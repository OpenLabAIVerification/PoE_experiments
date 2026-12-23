"""Bit-exact verification + 400 W cap benchmark of fast ldmatrix Tensor Core B=8 & B=64 fused GEMMs on H100 NVL."""
import ctypes
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gpu_common as GC

C_PRIME = 6993
P_PRIME = (1 << 32) - C_PRIME


def capture_graphs(torch, bodies):
    out = []
    for body in bodies:
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            body()
        out.append(g.replay)
    return out


def main():
    torch = GC.start_torch()
    mod_h = GC.CubinModule(torch, os.path.join(HERE, "build", "s2_32mp_honest.cubin"),
                           ["s2mp_enc_s2_v2", "s2mp_enc_w512_v2"])
    mod_tc = GC.CubinModule(torch, os.path.join(HERE, "build", "s2_32mp_gemm_tc.cubin"),
                            ["tc_b8_plain", "tc_b8_s2", "tc_b8_w512", "tc_b64_plain", "tc_b64_s2", "tc_b64_w512"])
    B0 = GC.base0_of(11)

    # 1. Bit-exactness check (plain == s2 == w512, and matches FP32 torch.mm!)
    print("=== [Verify] ldmatrix Tensor Core B=8 & B=64 ===", flush=True)
    N_t, K_t = 512, 5120
    W_p = (torch.randn((N_t, K_t), dtype=torch.bfloat16, device="cuda") * 0.05).contiguous()
    W_s2 = W_p.clone()
    W_w512 = W_p.clone()
    ss, ns, blk = GC.plan_rows(K_t // 4, N_t)
    for kn, Wt in [("s2mp_enc_s2_v2", W_s2), ("s2mp_enc_w512_v2", W_w512)]:
        mod_h.launch(kn, blk, 256, [
            ctypes.c_uint64(Wt.data_ptr()), ctypes.c_uint64(Wt.data_ptr()),
            ctypes.c_uint64(B0), ctypes.c_uint64(0), ctypes.c_uint32(N_t), ctypes.c_uint32(K_t // 4),
            ctypes.c_uint32(ss), ctypes.c_uint32(ns), ctypes.c_uint32(C_PRIME), ctypes.c_uint32(P_PRIME),
            ctypes.c_uint64(0)
        ])
    for B in (8, 64):
        X = (torch.randn((B, K_t), dtype=torch.bfloat16, device="cuda") * 0.25).contiguous()
        ref = torch.mm(X.float(), W_p.float().T).to(torch.bfloat16)
        ys = {}
        for suf, Wt in [("plain", W_p), ("s2", W_s2), ("w512", W_w512)]:
            Y = torch.empty((B, N_t), dtype=torch.bfloat16, device="cuda")
            mod_tc.launch(f"tc_b{B}_{suf}", (N_t + 63) // 64, 128, [
                ctypes.c_uint64(Wt.data_ptr()), ctypes.c_uint64(X.data_ptr()), ctypes.c_uint64(Y.data_ptr()),
                ctypes.c_uint64(B0), ctypes.c_uint32(N_t), ctypes.c_uint32(K_t),
                ctypes.c_uint32(C_PRIME), ctypes.c_uint32(P_PRIME)
            ])
            ys[suf] = Y
        torch.cuda.synchronize()
        assert torch.equal(ys["s2"], ys["plain"]), f"tc_b{B}_s2 != plain!"
        assert torch.equal(ys["w512"], ys["plain"]), f"tc_b{B}_w512 != plain!"
        err = (ys["plain"].float() - ref.float()).abs().max().item()
        assert err < 0.05, f"tc_b{B} err {err}"
        print(f"  PASS: tc_b{B} plain==s2==w512 BIT-EXACT; max_err vs FP32 ref = {err:.5f}", flush=True)

    # 2. Benchmark on Qwen3-32B gate_up [51200, 5120] (3 cold copies = 1.57 GB) at 400 W cap!
    N, K = 51200, 5120
    nb_w = N * K * 2
    NCH = 3
    Ws_plain = [(torch.randn((N, K), dtype=torch.bfloat16, device="cuda") * 0.02).contiguous() for _ in range(NCH)]
    Ws_enc = [torch.randint(-2**15, 2**15, (N, K), dtype=torch.int16, device="cuda").view(torch.bfloat16).contiguous() for _ in range(NCH)]
    Ws_plain_T = [w.T for w in Ws_plain]
    grid = (N + 63) // 64

    sampler = GC.Sampler()
    res_all = {}
    try:
        for B in (8, 64):
            X = (torch.randn((B, K), dtype=torch.bfloat16, device="cuda") * 0.1).contiguous()
            Y = torch.empty((B, N), dtype=torch.bfloat16, device="cuda")
            reps = 9
            nb_unit = nb_w * reps

            def mk_tc(kname, W_list):
                al = [[ctypes.c_uint64(Wt.data_ptr()), ctypes.c_uint64(X.data_ptr()), ctypes.c_uint64(Y.data_ptr()),
                       ctypes.c_uint64(B0), ctypes.c_uint32(N), ctypes.c_uint32(K),
                       ctypes.c_uint32(C_PRIME), ctypes.c_uint32(P_PRIME)] for Wt in W_list]
                def mk(sc):
                    def body():
                        for k in range(reps):
                            mod_tc.launch(kname, grid, 128, al[(sc + k) % NCH])
                    return body
                return capture_graphs(torch, [mk(c) for c in range(NCH)])

            def mk_cb():
                def mk(sc):
                    def body():
                        for k in range(reps):
                            torch.mm(X, Ws_plain_T[(sc + k) % NCH], out=Y)
                    return body
                return capture_graphs(torch, [mk(c) for c in range(NCH)])

            specs = [
                (f"tc_b{B}_plain",   mk_tc(f"tc_b{B}_plain", Ws_plain)),
                (f"tc_b{B}_s2_32mp", mk_tc(f"tc_b{B}_s2",    Ws_enc)),
                (f"tc_b{B}_w512",    mk_tc(f"tc_b{B}_w512",  Ws_enc)),
                (f"tc_b{B}_cublas",  mk_cb()),
            ]
            # Warmup
            for _, us in specs:
                for u in us:
                    u()
            torch.cuda.synchronize()

            summ = {}
            for k, us in specs:
                s_ms_list = []
                idx = 0
                for _ in range(12):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()
                    time.sleep(0.06)
                    e0.record()
                    us[idx % NCH]()
                    idx += 1
                    e1.record()
                    e1.synchronize()
                    s_ms_list.append(e0.elapsed_time(e1) / reps)

                all_ms = []
                rds = []
                for rd in range(3):
                    time.sleep(0.4)
                    ci = [0]
                    def lfn(u=us, c=ci):
                        u[c[0] % NCH]()
                        c[0] += 1
                    r = GC.b2b_cap(torch, lfn, 2.8, float(np.median(s_ms_list)) * reps, sampler, warm_s=0.9)
                    all_ms.extend([m / reps for m in r["steady_ms"]])
                    nv = r.get("nvml", {})
                    pj = (nv["energy_j"] / (nb_unit * len(r["steady_ms"])) * 1e12) if (nv.get("energy_j") and r["steady_ms"]) else None
                    rds.append(dict(round=rd, sm_mhz=nv.get("sm_mhz_median"),
                                    power_w=nv.get("power_from_energy_w") or nv.get("power_w_median"), pj_b=pj))
                c_ms = float(np.median(all_ms))
                summ[k] = dict(
                    single_ms=float(np.median(s_ms_list)),
                    cap_ms=c_ms,
                    cap_gbs=nb_w / (c_ms / 1e3) / 1e9,
                    cap_sm_mhz=float(np.median([x["sm_mhz"] for x in rds if x["sm_mhz"]])),
                    cap_power_w=float(np.median([x["power_w"] for x in rds if x["power_w"]])),
                    cap_pj_b=float(np.median([x["pj_b"] for x in rds if x["pj_b"]])),
                )
            p_ms = summ[f"tc_b{B}_plain"]["cap_ms"]
            cb_ms = summ[f"tc_b{B}_cublas"]["cap_ms"]
            print(f"\n  --- Fast Tensor Core Batch B={B} (gate_up [51200, 5120], 524.3 MB) ---", flush=True)
            print(f"  {'variant':18s} {'single ms':>10s} {'cap ms':>9s} {'cap GB/s':>9s} {'vs plain':>9s} {'vs cuBLAS':>10s} {'MHz':>6s} {'W':>6s} {'pJ/B':>7s}", flush=True)
            for k, _ in specs:
                r = summ[k]
                r["ratio_vs_plain"] = r["cap_ms"] / p_ms
                r["ratio_vs_cublas"] = r["cap_ms"] / cb_ms
                print(f"  {k:18s} {r['single_ms']:10.3f} {r['cap_ms']:9.3f} {r['cap_gbs']:9.1f} "
                      f"{r['ratio_vs_plain']:8.3f}x {r['ratio_vs_cublas']:9.3f}x {r['cap_sm_mhz']:6.0f} "
                      f"{r['cap_power_w']:6.1f} {r['cap_pj_b']:7.1f}", flush=True)
            res_all[f"B{B}"] = summ
    finally:
        sampler.stop()

    out_path = os.path.join(HERE, "gemm_tc_bench.json")
    with open(out_path, "w") as f:
        json.dump(res_all, f, indent=2)
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
