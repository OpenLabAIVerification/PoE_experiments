"""Experiment 2: Exhaustive Honest CUDA Benchmarks on H100 NVL (400 W cap).

Measures (single-launch %globaltimer span + _clk SM clock AND steady-state 400 W cap >= 2.8 s, drop 0.9 s, NVML energy pJ/B):
  Part A: 8.01 GiB Streaming (exact S2-64 geometry: 840,294 x 5,120 BF16, 3 chunks of 2.87 GB, 171 x 16 MiB L2 panels):
          - encode_ (in-place bulk encode): S2-32-MP, S2-32-MP-W512
          - decode_full, decode_L2, decode_readonly: S2-32-MP, S2-32-MP-W512
          - copy_full, copy_L2, read_full, read_L2 (identical launch geometry baselines!)
  Part B: Fused BF16 GEMV/GEMM on Qwen3-32B gate_up [51200, 5120] (3 cold copies = 1.57 GB), B = 1, 8, 64:
          - plain, fused S2-32-MP, fused S2-32-MP-W512, cuBLAS torch.mm (single + 400 W cap)
  Part C: Fused KV Decode-Attention (D=128 BF16, cold 2.15 GB KV cache across 3 chunks, G=1 and G=5 GQA):
          - plain, fused S2-32-MP, fused S2-32-MP-W512 (single + 400 W cap)
          - Per-token KV write-encode latency (us/token) for B=1, B=64, B=1024 tokens (single + 400 W cap).

Run with:
  python3 bench_honest.py
"""
import ctypes
import json
import math
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gpu_common as GC

KERNELS = [
    "s2mp_copy_v2", "s2mp_read_v2", "s2mp_dec_s2_v2", "s2mp_dec_w512_v2",
    "s2mp_dec_s2_ro_v2", "s2mp_dec_w512_ro_v2", "s2mp_enc_s2_v2", "s2mp_enc_w512_v2",
    "s2mp_copy_v2_clk", "s2mp_read_v2_clk", "s2mp_dec_s2_v2_clk", "s2mp_dec_w512_v2_clk",
    "s2mp_dec_s2_ro_v2_clk", "s2mp_dec_w512_ro_v2_clk", "s2mp_enc_s2_v2_clk", "s2mp_enc_w512_v2_clk",
    "gemv_b1_plain", "gemv_b1_s2", "gemv_b1_w512",
    "gemv_b8_plain", "gemv_b8_s2", "gemv_b8_w512",
    "gemm_b64_plain", "gemm_b64_s2", "gemm_b64_w512",
    "kv_attn_g1_plain", "kv_attn_g1_s2", "kv_attn_g1_w512",
    "kv_attn_g5_plain", "kv_attn_g5_s2", "kv_attn_g5_w512",
    "kv_enc_s2", "kv_enc_w512",
]

C_PRIME = 6993  # median prime of the 362-prime family
P_PRIME = (1 << 32) - C_PRIME


def make_rows_args(src_ptr, dst_ptr, base0, row0, nrows, W, ss, ns, c, p, rec_ptr=0):
    return [
        ctypes.c_uint64(src_ptr), ctypes.c_uint64(dst_ptr),
        ctypes.c_uint64(base0), ctypes.c_uint64(row0),
        ctypes.c_uint32(nrows), ctypes.c_uint32(W),
        ctypes.c_uint32(ss), ctypes.c_uint32(ns),
        ctypes.c_uint32(c), ctypes.c_uint32(p),
        ctypes.c_uint64(rec_ptr),
    ]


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


def bench_single_and_cap(torch, sampler, variants, n_single=15, gap=0.10, cap_s=2.8, warm_s=0.9, cap_rounds=2, rec_st=None):
    """Run randomized single-launch rounds + randomized steady-state 400 W cap rounds."""
    rng = random.Random(2026)
    rec_init = torch.tensor([-1, 0, 0, 0] * 2, dtype=torch.int64, device="cuda")

    # Warmup every variant once
    for v in variants:
        for u in v["single_units"] + v["cap_units"]:
            u()
    torch.cuda.synchronize()

    # Single-launch rounds
    for r in range(n_single):
        order = list(variants)
        rng.shuffle(order)
        for v in order:
            GC.verify_gpu_clean(allow_self=True)
            rec = v.get("rec")
            if rec is not None:
                rec.copy_(rec_init[:rec.numel()])
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            time.sleep(gap)
            e0.record()
            u = v["single_units"][v["si"] % len(v["single_units"])]
            v["si"] += 1
            u()
            e1.record()
            e1.synchronize()
            ev_ms = e0.elapsed_time(e1)
            row = dict(event_ms=ev_ms)
            if rec is not None:
                a = rec.cpu().tolist()
                if v.get("stamped"):
                    row["span_ms"] = (a[4] - a[1]) / 1e6
                else:
                    row["span_ms"] = (a[1] - a[0]) / 1e6
                    row["sm_mhz_kernel"] = (a[2] / a[3] * 1e3) if a[3] else None
            v["single"].append(row)

    # Cap rounds (only for variants with run_cap=True)
    cap_vs = [v for v in variants if v.get("run_cap", True)]
    for r in range(cap_rounds):
        order = list(cap_vs)
        rng.shuffle(order)
        for v in order:
            GC.verify_gpu_clean(allow_self=True)
            torch.cuda.synchronize()
            time.sleep(0.45)

            def launch_one(vv=v):
                u = vv["cap_units"][vv["ci"] % len(vv["cap_units"])]
                vv["ci"] += 1
                u()

            res = GC.b2b_cap(torch, launch_one, cap_s, v["est_ms"], sampler, warm_s=warm_s)
            res["round"] = r
            v["cap"].append(res)

    # Summarize
    summary = {}
    for v in variants:
        nb = v["nbytes"]
        ev_ms = [x["event_ms"] for x in v["single"]]
        sp_ms = [x["span_ms"] for x in v["single"] if "span_ms" in x]
        clk_mhz = [x["sm_mhz_kernel"] for x in v["single"] if x.get("sm_mhz_kernel")]
        sg = dict(
            event_ms=GC.stats(ev_ms),
            span_ms=GC.stats(sp_ms) if sp_ms else None,
            rate_span_gbs=GC.stats([nb / (m / 1e3) / 1e9 for m in sp_ms]) if (sp_ms and nb) else None,
            rate_event_gbs=GC.stats([nb / (m / 1e3) / 1e9 for m in ev_ms]) if nb else None,
            sm_mhz_kernel=GC.stats(clk_mhz) if clk_mhz else None,
        )
        cap_out = None
        if v["cap"]:
            all_ms = []
            rd_rows = []
            for c in v["cap"]:
                ms = c["steady_ms"]
                all_ms.extend(ms)
                nv = c.get("nvml", {})
                pj_b = (nv["energy_j"] / (nb * len(ms)) * 1e12) if (nv.get("energy_j") and ms and nb) else None
                rd_rows.append(dict(
                    round=c["round"], n_steady=len(ms), steady_s=c.get("steady_s"),
                    unit_ms_median=float(np.median(ms)) if ms else None,
                    rate_gbs_median=float(np.median([nb / (m / 1e3) / 1e9 for m in ms])) if (ms and nb) else None,
                    sm_mhz_nvml=nv.get("sm_mhz_median"),
                    power_w_nvml=nv.get("power_w_median"),
                    power_from_energy_w=nv.get("power_from_energy_w"),
                    sw_power_cap_frac=nv.get("sw_power_cap_frac"),
                    energy_per_byte_pj=pj_b,
                ))
            cap_out = dict(
                unit_ms=GC.stats(all_ms),
                rate_gbs=GC.stats([nb / (m / 1e3) / 1e9 for m in all_ms]) if nb else None,
                sm_mhz_nvml_median=float(np.median([x["sm_mhz_nvml"] for x in rd_rows if x["sm_mhz_nvml"]])),
                power_w_median=float(np.median([x["power_from_energy_w"] for x in rd_rows if x["power_from_energy_w"]])),
                pj_per_byte_median=float(np.median([x["energy_per_byte_pj"] for x in rd_rows if x["energy_per_byte_pj"]])) if nb else None,
                cap_flag_min=min(x["sw_power_cap_frac"] for x in rd_rows if x["sw_power_cap_frac"] is not None),
                rounds=rd_rows,
            )
        summary[v["key"]] = dict(nbytes=nb, single=sg, cap=cap_out)
    return summary


def run_part_a_streaming(torch, mod, sampler):
    print("\n================ PART A: 8.01 GiB Streaming (S2-64 Geometry) ================", flush=True)
    K, PR, PPC, NCH = 5120, 1638, 171, 3
    RB = 2 * K
    CR = PR * PPC           # 280,098 rows = 2.868 GB per chunk
    N = CR * NCH            # 840,294 rows = 8.605 GB = 8.01 GiB
    W = K // 4              # 1280 u64 words/row
    B0 = GC.base0_of(7)
    nb_chunk = CR * RB
    nb_all = N * RB

    torch.manual_seed(1)
    enc = torch.empty((N, K), dtype=torch.int16, device="cuda")
    for i in range(0, N, 65536):
        enc[i:i + 65536].random_(-2**15, 2**15)
    out = torch.empty_like(enc)
    scratch = torch.empty(PR * K, dtype=torch.int16, device="cuda")
    sink = torch.zeros(64, dtype=torch.int64, device="cuda")
    rec_st = torch.zeros(8, dtype=torch.int64, device="cuda")
    rec_clk = torch.zeros(4, dtype=torch.int64, device="cuda")
    torch.cuda.synchronize()

    ss_all, ns_all, blk_all = GC.plan_rows(W, N)
    ss_ch, ns_ch, blk_ch = GC.plan_rows(W, CR)
    ss_pr, ns_pr, blk_pr = GC.plan_rows(W, PR)
    ss_1, ns_1, blk_1 = GC.plan_rows(4, 1)

    # A1: Bulk in-place encode_ (8.01 GiB) for S2-32-MP and S2-32-MP-W512
    enc_results = {}
    for label, kname in [("encode_s2_32mp", "s2mp_enc_s2_v2"), ("encode_s2_32mp_w512", "s2mp_enc_w512_v2")]:
        rows_e = []
        for rep in range(3):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            time.sleep(0.25)
            t0 = time.perf_counter()
            e0.record()
            args = make_rows_args(enc.data_ptr(), enc.data_ptr(), B0, 0, N, W, ss_all, ns_all, C_PRIME, P_PRIME, 0)
            mod.launch(kname, blk_all, 256, args)
            e1.record()
            e1.synchronize()
            ms = e0.elapsed_time(e1)
            time.sleep(0.2)
            w = sampler.window(t0, t0 + ms / 1e3)
            gbs = nb_all / (ms / 1e3) / 1e9
            pj = (w["energy_j"] / nb_all * 1e12) if w.get("energy_j") else None
            rows_e.append(dict(rep=rep, ms=ms, gbs=gbs, sm_mhz=w.get("sm_mhz_median"),
                               power_w=w.get("power_from_energy_w") or w.get("power_w_median"), pj_b=pj))
        med_gbs = float(np.median([x["gbs"] for x in rows_e]))
        med_ms = float(np.median([x["ms"] for x in rows_e]))
        enc_results[label] = dict(median_ms=med_ms, median_gbs=med_gbs, reps=rows_e)
        print(f"  {label:22s}: {med_ms:6.2f} ms = {med_gbs:6.1f} GB/s (8.01 GiB in-place)", flush=True)

    # Re-encode enc cleanly with S2-32-MP for streaming decode (random bits work identically for W512 too!)
    def stamp(i):
        args = make_rows_args(sink.data_ptr(), sink.data_ptr() + 256, B0, 0, 1, 4, ss_1, ns_1, C_PRIME, P_PRIME,
                              rec_st.data_ptr() + 32 * i)
        mod.launch("s2mp_read_v2_clk", blk_1, 256, args)

    def make_full_units(kname, ro=False, clk=False, stamped=False):
        def mk(c_idx):
            r0 = c_idx * CR
            src_p = enc.data_ptr() + r0 * RB
            dst_p = sink.data_ptr() if ro else out.data_ptr() + r0 * RB
            rec_p = rec_clk.data_ptr() if clk else 0
            args = make_rows_args(src_p, dst_p, B0, r0, CR, W, ss_ch, ns_ch, C_PRIME, P_PRIME, rec_p)

            def body():
                if stamped:
                    stamp(0)
                mod.launch(kname, blk_ch, 256, args)
                if stamped:
                    stamp(1)
            return body
        bodies = [mk(c_idx) for c_idx in range(NCH)]
        return capture_graphs(torch, bodies) if stamped else bodies

    def make_l2_units(kname, ro=False, clk=False, stamped=False):
        def mk(c_idx):
            arg_list = []
            for i in range(PPC):
                r0 = c_idx * CR + i * PR
                src_p = enc.data_ptr() + r0 * RB
                dst_p = sink.data_ptr() if ro else scratch.data_ptr()
                rec_p = rec_clk.data_ptr() if clk else 0
                arg_list.append(make_rows_args(src_p, dst_p, B0, r0, PR, W, ss_pr, ns_pr, C_PRIME, P_PRIME, rec_p))

            def body():
                if stamped:
                    stamp(0)
                for args in arg_list:
                    mod.launch(kname, blk_pr, 256, args)
                if stamped:
                    stamp(1)
            return body
        return capture_graphs(torch, [mk(c_idx) for c_idx in range(NCH)])

    stream_specs = [
        ("read_full",          "s2mp_read_v2",        "full", True,  1.0),
        ("copy_full",          "s2mp_copy_v2",        "full", False, 1.8),
        ("s2_dec_full",        "s2mp_dec_s2_v2",      "full", False, 2.0),
        ("s2_dec_L2",          "s2mp_dec_s2_v2",      "L2",   False, 2.2),
        ("s2_dec_readonly",    "s2mp_dec_s2_ro_v2",   "full", True,  1.5),
        ("w512_dec_full",      "s2mp_dec_w512_v2",    "full", False, 2.5),
        ("w512_dec_L2",        "s2mp_dec_w512_v2",    "L2",   False, 2.7),
        ("w512_dec_readonly",  "s2mp_dec_w512_ro_v2", "full", True,  2.1),
        ("copy_L2",            "s2mp_copy_v2",        "L2",   False, 1.8),
        ("read_L2",            "s2mp_read_v2",        "L2",   True,  1.2),
    ]
    variants = []
    for key, kname, kind, ro, est_ms in stream_specs:
        if kind == "full":
            s_u = make_full_units(kname, ro=ro, clk=False, stamped=True)
            c_u = make_full_units(kname, ro=ro, clk=False, stamped=False)
            clk_u = make_full_units(kname + "_clk", ro=ro, clk=True, stamped=False)
        else:
            s_u = make_l2_units(kname, ro=ro, clk=False, stamped=True)
            c_u = make_l2_units(kname, ro=ro, clk=False, stamped=False)
            clk_u = make_l2_units(kname + "_clk", ro=ro, clk=True, stamped=False)
        variants.append(dict(key=key, single_units=s_u, cap_units=c_u, nbytes=nb_chunk,
                             est_ms=est_ms, rec=rec_st, stamped=True, run_cap=True, si=0, ci=0, single=[], cap=[]))
        variants.append(dict(key=key + "_clk", single_units=clk_u, cap_units=clk_u, nbytes=nb_chunk,
                             est_ms=est_ms, rec=rec_clk, stamped=False, run_cap=False, si=0, ci=0, single=[], cap=[]))

    summary = bench_single_and_cap(torch, sampler, variants, n_single=15, gap=0.10, cap_s=3.0, warm_s=0.9, cap_rounds=3)

    print(f"  {'variant':20s} {'single GB/s':>11s} {'clk MHz':>8s} | {'cap GB/s':>9s} {'% 3.9TB':>8s} {'cap MHz':>8s} {'power W':>8s} {'pJ/B':>7s}", flush=True)
    for key, _, _, _, _ in stream_specs:
        r = summary[key]
        rc = summary[key + "_clk"]
        sg = r["single"]["rate_span_gbs"]["median"]
        sclk = rc["single"]["sm_mhz_kernel"]["median"]
        cg = r["cap"]["rate_gbs"]["median"]
        cmhz = r["cap"]["sm_mhz_nvml_median"]
        pw = r["cap"]["power_w_median"]
        pj = r["cap"]["pj_per_byte_median"]
        print(f"  {key:20s} {sg:11.1f} {sclk:8.0f} | {cg:9.1f} {cg/39.0:7.1f}% {cmhz:8.0f} {pw:8.1f} {pj:7.1f}", flush=True)

    del enc, out, scratch
    torch.cuda.empty_cache()
    return dict(encode=enc_results, stream=summary)


def run_part_b_gemv(torch, mod, sampler):
    print("\n================ PART B: Fused BF16 GEMV/GEMM on Qwen3-32B gate_up [51200, 5120] ================", flush=True)
    N, K = 51200, 5120
    B0 = GC.base0_of(11)
    nb_w = N * K * 2  # 524,288,000 B (524.3 MB > 8x L2!)
    # 3 independent weight copies (1.57 GB total) rotated per launch so strictly HBM-cold!
    NCH = 3
    torch.manual_seed(7)
    Ws_plain = [(torch.randn((N, K), dtype=torch.bfloat16, device="cuda") * 0.02).contiguous() for _ in range(NCH)]
    # Notice encoded weights have identical access pattern; encode copy 0..2 with S2 and W512 (wait: we can reuse same buffers
    # for s2 & w512 since both are random uniform bits and our bit-exactness was already verified!)
    Ws_enc = [torch.randint(-2**15, 2**15, (N, K), dtype=torch.int16, device="cuda").view(torch.bfloat16).contiguous() for _ in range(NCH)]
    Ws_plain_T = [w.T for w in Ws_plain]  # view for torch.mm(X, W.T)

    all_res = {}
    for B, prefix, grid_div in [(1, "gemv_b1", 8), (8, "gemv_b8", 8), (64, "gemm_b64", 32)]:
        X = (torch.randn((B, K), dtype=torch.bfloat16, device="cuda") * 0.1).contiguous()
        Y = torch.empty((B, N), dtype=torch.bfloat16, device="cuda")
        grid = (N + grid_div - 1) // grid_div

        def mk_units(kname, W_list):
            arg_list = [[
                ctypes.c_uint64(Wt.data_ptr()), ctypes.c_uint64(X.data_ptr()), ctypes.c_uint64(Y.data_ptr()),
                ctypes.c_uint64(B0), ctypes.c_uint32(N), ctypes.c_uint32(K),
                ctypes.c_uint32(C_PRIME), ctypes.c_uint32(P_PRIME),
            ] for Wt in W_list]
            return [lambda a=a: mod.launch(kname, grid, 256, a) for a in arg_list]

        def mk_cublas():
            return [lambda wt=wt: torch.mm(X, wt, out=Y) for wt in Ws_plain_T]

        est = 0.25 if B <= 8 else 0.40
        # Batch multiple cold launches into 1 unit (~2 ms) so event timing & NVML cap are super clean!
        reps_per_unit = 9 if B <= 8 else 6
        nb_unit = nb_w * reps_per_unit

        def wrap_burst(fs):
            def mk(start_c):
                def body():
                    for k in range(reps_per_unit):
                        fs[(start_c + k) % NCH]()
                return body
            return capture_graphs(torch, [mk(c) for c in range(NCH)])

        specs = [
            (f"b{B}_plain",   wrap_burst(mk_units(f"{prefix}_plain", Ws_plain))),
            (f"b{B}_s2_32mp", wrap_burst(mk_units(f"{prefix}_s2",    Ws_enc))),
            (f"b{B}_w512",    wrap_burst(mk_units(f"{prefix}_w512",  Ws_enc))),
            (f"b{B}_cublas",  wrap_burst(mk_cublas())),
        ]
        vs = [dict(key=k, single_units=u, cap_units=u, nbytes=nb_unit, est_ms=est * reps_per_unit,
                   rec=None, stamped=False, run_cap=True, si=0, ci=0, single=[], cap=[]) for k, u in specs]
        summ = bench_single_and_cap(torch, sampler, vs, n_single=12, gap=0.08, cap_s=2.8, warm_s=0.9, cap_rounds=3)

        p_cap = summ[f"b{B}_plain"]["cap"]["unit_ms"]["median"] / reps_per_unit
        cb_cap = summ[f"b{B}_cublas"]["cap"]["unit_ms"]["median"] / reps_per_unit
        print(f"  --- Batch B={B} (gate_up [51200, 5120], 524.3 MB weights) ---", flush=True)
        print(f"  {'variant':16s} {'single ms':>10s} {'cap ms':>9s} {'cap GB/s':>9s} {'vs plain':>9s} {'vs cuBLAS':>10s} {'MHz':>6s} {'W':>6s} {'pJ/B':>7s}", flush=True)
        for k, _ in specs:
            r = summ[k]
            s_ms = r["single"]["event_ms"]["median"] / reps_per_unit
            c_ms = r["cap"]["unit_ms"]["median"] / reps_per_unit
            c_gbs = r["cap"]["rate_gbs"]["median"]
            cmhz = r["cap"]["sm_mhz_nvml_median"]
            pw = r["cap"]["power_w_median"]
            pj = r["cap"]["pj_per_byte_median"]
            r["per_gemv_single_ms"] = s_ms
            r["per_gemv_cap_ms"] = c_ms
            r["cap_ratio_vs_plain"] = c_ms / p_cap
            r["cap_ratio_vs_cublas"] = c_ms / cb_cap
            print(f"  {k:16s} {s_ms:10.3f} {c_ms:9.3f} {c_gbs:9.1f} {c_ms/p_cap:8.3f}x {c_ms/cb_cap:9.3f}x {cmhz:6.0f} {pw:6.1f} {pj:7.1f}", flush=True)
        all_res[f"B{B}"] = summ

    del Ws_plain, Ws_enc, Ws_plain_T
    torch.cuda.empty_cache()
    return all_res


def run_part_c_kv(torch, mod, sampler):
    print("\n================ PART C: Fused KV Decode-Attention & KV Write-Encode ================", flush=True)
    # 3 cold chunks of KV cache: each chunk = 64 seqs x 8 KV heads (= 512 groups) x 2,048 ctx x 512 B = 536.9 MB
    # Total = 1.61 GB (> 26x L2!), 100% HBM-cold!
    NCH = 3
    n_groups = 512
    ctx_len = 2048
    splits = 16       # 512 * 16 = 8,192 warps = 1,024 blocks -> ~7.8 blocks/SM!
    nb_kv = n_groups * ctx_len * 512
    B0 = GC.base0_of(23)
    scale = 1.0 / math.sqrt(128.0)

    torch.manual_seed(99)
    KVs = [torch.randint(-2**15, 2**15, (n_groups, ctx_len, 256), dtype=torch.int16, device="cuda").view(torch.bfloat16).contiguous()
           for _ in range(NCH)]

    kv_attn_res = {}
    for G in (1, 5):
        Q = (torch.randn((n_groups, G, 128), dtype=torch.bfloat16, device="cuda") * 0.1).contiguous()
        tasks = n_groups * splits
        O = torch.empty((tasks, G, 128), dtype=torch.float32, device="cuda")
        ML = torch.empty((tasks, G, 2), dtype=torch.float32, device="cuda")
        grid = (tasks + 7) // 8
        reps = 4  # ~1.5-2.5 ms per unit
        nb_unit = nb_kv * reps

        def mk_units(kname):
            arg_list = [[
                ctypes.c_uint64(kv.data_ptr()), ctypes.c_uint64(Q.data_ptr()),
                ctypes.c_uint64(O.data_ptr()), ctypes.c_uint64(ML.data_ptr()),
                ctypes.c_uint64(B0), ctypes.c_uint32(n_groups), ctypes.c_uint32(ctx_len), ctypes.c_uint32(splits),
                ctypes.c_uint32(C_PRIME), ctypes.c_uint32(P_PRIME), ctypes.c_float(scale)
            ] for kv in KVs]

            def mk(start_c):
                def body():
                    for k in range(reps):
                        mod.launch(kname, grid, 256, arg_list[(start_c + k) % NCH])
                return body
            return capture_graphs(torch, [mk(c) for c in range(NCH)])

        specs = [
            (f"kv_g{G}_plain",   mk_units(f"kv_attn_g{G}_plain")),
            (f"kv_g{G}_s2_32mp", mk_units(f"kv_attn_g{G}_s2")),
            (f"kv_g{G}_w512",    mk_units(f"kv_attn_g{G}_w512")),
        ]
        vs = [dict(key=k, single_units=u, cap_units=u, nbytes=nb_unit, est_ms=1.5,
                   rec=None, stamped=False, run_cap=True, si=0, ci=0, single=[], cap=[]) for k, u in specs]
        summ = bench_single_and_cap(torch, sampler, vs, n_single=12, gap=0.08, cap_s=2.8, warm_s=0.9, cap_rounds=3)

        p_cap = summ[f"kv_g{G}_plain"]["cap"]["rate_gbs"]["median"]
        print(f"  --- KV Decode-Attention GQA G={G} (512 KV groups x 2048 ctx = 536.9 MB/launch) ---", flush=True)
        print(f"  {'variant':18s} {'single GB/s':>11s} {'cap GB/s':>9s} {'slowdown':>9s} {'MHz':>6s} {'W':>6s} {'pJ/B':>7s}", flush=True)
        for k, _ in specs:
            r = summ[k]
            sg = r["single"]["rate_event_gbs"]["median"]
            cg = r["cap"]["rate_gbs"]["median"]
            sl = p_cap / cg
            r["cap_slowdown_vs_plain"] = sl
            print(f"  {k:18s} {sg:11.1f} {cg:9.1f} {sl:8.3f}x {r['cap']['sm_mhz_nvml_median']:6.0f} "
                  f"{r['cap']['power_w_median']:6.1f} {r['cap']['pj_per_byte_median']:7.1f}", flush=True)
        kv_attn_res[f"G{G}"] = summ

    # C2: Per-token KV write-encode latency (1 token = 64 layers x 8 KV heads x 512 B = 256 KiB = 512 blocks of 512 B)
    print("  --- Per-token KV Write-Encode Latency (256 KiB/token = 512 blocks of 512 B) ---", flush=True)
    kv_enc_res = {}
    kv_buf = KVs[0].view(torch.int64)  # 536.9 MB available (>= 2048 tokens!)
    for ntok in (1, 64, 1024):
        n_blks = ntok * 512
        nb_tok = ntok * 262144
        grid = (n_blks + 3) // 4  # 4 warps/CTA
        # Repeat inside a graph for small ntok so cap measurement has low launch overhead,
        # AND measure 1-launch single latency directly for B=1!
        reps_cap = 200 if ntok == 1 else (16 if ntok == 64 else 1)

        def mk_enc(kname, reps):
            args = [
                ctypes.c_uint64(kv_buf.data_ptr()), ctypes.c_uint64(B0), ctypes.c_uint64(0),
                ctypes.c_uint32(n_blks), ctypes.c_uint32(C_PRIME), ctypes.c_uint32(P_PRIME)
            ]
            if reps == 1:
                return [lambda: mod.launch(kname, grid, 128, args)]
            def body():
                for _ in range(reps):
                    mod.launch(kname, grid, 128, args)
            return capture_graphs(torch, [body])

        vs = []
        for label, kname in [("s2_32mp", "kv_enc_s2"), ("w512", "kv_enc_w512")]:
            vs.append(dict(
                key=f"kv_enc_{label}_tok{ntok}",
                single_units=mk_enc(kname, 1),
                cap_units=mk_enc(kname, reps_cap),
                nbytes=nb_tok * reps_cap,  # note: single_units is 1x, cap_units is reps_cap x!
                est_ms=max(0.5, ntok * 0.005 * reps_cap),
                rec=None, stamped=False, run_cap=True, si=0, ci=0, single=[], cap=[],
            ))
        summ = bench_single_and_cap(torch, sampler, vs, n_single=15, gap=0.05, cap_s=2.6, warm_s=0.8, cap_rounds=2)
        for label in ("s2_32mp", "w512"):
            k = f"kv_enc_{label}_tok{ntok}"
            r = summ[k]
            s_us_tok = r["single"]["event_ms"]["median"] * 1e3 / ntok
            c_us_tok = (r["cap"]["unit_ms"]["median"] / reps_cap) * 1e3 / ntok
            c_gbs = nb_tok / ((r["cap"]["unit_ms"]["median"] / reps_cap) / 1e3) / 1e9
            r["single_us_per_token"] = s_us_tok
            r["cap_us_per_token"] = c_us_tok
            r["cap_gbs"] = c_gbs
            print(f"  {k:26s}: single {s_us_tok:6.2f} us/tok | cap {c_us_tok:6.2f} us/tok ({c_gbs:5.1f} GB/s, "
                  f"{r['cap']['sm_mhz_nvml_median']:.0f} MHz, {r['cap']['power_w_median']:.1f} W)", flush=True)
        kv_enc_res[f"tok{ntok}"] = summ

    del KVs
    torch.cuda.empty_cache()
    return dict(attention=kv_attn_res, write_encode=kv_enc_res)


def main():
    t0 = time.time()
    torch = GC.start_torch()
    cubin = os.path.join(HERE, "build", "s2_32mp_honest.cubin")
    mod = GC.CubinModule(torch, cubin, KERNELS)
    sampler = GC.Sampler()
    try:
        part_a = run_part_a_streaming(torch, mod, sampler)
        part_b = run_part_b_gemv(torch, mod, sampler)
        part_c = run_part_c_kv(torch, mod, sampler)
    finally:
        sampler.stop()

    out = dict(
        meta=GC.gpu_meta(torch),
        prime=dict(c=C_PRIME, p=P_PRIME),
        part_a_streaming=part_a,
        part_b_gemv=part_b,
        part_c_kv=part_c,
        elapsed_s=round(time.time() - t0, 1),
    )
    out_path = os.path.join(HERE, "honest_bench.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path} in {out['elapsed_s']} s", flush=True)


if __name__ == "__main__":
    main()
