"""This card's achievable ceilings, measured.

1. cuBLAS BF16 GEMM speed (torch.mm) over Qwen3-32B's four layer GEMMs (qkv 5,120 -> 10,240; o_proj 8,192 -> 5,120;
   gate_up 5,120 -> 51,200; down 25,600 -> 5,120) at token counts 1 to 16,384, plus square GEMMs (4,096^3, 8,192^3,
   16,384^3). Each configuration is a CUDA graph of back-to-back GEMMs replayed for --warm seconds, then timed over
   --window seconds (CUDA events); configurations run in a new random order in every round (--rounds), back to back,
   so the card stays at its power-capped clock. Then the largest shapes again for longer (--long-warm, --long-window)
   and once after a rest (--rest seconds idle, first ~20 ms timed: the clock before the power cap bites).
2. Memory read bandwidth: torch reductions that read a --read-gib buffer once and write a scalar (sum over a float32
   view, amax over BF16, max over an int64 view), sustained (back to back) and rested (one pass after --rest-read
   seconds idle). Interleaved rounds.

Every timed window also records NVML's SM clock and power. Output: one JSON row (baseline/results/ceilings.json).

    python baseline/ceilings.py [--rounds 5] [--out baseline/results/ceilings.json]
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ADVERTISED = dict(bf16_dense_tflops=835.5, hbm_tb_s=3.9,
                  source="H100 NVL datasheet: BF16 Tensor Core 1,671 TFLOPS with sparsity (dense = half), 3.9 TB/s")


def graph_of(fn, calls, stream):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for _ in range(calls):
            fn()
    torch.cuda.synchronize()
    return g


class Cfg:
    """One GEMM configuration: a graph of `calls` back-to-back GEMMs (each >= ~10 ms per graph replay)."""

    def __init__(self, name, m, K, N, bufs, stream):
        self.name, self.m, self.K, self.N = name, m, K, N
        a = bufs["a"][:m * K].view(m, K)
        w = bufs["w_" + name] if ("w_" + name) in bufs else bufs["wsq"][:N * K].view(N, K)
        out = bufs["out"][:m * N].view(m, N)
        self.fn = lambda: torch.mm(a, w.t(), out=out)
        self.flop = 2.0 * m * K * N
        self.bytes = 2.0 * (m * K + N * K + m * N)
        self.fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(5):
            self.fn()
        e1.record()
        torch.cuda.synchronize()
        t1 = e0.elapsed_time(e1) / 5 / 1e3
        self.calls = int(min(2000, max(1, np.ceil(0.01 / t1))))
        self.g = graph_of(self.fn, self.calls, stream)

    def run(self, warm, window, sampler):
        """Replay for `warm` seconds, then time `window` seconds; returns (seconds per GEMM, NVML window)."""
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < warm:
            self.g.replay()
            torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        h0 = time.perf_counter()
        e0.record()
        k = 0
        while True:
            self.g.replay()
            k += 1
            if k % 4 == 0:
                torch.cuda.synchronize()
                if time.perf_counter() - h0 >= window:
                    break
        e1.record()
        torch.cuda.synchronize()
        h1 = time.perf_counter()
        return e0.elapsed_time(e1) / 1e3 / (k * self.calls), sampler.window(h0, h1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warm", type=float, default=0.3)
    ap.add_argument("--window", type=float, default=0.3)
    ap.add_argument("--long-warm", type=float, default=3.0)
    ap.add_argument("--long-window", type=float, default=1.0)
    ap.add_argument("--rest", type=float, default=2.0)
    ap.add_argument("--read-gib", type=float, default=16.0)
    ap.add_argument("--rest-read", type=float, default=0.5)
    ap.add_argument("--quick", action="store_true", help="a short functional run (1 round, few configurations)")
    ap.add_argument("--out", default=os.path.join(C.BASE, "results", "ceilings.json"))
    a = ap.parse_args()
    C.assert_gpu_free()
    torch.manual_seed(0)
    random.seed(1)
    smp = C.Sampler()
    s = torch.cuda.Stream()
    ms = [1, 8, 32, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    if a.quick:
        ms, a.rounds, a.warm, a.window, a.long_warm, a.long_window, a.rest = [1, 512, 8192], 1, 0.1, 0.1, 0.3, 0.2, 0.3
    M = max(ms)
    bf = torch.bfloat16
    bufs = dict(a=torch.randn(M * C.INTER, dtype=bf, device="cuda"),
                out=torch.empty(M * 2 * C.INTER, dtype=bf, device="cuda"),
                wsq=torch.randn(16384 * 16384, dtype=bf, device="cuda") / 128)
    bufs["a"] /= 8
    for name, (K, N) in list(C.GEMMS.items()) + [("lm_head", C.LM_HEAD)]:
        bufs["w_" + name] = torch.randn(N, K, dtype=bf, device="cuda") / K ** 0.5
    cfgs = [Cfg(name, m, K, N, bufs, s) for name, (K, N) in C.GEMMS.items() for m in ms]
    cfgs += [Cfg("lm_head", m, *C.LM_HEAD, bufs, s) for m in ms if m <= 512]
    for d in (4096, 8192, 16384):
        if a.quick and d != 8192:
            continue
        cfgs.append(Cfg(f"square{d}", d, d, d, bufs, s))
    print(f"{len(cfgs)} GEMM configurations; rounds {a.rounds}", flush=True)
    res = {c: [] for c in range(len(cfgs))}
    clk = {c: [] for c in range(len(cfgs))}
    for r in range(a.rounds):
        order = list(range(len(cfgs)))
        random.shuffle(order)
        for i in order:
            t, w = cfgs[i].run(a.warm, a.window, smp)
            res[i].append(t)
            clk[i].append(w)
        print(f"round {r}: done", flush=True)
    sweep = []
    for i, c in enumerate(cfgs):
        ts = res[i]
        tf = [c.flop / t / 1e12 for t in ts]
        sweep.append(dict(gemm=c.name, m=c.m, K=c.K, N=c.N, flop=c.flop, min_bytes=c.bytes,
                          seconds=C.stats(ts), tflops=C.stats(tf), tb_s_min_bytes=C.stats([c.bytes / t / 1e12 for t in ts]),
                          sm_mhz_median=float(np.median([w.get("sm_mhz_median", np.nan) for w in clk[i]])),
                          power_w_median=float(np.median([w.get("power_w_median", np.nan) for w in clk[i]]))))
        print(f"  {c.name:9s} m {c.m:6d}: {np.median(ts) * 1e3:9.4f} ms  {np.median(tf):7.1f} TFLOPS  "
              f"{c.bytes / np.median(ts) / 1e12:5.2f} TB/s (min bytes)  SM {sweep[-1]['sm_mhz_median']:.0f} MHz", flush=True)
    # the largest shapes held longer, interleaved, and once after a rest
    big = sorted(range(len(cfgs)), key=lambda i: -np.median([cfgs[i].flop / t for t in res[i]]))[:6]
    long_t = {i: [] for i in big}
    long_w = {i: [] for i in big}
    rest_t = {i: [] for i in big}
    rest_w = {i: [] for i in big}
    for r in range(a.rounds):
        order = list(big)
        random.shuffle(order)
        for i in order:
            t, w = cfgs[i].run(a.long_warm, a.long_window, smp)
            long_t[i].append(t)
            long_w[i].append(w)
        for i in order:
            torch.cuda.synchronize()
            time.sleep(a.rest)
            t, w = cfgs[i].run(0.0, 0.02, smp)
            rest_t[i].append(t)
            rest_w[i].append(w)
        print(f"long/rested round {r}: done", flush=True)
    sustained, rested = [], []
    for i in big:
        c = cfgs[i]
        for lst, T, W in ((sustained, long_t, long_w), (rested, rest_t, rest_w)):
            lst.append(dict(gemm=c.name, m=c.m, K=c.K, N=c.N, tflops=C.stats([c.flop / t / 1e12 for t in T[i]]),
                            sm_mhz=C.stats([w.get("sm_mhz_median", np.nan) for w in W[i]]),
                            power_w=C.stats([w.get("power_w_median", np.nan) for w in W[i]])))
    for nm, lst in (("sustained", sustained), ("rested", rested)):
        for x in lst:
            print(f"  {nm:9s} {x['gemm']:9s} m {x['m']:6d}: {x['tflops']['median']:7.1f} TFLOPS "
                  f"(min {x['tflops']['min']:.1f}, max {x['tflops']['max']:.1f}), SM {x['sm_mhz']['median']:.0f} MHz, "
                  f"{x['power_w']['median']:.0f} W", flush=True)
    del cfgs, bufs
    torch.cuda.empty_cache()

    # ---------------- memory read bandwidth
    nb = int(a.read_gib * 2 ** 30)
    buf = torch.empty(nb // 4, dtype=torch.float32, device="cuda")
    buf.normal_()                                  # finite in every view below
    f32, b16, i64 = buf, buf.view(torch.bfloat16), buf.view(torch.int64)
    ops = {"sum_f32": lambda: torch.sum(f32), "amax_bf16": lambda: torch.amax(b16), "max_i64": lambda: torch.max(i64)}
    graphs = {}
    for k, fn in ops.items():
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            fn()
        torch.cuda.synchronize()
        graphs[k] = g
    rd = {k: dict(sustained=[], sustained_w=[], rested=[], rested_w=[]) for k in ops}
    rounds = a.rounds
    for r in range(rounds):
        order = list(ops)
        random.shuffle(order)
        for k in order:
            g = graphs[k]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < a.long_warm:
                for _ in range(10):
                    g.replay()
                torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            h0 = time.perf_counter()
            e0.record()
            n = 0
            while time.perf_counter() - h0 < a.long_window:
                for _ in range(10):
                    g.replay()
                n += 10
                torch.cuda.synchronize()
            e1.record()
            torch.cuda.synchronize()
            h1 = time.perf_counter()
            rd[k]["sustained"].append(nb / (e0.elapsed_time(e1) / 1e3 / n) / 1e12)
            rd[k]["sustained_w"].append(smp.window(h0, h1))
        for k in order:
            g = graphs[k]
            vals, ws = [], []
            for _ in range(5):
                torch.cuda.synchronize()
                time.sleep(a.rest_read)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                h0 = time.perf_counter()
                e0.record()
                g.replay()
                e1.record()
                torch.cuda.synchronize()
                vals.append(nb / (e0.elapsed_time(e1) / 1e3) / 1e12)
                ws.append(smp.window(h0, time.perf_counter()))
            rd[k]["rested"].append(float(np.median(vals)))
            rd[k]["rested_w"].append(ws[len(ws) // 2])
        print(f"read round {r}: done", flush=True)
    reads = {}
    for k, v in rd.items():
        reads[k] = dict(sustained_tb_s=C.stats(v["sustained"]), rested_tb_s=C.stats(v["rested"]),
                        sustained_sm_mhz=C.stats([w.get("sm_mhz_median", np.nan) for w in v["sustained_w"]]),
                        sustained_power_w=C.stats([w.get("power_w_median", np.nan) for w in v["sustained_w"]]),
                        rested_sm_mhz=C.stats([w.get("sm_mhz_median", np.nan) for w in v["rested_w"]]))
        print(f"  read {k:10s}: sustained {reads[k]['sustained_tb_s']['median']:.3f} TB/s "
              f"(min {reads[k]['sustained_tb_s']['min']:.3f}, max {reads[k]['sustained_tb_s']['max']:.3f}; SM "
              f"{reads[k]['sustained_sm_mhz']['median']:.0f} MHz, {reads[k]['sustained_power_w']['median']:.0f} W), "
              f"rested {reads[k]['rested_tb_s']['median']:.3f} TB/s", flush=True)
    smp.stop()
    best_s = max(sustained, key=lambda x: x["tflops"]["median"])
    best_r = max(rested, key=lambda x: x["tflops"]["median"])
    best_read = max(reads, key=lambda k: reads[k]["sustained_tb_s"]["median"])
    best_read_r = max(reads, key=lambda k: reads[k]["rested_tb_s"]["median"])
    p = torch.cuda.get_device_properties(0)
    pv, h = C.nvml()
    fmax = pv.nvmlDeviceGetMaxClockInfo(h, pv.NVML_CLOCK_SM)
    row = dict(kind="ceilings", **C.meta(__file__),
               method=dict(rounds=a.rounds, warm_s=a.warm, window_s=a.window, long_warm_s=a.long_warm,
                           long_window_s=a.long_window, rest_s=a.rest, read_bytes=nb, rest_read_s=a.rest_read,
                           timing="CUDA events over CUDA-graph replays of back-to-back kernels; medians over rounds",
                           gemm="torch.mm(a, W.t(), out=...) BF16, random normal data"),
               ceilings=dict(
                   gemm_tflops_sustained=best_s["tflops"]["median"], gemm_sustained_shape=f"{best_s['gemm']} m={best_s['m']}",
                   gemm_tflops_rested=best_r["tflops"]["median"], gemm_rested_shape=f"{best_r['gemm']} m={best_r['m']}",
                   read_tb_s_sustained=reads[best_read]["sustained_tb_s"]["median"], read_op_sustained=best_read,
                   read_tb_s_rested=reads[best_read_r]["rested_tb_s"]["median"], read_op_rested=best_read_r,
                   bf16_dense_tflops_at_max_clock=p.multi_processor_count * 4096 * fmax * 1e6 / 1e12,
                   advertised=ADVERTISED),
               gemm_sweep=sweep, gemm_sustained=sustained, gemm_rested=rested, reads=reads)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(row, open(a.out, "w"), indent=1)
    c = row["ceilings"]
    print(f"ceilings: GEMM {c['gemm_tflops_sustained']:.1f} TFLOPS sustained ({c['gemm_sustained_shape']}), "
          f"{c['gemm_tflops_rested']:.1f} rested; read {c['read_tb_s_sustained']:.3f} TB/s sustained ({c['read_op_sustained']}), "
          f"{c['read_tb_s_rested']:.3f} rested ({c['read_op_rested']}); wrote {C.rel(a.out)}", flush=True)


if __name__ == "__main__":
    main()
