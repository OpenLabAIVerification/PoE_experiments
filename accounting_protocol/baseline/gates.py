"""The absolute cost of a pause gate inside a CUDA graph between real-shaped GEMMs.

A pause gate (src/b3k.py gate_kernel, launched by prover.forward_proxy) is a one-thread kernel that reads a
host-mapped control word and parks the stream if a pause was requested. Here it is never requested, so the cost is
the gate's own time in the stream: one more kernel boundary plus a read across PCIe.

The stand-in forward (common.Proxy) has vLLM's layer structure without attention: per layer the four GEMMs (qkv,
o_proj, gate_up, down; random BF16 weights of Qwen3-32B's shapes, 8 distinct layers cycled over 64), the KV write,
SiLU-and-multiply, residual adds; then lm_head (one row per token for decode-sized steps, one row for larger ones).
Variants, each captured as one CUDA graph:
  base        no gates
  gated       a gate before every GEMM, every KV write and lm_head (5 x 64 + 1 = 321 gates)
  noop        a tiny device-only kernel (torch add on one integer) at the same places: separates the extra kernel
              boundary from the control-word read
  noop4       four such kernels at each place: whether the cost grows with the number of kernels
  cut         (larger steps) every GEMM cut into column pieces short enough to keep a piece under ~0.1 ms at the speed
              measured by ceilings.py (model.pieces_measured_rule), no gates
  cut_gated   cut, with a gate before every piece, every KV write and lm_head
Rounds (--rounds) visit the token counts in a new random order and the variants of a token count in a new random
order, back to back; each variant is replayed several times per round (CUDA events, median). Per round: cost per
gate = (gated - base) / gates, (cut_gated - cut) / gates; cutting cost = cut - base. Medians over rounds and spread.
Also: graphs of 321 gates (or no-op kernels) alone.
Not captured here: vLLM's attention kernels, and any overlap between neighbouring kernels that a gate removes (with
programmatic dependent launch or concurrent streams); so this is likely a low estimate of the cost in vLLM.

    python baseline/gates.py [--rounds 7] [--ceilings baseline/results/ceilings.json] [--out baseline/results/gates.json]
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
import model as M  # noqa: E402

C.register(M.__file__)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--tokens", default="1,8,32,128,256,512,1024,2048,4096,8192")
    ap.add_argument("--decode-max", type=int, default=256, help="up to this many tokens: one lm_head row per token")
    ap.add_argument("--sets", type=int, default=8)
    ap.add_argument("--ceilings", default=os.path.join(C.BASE, "results", "ceilings.json"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(C.BASE, "results", "gates.json"))
    a = ap.parse_args()
    C.assert_gpu_free()
    random.seed(3)
    ns = [int(x) for x in a.tokens.split(",")]
    if a.quick:
        ns, a.rounds = [8, 2048], 2
    ceil = json.load(open(a.ceilings))
    tab = M.gemm_seconds_table(ceil)
    mod, ext = C.b3k()
    smp = C.Sampler()
    px = C.Proxy(max(ns), sets=a.sets)
    s = torch.cuda.Stream()
    # gates alone
    def chain(kind, k=321):
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            for i in range(k):
                if kind == "gate":
                    ext.gate(px.ctl.data_ptr(), i)
                else:
                    px.noop_t.add_(1)
        torch.cuda.synchronize()
        return g
    alone = {k: chain(k) for k in ("gate", "noop")}
    cfg = {}
    for n in ns:
        lm = n if n <= a.decode_max else 1
        p = M.pieces_measured_rule(tab, n, lm)
        v = {}
        for mode in ("base", "gated", "noop", "noop4"):
            v[mode] = px.capture(n, lm, mode, None, s)
        if any(x > 1 for x in p.values()):
            v["cut"] = px.capture(n, lm, "base", p, s)
            v["cut_gated"] = px.capture(n, lm, "gated", p, s)
        cfg[n] = dict(lm_rows=lm, pieces=p, graphs={k: g for k, (g, _) in v.items()},
                      gates={k: c for k, (_, c) in v.items()})
        print(f"captured n={n}: variants {list(v)}; gate positions {cfg[n]['gates']['gated']} uncut"
              + (f", {cfg[n]['gates']['cut_gated']} cut (pieces {p})" if 'cut' in v else ""), flush=True)
    times = {n: {k: [] for k in c["graphs"]} for n, c in cfg.items()}
    clocks = {n: {k: [] for k in c["graphs"]} for n, c in cfg.items()}
    alone_t = {k: [] for k in alone}

    def timed(g, reps):
        ts = []
        for _ in range(reps):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(s):
                e0.record()
                g.replay()
                e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return float(np.median(ts))

    for r in range(a.rounds):
        order = list(ns)
        random.shuffle(order)
        for n in order:
            c = cfg[n]
            reps = 5 if n <= a.decode_max else 2
            ks = list(c["graphs"])
            random.shuffle(ks)
            timed(c["graphs"]["base"], 1)                       # settle after the previous token count
            for k in ks:
                h0 = time.perf_counter()
                times[n][k].append(timed(c["graphs"][k], reps))
                clocks[n][k].append(smp.window(h0, time.perf_counter()).get("sm_mhz_median"))
        for k, g in alone.items():
            alone_t[k].append(timed(g, 5))
        print(f"round {r}: done", flush=True)
    smp.stop()
    out = {}
    for n in ns:
        c, t = cfg[n], times[n]
        G = c["gates"]
        per_round = lambda a_, b_, k: [(x - y) * 1e3 / k for x, y in zip(t[a_], t[b_])]     # µs per gate
        row = dict(lm_rows=c["lm_rows"], pieces={g: len(C.col_blocks(C.GEMMS[g][1] if g in C.GEMMS else C.VOCAB, p))
                                                 for g, p in c["pieces"].items()} if "cut" in t else None, gate_positions=G,
                   ms={k: C.stats(v) for k, v in t.items()},
                   sm_mhz={k: float(np.median([x for x in v if x is not None])) if any(x is not None for x in v) else None
                           for k, v in clocks[n].items()},
                   us_per_gate=C.stats(per_round("gated", "base", G["gated"])),
                   us_per_noop=C.stats(per_round("noop", "base", G["noop"])),
                   us_per_noop_of4=C.stats(per_round("noop4", "base", 4 * G["noop4"])),
                   gated_pct=C.stats([100 * (x / y - 1) for x, y in zip(t["gated"], t["base"])]))
        if "cut" in t:
            row["us_per_gate_cut"] = C.stats(per_round("cut_gated", "cut", G["cut_gated"]))
            row["cut_ms"] = C.stats([x - y for x, y in zip(t["cut"], t["base"])])
            row["cut_pct"] = C.stats([100 * (x / y - 1) for x, y in zip(t["cut"], t["base"])])
            row["cut_gated_pct"] = C.stats([100 * (x / y - 1) for x, y in zip(t["cut_gated"], t["base"])])
        out[str(n)] = row
        print(f"n {n:5d}: base {row['ms']['base']['median']:.3f} ms; gate {row['us_per_gate']['median']:.2f} µs "
              f"(min {row['us_per_gate']['min']:.2f}, max {row['us_per_gate']['max']:.2f}) x {G['gated']} = "
              f"+{row['gated_pct']['median']:.2f}%; no-op kernel {row['us_per_noop']['median']:.2f} µs (four per place: "
              f"{row['us_per_noop_of4']['median']:.2f} µs each)"
              + (f"; cut +{row['cut_pct']['median']:.1f}% ({row['cut_ms']['median']:.2f} ms), gate in cut graph "
                 f"{row['us_per_gate_cut']['median']:.2f} µs x {G['cut_gated']}, cut+gated +{row['cut_gated_pct']['median']:.1f}%"
                 if 'cut' in t else ""), flush=True)
    alone_row = {k: dict(ms=C.stats(v), us_per_kernel=C.stats([x * 1e3 / 321 for x in v])) for k, v in alone_t.items()}
    print(f"alone: gate {alone_row['gate']['us_per_kernel']['median']:.2f} µs, no-op {alone_row['noop']['us_per_kernel']['median']:.2f} µs "
          f"per kernel (graphs of 321)", flush=True)
    rules = {str(n): dict(per_gemm=M.gates_per_step(n, "per_gemm"), current=M.gates_per_step(n, "current"),
                          measured=M.gates_per_step(n, "measured", tab),
                          pieces_measured={g: len(C.col_blocks(C.GEMMS[g][1] if g in C.GEMMS else C.VOCAB, p))
                                           for g, p in M.pieces_measured_rule(tab, n).items()},
                          pieces_current=M.pieces_current_rule(n))
             for n in [1, 8, 32, 128, 256, 512, 1024, 2048, 4096, 8192]}
    row = dict(kind="gates", **C.meta(__file__, extra_files=[mod.__file__],
                                      notes=f"b3k source tag {C.B3K_TAG} (gate_kernel); ceilings row {C.rel(a.ceilings)} "
                                            f"sha256 {C.sha256(a.ceilings)}"),
               method=dict(rounds=a.rounds, tokens=ns, decode_max=a.decode_max, weight_sets=a.sets,
                           reps_per_round="5 (decode-sized) or 2 (larger), median per round",
                           timing="CUDA events around one CUDA-graph replay"),
               by_tokens=out, alone=alone_row, gates_per_step_rules=rules)
    json.dump(row, open(a.out, "w"), indent=1)
    print(f"wrote {C.rel(a.out)}", flush=True)


if __name__ == "__main__":
    main()
