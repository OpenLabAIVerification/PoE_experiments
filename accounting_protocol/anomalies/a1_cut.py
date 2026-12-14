"""Anomaly 1: the cost of cutting the stand-in forward's GEMMs into pieces, 2,048 tokens (scripts/pause_graph.py found
+15.9% for 8 pieces but +4.2% for 16, each against its own uncut reference timed separately: 151.42 / 140.80 /
153.35 ms).

Same image and graphs as pause_graph.py (prover.Image with Qwen3-32B's weights, prover.forward_proxy captured as one
CUDA graph per variant; gates before every GEMM piece and KV write, never triggered), but every variant is replayed in
the same rounds: each round visits the variants in a new random order, `reps` replays each, back to back (no rest),
CUDA events per replay, NVML SM clock and power sampled every 5 ms over each replay. The cost of a variant is taken per
round against the uncut reference of the same round.
Also (--rested-rounds): the same with a rest (--rest s) before every replay, to see what a rested GPU does to the
reference and to the cut graphs.

    python anomalies/a1_cut.py [--rounds 40] [--reps 3] [--variants 1,1g,4,8,8g,16,16g,32] [--out a1_cut.json]
    (--nvtx: mark each replay with an NVTX range, for a run under nsys --cuda-graph-trace=node)
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acommon as A  # noqa: E402
import prover  # noqa: E402

C = A.C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--variants", default="1,1g,4,8,8g,16,16g,32")
    ap.add_argument("--rested-rounds", type=int, default=0)
    ap.add_argument("--rested-variants", default="1,8,16")
    ap.add_argument("--rest", type=float, default=0.5)
    ap.add_argument("--margin-mib", type=int, default=2048, help="free memory the pad leaves (graphs need some)")
    ap.add_argument("--nvtx", action="store_true")
    ap.add_argument("--out", default="a1_cut.json")
    a = ap.parse_args()
    C.assert_gpu_free()
    random.seed(17)
    t0 = time.time()
    img = prover.Image(5527, prover.Keys(b"p" * 32, b"v" * 32), workspace_bytes=1558183936,
                       margin_bytes=a.margin_mib << 20)
    print(f"image ready in {time.time() - t0:.0f} s", flush=True)
    rng = np.random.default_rng(11)
    ctl = img.pause_ctl()
    ctl.numpy()[:] = 0
    sA, _ = img.streams()
    n = a.tokens

    def capture(pieces, gates, fine=True):                 # as scripts/pause_graph.py
        slots = torch.from_numpy(rng.choice(img.nslots, n, replace=False).astype(np.int64)).cuda()
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.stream(sA):                       # warm-up outside the capture
            img.forward_proxy(slots, n, ctl=ctl if gates else None, pieces=pieces, fine=fine, layers=8)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=sA):
            img.forward_proxy(slots, n, ctl=ctl if gates else None, pieces=pieces, fine=fine)
        torch.cuda.synchronize()
        return g, slots

    names = a.variants.split(",")
    graphs = {}
    for v in names:
        graphs[v] = capture(int(v.rstrip("g")), v.endswith("g"))
        print(f"captured {v}", flush=True)
    smp = A.Sampler(period=0.005)

    def replay(v, tag):
        g = graphs[v][0]
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        h0 = time.perf_counter()
        if a.nvtx:
            torch.cuda.nvtx.range_push(f"{tag}:{v}")
        with torch.cuda.stream(sA):
            e0.record()
            g.replay()
            e1.record()
        torch.cuda.synchronize()
        if a.nvtx:
            torch.cuda.nvtx.range_pop()
        h1 = time.perf_counter()
        w = smp.window(h0, h1)
        return dict(ms=e0.elapsed_time(e1), sm=w.get("sm_mhz_median"), sm_min=w.get("sm_mhz_min"),
                    sm_max=w.get("sm_mhz_max"), power=w.get("power_w_median"), power_inst=w.get("power_inst_w_median"),
                    temp=w.get("temp_c"), pcap=w.get("sw_power_cap_frac"), samples=w.get("samples", 0))

    for v in names:                                       # first replays (graph upload) untimed
        replay(v, "warm")
    data = {v: [] for v in names}
    for r in range(a.rounds):
        order = list(names)
        random.shuffle(order)
        for pos, v in enumerate(order):
            for k in range(a.reps):
                x = replay(v, f"r{r}")
                x.update(round=r, rep=k, pos=pos)
                data[v].append(x)
        if r % 5 == 0:
            print(f"round {r}: " + ", ".join(f"{v} {np.median([x['ms'] for x in data[v] if x['round'] == r]):.2f}"
                                             for v in names), flush=True)
    rested = {v: [] for v in a.rested_variants.split(",")} if a.rested_rounds else {}
    for r in range(a.rested_rounds):
        order = list(rested)
        random.shuffle(order)
        for pos, v in enumerate(order):
            torch.cuda.synchronize()
            time.sleep(a.rest)
            x = replay(v, f"rested{r}")
            x.update(round=r, pos=pos)
            rested[v].append(x)
    smp.stop()

    def per_round(rows, v, ref, key):
        out = []
        for r in sorted({x["round"] for x in rows[v]}):
            xv = [x for x in rows[v] if x["round"] == r]
            xr = [x for x in rows[ref] if x["round"] == r]
            if key == "ms":
                f = lambda xs: np.median([x["ms"] for x in xs])
            else:                                          # cycles: ms x SM clock (Mcycles)
                f = lambda xs: np.median([x["ms"] * x["sm"] / 1e3 for x in xs if x["sm"]])
            out.append(100 * (f(xv) / f(xr) - 1))
        return out

    summary = {}
    for rows, tag in ((data, "back_to_back"), (rested, "rested")):
        if not rows:
            continue
        ref = "1"
        s = {}
        for v in rows:
            ms = [x["ms"] for x in rows[v]]
            s[v] = dict(ms=A.summ(ms), sm_mhz=A.summ([x["sm"] for x in rows[v] if x["sm"]]),
                        power_w=A.summ([x["power"] for x in rows[v] if x["power"]]),
                        power_inst_w=A.summ([x["power_inst"] for x in rows[v] if x.get("power_inst")]),
                        temp_c=A.summ([x["temp"] for x in rows[v] if x.get("temp")]),
                        sw_power_cap_frac=A.summ([x["pcap"] for x in rows[v] if x.get("pcap") is not None]),
                        mcycles=A.summ([x["ms"] * x["sm"] / 1e3 for x in rows[v] if x["sm"]]))
            if v != ref and ref in rows:
                s[v]["pct_vs_uncut_same_round"] = A.summ(per_round(rows, v, ref, "ms"))
                s[v]["pct_cycles_vs_uncut_same_round"] = A.summ(per_round(rows, v, ref, "cycles"))
            if v.endswith("g") and v.rstrip("g") in rows:
                s[v]["pct_vs_same_cut_without_gates"] = A.summ(per_round(rows, v, v.rstrip("g"), "ms"))
        summary[tag] = s
        print(f"== {tag}", flush=True)
        for v in rows:
            x = s[v]
            print(f"  {v:>4}: {x['ms']['median']:.2f} ms (p25 {x['ms']['p25']:.2f}, p75 {x['ms']['p75']:.2f}, n "
                  f"{x['ms']['n']}); SM {x['sm_mhz']['median'] if x['sm_mhz'] else float('nan'):.0f} MHz, power "
                  f"{x['power_w']['median'] if x['power_w'] else float('nan'):.0f} W (instant "
                  f"{x['power_inst_w']['median'] if x['power_inst_w'] else float('nan'):.0f} W), power-capped "
                  f"{x['sw_power_cap_frac']['median'] if x['sw_power_cap_frac'] else float('nan'):.2f}, "
                  f"{x['temp_c']['median'] if x['temp_c'] else float('nan'):.0f} C"
                  + (f"; vs uncut same round {x['pct_vs_uncut_same_round']['median']:+.2f}% (CI "
                     f"{x['pct_vs_uncut_same_round']['ci95_median']}), in cycles "
                     f"{x['pct_cycles_vs_uncut_same_round']['median']:+.2f}%" if "pct_vs_uncut_same_round" in x else "")
                  + (f"; gates vs same cut {x['pct_vs_same_cut_without_gates']['median']:+.2f}%"
                     if "pct_vs_same_cut_without_gates" in x else ""), flush=True)
    row = dict(kind="anomaly1_cut_interleaved",
               **A.meta(__file__, extra=[prover.__file__, os.path.join(A.HERE, "acommon.py")]),
               method=dict(tokens=n, rounds=a.rounds, reps=a.reps, variants=names, rested_rounds=a.rested_rounds,
                           rest_s=a.rest, margin_mib=a.margin_mib,
                           variant_names="k = GEMMs cut into k pieces, no gates; kg = same with a gate before every "
                                         "GEMM piece and KV write (fine), never triggered",
                           image="prover.Image(5527, weights of Qwen3-32B, workspace 1,558,183,936 B) as pause_graph.py",
                           timing="CUDA events around one graph replay on the forward's stream; NVML every 5 ms over "
                                  "the replay's host window; rounds in random variant order; cost per round against "
                                  "the uncut graph's median in the same round"),
               summary=summary, replays=data, rested_replays=rested)
    A.write_row(a.out, row)


if __name__ == "__main__":
    main()
