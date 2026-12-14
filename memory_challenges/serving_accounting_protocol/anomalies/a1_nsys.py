"""Anomaly 1, per-kernel view: reads the Nsight Systems report of an a1_cut.py run (--nvtx, nsys --cuda-graph-trace=node)
and splits every timed replay of the 2,048-token stand-in forward into its kernels: per layer the gate GEMM's pieces
(x0 @ Wg[piece]^T), the down GEMM's pieces (first one a plain mm, the rest addmm accumulating into x0), tanh, the KV
write, the gates. Per variant: time per kernel kind (median over replays), the cuBLAS kernel names and grids, achieved
TFLOPS, idle time between kernels.

    python anomalies/a1_nsys.py anomalies/nsys/a1.nsys-rep [--out a1_nsys.json]
"""
import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsys_kernels as NK  # noqa: E402

M, HID, INTER, L = 2048, 5120, 25600, 64


def kind(k):
    n = k["name"]
    if "gate_kernel" in n:
        return "gate"
    if "fill_rows" in n:
        return "kv_write"
    if "fill_kernel" in n:
        return "fill"
    if "tanh" in k["full"]:
        return "tanh"
    if "normal" in k["full"] or "distribution" in k["full"]:
        return "init"
    if any(s in n.lower() for s in ("gemm", "xmma", "cutlass", "nvjet", "sm90", "kernel_mma", "splitk", "reduce")):
        return "gemm"
    return "other:" + n[:40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rep")
    ap.add_argument("--out", default="a1_nsys.json")
    a = ap.parse_args()
    import acommon as A
    d = NK.load(a.rep)
    ks = d["kernels"]
    by_var = defaultdict(list)
    for (t0, t1, text) in d["nvtx"]:
        if not text or ":" not in text or text.startswith("warm"):
            continue
        tag, v = text.split(":", 1)
        kk = NK.in_range(ks, t0, t1)
        if kk:
            by_var[("rested" if tag.startswith("rested") else "back_to_back", v)].append(kk)
    out = {}
    for (state, v), reps in sorted(by_var.items()):
        P = int(v.rstrip("g"))
        per = defaultdict(list)
        names = defaultdict(Counter)
        for kk in reps:
            kinds = [kind(k) for k in kk]
            gem = [k for k, t in zip(kk, kinds) if t == "gemm"]
            # GEMM-side helper kernels (e.g. split-K reductions) would break 2P per layer: detect
            if len(gem) != 2 * P * L:
                per["gemm_count_mismatch"].append(len(gem))
            span = (kk[-1]["end"] - kk[0]["start"]) / 1e6
            busy = sum(k["end"] - k["start"] for k in kk) / 1e6
            per["span_ms"].append(span)
            per["busy_ms"].append(busy)
            per["idle_ms"].append(span - busy)
            per["gemm_total_ms"].append(sum((k["end"] - k["start"]) for k, tt in zip(kk, kinds) if tt == "gemm") / 1e6)
            for t in set(kinds):
                per[f"{t}_ms"].append(sum((k["end"] - k["start"]) for k, tt in zip(kk, kinds) if tt == t) / 1e6)
            if len(gem) == 2 * P * L:
                g = np.array([(k["end"] - k["start"]) / 1e3 for k in gem]).reshape(L, 2, P)   # us
                per["gate_gemm_ms"].append(g[:, 0, :].sum() / 1e3)
                per["down_gemm_ms"].append(g[:, 1, :].sum() / 1e3)
                per["gate_piece_us"].append(float(np.median(g[:, 0, :])))
                per["down_first_us"].append(float(np.median(g[:, 1, 0])))
                if P > 1:
                    per["down_rest_us"].append(float(np.median(g[:, 1, 1:])))
                for li in range(L):
                    for p in range(P):
                        names["gate_piece"][(gem[li * 2 * P + p]["name"], gem[li * 2 * P + p]["grid"])] += 1
                        names["down_first" if p == 0 else "down_rest"][(gem[li * 2 * P + P + p]["name"],
                                                                        gem[li * 2 * P + P + p]["grid"])] += 1
            # gaps between consecutive kernels
            gaps = [(kk[i + 1]["start"] - kk[i]["end"]) / 1e3 for i in range(len(kk) - 1)]
            per["gap_median_us"].append(float(np.median(gaps)))
        o = P and INTER // P
        flop_gate = 2 * M * HID * o           # one gate piece
        flop_down = 2 * M * o * HID           # one down piece
        res = {k: A.summ(x) for k, x in per.items()}
        res["replays"] = len(reps)
        res["kernel_names"] = {k: [dict(name=n, grid=list(gr), count=c) for (n, gr), c in cnt.most_common(4)]
                               for k, cnt in names.items()}
        if "gate_piece_us" in per:
            res["tflops_gate_piece"] = flop_gate / (np.median(per["gate_piece_us"]) * 1e-6) / 1e12
            res["tflops_down_first"] = flop_down / (np.median(per["down_first_us"]) * 1e-6) / 1e12
            if per.get("down_rest_us"):
                res["tflops_down_rest"] = flop_down / (np.median(per["down_rest_us"]) * 1e-6) / 1e12
        out[f"{state}|{v}"] = res
        print(f"{state:>12} {v:>4}: span {res['span_ms']['median']:.2f} ms, busy {res['busy_ms']['median']:.2f}, idle "
              f"{res['idle_ms']['median']:.2f}; GEMMs {res['gemm_total_ms']['median']:.2f}: gate {res.get('gate_gemm_ms', {}).get('median', float('nan')):.2f} ms "
              f"(piece {res.get('gate_piece_us', {}).get('median', float('nan')):.1f} us, "
              f"{res.get('tflops_gate_piece', float('nan')):.0f} TFLOPS), down "
              f"{res.get('down_gemm_ms', {}).get('median', float('nan')):.2f} ms (first "
              f"{res.get('down_first_us', {}).get('median', float('nan')):.1f} us {res.get('tflops_down_first', float('nan')):.0f} "
              f"TFLOPS, rest {res.get('down_rest_us', {}).get('median', float('nan')) if res.get('down_rest_us') else float('nan'):.1f} us "
              f"{res.get('tflops_down_rest', float('nan')):.0f} TFLOPS)", flush=True)
        for k, lst in res["kernel_names"].items():
            print(f"      {k}: " + "; ".join(f"{x['name'][:90]} grid {x['grid']} x{x['count']}" for x in lst), flush=True)
    ex = [os.path.join(A.HERE, "nsys_kernels.py"), os.path.join(A.HERE, "acommon.py")]
    A.C.register(*ex)
    row = dict(kind="anomaly1_per_kernel", **A.C.meta(__file__, extra_files=ex, gpu=False),
               method=dict(report=os.path.basename(a.rep), note="kernel times from Nsight Systems (CUPTI, graph nodes "
                           "traced); one NVTX range per timed replay"),
               by_variant=out)
    A.write_row(a.out, row)


if __name__ == "__main__":
    main()
