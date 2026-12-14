"""Anomaly 3, timeline view: reads the Nsight Systems report of an a3_gates.py run (--nvtx, nsys --cuda-graph-trace=node)
and measures what each gate adds between the kernels around it.

For every replay the kernels are split into gates and the rest. The rest is the same kernel sequence in the graphs
with and without gates (checked). At every gate position i (a gate between kernel i and i+1 of that sequence):
  gap_gated(i) = start(i+1) - end(i) in the gated graph (the gate(s) and the boundaries around them)
  gap_base(i)  = the same boundary in the graph without gates
Added per gate = median over replays of gap_gated(i) - gap_base(i), averaged over the positions; also the change in
the other kernels' own durations (a kernel after a gate may start colder), and in the whole replay's span.

    python anomalies/a3_nsys.py anomalies/nsys/a3.nsys-rep [--out a3_nsys.json]
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsys_kernels as NK  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rep")
    ap.add_argument("--out", default="a3_nsys.json")
    a = ap.parse_args()
    import acommon as A
    d = NK.load(a.rep)
    ks = d["kernels"]
    reps = defaultdict(list)                        # (n, variant) -> list of kernel lists
    for (t0, t1, text) in d["nvtx"]:
        if not text or not text.startswith("r") or text.count(":") != 2:
            continue
        _, n, v = text.split(":")
        kk = NK.in_range(ks, t0, t1)
        if kk:
            reps[(int(n), v)].append(kk)
    out = {}
    for n in sorted({k[0] for k in reps}):
        base = reps.get((n, "base"), [])
        if not base:
            continue
        seq_b = [k["name"] for k in base[0]]
        nb = len(seq_b)
        gb = np.array([[(kk[i + 1]["start"] - kk[i]["end"]) for i in range(nb - 1)] for kk in base if len(kk) == nb]) / 1e3
        db = np.array([[(k["end"] - k["start"]) for k in kk] for kk in base if len(kk) == nb]) / 1e3
        span_b = np.array([(kk[-1]["end"] - kk[0]["start"]) for kk in base]) / 1e6
        res = dict(base_replays=len(base), base_kernels=nb, base_span_ms=A.summ(span_b),
                   base_gap_us=A.summ(np.median(gb, axis=0)))
        for v in sorted({k[1] for k in reps if k[0] == n and k[1] != "base"}):
            gated = reps[(n, v)]
            pos_gap, dur, span, ngates, gate_dur = [], [], [], [], []
            ok = 0
            for kk in gated:
                rest = [k for k in kk if "gate_kernel" not in k["name"]]
                if [k["name"] for k in rest] != seq_b:
                    continue
                ok += 1
                idx, j = [], -1                       # for each gate group: index of the kernel before it
                gpos = []
                for k in kk:
                    if "gate_kernel" in k["name"]:
                        gate_dur.append((k["end"] - k["start"]) / 1e3)
                        if not gpos or gpos[-1] != j:
                            gpos.append(j)
                    else:
                        j += 1
                ngates.append(sum(1 for k in kk if "gate_kernel" in k["name"]))
                g = np.array([(rest[i + 1]["start"] - rest[i]["end"]) for i in range(nb - 1)]) / 1e3
                pos_gap.append((gpos, g))
                dur.append(np.array([(k["end"] - k["start"]) for k in rest]) / 1e3)
                span.append((kk[-1]["end"] - kk[0]["start"]) / 1e6)
            if not ok:
                res[v] = dict(error="kernel sequence differs from the base graph")
                continue
            gpos = pos_gap[0][0]
            gpos_in = [p for p in gpos if 0 <= p < nb - 1]
            G = np.array([pg[1] for pg in pos_gap])                    # replays x boundaries
            med_g = np.median(G, axis=0)
            med_b = np.median(gb, axis=0)
            added_at_gate = med_g[gpos_in] - med_b[gpos_in]            # us, per gate position
            other = np.setdiff1d(np.arange(nb - 1), gpos_in)
            dd = np.median(np.array(dur), axis=0) - np.median(db, axis=0)
            ng = int(np.median(ngates))
            per_pos = ng / max(1, len(gpos))
            # per replay: total added gap at gate positions (paired against the median base gaps), per gate
            per_rep = [(pg[1][gpos_in] - med_b[gpos_in]).sum() / ng for pg in pos_gap]
            res[v] = dict(replays=ok, gates=ng, gate_positions=len(gpos), gates_per_position=per_pos,
                          gate_kernel_us=A.summ(gate_dur),
                          added_gap_per_gate_us=A.summ(per_rep),
                          added_gap_per_position_us=A.summ(added_at_gate),
                          other_boundaries_change_us_total=float((med_g[other] - med_b[other]).sum()),
                          kernel_duration_change_us_total=float(dd.sum()),
                          kernel_duration_change_after_gate_us=A.summ(dd[[p + 1 for p in gpos_in]]),
                          span_ms=A.summ(span),
                          span_change_per_gate_us=float((np.median(span) - np.median(span_b)) * 1e3 / ng))
            r = res[v]
            print(f"n {n:5d} {v:>4}: {ng} gates ({per_pos:.0f} per position); gate kernel {r['gate_kernel_us']['median']:.2f} us; "
                  f"added gap per gate {r['added_gap_per_gate_us']['median']:.2f} us (CI {r['added_gap_per_gate_us']['ci95_median']}); "
                  f"kernels' own durations {r['kernel_duration_change_us_total'] / ng:+.2f} us per gate; span "
                  f"{r['span_change_per_gate_us']:+.2f} us per gate; base gap median {res['base_gap_us']['median']:.2f} us",
                  flush=True)
        out[str(n)] = res
    ex = [os.path.join(A.HERE, "nsys_kernels.py"), os.path.join(A.HERE, "acommon.py")]
    A.C.register(*ex)
    row = dict(kind="anomaly3_gates_timeline", **A.C.meta(__file__, extra_files=ex, gpu=False),
               method=dict(report=os.path.basename(a.rep), note="kernel times from Nsight Systems (CUPTI, graph nodes "
                           "traced; tracing may itself stretch kernel boundaries, the same in both graphs)"),
               by_tokens=out)
    A.write_row(a.out, row)


if __name__ == "__main__":
    main()
