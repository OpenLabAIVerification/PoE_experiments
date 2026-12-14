"""Anomaly 2, timeline view: reads the Nsight Systems report of an a2_commit.py run (--only micro under nsys, CUDA API
and kernels traced) and splits every commit of the harness's micro-benchmark (img.step: stand-in forward, then
_commit_and_chain) into: the host-to-device copies before the first event (each waits for the stream), the host's
first-event record call, the host's records-kernel launch call, the GPU idle time between the last copy and the
records kernel, the records kernel, the ledger root's kernels (chunks + reductions).

    python anomalies/a2_nsys.py anomalies/nsys/a2_micro.nsys-rep [--out a2_nsys.json]
"""
import argparse
import bisect
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsys_kernels as NK  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rep")
    ap.add_argument("--out", default="a2_nsys.json")
    a = ap.parse_args()
    import acommon as A
    d = NK.load(a.rep)
    ks, rt, mc = d["kernels"], d["runtime"], d["memcpy"]
    by_corr = {r["corr"]: r for r in rt}
    ev_rec = [r for r in rt if r["name"].startswith("cudaEventRecord")]
    ev_t = [r["start"] for r in ev_rec]
    gpu_items = sorted([(k["start"], k["end"], "k:" + k["name"]) for k in ks] +
                       [(m["start"], m["end"], f"m:{m['kind']}") for m in mc])
    gpu_end_sorted = [x[1] for x in gpu_items]
    rec_idx = [i for i, k in enumerate(ks) if "record_kernel" in k["name"]]
    phases = [(a_, b_, t) for a_, b_, t in d["nvtx"] if t in ("micro", "replay_b0", "replay_b8")]

    def phase_of(t):
        for a_, b_, name in phases:
            if a_ <= t <= b_:
                return name
        return "other"
    count = defaultdict(int)
    rows = []
    for i in rec_idx:
        k = ks[i]
        launch = by_corr.get(k["correlationId"])
        if launch is None:
            continue
        j = bisect.bisect_left(ev_t, launch["start"]) - 1           # the last event record before the launch: e0
        if j < 0:
            continue
        e0 = ev_rec[j]
        # the root: the next chunks_kernel and the reduce kernels up to the one before the next non-root kernel
        nxt = ks[i + 1:i + 6]
        root = []
        for kk in nxt:
            if "chunks_kernel" in kk["name"] or "reduce_kernel" in kk["name"]:
                root.append(kk)
            elif root:
                break
        # last GPU activity that ended before the records kernel started
        p = bisect.bisect_right(gpu_end_sorted, k["start"]) - 1
        prev = gpu_items[p] if p >= 0 else None
        grid = k["grid"][0]
        ph = phase_of(launch["start"])
        if ph == "micro":                                    # 7 sizes x 20 steps per micro rep, then 20 roots
            ph = f"micro_rep{count[ph] // 140}"
            count["micro"] += 1
        rows.append(dict(phase=ph, tokens=grid, host_e0_to_launch_us=(launch["start"] - e0["end"]) / 1e3,
                         host_launch_call_us=(launch["end"] - launch["start"]) / 1e3,
                         gpu_e0_call_to_records_start_us=(k["start"] - e0["start"]) / 1e3,
                         gpu_idle_before_records_us=(k["start"] - prev[1]) / 1e3 if prev else None,
                         prev_gpu_item=prev[2] if prev else None,
                         records_us=(k["end"] - k["start"]) / 1e3,
                         root_us=((root[-1]["end"] - root[0]["start"]) / 1e3) if root else None,
                         records_end_to_root_start_us=((root[0]["start"] - k["end"]) / 1e3) if root else None,
                         window_from_e0_call_us=((root[-1]["end"] - e0["start"]) / 1e3) if root else None))
    by = defaultdict(list)
    for r in rows:
        if r["phase"] != "other":
            by[(r["phase"], r["tokens"])].append(r)
    out = {}
    for (ph, n), rs in sorted(by.items()):
        key = f"{ph}|{n}"
        out[key] = {k: A.summ([r[k] for r in rs if r[k] is not None]) for k in rs[0] if k not in ("phase", "tokens", "prev_gpu_item")}
        out[key]["prev_gpu_item"] = max(set(r["prev_gpu_item"] for r in rs), key=[r["prev_gpu_item"] for r in rs].count)
        o = out[key]
        print(f"{ph:>11} n {n:5d} ({len(rs)} commits): e0 call -> records start {o['gpu_e0_call_to_records_start_us']['median']:.1f} us "
              f"(host e0 -> launch call {o['host_e0_to_launch_us']['median']:.1f}, launch call {o['host_launch_call_us']['median']:.1f}); "
              f"GPU idle before records {o['gpu_idle_before_records_us']['median']:.1f} us after {o['prev_gpu_item']}; records "
              f"{o['records_us']['median']:.1f} us, gap {o['records_end_to_root_start_us']['median']:.1f}, root "
              f"{o['root_us']['median']:.1f} us; e0 call -> root end {o['window_from_e0_call_us']['median']:.1f} us", flush=True)
    ex = [os.path.join(A.HERE, "nsys_kernels.py"), os.path.join(A.HERE, "acommon.py")]
    A.C.register(*ex)
    row = dict(kind="anomaly2_commit_timeline", **A.C.meta(__file__, extra_files=ex, gpu=False),
               method=dict(report=os.path.basename(a.rep), note="Nsight Systems CUDA API + kernel trace; tokens = "
                           "records kernel grid (one block per token)"),
               by_tokens=out, commits=rows)
    A.write_row(a.out, row)


if __name__ == "__main__":
    main()
