"""Anomaly 3, consequence: the README's gate estimate ("321 gates, nothing cut": gate time over vLLM's execute time,
per workload; baseline/tables.py section 4) recomputed with the per-gate costs measured here, next to the value the
shipped tables use (baseline/results/gates.json: per token count the larger of the uncut and cut medians).

Per step: 321 gates x cost per gate at its token count (linear in log n between measured counts, nearest value
outside: baseline/tables.py's interpolation), summed, over vLLM's execute time (results/vllm_trace).
Variants of the per-gate cost: 'shipped' (gates.json as the tables use it); 'g1' (single gates, a3 medians);
'gK' (K gates per place, a3 medians: the marginal cost); 'g1_hi'/'gK_hi' (upper ends of the 95% CIs).

    python anomalies/a3_estimate.py anomalies/results/a3_gates.json [--other ROW ...] [--out a3_estimate.json]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acommon as A  # noqa: E402

C = A.C
import model as M  # noqa: E402  (baseline/model.py)
import tables as T  # noqa: E402  (baseline/tables.py: gate_cost_us, interp_log)


def pts_of(row, key, part="median"):
    out = []
    for n, v in row["by_tokens"].items():
        x = v[key]
        val = x["ci95_median"][1] if part == "hi" else x["ci95_median"][0] if part == "lo" else x["median"]
        out.append((int(n), val))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--out", default="a3_estimate.json")
    a = ap.parse_args()
    shipped = json.load(open(os.path.join(C.BASE, "results", "gates.json")))
    trace = M.default_trace()
    res = {}
    for w in M.WORKLOADS:
        tr = M.load_trace(trace, w)
        n = tr["n"].astype(float)
        live = n > 0
        ex = float(tr["exec_ms"].sum())
        gu = np.where(live, 321.0, 0.0)
        r = dict(steps=int(len(n)), exec_ms=ex)
        r["shipped"] = float((gu * T.gate_cost_us(shipped, n)).sum() / 1e3)
        for path in a.rows:
            row = json.load(open(path))
            tag = os.path.basename(path).replace(".json", "")
            K = row["method"]["K"]
            for key, name in (("us_per_gate_g1", "g1"), (f"us_per_gate_g{K}", "gK")):
                for part in ("median", "lo", "hi"):
                    pts = pts_of(row, key, part)
                    r[f"{tag}:{name}:{part}"] = float((gu * T.interp_log(pts, n)).sum() / 1e3)
        res[w] = r
        print(f"{w:>14}: shipped {r['shipped']:.0f} ms = {100 * r['shipped'] / ex:.3f}%; " + "; ".join(
            f"{k.split(':', 1)[1]} {v:.0f} ms = {100 * v / ex:.3f}%" for k, v in r.items()
            if ":" in k and k.endswith("median")), flush=True)
        for path in a.rows:
            tag = os.path.basename(path).replace(".json", "")
            print(f"{'':>16}{tag}: gK 95% range {100 * r[f'{tag}:gK:lo'] / ex:.3f}-{100 * r[f'{tag}:gK:hi'] / ex:.3f}%, "
                  f"g1 95% range {100 * r[f'{tag}:g1:lo'] / ex:.3f}-{100 * r[f'{tag}:g1:hi'] / ex:.3f}%", flush=True)
    ex = [os.path.join(A.HERE, "acommon.py"), M.__file__, T.__file__] + list(a.rows) + \
         [os.path.join(C.BASE, "results", "gates.json")]
    C.register(*ex)
    out = dict(kind="anomaly3_gate_estimate", **C.meta(__file__, extra_files=ex, gpu=False),
               method=dict(rule="321 gates per step (nothing cut), cost per gate interpolated in log n as "
                                "baseline/tables.py; percent of vLLM's execute time (results/vllm_trace)",
                           rows=[C.rel(p) for p in a.rows]),
               by_workload=res)
    A.write_row(a.out, out)


if __name__ == "__main__":
    main()
