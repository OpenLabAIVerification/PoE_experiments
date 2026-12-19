"""Build the standalone deadline explorer from the validated public rows."""
import argparse
import json
from pathlib import Path

import numpy as np

import budget
import tables

TEMPLATE = Path(__file__).with_name("report.html")
MIN_US, MAX_US, STEP_US = 2500, 5500, 50


def panel(rounds, role):
    rows = [rounds[role+i] for i in ("1", "2")]
    total, bases = tables.memory(role)
    x = tables.together(rows)
    n = len(x["witness"])
    grid = []
    for us in range(MIN_US, MAX_US+1, STEP_US):
        k = int(sum(x["witness"] > us*1000))
        grid.append([us, k, budget.upper_rate(n, k)])
    risks = {}
    for key, base in bases.items():
        for percent in (5, 10, 25, 50):
            for sensitivity in (50, 100):
                p = budget.exposure_rate(total, base, percent/100, sensitivity/100)
                risks[f"{key}-{percent}-{sensitivity}"] = [
                    base/tables.MIB, p, budget.zero_miss_size(p), budget.count_limit(tables.FIXED_N, p)]
    slow = []
    for i, row in enumerate(rows):
        v = tables.vectors(row)
        for cid in np.argsort(v["witness"])[-5:]:
            gate = row["gate_sites"][str(v["gate"][cid])]
            w, wait, gpu = (int(v[k][cid]) for k in ("witness", "ready", "gpu"))
            slow.append([w, f"{role}{i+1} / {cid}", gate, wait, gpu, w-wait-gpu])
    return dict(name=rows[0]["unit"].capitalize(), grid=grid, risks=risks, n=n,
                p99=float(np.percentile(x["witness"], 99)), slow=sorted(slow, reverse=True)[:5],
                samples=[r["ns"]["witness"] for r in rows])


def render(rounds):
    data = dict(panels=[panel(rounds, r) for r in ("p", "d")], fixed=tables.FIXED_N)
    template = TEMPLATE.read_text()
    assert template.count("@ROWS@") == 1
    return template.replace("@ROWS@", json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rows", type=Path, default=tables.ROWS)
    args = parser.parse_args()
    page = render(tables.load(args.rows))
    with args.out.open("x") as f:
        f.write(page)
