"""Write a standalone latency explorer to stdout from validated public rows."""
import json
from pathlib import Path

from rows import ARMS, ROLES, publish
from tables import tail


def points(name):
    x = publish(name)
    m = x["meta"]
    samples = dict.fromkeys(ROLES)
    for role in ROLES:
        rows = []
        for c in x["cases"]:
            if c["role"] != role:
                continue
            for i, t in enumerate(c["trials"]):
                # Negative park times encode replies using the post-commit image.
                j = max(0, i - x["trials"] + 1)
                row = [c["source_step"], j, c["imports"], c["new"], c["resets"]]
                for arm in ARMS:
                    r = t[arm]["reply"]
                    row.append([r[k] for k in ("ready_ns", "reply_ns", "park_ns", "commit_wait_ns", "cid")])
                rows.append(row)
        # Use the same quantile and rounding convention as the printed tables.
        stats = {}
        for phase in (-1, 0, 1, 2):
            subset = [r for r in rows if phase < 0 or r[1] == phase]
            stats[phase] = [[tail([r[arm][k] for r in subset]).split("/") for arm in (5, 6)]
                            for k in (0, 1)]
        samples[role] = dict(rows=rows, stats=stats)
    return dict(job=m["job_id"], board=m["board"], gpu=m["gpu"], watts=m["power_cap_w"],
                pages=x["pages"], chunk=x["chunk"], offsets=x["trials"], samples=samples)


if __name__ == "__main__":
    runs = {name: points(name) for name in ("full01", "full02", "ready528", "trace528", "trace528b")}
    html = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    print(html.replace("/*DATA*/", json.dumps(runs, separators=(",", ":")).replace("<", "\\u003c")).rstrip())
