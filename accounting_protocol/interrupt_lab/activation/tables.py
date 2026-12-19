"""Verify activation microbenchmark rows and summarize paired costs on a CPU."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from stock import CUBIN_SHA256, partition

BASE = Path(__file__).resolve().parents[2]


def spread(values):
    med, low, high = np.percentile(values, [50, 25, 75])
    return f"{med:.2f} [{low:.2f}, {high:.2f}]"


def show(path):
    row = json.loads(path.read_bytes())
    m, p = row["meta"], row["plan"]
    assert m["selected"]["cubin_sha256"] == CUBIN_SHA256
    assert not m["files_changed_during_run"] and p["simulated_inputs"]
    print(path.name, m["job_id"], m["board"], m["gpu"], m["power_cap_w"], "W",
          "reduced check" if p["check"] else "full", "rounds", p["rounds"], "reps",p["reps"])
    changes = [f for f,h in m["script_sha256"].items() if hashlib.sha256((BASE/f).read_bytes()).hexdigest()!=h]
    print("changed files",changes,"SMs",p["sms"],"hold us",p["hold_us"],"width",p["width"])
    for case in row["cases"]:
        n = case["rows"]
        assert all(case[k] for k in ("input_exact","prefixes_exact","fp8_exact","scale_exact"))
        assert len(case["rounds"])==p["rounds"]
        print("rows",n,"FP8 and scales match, all boundaries checked")
        print("groups, parks/attempts, request-to-park us (median, p99, max), gate hits")
        for g in p["groups"]:
            trials = [t for t in case["trials"] if t["groups"]==g]
            assert len(trials)==p["requests"]+1
            assert case["ends"][str(g)] == [b for _,b in partition(n,g,p["alignment"])]
            hits = [t for t in trials if t["gate"]!=-1]
            assert hits and all(1<=t["gate"]<=g and t["held_ns"]>=1000*p["hold_us"] for t in hits)
            us = np.asarray([t["wait_ns"] for t in hits])/1000
            print(g, len(hits),"/",len(trials), np.round(np.percentile(us,[50,99,100]),2),
                  dict(sorted(Counter(t["gate"] for t in hits).items())))
        if p["check"]:
            continue
        print("groups, median/p99/max interval us incl terminal gate, stock us, split us, paired Δ %")
        print("timings and changes each median [p25,p75] over ABBA rounds")
        for g in p["groups"]:
            windows = [v["ns"] for v in case["intervals"] if v["groups"]==g]
            assert np.shape(windows)==(p["probe_rounds"],g) and np.min(windows)>0
            print(g, "rows through", case["ends"][str(g)], "intervals",np.round(np.percentile(windows,[50,99,100])/1e3,2))
            for last in ([True] if g==1 else [False, True]):
                pairs = [x["ns"] for r in case["rounds"] for x in r if x["groups"]==g and x["terminal"]==last]
                assert np.shape(pairs)==(p["rounds"],4) and np.min(pairs)>0
                a,b,c,d = np.asarray(pairs).T / 1e3
                print("  terminal",last,spread((a+d)/2),spread((b+c)/2),spread(100*((b+c)/(a+d)-1)))


if __name__ == "__main__":
    default = [BASE/"results/interrupt_lab"/f for f in ("acheck01.json","a01.json")]
    for path in (list(map(Path, sys.argv[1:])) or default):
        show(path)
