"""CPU checks for the specialized activation kernels with synthetic Qwen3 inputs."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from stock import CUBIN_SHA256, partition
from tables import BASE, spread

ROWS = Path(os.environ.get("POE_INTERRUPT_ROWS", BASE/"results/interrupt_lab"))


def select(rows, name, groups):
    return [v for v in rows if v["kernel"]==name and v["groups"]==groups]


def show(path, prior=None):
    row = json.loads(path.read_bytes())
    m, p = row["meta"], row["plan"]
    assert m["selected"]["cubin_sha256"] == CUBIN_SHA256 and p["simulated_inputs"]
    assert not m["files_changed_during_run"] and set(m["candidates"]) == {"exact","padded"}
    assert p["groups"] == [1,2,4,8] and p["width"] == 25600 and p["sms"]==132
    print(path.name, m["job_id"], m["board"], m["gpu"], m["power_cap_w"], "W",
          "reduced check" if p["check"] else "full", "rounds",p["rounds"],"reps",p["reps"])
    changes = [f for f,h in m["script_sha256"].items() if hashlib.sha256((BASE/f).read_bytes()).hexdigest()!=h]
    print("changed files",changes,"SMs",p["sms"],"hold us",p["hold_us"],"width",p["width"],
          "Triton", m["triton"], "stock",m["selected"]["cubin_sha256"])
    print("compiled",m["candidates"])
    for case in row["cases"]:
        n = case["rows"]
        assert all(case[k] for k in ("input_exact","prefixes_exact","fp8_exact","scale_exact"))
        assert len(case["rounds"])==p["rounds"]
        if prior is not None:
            old, = [v for v in prior["cases"] if v["rows"]==n]
            for k in ("input_sha256", "fp8_sha256", "scale_sha256"):
                assert old[k]==case[k]
        print("rows",n,"FP8 and scales match, all boundaries checked")
        choices = [("stock",1)] + [(v,g) for v in sorted(m["candidates"]) for g in p["groups"]]
        for batch in case["rounds"]:
            assert sorted((x["kernel"],x["groups"],x["terminal"]) for x in batch) == sorted(
                (v,g,t) for v,g in choices for t in (False,True) if v!="stock" or t)
        assert len(case["trials"]) == len(choices)*(1+p["requests"])
        assert len(case["intervals"]) == len(choices)*p["probe_rounds"]
        print("parks/attempts, request-to-park us (median, p99, max), gate hits")
        print("timing rows give groups, terminal gate, stock us, candidate us, paired Δ %")
        print("timings and changes each median [p25,p75] over ABBA rounds")
        for name,g in choices:
            trials = select(case["trials"],name,g)
            assert len(trials)==p["requests"]+1
            assert case["ends"][str(g)] == [b for _,b in partition(n,g,p["alignment"])]
            hits = [t for t in trials if t["gate"]!=-1]
            assert hits and all(1<=t["gate"]<=g and t["held_ns"]>=1000*p["hold_us"] for t in hits)
            us = np.asarray([t["wait_ns"] for t in hits])/1000
            print(name,g,len(hits),"/",len(trials),"park",np.round(np.percentile(us,[50,99,100]),2),
                  dict(sorted(Counter(t["gate"] for t in hits).items())))
            missed = [t for t in trials if t["gate"]==-1]
            if missed:
                targets = sorted(t["delay_ns"] for t in trials)
                print("  no park, delay ranks among all trials (ascending, one-based)",
                      sorted(targets.index(t["delay_ns"])+1 for t in missed),
                      "not armed before finish",sum(t["request_offset_ns"] is None for t in missed))
            if p["check"]:
                continue
            windows = [v["ns"] for v in select(case["intervals"],name,g)]
            assert np.shape(windows)==(p["probe_rounds"],g) and np.min(windows)>0
            print("  rows through",case["ends"][str(g)],"interval us median/p99/max",
                  np.round(np.percentile(windows,[50,99,100])/1e3,2),
                  ">=1 ms",np.count_nonzero(np.array(windows)>=1_000_000),"/",np.size(windows))
            for last in ([True] if name=="stock" else [False,True]):
                pairs = [x["ns"] for r in case["rounds"] for x in select(r,name,g) if x["terminal"]==last]
                assert np.shape(pairs)==(p["rounds"],4) and np.min(pairs)>0
                a,b,c,d = np.asarray(pairs).T / 1e3
                print(" ",name,g,last,spread((a+d)/2),spread((b+c)/2),spread(100*((b+c)/(a+d)-1)))
    return m["candidates"]


if __name__ == "__main__":
    if len(sys.argv)>1:
        for path in map(Path,sys.argv[1:]):
            show(path)
    else:
        checked = show(ROWS/"aoptcheck01.json", json.loads((ROWS/"acheck01.json").read_bytes()))
        timed = show(ROWS/"aopt01.json", json.loads((ROWS/"a01.json").read_bytes()))
        assert checked==timed
