"""Verify and summarize synthetic decode preparation rows on CPU."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("POE_INTERRUPT_ROWS", str(HERE.parents[1] / "results/interrupt_lab/decode_entry"))
from method import paired, read, spread, tail


def branch(r):
    if r["early"]:
        return "entry"
    return {804: "GPU 804", -1: "commit gate", None: "committed"}[r["gate"]]


def validate(row):
    meta = row["meta"]
    check, rounds, trials = row["check"], row["rounds"], row["trials"]
    assert check == ("--tool memcheck" in meta["command"]) == (trials == 0)
    assert "interrupt_lab/decode_entry/bench.py <OUT>" in meta["command"]
    assert {"interrupt_lab/decode_entry/bench.py", "interrupt_lab/decode_entry/fixture.py",
            "live/decode_entry.py", "live/responder.py", "live/responder_p2.py",
            "side_by_side/chain.cu", "src/chal.py", "src/b3k.py"} <= set(meta["script_sha256"])
    assert row["pre_and_post_roots_distinguished"] and row["page_bytes"] == 2**21 and row["slices"] == 16
    assert (row["pages"], row["lanes"], row["rounds_per_lane"]) == (
        (32, 256, 24) if check else (4096, 4224, 600))
    assert row["holds_ns"] == {"prepare": 1_500_000, "race": 0, "queued": 125_000}
    silent, samples = row["silent"], row["samples"]
    assert len(silent) == 4*rounds and len({s["n"] for s in silent}) == 1
    t, k, cid, steps, waits, handoffs = 0, 0, 0, 0, 0, 0
    for i in range(rounds):
        order = [False, True, True, False] if i % 2 == 0 else [True, False, False, True]
        for j, entry in enumerate(order):
            batch = silent[4*i+j]
            assert batch["entry"] is entry and batch["round"] == i and batch["n"] > 0
            assert 0 < batch["host_ns"] <= batch["step_ns"]
            t += batch["n"]+1  # warmup
            if entry:
                steps += batch["n"]+1
            cases = ["prepare"]*trials
            if entry and j == order.index(True):
                cases.extend(["twice"] if check else ["twice", "closed", "queued", "race"])
            for case in cases:
                t, k = t+1, k+1
                s = samples[k-1]
                assert (s["case"], s["t"], s["round"], s["entry"]) == (case, t, i, entry)
                assert s["prep_ns"] >= row["holds_ns"].get(case, 0)
                assert 0 < s["announce_ns"]+s["prep_ns"]+s["dispatch_ns"] <= s["step_ns"]
                steps += entry
                waits += s["waited"]
                replies = s["replies"]
                assert len(replies) == (2 if case in ("queued", "twice") else 1)
                paths = list(map(branch, replies))
                assert not s["waited"] or paths[0] == "entry"
                if case == "twice":
                    assert paths == ["entry", "entry"]
                if case == "closed":
                    assert paths == ["GPU 804"]
                if case == "queued" and s["waited"]:
                    assert paths[1] != "entry" or replies[0]["submit_after_done_ns"] > s["dispatch_ns"]
                for r in replies:
                    assert r["cid"] == cid and r["pending"] in (0, 1)
                    cid += 1
                    assert r["gate"] in (None, 804, -1) and r["commit"] == t-int(r["gate"] is not None)
                    assert r["answer_ns"] > 0 and r["gpu_ns"] > 0
                    assert min(r[key+"_ns"] for key in ("lock", "handoff", "gate", "send")) >= 0
                    handoffs += r["handoff_ns"] > 0
                    if r["gate"] is not None:
                        assert r["pending"] and not r["handoff_ns"]
                    if r["early"]:
                        assert entry and r["gate"] == 804 and r["submit_after_done_ns"] >= 0
                    else:
                        assert r["submit_after_done_ns"] <= 0
                    assert (r["park_ns"] == -1) == (r["early"] or r["gate"] is None)
    assert len(samples) == k and cid == row["stats"]["replies"]
    assert handoffs == row["stats"]["replies_after_commit"]
    assert (steps, waits) == (row["entry_steps"], row["entry_waits"])
    print(meta["job_id"], meta["gpu"], meta["power_cap_w"], "W", rounds, "rounds",
          cid, "checked replies", waits, "busy closes", row["stats"]["retries"], "retries")
    print(row["pages"], "pages of", row["page_bytes"], "bytes", row["lanes"], "lanes",
          row["rounds_per_lane"], "rounds per lane", row["slices"], "slices")
    print(row["pages"]*row["page_bytes"]/2**30, "GiB image", len(samples), "challenge steps")


def report(row):
    samples, silent = row["samples"], row["silent"]
    counts = Counter((s["case"], s["entry"], s["waited"], " then ".join(map(branch, s["replies"])))
                     for s in samples)
    print("case | enabled | waited | replies | count")
    for key, n in sorted(counts.items()):
        print(*key, n, sep=" | ")
    if row["check"]:
        return
    print(row["holds_ns"], "ns emulated delays")
    print("Silent steps per arm", sum(s["n"] for s in silent if s["entry"]))
    print("Prepare trials per arm", 2*row["rounds"]*row["trials"])
    print("microseconds, median [Q1, Q3] across paired rounds")
    print("metric | GPU only | entry enabled | paired difference | paired %")

    def show(label, data, field, reduce):
        def measure(i, arm):
            return reduce([field(r) for r in data if r["round"] == i and r["entry"] is arm])/1000
        a, b = np.array([[measure(i, arm) for i in range(row["rounds"])] for arm in [False, True]])
        print(label, spread(a, 3), spread(b, 3), spread(b-a, 3), spread(paired(a, b)), sep=" | ")

    show("silent announce + dispatch", silent, lambda r: r["host_ns"]/r["n"], np.mean)
    show("silent step", silent, lambda r: r["step_ns"]/r["n"], np.mean)
    prepared = [s for s in samples if s["case"] == "prepare"]
    metrics = {"preparation": lambda s: s["prep_ns"], "dispatch": lambda s: s["dispatch_ns"],
               "ready": lambda s: sum(s["replies"][0][k+"_ns"] for k in ("lock", "handoff", "gate")),
               "challenge GPU": lambda s: s["replies"][0]["gpu_ns"], "step": lambda s: s["step_ns"]}
    metrics["reply"] = lambda s: metrics["ready"](s) + sum(s["replies"][0][k+"_ns"] for k in ("answer", "send"))
    for name, f in metrics.items():
        show(name, prepared, f, np.median)
    print("Prepare trials in microseconds, pooled median / p99 / maximum")
    for name in ("ready", "reply", "dispatch", "step"):
        print(name, *(tail([metrics[name](s)/1000 for s in prepared if s["entry"] is arm], 3)
                      for arm in (False, True)), sep=" | ")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", nargs="*", default=["check01", "pilot01", "main01"])
    args = parser.parse_args()
    for stem in args.rows:
        data = read(stem)
        validate(data)
        if stem != "pilot01":
            report(data)
