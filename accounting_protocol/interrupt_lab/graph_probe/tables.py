"""Reproduce the synthetic CUDA graph timing comparison on a CPU."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import method


def report(name):
    script = "interrupt_lab/graph_probe/bench.py"
    pilot = name == "pilot01"
    row = method.read("graph_probe/" + name, allow_changed=[script] if pilot else [])
    m = row["meta"]
    if pilot:
        # The first diagnostic put its timestamp before the first graph kernel.
        original = (method.BASE / script).read_bytes().replace(b"        small.add_(1)\n", b"", 1)
        original = original.replace(b"for i in range(1, nodes):", b"for i in range(nodes):", 1)
        assert hashlib.sha256(original).hexdigest() == m["script_sha256"][script]
    if "timer" in row:
        assert row["timer"] == "globaltimer"
        print("GPU timer at the first graph kernel. No in-graph events.")
    else:
        print("Graph event", "before" if pilot else "after", "first kernel")
    counts = {int(n): c for n, c in row["counts"].items()}
    reference = json.loads((method.BASE / "results/interrupt_lab/graph_gaps/decode.json").read_bytes())
    matched = reference["runs"]["dq2"]["entry_by_nodes"]
    assert counts == {int(n): s["n"] for n, s in matched.items()}
    print(name, m["job_id"], m["gpu"], m["power_cap_w"], "W, CUPTI", m["cupti"])
    print(m["command"])
    if row.get("check"):
        (arm,), = row["rounds"]
        sample, = arm["samples"]
        assert sample["nodes"] == 33 and not arm["traced"] and arm["stats"] is None
        assert sample["run_ns"] > sample["entry_ns"] > 0
        print("Reduced memcheck fixture", sample["nodes"], "kernel nodes")
        return
    if name == "pairs01":
        check = method.read("graph_probe/check01")
        assert check["check"] and check["meta"]["script_sha256"] == m["script_sha256"]
        print("One timing kernel, 256 large additions. Node count matches one plus",
              "14 fixed launches per layer across 64 layers and three per attention group.")
    print(len(row["rounds"]), "pairs,", row["repeats"], "replays per size per arm,",
          row["mib"], "MiB per large array,", sum(counts.values()), "reference steps")
    keys = ["entry_ns", "host_ns", "run_ns", "trace_entry_ns", "trace_inside_max_ns"]
    data = {}
    for i, arms in enumerate(row["rounds"]):
        order = sorted(counts) * row["repeats"]
        random.Random(row["seed"]+i).shuffle(order)
        assert [x["traced"] for x in arms] == [bool(i%2), not bool(i%2)]
        for arm in arms:
            traced = arm["traced"]
            if traced:
                assert arm["stats"] == dict(entries=sum(order)+len(order), status=0, invalid=0, dropped=0)
            else:
                assert arm["stats"] is None
            assert [v["nodes"] for v in arm["samples"]] == order
            assert Counter(order) == {n: row["repeats"] for n in counts}
            for n in counts:
                for key in (keys if traced else keys[:3]):
                    samples = np.array([s[key] for s in arm["samples"] if s["nodes"] == n])
                    assert len(samples) == row["repeats"] and (samples >= 0).all()
                    if key in keys[:3]:
                        assert (samples > 0).all()
                    data.setdefault((n, traced, key), []).append(samples/1000)
    def med(n, flag, key="entry_ns"):
        return np.median(data[n, flag, key], axis=1)
    for key in keys[:3]:
        print(f"\n{key[:-3]} in µs, arm medians and paired change [p25, p75]")
        print("nodes | steps | off | on | on − off | maximum off / on | ≥1 ms off / on")
        for n in sorted(counts):
            a, b = [med(n, flag, key) for flag in (False, True)]
            raw = [np.array(data[n, flag, key]) for flag in (False, True)]
            print(n, counts[n], *[method.spread(x, 1) for x in (a, b, b-a)],
                  " / ".join(f"{r.max():.1f}" for r in raw),
                  " / ".join(str(int((r>=1000).sum())) for r in raw), sep=" | ")
        weighted = sum((med(n, True, key) - med(n, False, key))*c for n, c in counts.items())/1e6
        print("Estimated change in seconds over reference replay mix", method.spread(weighted, 3))
    print("\nCUPTI measured entry and maximum interior gap (µs)")
    for n in sorted(counts):
        print(n, method.spread(med(n, True, "trace_entry_ns"), 1),
              f'{np.max(data[n, True, "trace_inside_max_ns"]):.1f}')
    print("Entry samples per arm", len(row["rounds"])*row["repeats"]*len(counts))
    for flag in (False, True):
        a = np.array([data[n, flag, "entry_ns"] for n in counts])
        print("on" if flag else "off", "≥1 ms", int((a>=1000).sum()), "max µs", a.max())
    if "timer" in row:
        a = np.array([data[n, True, "trace_entry_ns"] for n in counts])
        b = np.array([data[n, True, "entry_ns"] for n in counts])
        d = np.array([data[n, True, "trace_inside_max_ns"] for n in counts])
        print("CUPTI entry ≥1 ms", int((a>=1000).sum()), "CUPTI minus GPU marker µs",
              method.tail((a-b).ravel()), "replays with an interior gap ≥1 ms", int((d>=1000).sum()))
        print("GPU marker median across all rounds and sizes, unweighted µs",
              [float(np.median([data[n, flag, "entry_ns"] for n in counts])) for flag in (False, True)])
    print()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    for label in sys.argv[1:] or ["pilot01", "pilot02", "check01", "pairs01"]:
        report(label)
