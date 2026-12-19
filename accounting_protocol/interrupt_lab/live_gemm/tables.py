"""Reproduce the live GEMM microbenchmark checks and timing table on CPU."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from method import BASE, paired, read, spread, tail

SHAPES = {804: ("QKV", 5120, 10240), 801: ("output", 8192, 5120),
          802: ("gate-up", 5120, 51200), 803: ("down", 25600, 5120)}
REDUCED = [[257, 804], [512, 1801], [4096, 804]]
FULL = REDUCED + [[m, gid] for m in (4831, 8192) for gid in (804, 1801, 1802, 1803)]


def check_trial(trial, plan, gid):
    events = trial["events"]
    assert trial["exact"] and trial["gid"] == gid and len(events) == plan["requests"]
    issued = [e for e in events if e[0] >= 0]
    hits = [e for e in events if e[1] >= 0]
    assert issued == events[:len(issued)] and len(hits) <= len(issued) <= len(hits) + 1
    assert hits == events[:len(hits)] and trial["passes"] in (len(hits), len(hits)+1)
    assert all(e == [-1]*6 for e in events[len(issued):])
    assert all(e[1:] == [-1]*5 for e in issued[len(hits):])
    earliest = plan["gap_ns"]
    for start, wait, gate, steps, reserved, held in hits:
        assert start >= earliest and wait >= 0 and gate == gid
        assert [steps, reserved] == plan["sentinels"] and held >= plan["hold_ns"]
        earliest = start + wait + held + plan["gap_ns"]
    return len(issued), [e[1]/1e3 for e in hits]


def timings(rows, rounds):
    assert len(rows) == rounds
    assert all(t["order"] == ("BAAB" if i % 2 else "ABBA") for i, t in enumerate(rows))
    sel = np.array([list(r["order"]) for r in rows]) == "A"
    times = {}
    for key, unit, scale in (("ns", "CUDA event ms", 1e6), ("submit_ns", "host submit us", 1e3)):
        ns = np.asarray([r[key] for r in rows], dtype=float)
        assert ns.shape == (rounds, 4) and np.all(ns > 0)
        stock, repeat = (ns[mask].reshape(rounds, 2).mean(axis=1)/scale for mask in (sel, ~sel))
        times[key] = np.stack((stock, repeat))
        print(" ", unit, "stock, repeat and paired change %, median [quartiles]",
              spread(stock, 3), spread(repeat, 3), spread(paired(stock, repeat)))
    return times["ns"]


def project(times):
    # The historic serving row supplies only the count of each M. Match
    # round indices across separately measured shapes. No elapsed serving
    # times, scheduling costs or other operations enter this estimate.
    demo = json.loads((BASE / "results/commit_time/p1.json").read_bytes())
    counts = Counter(demo["steps"]["forward"])
    assert demo["unit"] == "prefill" and not demo["meta"]["files_changed_during_run"]
    assert set(counts) == {4831, 8192} and len(times) == len(counts)*len(SHAPES)
    print("Estimated change in CUDA event time for the four projections only, median [quartiles]")
    print("Step counts from", demo["meta"]["job_id"], dict(counts))
    total = 0
    for m in sorted(counts):
        both = sum(times[m, pos] for pos in SHAPES)
        assert both.shape == (2, 31)
        print(" ", m, "paired %", spread(paired(*both)))
        total += counts[m]*both
    print("  step-count weighted paired %", spread(paired(*total)))


def summarize(row):
    assert row["complete"]
    p, meta = row["plan"], row["meta"]
    small = p["small"]
    assert p["synthetic"] and p["shapes"] == (REDUCED if small else FULL)
    assert (p["gap_ns"], p["hold_ns"], p["sentinels"], p["requests"]) == (50_000, 2_000_000, [37, 0x1234], 5)
    assert (p["trials"], p["rounds"]) == ((2, 0) if small else (12, 31))
    cmd = "compute-sanitizer --tool memcheck --error-exitcode 77 " if small else ""
    cmd += "python -u interrupt_lab/live_gemm/bench.py <OUT>" + (" --small" if small else "")
    assert meta["command"] == cmd
    assert len(row["cases"]) == len(p["shapes"])
    assert set(meta["generated_sha256"]) == {"co_first", "co_more", "pp_first", "pp_more", "graph"}
    for mode in ("live", "offline"):
        dispatch = row[mode]
        assert dispatch["generated_sha256"] == meta["generated_sha256"]
        assert dispatch["modules"] == meta["modules"] and dispatch["schedule"] == "repeat"
        assert dispatch["stock_calls"] == 0 and dispatch["progress_bytes"] == 2048
        activity = dispatch["repeat_dispatch"]
        assert activity["instantiate"] == 2 and activity["update"] >= 1
        assert activity["capture"] == (len(row["cases"]) if mode == "live" else 0)
        assert sum(activity.values()) == sum(dispatch["repeat_calls"].values()) == dispatch["cooperative_calls"]
        assert all(dispatch["repeat_calls"][k] > 0 for k in ("pp", "co"))
    print("Reduced memcheck" if small else "Live GEMM microbenchmark", meta["job_id"], meta["board"],
          meta["gpu"], meta["power_cap_w"], "W", p["rounds"], "rounds", p["trials"], "bursts per large shape")
    print("Live dispatch", row["live"]["repeat_dispatch"], "offline dispatch", row["offline"]["repeat_dispatch"])
    print("Requests per burst", p["requests"], "gap us", p["gap_ns"]/1e3, "hold us", p["hold_ns"]/1e3,
          "progress bytes", row["live"]["progress_bytes"], "shapes", len(row["cases"]),
          "stock through", row["live"]["stock_through_tokens"])
    requests, hits, resumed, stops = 0, [], [], 0
    by_m, times = {}, {}
    for case, (m, gid) in zip(row["cases"], p["shapes"], strict=True):
        name, k, n = SHAPES[gid % 1000]
        kind = "pp" if m in (4096, 8192) and k == 5120 else "co"
        assert [case[f] for f in ("m", "gid", "k", "n", "schedule")] == [m, gid, k, n, kind]
        assert case["exact"] and case["capture_exact"] and case["offline_exact"] and case["forced_passes"] == 5
        trials = case["trials"]
        assert len(trials) == (p["trials"] if m >= 4096 else 0)
        waits = []
        sent = 0
        for i, trial in enumerate(trials):
            count, values = check_trial(trial, p, gid + (i % 2)*1000)
            requests += count
            sent += count
            waits.extend(values)
            resumed.extend(values[1:])
            stops += trial["passes"] - 1
        hits.extend(waits)
        if trials:
            group = by_m.setdefault(m, dict(issued=0, waits=[], bursts=0, stops=0))
            group["issued"] += sent
            group["waits"].extend(waits)
            group["bursts"] += len(trials)
            group["stops"] += sum(t["passes"] - 1 for t in trials)
        print(name, m, kind, "byte checks passed including four forced cuts", end="")
        if trials:
            passes = [t["passes"] for t in trials]
            assert max(passes) >= 3
            print(", passes min/max", min(passes), max(passes), "parks", len(waits), end="")
            if not small:
                print(", host wait us median/p99/max", tail(waits), end="")
        print()
        if m in (4831, 8192):
            times[m, gid % 1000] = timings(case["timings"], p["rounds"])
        else:
            assert not case["timings"]
    print("Parks / issued requests", len(hits), "/", requests, "with work left", stops, "resumed parks", len(resumed))
    if not small:
        print("All park waits and resumed waits us, median/p99/max", tail(hits), tail(resumed))
        for m, group in by_m.items():
            print(m, "bursts", group["bursts"], "parks/issued", len(group["waits"]), "/", group["issued"],
                  "with work left", group["stops"], "wait us median/p99/max", tail(group["waits"]))
        print("Observed demo sizes together, parks/issued",
              sum(len(by_m[m]["waits"]) for m in (4831, 8192)), "/",
              sum(by_m[m]["issued"] for m in (4831, 8192)))
        project(times)


def show(check="live_gemm/check01", full="live_gemm/main01"):
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    pilot, measured = read(check), read(full)
    assert pilot["plan"]["small"] and not measured["plan"]["small"]
    for key in ("generated_sha256", "script_sha256", "modules", "vllm", "torch", "cuda_runtime"):
        assert pilot["meta"][key] == measured["meta"][key]
    summarize(pilot)
    summarize(measured)


if __name__ == "__main__":
    show(*sys.argv[1:])
