"""Summarize queue_probe.py from its rows. Called by pause_lab/tables.py."""
from collections import Counter, defaultdict

import numpy as np


def spread(xs, digits=0):
    lo, mid, hi = np.percentile(xs, [25, 50, 75])
    return f"{mid:,.{digits}f} [{lo:,.{digits}f}, {hi:,.{digits}f}]"


def slow_trials(groups):
    outliers = []
    for trials in groups.values():
        wall = np.array([t["enqueued_us"] + t["sync_us"] for t in trials])
        for t, excess in zip(trials, wall - np.median(wall)):
            if excess > 500000:
                mode = "graph" if t["graph"] else "eager"
                outliers.append(f"- {t['time_utc']} {t['kind']}, {mode}, {excess / 1000:.2f} ms over median.")
    print(f"Trials over their condition’s median by more than 500 ms — {len(outliers)}.\n")
    if outliers:
        print("\n".join(outliers), end="\n\n")


def show(load, meta_line):
    row = load("queue_probe.json")
    if row is None:
        return
    groups = defaultdict(list)
    for t in row["trials"]:
        groups[t["kind"], t["graph"], t["hold_us"], t["watch"]].append(t)
        if t["hold_us"]:
            assert t["gate_id"] == 2 and t["held_us"] >= t["hold_us"]
    assert row["verified"] == len(row["trials"])
    assert all(sorted(t["round"] for t in ts) == list(range(row["rounds"])) for ts in groups.values())
    modes = sorted({k[:2] for k in groups}, key=lambda k: (int(k[0][4:]) if k[0] != "mixed" else 0, k[1]))
    holds = sorted({k[2] for k in groups if k[2]})
    calls = groups["mixed", False, 0, False][0]["calls"]
    print("### Launches behind a parked QKV gate (measured)\n")
    print(f"{row['rounds']} randomized rounds. First prefill, {row['tokens']:,} tokens after {row['prefix']}. "
          f"Mixed runs {row['layers']} lab layers with {row['weights']} weight sets cycled, gates after each "
          f"GEMM and attention. Of {calls:,} host calls, {calls - 3:,} follow the first gate. The other cases "
          "run QKV, its gate and the indicated number of extra gates. Each graph submits the same work in one "
          f"replay. All {row['verified']} trials matched their unpaused output byte for byte.\n")

    def label(kind, graph):
        work = "Mixed" if kind == "mixed" else f"{int(kind[4:]):,} gates"
        return f"{work}, {'graph' if graph else 'eager'}"

    print("Host time through the last launch, ms, median [quartiles]. The last column omits both observers.\n")
    columns = [(0, False), *((h, True) for h in holds), (holds[-1], False)]
    titles = ["No park"] + [f"{h / 1000:g} ms" for h in holds] + [f"{holds[-1] / 1000:g} ms alone"]
    print("| Work | " + " | ".join(titles) + " |")
    print("|---|" + "---:|" * len(columns))
    for k, g in modes:
        def cell(h, w):
            ts = groups.get((k, g, h, w))
            return spread([t["enqueued_us"] / 1000 for t in ts], 3) if ts else "–"
        print(f"| {label(k, g)} | " + " | ".join(cell(h, w) for h, w in columns) + " |")

    print("\nPer trial, take the launch call that overlapped the park longest. Time inside the park is "
          "median [quartiles]. Wall and thread CPU times cover that entire call, including any wait after "
          "release. Zero if no overlap. Returned counts all calls finished by release. Other values are medians.\n")
    print("| Work | Hold, ms | Returned | Launch overlap, µs | Wall / CPU, µs | Final sync overlap, µs |")
    print("|---|---:|---:|---:|---:|---:|")
    for k, g in modes:
        for h in holds:
            ts = groups[k, g, h, True]
            field = lambda f: [(t["during"] or {}).get(f, 0) for t in ts]
            print(f"| {label(k, g)} | {h / 1000:g} | {np.median([t['returned_by_release'] for t in ts]):,.0f} | "
                  f"{spread(field('overlap_us'))} | {np.median(field('wall_us')):,.0f} / "
                  f"{np.median(field('cpu_us')):,.0f} | {np.median([t['sync_overlap_us'] for t in ts]):,.0f} |")

    print(f"\nEager calls with the longest overlap in each {holds[-1] / 1000:g} ms stress trial, "
          "with both observers. Call number includes the initial work and gate. A launch that was still "
          "running at release can keep waiting as the queue drains. Times are median / maximum.\n")
    print("| Work | Call number [quartiles] | Operation (count) | Overlap, ms | Whole call, ms |")
    print("|---|---:|---|---:|---:|")
    for k, g in modes:
        if g:
            continue
        ts = [t["during"] for t in groups[k, g, holds[-1], True] if t["during"]]
        if not ts:
            continue
        counts = Counter(t["op"] for t in ts)
        ops = ", ".join(f"`{op}` ({n})" for op, n in counts.most_common())
        def ms(field):
            xs = [t[field] / 1000 for t in ts]
            return f"{np.median(xs):.3f} / {max(xs):.3f}"
        print(f"| {label(k, g)} | {spread([t['call'] for t in ts])} | {ops} | "
              f"{ms('overlap_us')} | {ms('wall_us')} |")

    print(f"\nTwo warmed threads observe each park. One requests the Python lock (switch interval "
          f"{row['switch_us']:,} µs). The other copies {row['copy_bytes']:,} pinned bytes to the GPU on an "
          f"independent stream and synchronizes it without Python. Each sleeps {row['spacing_us']} µs between "
          "probes. Times are median / max of the slowest call per trial, including calls that returned after "
          "release. Completions count trials with progress during the park.\n")
    print("| Work | Hold, ms | GIL, µs | H2D, µs | Side sync, µs | GIL / copy completions |")
    print("|---|---:|---:|---:|---:|---:|")
    for k, g in modes:
        for h in holds:
            ts = groups[k, g, h, True]
            def peaks(which, field="max_us"):
                xs = [t[which][field] for t in ts if t[which]["samples"]]
                if not xs:
                    return "–"
                count = f" ({len(xs)} trials)" if len(xs) != len(ts) else ""
                return f"{np.median(xs):,.1f} / {max(xs):,.1f}{count}"
            completed = [sum(t[w]["completed"] > 0 for t in ts) for w in ("gil", "copy")]
            print(f"| {label(k, g)} | {h / 1000:g} | {peaks('gil')} | {peaks('copy')} | "
                  f"{peaks('copy', 'max_sync_us')} | {completed[0]} / {completed[1]} |")
    print()
    slow_trials(groups)
    print(f"Row {meta_line(row['meta'])}\n")
    offset_test(load, meta_line, calls)


def offset_test(load, meta_line, base_calls):
    row = load("queue_probe_offsets.json")
    if not row:
        return
    groups = defaultdict(list)
    for t in row["trials"]:
        n = int(t["kind"].removeprefix("mixed"))
        assert t["watch"] and not t["graph"] and t["calls"] == base_calls + n
        assert t["gate_id"] == 2 and t["held_us"] >= t["hold_us"]
        groups[n, t["hold_us"]].append(t)
    assert all(sorted(t["round"] for t in ts) == list(range(row["rounds"])) for ts in groups.values())
    assert row["verified"] == len(row["trials"])
    short, long = sorted({h for _, h in groups})
    print("### Which launch keeps the Python lock?\n")
    print(f"The same {row['layers']}-layer eager workload, repeating the gate at the end of the first "
          f"layer to shift the launch order. Math and first parked gate unchanged. {row['rounds']} randomized "
          f"rounds, all {row['verified']} trials byte-identical. During the {long / 1000:g} ms hold, take "
          "the host call that overlapped the park longest. Overlap is median [quartiles]. CPU is median thread "
          "time during that call. GIL is median / max of the slowest lock acquisition per trial. Side stream "
          "is the largest observed copy or sync call.\n")
    print("| Extra gates | Call | Operation (count) | Overlap, ms | CPU, ms | GIL, ms | Side stream, µs |")
    print("|---:|---:|---|---:|---:|---:|---:|")
    offsets = sorted({n for n, _ in groups})
    for n in offsets:
        trials = groups[n, long]
        assert all(t["gil"]["samples"] and t["copy"]["samples"] for t in trials)
        launch = [t["during"] for t in trials]
        counts = Counter(item["op"] for item in launch)
        calls = ", ".join(str(i) for i in sorted({item["call"] for item in launch}))
        ops = ", ".join(f"`{op}` ({k})" for op, k in counts.most_common())
        overlap = [item["overlap_us"] / 1000 for item in launch]
        cpu = np.median([item["cpu_us"] for item in launch]) / 1000
        gil = [t["gil"]["max_us"] / 1000 for t in trials]
        side = max(max(t["copy"]["max_us"], t["copy"]["max_sync_us"]) for t in trials)
        print(f"| {n} | {calls} | {ops} | {spread(overlap, 2)} | {cpu:.2f} | "
              f"{np.median(gil):.3f} / {max(gil):.3f} | {side:.1f} |")
    trials = [t for n in offsets for t in groups[n, short]]
    longest = max(t["during"]["overlap_us"] for t in trials)
    gil = max(t["gil"]["max_us"] for t in trials)
    print(f"\nWith the {short / 1000:g} ms hold, the longest overlap across {len(trials)} trials "
          f"was {longest:.1f} µs. The longest wait for Python was {gil:.1f} µs.\n")
    slow_trials(groups)
    print(f"Row {meta_line(row['meta'])}\n")
