"""Reproduce the study and inspect each slow call using only the two logs."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, quantiles

from protocol import plan

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results" / "interference_lab"
PROBES = ("is_pinned", "allocate", "delete")
CALLS = ("host", *PROBES, "pinned", "pageable", "launch", "d2h", "sync", "info")
MS = 1_000_000
SECOND = 1000 * MS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def phases(config):
    kind = config["kind"]
    if kind == "engine":
        return ["start", "exit"]
    if kind == "smi":
        return ["uuid", "usage", "processes", "summary", "exit"]
    if kind == "context":
        return ["create", "reset", "exit"]
    acquire, release = {"alloc": (["cudaHostAlloc"], ["cudaFreeHost"]),
                        "register": (["touch", "cudaHostRegister"], ["cudaHostUnregister", "unmap"]),
                        "device": (["cudaMalloc"], ["cudaFree"])}[kind]
    return ["create"] + acquire + (release if config["mode"] == "explicit" else []) + ["exit"]


def load(path):
    run = json.loads((path / "run.json").read_text())
    victim = json.loads((path / "victim.json").read_text())
    events = [json.loads(line) for line in (path / "aggressor.jsonl").read_text().splitlines()]
    require(run["script_sha256"] == run["script_sha256_end"], "source changed during measurement")
    commit_calls = run.get("commit_calls", False)
    expected_plan = plan(run["seed"], len(run["jobs"]), commit_calls,
                         run.get("repeat_tail", False), run.get("remaining", False), run.get("allocations", False))
    require(run["blocks"] == expected_plan, "unexpected trial plan")
    require(bool(victim.get("query_every")) == commit_calls, "wrong victim loop")
    interval = victim.get("probe_every", 0)
    require(bool(interval) == run.get("allocations", False), "wrong probe loop")
    if interval:
        require(not commit_calls and victim["caching_allocator_enabled"] == [False, False], "cache enabled")
        n = victim["iterations"]
        for index, name in enumerate(PROBES):
            expected_count = (n - 1 - index * interval) // (interval * len(PROBES)) + 1
            require(victim["probes"][name] == expected_count, "wrong rotation")
    expected = []
    for r, (job, block) in enumerate(zip(run["jobs"], run["blocks"], strict=True), 1):
        require(job["meta"]["job_id"] == job["start"]["job_id"], "board c job mismatch")
        expected.append((r, 0, "job", 0, "", "metadata"))
        for index, config in enumerate(block, 1):
            for name in phases(config):
                expected.append((r, index, config["kind"], config["gib"], config["mode"], name))
    actual = [(e["round"], e["index"], e["kind"], e["gib"], e["mode"], e["phase"]) for e in events]
    require(actual == expected, "missing, duplicated or out-of-order phase")
    for before, after in zip(events, events[1:]):
        if before["round"] == after["round"]:
            require(after["start_ns"] - before["end_ns"] >= run["gap_s"] * SECOND, "missing idle gap")
    for e in events:
        require(run["jobs"][e["round"] - 1]["meta"]["job_id"] == e["job_id"], "wrong event job")
    for r, job in enumerate(run["jobs"], 1):
        events.append(dict(job["start"], round=r, index=0, kind="job", mode="", gib=0, phase="wrapper"))
    require(victim["meta"]["job_id"] == run["victim_start"]["job_id"], "wrong victim")
    for meta in [victim["meta"]] + [j["meta"] for j in run["jobs"]]:
        require(meta["script_sha256"] == run["script_sha256"], "unexpected source")
    return run, victim, sorted(events, key=lambda e: e["start_ns"])


def join(victim, events):
    """Use half-open windows and the onset of the longest call, once per iteration."""
    windows = []
    previous = victim["start_ns"]
    for event in events:
        start, end = event["start_ns"], event["end_ns"]
        require(previous <= start < end <= victim["end_ns"], "overlap or event outside victim loop")
        if previous < start:
            windows.append(dict(start_ns=previous, end_ns=start, phase="gap", slow=[]))
        windows.append(dict(event, slow=[]))
        previous = end
    if previous < victim["end_ns"]:
        windows.append(dict(start_ns=previous, end_ns=victim["end_ns"], phase="gap", slow=[]))
    starts = [w["start_ns"] for w in windows]
    previous = victim["start_ns"]
    i = 0
    for raw in victim["slow"]:
        sample = dict.fromkeys(PROBES, 0)
        sample.update(raw)
        period = victim.get("probe_every")
        step = sample["i"] - 1
        scheduled = {PROBES[step // period % len(PROBES)]} if period and not step % period else set()
        require(scheduled == set(raw).intersection(PROBES), "unexpected allocation probe timing")
        if not victim.get("query_every"):
            sample.update(d2h=0, info=0)
        elif (sample["i"] - 1) % victim["query_every"]:
            require(sample["info"] == 0, "memory query outside its scheduled iteration")
        elapsed = sum(sample[key] for key in CALLS)
        require(elapsed > victim["threshold_ns"] and min(sample[key] for key in CALLS) >= 0, "bad sample")
        require(i < sample["i"] <= victim["iterations"], "bad iteration sequence")
        require(previous <= sample["start_ns"], "overlapping iterations")
        i = sample["i"]
        previous = sample["start_ns"] + elapsed
        require(previous <= victim["end_ns"], "iteration outside measurement")
        call = max(CALLS, key=sample.get)
        offset = sum(sample[k] for k in CALLS[:CALLS.index(call)])
        onset = sample["start_ns"] + offset
        w = windows[bisect_right(starts, onset) - 1]
        w["slow"].append(dict(i=i, call=call, elapsed=elapsed, duration=sample[call],
                              parts={k: sample[k] for k in CALLS if sample[k] > MS},
                              start_ns=onset, wall_ns=sample["wall_ns"] + offset, cpu_ns=sample["cpu_ns"],
                              crosses=onset + sample[call] > w["end_ns"]))
    return windows


def name(w):
    phase = w["phase"]
    if phase == "gap":
        return "Between events"
    if phase == "create":
        return "CUDA context creation"
    if phase == "exit":
        if w["kind"] in ("register", "alloc", "device"):
            memory = {"alloc": "cudaHostAlloc", "register": "cudaHostRegister", "device": "cudaMalloc"}[w["kind"]]
            state = "after freeing" if w["mode"] == "explicit" else "holding"
            return f"Exit {state} {memory} memory"
        return {"smi": "Query script exit", "context": "Exit after reset", "engine": "vLLM exit"}[w["kind"]]
    return {"start": "vLLM startup", "wrapper": "job.sh checks", "metadata": "NVML and job metadata",
            "reset": "cudaDeviceReset", "touch": "Allocate and touch host pages", "unmap": "Release host pages",
            "uuid": "nvidia-smi UUID", "usage": "nvidia-smi memory", "processes": "nvidia-smi processes",
            "summary": "nvidia-smi summary"}.get(phase, phase)


def stats(values):
    if not values:
        return "–"
    lo, _, hi = quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
    return f"{median(values):,.2f} [{lo:,.2f}, {hi:,.2f}] / {max(values):,.2f}"


def duration(w):
    return w["end_ns"] - w["start_ns"]


def slow(group):
    return [s for w in group for s in w["slow"]]


def call_counts(samples):
    counts = Counter(s["call"] for s in samples)
    return ", ".join(f"{key} {counts[key]}" for key in CALLS if counts[key]) or "–"


def utc(ns):
    return datetime.fromtimestamp(ns / SECOND, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def grouped(windows):
    groups = defaultdict(list)
    for w in windows:
        size = w.get("gib") if w.get("kind") in ("alloc", "register", "device") and w["phase"] != "create" else None
        groups[(name(w), size)].append(w)
    return sorted(groups.items())


def phases_table(windows):
    rows = []
    for (label, size), group in grouped(windows):
        samples = slow(group)
        exposed = sum(duration(w) for w in group) / SECOND
        affected = sum(bool(w["slow"]) for w in group)
        sham = size == 0 and group[0]["phase"] != "exit"
        event_time = "skipped" if sham else stats([duration(w) / MS for w in group])
        exposure = "<0.001" if exposed < .001 else f"{exposed:.3f}"
        rows.append([label, "–" if size is None else size, event_time,
                     f"{affected}/{len(group)}", exposure, f"{len(samples)*60/exposed:.2f}",
                     stats([s["elapsed"] / MS for s in samples]), call_counts(samples)])
    table(["Aggressor event", "GiB", "Event ms", "Hits", "Exposure s", "Slow/min",
           "Victim iteration ms", "Longest call (count)"], rows)


def by_call(windows, victim):
    """Any call over the threshold guarantees its iteration was logged."""
    samples = slow(windows)
    rows = []
    for key in CALLS:
        if key in PROBES and not victim.get("probe_every"):
            continue
        if key in ("d2h", "info") and not victim.get("query_every"):
            continue
        times = [s["parts"][key] / MS for s in samples if key in s["parts"]]
        counts = [sum(t > n for t in times) for n in (1, 10, 100, 1000)]
        rows.append([key, *(f"{value:,}" for value in counts), stats(times)])
    table(["Victim call", ">1 ms", ">10 ms", ">100 ms", ">1 s", "Call ms when >1 ms"], rows)


def long_calls(windows):
    """For long interruptions, show the longest call and the sum including separate waits."""
    rows = []
    for (label, size), group in grouped(windows):
        calls = [[s for s in w["slow"] if s["duration"] > MS] for w in group]
        maximum = [max((s["duration"] / MS for s in case), default=0) for case in calls]
        if max(maximum) <= 10:
            continue
        total = [sum(s["duration"] / MS for s in case) for case in calls]
        large = [s for case in calls for s in case if s["duration"] > 10 * MS]
        rows.append([label, "–" if size is None else size,
                     f"{sum(x > 10 for x in maximum)}/{len(group)}",
                     call_counts(large), stats([len(case) for case in calls]), stats(maximum), stats(total)])
    if rows:
        print("Events with a victim call over 10 ms. Times include zeros for unaffected events.\n")
        table(["Event", "GiB", "Hits >10 ms", "Calls >10 ms", "Calls >1 ms/event", "Longest ms", "Sum >1 ms"], rows)


def alignment(windows):
    """Align the worst call at each large held exit to the parent's wait return."""
    selected = [w for w in windows if w["phase"] == "exit" and w["kind"] in ("register", "alloc")
                and w["mode"] == "held" and w["gib"] == 48]
    peaks = [(w, max(w["slow"], key=lambda s: s["duration"])) for w in selected if w["slow"]]
    peaks = [(w, s) for w, s in peaks if s["duration"] > SECOND]
    if not peaks:
        return
    deltas = [(s["start_ns"] + s["duration"] - w["end_ns"]) / MS for w, s in peaks]
    lo, hi = min(deltas), max(deltas)
    if hi <= 0:
        when = f"{-hi:.3f} to {-lo:.3f} ms before"
    elif lo >= 0:
        when = f"{lo:.3f} to {hi:.3f} ms after"
    else:
        when = f"{-lo:.3f} ms before to {hi:.3f} ms after"
    cpu = [s["cpu_ns"] / MS for _, s in peaks]
    hits = [s for _, s in peaks]
    print(f'At {len(hits)} of {len(selected)} held 48 GiB host exits, a call lasted over 1 s '
          f'({call_counts(hits)}). The longest calls ended {when} the parent observed process exit. '
          f'Their iterations used '
          f'{min(cpu):.3f}–{max(cpu):.3f} ms of victim thread CPU time.\n')


def trace(windows, limit=None):
    rows = []
    for w in windows:
        for s in w["slow"]:
            label = name(w)
            if w.get("kind") in ("alloc", "register", "device") and w["phase"] != "create":
                label += f' ({w["gib"]} GiB)'
            rows.append([utc(s["wall_ns"]), label, s["call"], s["elapsed"] / MS,
                         s["duration"] / MS, s["cpu_ns"] / MS, (s["start_ns"] - w["start_ns"]) / MS,
                         (s["start_ns"] + s["duration"] - w["end_ns"]) / MS])
    if not rows:
        return
    if limit is not None:
        print("Longest observed slow iterations by elapsed time.\n")
        rows = sorted(rows, key=lambda row: row[3], reverse=True)[:limit]
    table(["Onset UTC", "Event", "Victim call", "Iteration ms", "Call ms", "CPU ms", "From start ms", "Past end ms"],
          [r[:3] + [f"{value:,.3f}" for value in r[3:]] for r in rows])


def describe(records):
    """Check that the clocks, GPU profile and jobs directly support the comparison."""
    runs, jobs = [], []
    shared = {}
    seen = set()
    for label, (run, victim, events, windows) in records.items():
        seconds = duration(victim) / SECOND
        samples = slow(windows)
        reference = victim["wall_ns"] - victim["start_ns"]
        drift = max(abs(e["wall_ns"] - e["start_ns"] - reference) for e in events + victim["slow"]) / MS
        runs.append([label, utc(victim["wall_ns"]), f"{seconds:,.3f}", f'{victim["iterations"]:,}',
                     f'{seconds * 1e6 / victim["iterations"]:.2f}', f"{len(samples):,}",
                     sum(s["crosses"] for s in samples), f"{drift:.4f}",
                     f'{len(run["jobs"])} × {len(run["blocks"][0])}', run["seed"]])
        require(run["preflight_processes"] == 0, "busy node at preflight")
        for key in ("work_bytes", "copy_bytes", "warmup", "threshold_ns", "gap_s"):
            value = (run if key == "gap_s" else victim)[key]
            require(shared.setdefault(key, value) == value, f"{key} mismatch")
        for event in events:
            if "profile" in event:
                require(shared.setdefault("profile", event["profile"]) == event["profile"], "engine profile mismatch")
        for meta in [victim["meta"]] + [j["meta"] for j in run["jobs"]]:
            for key in ("python", "torch", "cuda_runtime", "driver", "vllm", "gpu", "power_cap_w"):
                require(shared.setdefault(key, meta[key]) == meta[key], f"{key} mismatch")
            require(meta["job_id"] not in seen, "job counted twice")
            seen.add(meta["job_id"])
        jobs.append([label, utc(run["victim_start"]["wall_ns"]), victim["meta"]["job_id"],
                     ", ".join(j["meta"]["job_id"] for j in run["jobs"])])
    print(f'Measured on {shared["gpu"]} boards with {shared["power_cap_w"]:g} W caps. '
          f'Python {shared["python"]}, torch {shared["torch"]}, vLLM {shared["vllm"]}, '
          f'CUDA runtime {shared["cuda_runtime"]}, driver {shared["driver"]}. '
          f'Each run started after a preflight listing no GPU processes. '
          f'Trials had at least {shared["gap_s"]:g} s between timed actions.\n')
    print(f'Each iteration copied {shared["copy_bytes"]:,} bytes apiece from pinned and pageable memory '
          f'and incremented {shared["work_bytes"] / (1<<20):g} MiB in place. '
          f'Timing began after {shared["warmup"]:,} warmup iterations. '
          f'Slow iterations took more than {shared["threshold_ns"] / MS:g} ms. '
          'Crossings count longest calls that extended beyond their assigned interval. '
          'Clock drift is the maximum absolute change in the wall minus monotonic clock offset '
          'at event and slow iteration starts, relative to the loop start.\n')
    if "profile" in shared:
        profile = shared["profile"]
        print(f'Engine profile {profile["model"]}, {profile["quantization"]} weights, '
              f'{profile["kv_cache_dtype"]} KV, {profile["kv_cache_memory_bytes"] / (1<<30):g} GiB KV pool, '
              f'{profile["max_num_batched_tokens"]:,} tokens per batch.\n')
    for label, (run, victim, _, _) in records.items():
        if victim.get("probe_every"):
            counts = ", ".join(f"{p} {victim['probes'][p]:,}" for p in PROBES)
            flags = victim["caching_allocator_enabled"]
            print(f'In `{label}`, a rotating probe every {victim["probe_every"]} iterations '
                  f'({counts}). Allocation size {victim["copy_bytes"]:,} bytes. '
                  f'Caching allocator enabled before warmup / after timing — {flags[0]} / {flags[1]}.\n')
        if victim.get("query_every"):
            queries = (victim["iterations"] - 1) // victim["query_every"] + 1
            print(f'In `{label}`, a pinned {victim["copy_bytes"]:,}-byte return copy per iteration and '
                  f'`torch.cuda.mem_get_info()` every {victim["query_every"]} iterations, '
                  f'{queries:,} queries in all.\n')
    table(["Raw run", "Loop start UTC", "Seconds", "Iterations", "Mean µs", "Slow",
           "Crossings", "Clock drift ms", "Blocks × trials", "Seed"], runs)
    table(["Run", "Victim launcher UTC", "Victim (board a)", "Aggressor jobs (board c)"], jobs)
    print("All measured scripts stayed unchanged during their runs.\n")
    for label, (run, _, _, _) in records.items():
        changed = [p for p, digest in run["script_sha256"].items()
                   if not (ROOT / p).is_file() or sha256((ROOT / p).read_bytes()).hexdigest() != digest]
        if changed:
            print(f'- Files changed since `{label}` include ' + ", ".join(f"`{p}`" for p in changed) + ".")
    print()


def summary(windows, victim):
    gaps = [w for w in windows if w["phase"] == "gap"]
    rows = []
    for label, group in (("Between events", gaps), ("During events", [w for w in windows if w["phase"] != "gap"]),
                         ("Overall", windows)):
        samples = slow(group)
        exposed = sum(duration(w) for w in group) / SECOND
        counts = [sum(s["elapsed"] > threshold * MS for s in samples) for threshold in (10, 100, 1000)]
        rows.append([label, f"{exposed:,.3f}", f"{len(samples):,}", f"{len(samples)*60/exposed:.2f}",
                     *(f"{value:,}" for value in counts),
                     stats([s["elapsed"] / MS for s in samples]), call_counts(samples)])
    table(["Onset", "Seconds", "Slow", "Slow/min", ">10 ms", ">100 ms", ">1 s", "Victim iteration ms",
           "Longest call (count)"], rows)
    by_call(windows, victim)
    phases_table(windows)
    long_calls(windows)
    alignment(windows)
    trace(windows, 5)


def clean_grid(root):
    """Replace entire potentially overlapping trials. Preserve the original logs."""
    note = json.loads((root / "overlap.json").read_text())
    run, victim, events = load(root / "grid")
    extra, v2, e2 = load(root / "tail")
    require(note["victim_job_id"] == victim["meta"]["job_id"], "note for wrong run")
    require(victim["end_ns"] < v2["start_ns"], "repeat not after grid")
    for key in ("work_bytes", "copy_bytes", "threshold_ns", "warmup"):
        require(victim[key] == v2[key], "different victim work")
    for key in ("board", "gpu", "driver", "torch", "power_cap_w"):
        require(victim["meta"][key] == v2["meta"][key], "different victim environment")

    # The observation is a whole-second process start, not a measured GPU activity interval.
    at = int(datetime.fromisoformat(note["process_start_utc"]).timestamp() * SECOND)
    affected = {(e["round"], e["index"]) for e in events if e["index"] and e["wall_ns"] + duration(e) >= at}
    cutoff = min(e["start_ns"] for e in events if (e["round"], e["index"]) in affected)
    old = join(victim, events)
    kept = [w for w in old if w["end_ns"] <= cutoff]
    omitted = old[len(kept):]
    repeat = join(v2, e2)
    result = kept + repeat
    counts = Counter((w["kind"], w["gib"], w["mode"]) for w in result if w["phase"] == "exit")
    expected = Counter((e["kind"], e["gib"], e["mode"]) for e in events if e["phase"] == "exit")
    require(counts == expected, "repeated trials do not cover the omitted tail")
    print(f'A later preflight at {note["observation_utc"]} found another GPU process. '
          f'Its approximate process start was {note["process_start_utc"]}. '
          f'The process list did not show when GPU use began. '
          f'We excluded the last {len(affected)} trials in their entirety '
          f'(from {utc(victim["wall_ns"] + cutoff - victim["start_ns"])}), '
          f'plus their intervening and trailing gaps. '
          f'The excluded window contained {len(slow(omitted))} slow iterations. '
          f'It had a maximum of {max(s["elapsed"] for s in slow(omitted))/MS:.2f} ms. '
          f'The repeat used seed {extra["seed"]} and the same victim code. '
          f'The pooled sample contains {min(counts.values())} trials per case.\n')
    return result


def read_run(path):
    run, victim, events = load(path)
    return run, victim, events, join(victim, events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path, nargs="?", help="single run directory (default: all study rows)")
    parser.add_argument("--trace", action="store_true", help="print every slow iteration and its matched event")
    args = parser.parse_args()
    if args.rows:
        records = {args.rows.name: read_run(args.rows)}
    else:
        parts = ("grid", "tail", "commit-calls", "remaining", "allocations")
        records = {part: read_run(DEFAULT / part) for part in parts if (DEFAULT / part).is_dir()}
    if args.trace:
        for record in records.values():
            trace(record[3])
        return
    describe(records)
    if args.rows:
        _, victim, _, windows = records[args.rows.name]
        summary(windows, victim)
        return
    print("## Preallocated copies, launch and synchronize\n")
    summary(clean_grid(DEFAULT), records["grid"][1])
    if "commit-calls" in records:
        print("## Return copies and end-of-commit memory queries\n")
        windows = records["commit-calls"][3]
        if "remaining" in records:
            windows = windows + records["remaining"][3]
            expected = Counter((e["kind"], e["gib"], e["mode"]) for e in records["grid"][2] if e["phase"] == "exit")
            actual = Counter((w["kind"], w["gib"], w["mode"]) for w in windows if w["phase"] == "exit")
            require(expected == actual, "incomplete commit query coverage")
        summary(windows, records["commit-calls"][1])
    if "allocations" in records:
        print("## Pinned-pointer checks and uncached allocations\n")
        summary(records["allocations"][3], records["allocations"][1])


if __name__ == "__main__":
    main()
