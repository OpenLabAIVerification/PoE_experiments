"""CPU tables for the FA3 microbenchmarks. Use --all, --write or --check."""
import argparse
import contextlib
from functools import lru_cache
import io
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results/fa3_stop"
BEGIN = "<!-- measured tables -->"
END = "<!-- end measured tables -->"
NAMES = {"vllm": "Stock", "step1": "Every block", "step4": "Every fourth", "step8": "Every eighth",
         "idle": "Idle", "empty": "Empty", "park_only": "Empty gate", "static": "Static",
         "plain_pv_first": "PV first, plain", "pv_first": "PV first, hook",
         "plain_both": "Independent, plain", "both": "Independent, hook",
         "plain_combined": "One wave, plain", "combined": "One wave, hook",
         "stagger": "Staggered, hook", "plain_stagger": "Staggered, plain",
         "uncut": "Uncut", "bare_uncut": "Uncut, no gate", "bare_stagger": "Staggered, no gate"}
RECORDS = [
    ("timing01", "check02", "9006b54", "Static schedule"),
    ("timing02", "check03", "459950d", "Persistent first pass"),
    ("timing03", "check04", "ae8aeb4", "Earlier decision"),
    ("handoff01", "check05", "16ee19c", "Event and resident gate"),
    ("timing04", "check06", "5147921", "Persistent resume"),
    ("timing05", "check07", "039b5f9", "Descending key index"),
    ("q32a", "check08", "4e56b36", "All chunks, interior timings"),
    ("handoff02", "check09", "bc10fe9", "Shared memory reservation"),
    ("handoff03", "check10", "741ea29", "Challenge block sizes"),
    ("q32b", "check11", "944ea64", "All chunks, full span"),
    ("tune01", "check12", "a63dead", "FP32 backup in shared memory"),
    ("tune02", "check13", "047e71e", "Separate backups and waits"),
    ("tune03", "check14", "e19d30a", "Reorder the products"),
    ("q32c", "check15", "7489bd2", "Full PV-first schedules"),
    ("tune04", "check16", "86b25b3", "One wave and earlier polling"),
    ("tune05", "check17", "bac8c24", "Single cutoff and synchronization"),
    ("q32d", "check18", "a6e123d", "Full one-wave comparison"),
]


@lru_cache(maxsize=None)
def load(name):
    return json.loads((DATA / (name + ".json")).read_text())


def vals(a, unit=1):
    return np.asarray(a, dtype=float) / unit


def spread(a, unit=1, digits=1):
    if not len(a):
        return "—"
    q1, mid, q3 = np.percentile(vals(a, unit), [25, 50, 75])
    return f"{mid:.{digits}f} [{q1:.{digits}f}, {q3:.{digits}f}]"


def tail(a, unit=1, digits=1):
    if not len(a):
        return "—"
    p99, mx = np.percentile(vals(a, unit), [99, 100])
    return f"{p99:.{digits}f} / {mx:.{digits}f}"


def med(a, unit=1, digits=1):
    return f"{np.median(vals(a, unit)):.{digits}f}" if len(a) else "—"


def table(headers, data):
    def row(items):
        return "| " + " | ".join(map(str, items)) + " |"
    print(row(headers))
    print(row(["---"] * len(headers)))
    for r in data:
        if len(r) != len(headers):
            raise ValueError(f"wrong width in {r}")
        print(row(r))
    print()


def choose(ts, **kwargs):
    return [t for t in ts if all(t.get(k) == v for k, v in kwargs.items())]


def field(ts, name):
    return [r[name] for r in ts if r.get(name) is not None]


def cost(ratios):
    return spread((vals(ratios) - 1) * 100, digits=2)


def paired(first, second, key):
    a = {r["pair"]: key(r) for r in first}
    b = {r["pair"]: key(r) for r in second}
    return [a[i] - b[i] for i in sorted(set(a) & set(b))]


def qtrials(c, name, thread_count):
    ts = c["p2"]
    if "threads" not in ts[0]:
        if thread_count != 512:
            return []
        return choose(ts, name=name)
    return choose(ts, name=name, threads=thread_count)


def at_gate(ts, chunks):
    return [r for r in ts if r.get("park_ns") is not None and 0 <= r["gate"] < chunks]


def span(ts, name):
    t = field(ts, name)
    return f"{min(t)}–{max(t)}" if min(t) != max(t) else str(t[0])


def summary(d):
    m, p, g = d["meta"], d["plan"], d["challenge"]
    print(f'Measured on {m["board"]}, {m["gpu"]}, {m["power_cap_w"]:.0f} W. Job `{m["job_id"]}`. '
          f'The p2 challenge used {g["lanes"]:,} lanes, {g["rounds"]} rounds, {g["image_mib"]//1024} GiB '
          f'of synthetic memory and a keyed BLAKE3 root. Each timing shows the median [25th, 75th percentiles]. '
          f'Tail columns give the empirical p99 and maximum.\n')
    print("### Uninterrupted attention\n")
    print(f'{p["rounds"]} interleaved rounds per comparison. Each cell covers all {p["shapes"][0][2]} '
          'query chunks in a CUDA graph with the host gate. The change is the paired percentage '
          'against stock chunked attention. The uncut call has just a final gate.\n')
    data = []
    for c in d["cases"]:
        t, r = c["times_us"], c["ratios"]
        data.append([f'{c["keys"]:,}', f'{c["queries"]:,}', spread(t["uncut"], 1000, 2),
                     spread(t["vllm"], 1000, 2), cost(r["step1"]), cost(r["step4"])])
    table(["Keys", "New queries", "Uncut, ms", "Stock, ms", "Every block, %", "Every fourth, %"], data)
    print("### Request to park and full reply\n")
    print(f'{p["pauses"]} scheduled requests per row, interleaved. The resident gate stays on the GPU. '
          f'The challenge uses {min(p["threads"])} threads per block. Park timing includes requests '
          'that reached a chunk gate. Full reply timing includes every scheduled request, through the '
          'root copy to host memory. Idle has no attention or gate.\n')
    data = []
    for c in d["cases"]:
        k, chunks = f'{c["keys"]:,}', len(c["steps"])
        for n in ("idle", *p["variants"]):
            ts = qtrials(c, n, min(p["threads"]))
            park = field(at_gate(ts, chunks), "park_ns")
            root = field(ts, "root_ns")
            data.append([k, NAMES[n], len(park) if n != "idle" else "—", spread(park, 1e3), tail(park, 1e3),
                         spread(root, 1e6, 3), tail(root, 1e6, 3)])
    table(["Keys", "Variant", "Parks", "Park, µs", "p99 / max, µs",
           "Reply, ms", "p99 / max, ms"], data)
    print("### What was replayed\n")
    print("A stopped tile recomputes its whole contribution. Only its discarded prefix is duplicated work. "
          "The denominator counts causal key blocks across all chunks. These are counts of block iterations, "
          "not elapsed time. The table covers requests that actually interrupted a tile.\n")
    data = []
    for c in d["cases"]:
        for n in ("step1", "step4"):
            ts = qtrials(c, n, min(p["threads"]))
            ints = field(ts, "interrupted")
            total = sum(c["steps"])
            data.append([f'{c["keys"]:,}', NAMES[n], len(ints), spread(field(ints, "aborted"), digits=0),
                         spread(vals(field(ints, "duplicated"))*100/total, digits=2),
                         med([max(field(ints, "duplicated"))*100/total], digits=2)])
    table(["Keys", "Variant", "Interruptions", "Tiles replayed", "Duplicated work, %", "Most, %"], data)


def all_chunks(d):
    m, plan = d["meta"], d["plan"]
    threads = plan.get("threads", [512])
    print(f'### {plan["pauses"]} scheduled requests per variant, job `{m["job_id"]}`\n')
    print('Host requests use a native thread, a mapped flag and an independent timed release. '
          'Unissued means the graph finished before the worker wrote the flag. A miss was issued but '
          'received no acknowledgement. A park can succeed after all the tiles have finished.\n')
    data = []
    for c in d["cases"]:
        for n in plan["variants"]:
            ts = choose(c["native"], name=n)
            parked = [r for r in ts if r["pause_us"] is not None]
            unissued = sum(r["trigger_us"] is None for r in ts)
            times = field(parked, "pause_us")
            data.append([f'{c["keys"]:,}', NAMES[n], len(times), unissued, len(ts)-unissued-len(times),
                         len(set(field(parked, "gate_id"))), len(field(parked, "interrupted")),
                         spread(times), tail(times)])
    table(["Keys", "Variant", "Parked", "Unissued", "Missed", "Gates seen", "Interrupted", "µs", "p99 / max"], data)
    print('GPU requests use an armed high-priority graph and a resident gate. '
          'The SM count is the range of distinct SMs which ran chain work. '
          'The last marker and misses are separate from chunk gates. All replies count.\n')
    data = []
    for c in d["cases"]:
        for t in threads:
            for n in ("idle", "park_only", *plan["variants"]):
                ts = qtrials(c, n, t)
                pts = at_gate(ts, len(c["steps"])) if n in plan["variants"] else []
                other = sum(r.get("park_ns") is not None and r.get("gate") == 2000 for r in ts)
                root = field(ts, "root_ns")
                data.append([f'{c["keys"]:,}', t, NAMES[n], span(ts, "chain_sms"),
                             len(set(field(pts, "gate"))) if pts else "—",
                             f"{len(pts)} / {other} / {len(ts)-len(pts)-other}" if n in plan["variants"] else "—",
                             len(field(pts, "interrupted")), spread(root, 1e6, 3), tail(root, 1e6, 3)])
    table(["Keys", "Threads", "Variant", "SMs", "Gates seen", "Park / last / miss",
           "Interrupted", "Root, ms", "p99 / max"], data)
    print("Clocked separately with the host gate. Changes are paired against stock chunked attention.\n")
    data = []
    for c in d["cases"]:
        for n in ("uncut", *plan["variants"], *["plain_" + m for m in plan.get("modes", [])]):
            data.append([f'{c["keys"]:,}', NAMES.get(n, "Uncut"), spread(c["times_us"][n], 1000, 2),
                         cost(c["ratios"][n]) if n != "vllm" else "reference"])
    table(["Keys", "Variant", "Attention, ms", "Change, %"], data)


def effect(d):
    print("### Paired full replies\n")
    print("Only pairs where both requests reached a chunk gate count here. Positive time saved "
          "means the second variant replied sooner. The two block sizes are tested at exactly the "
          "same scheduled delay for a given variant. Across attention variants the delay is the "
          "same fraction of each variant's own calibration.\n")
    data = []
    for c in d["cases"]:
        def valid(n, t):
            return at_gate(qtrials(c, n, t), len(c["steps"]))
        for a, ta, b, tb in [("vllm", 512, "vllm", 256), ("step1", 512, "step1", 256),
                             ("vllm", 256, "step1", 256), ("vllm", 256, "step4", 256),
                             ("vllm", 512, "step1", 256)]:
            v = paired(valid(a, ta), valid(b, tb), lambda r: r["root_ns"])
            data.append([f'{c["keys"]:,}', f"{NAMES[a]} {ta}", f"{NAMES[b]} {tb}", len(v),
                         spread(v, 1e3), sum(x > 0 for x in v)])
    table(["Keys", "First", "Second", "Pairs", "Saved, µs", "Second faster"], data)


def isolated():
    print("## Last chunk of attention\n")
    print("Each job timed the same final query strip, with freshly generated inputs from the same seed. "
          "The change in uninterrupted time is paired with the installed kernel and the same host gate. "
          "The rebuilt control keeps the original persistent scheduler. The static control uses "
          "one block per tile. The first job uses that schedule on the interruptible path too.\n")
    data = []
    for name, _, _, desc in RECORDS:
        if not name.startswith("timing"):
            continue
        d = load(name)
        for c in d["cases"]:
            r = c["native"]["ratios"]
            data.append([desc, f'{c["keys"]:,}', c["queries"], cost(r["rebuilt"]), cost(r["static"]),
                         cost(r["step1"]), cost(r["step4"])])
    table(["Build", "Keys", "Queries", "Rebuilt, %", "Static, %", "Every block, %", "Every fourth, %"], data)
    print("### Checks and pauses by build\n")
    print("Forced checks include completed tiles, unfinished tiles and a mixed case with "
          "canaries on the completed tiles during resume. A successful park need not discard any tiles. "
          "Host counts cover all tested stop variants. Final chunk times after the root include "
          "the gate release and last marker. These separate jobs used the original p2 launch.\n")
    data = []
    for name, _, _, desc in RECORDS:
        if not name.startswith("timing"):
            continue
        d = load(name)
        for c in d["cases"]:
            native = c["native"]["trials"]
            forced = c["checks"]["forced"]
            trials = choose(c["p2"]["trials"], name="step1")
            data.append([desc, f'{c["keys"]:,}', sum(c["tile_steps"]), len(forced),
                         sum(x["skip_canaries"] for x in forced),
                         f'{len(field(native, "pause_us"))}/{len(native)}', len(field(native, "trigger_us")),
                         spread(field(trials, "park_ns"), 1e3),
                         spread([t["closed_ns"] - t["root_ns"] for t in trials], 1e3)])
    table(["Build", "Keys", "Steps", "Cut tests", "Mixed", "Parks", "Issued",
           "Every block park, µs", "After root, µs"], data)
    last = load("timing05")
    print("### Final isolated polling sweep\n")
    print("This build uses a descending key index for checks on every block, specializes every fourth "
          "and takes the remaining intervals at runtime. All resumption uses the persistent schedule. "
          "Only uninterrupted time was measured for the intervals without a pause sample.\n")
    data = []
    for c in last["cases"]:
        for n in last["plan"]["intervals"]:
            v = f"step{n}"
            native = choose(c["native"]["trials"], name=v)
            gpu = choose(c["p2"]["trials"], name=v)
            data.append([f'{c["keys"]:,}', n, cost(c["native"]["ratios"][v]),
                         len(native), spread(field(native, "pause_us")), tail(field(native, "pause_us")),
                         spread(field(gpu, "park_ns"), 1e3), tail(field(gpu, "park_ns"), 1e3)])
    table(["Keys", "Interval", "Change, %", "Stops tested", "Host, µs", "p99 / max",
           "GPU, µs", "p99 / max"], data)


def rel(case, trial, reference="vllm"):
    """Match each round after normalizing to its own flanking vLLM timings."""
    ratios = case["ratios"]
    x = 1 if trial == "vllm" else vals(ratios[trial])
    y = 1 if reference == "vllm" else vals(ratios[reference])
    return x / y


def comparison(d, fast="both", unrestricted="plain_pv_first"):
    print("### Paired change in uninterrupted attention\n")
    print("The same gated chunking is used unless the reference is uncut. Each variant is divided by "
          "its own two flanking stock timings, then the normalized values are compared within each round. "
          "Negative percentages mean the interruptible kernel took less time. The matched plain control "
          "uses the same arithmetic schedule without the stop hook or resume.\n")
    data = []
    for c in d["cases"]:
        data.append([f'{c["keys"]:,}', cost(rel(c, fast)), cost(rel(c, fast, "uncut")),
                     cost(rel(c, fast, "step1")), cost(rel(c, fast, "plain_" + fast)),
                     cost(rel(c, fast, unrestricted))])
    table(["Keys", "vs stock, %", "vs uncut, %", "vs old hook, %", "vs matched plain, %",
           "vs PV first plain, %"], data)


def controls():
    print("## What costs time without a stop?\n")
    print("These screens use the last chunk and a resident challenge image but issue no challenges. "
          "Bare is stock without a gate. Rebuilt is the ordinary persistent schedule with the gate. "
          "Empty adds a reset and a resume that skips every tile. First omits the resume from the "
          "original hook. Changes are relative to gated stock except for the last column, "
          "which compares the old per-block hook to the first pass with the same gate.\n")
    data = []
    for job in ("tune01", "tune02", "tune03", "tune04", "tune05"):
        for c in load(job)["cases"]:
            data.append([job, f'{c["keys"]:,}', *[cost(c["ratios"][k]) for k in
                         ("bare", "rebuilt", "empty", "first", "step1", "step4")], cost(rel(c, "step1", "first"))])
    table(["Job", "Keys", "Bare, %", "Rebuilt, %", "Empty, %", "First, %", "Every block, %", "Every fourth, %",
           "Add resume, %"], data)
    print("### FP32 backups\n")
    print("Each entry uses the original interrupt mechanism. Percent changes are against gated stock. "
          "The compiler control uses register usage level 3. The other columns give the number of "
          "FP32 output values backed up in shared memory per consumer thread. The zero-width version also "
          "changes wait placement. The first job waits inside the inner PV call and the second waits "
          "inside both PV calls and uses separate loops. Both keep two-level accumulation.\n")
    widths = load("tune01")["plan"]["widths"]
    data = []
    for job in ("tune01", "tune02"):
        for c in load(job)["cases"]:
            data.append([job, f'{c["keys"]:,}', cost(c["ratios"]["reg3"]),
                         *[cost(c["ratios"][f"save{i}"]) for i in widths]])
    table(["Job", "Keys", "Compiler", *widths], data)
    print("### FA3 schedules and synchronization\n")
    print("Each schedule gets a plain version with the same gate, and a version with checks, gate and "
          "masked resume. Each uses the same FP8 products and FP32 accumulation order within each output. "
          "Plain and hook are changes against stock. The last column compares the two normalized timings "
          "within each round. The compiler can change other instructions between builds, so this is a "
          "whole-implementation comparison. Cut tests include the no-stop control.\n")
    data = []
    for job in ("tune03", "tune04", "tune05"):
        x = load(job)
        for c in x["cases"]:
            for name in x["plan"]["modes"]:
                plain = "plain_" + name
                data.append([job, f'{c["keys"]:,}', f"`{name}`", len(c["forced"][name]),
                             cost(rel(c, plain)), cost(rel(c, name)), cost(rel(c, name, plain))])
    table(["Job", "Keys", "Schedule", "Cut tests", "Plain, %", "Hook, %", "Hook vs plain, %"], data)


def handoffs():
    print("## Isolated challenge handoff\n")
    print("The resident gate stays on an SM. Event release splits attention into prearranged graphs, "
          "with a stream dependency on the challenge before resumption. It only handles a known "
          "boundary. The reservation control asks for extra shared memory per challenge block. "
          "SMs is the range of distinct SMs visited by the memory chain. Drain is request to park "
          "or to the closing marker. After root measures the rest of the isolated graph.\n")
    data = []
    for job in ("handoff01", "handoff02", "handoff03"):
        x = load(job)
        for c in x["cases"]:
            groups = {}
            for r in c["trials"]:
                key = (r.get("threads", 512), r["split"], r.get("one", False), r["name"])
                groups.setdefault(key, []).append(r)
            for (threads, event, one, n), ts in sorted(groups.items(), reverse=True):
                mode = "Event" if event else "Reserved" if one else "Resident" if n != "idle" else "Idle"
                data.append([job, f'{c["keys"]:,}', threads, mode, NAMES[n], len(ts), span(ts, "chain_sms"),
                             spread([r.get("drain_ns", r.get("park_ns")) for r in ts
                                     if r.get("drain_ns", r.get("park_ns")) is not None], 1000),
                             spread(field(ts, "root_ns"), 1e6, 3), tail(field(ts, "root_ns"), 1e6, 3),
                             spread([r["finish_ns"]-r["root_ns"] for r in ts if "finish_ns" in r], 1000)])
    table(["Job", "Keys", "Threads", "Mode", "Attention", "N", "SMs", "Drain, µs", "Reply, ms", "p99 / max, ms",
           "After root, µs"], data)
    a = load("handoff02")["attributes"]["placement"]
    print(f'The reservation was {a["extra_bytes"]//1024} KiB per block. The occupancy calculation '
          f'gave a maximum of {a["max_blocks"]} challenge block per SM.\n')


def ledger():
    a = load("check01")
    print("## Reproduction ledger\n")
    print(f'The first reduced run, `{a["meta"]["job_id"]}` in `check01.json`, failed while '
          'viewing a non-contiguous LSE slice as bytes in Python. Its sanitizer log reported '
          f'{load("memcheck01")["runs"]["check01.json"]["errors"]} memory errors. '
          "All subsequent reduced runs completed. Each is paired with the full job made from "
          "the same measured files. Use the listed revision for historic builds. The row name links "
          "to the full record. Checks are numbered in execution order.\n")
    rows = []
    for name, check, revision, purpose in RECORDS:
        d, red = load(name), load(check)
        p, m = d["plan"], d["meta"]
        rows.append([f'[{name}](../results/fa3_stop/{name}.json)', f'`{revision}`', purpose, check,
                     f'`{red["meta"]["job_id"]}`', f'`{m["job_id"]}`', p.get("rounds", "—"),
                     p.get("reps", 1) if p.get("rounds") else "—", p.get("pauses", "—"),
                     p.get("replies", p.get("pauses", "—"))])
    table(["Row", "Git", "Experiment", "Check", "Reduced job", "Measured job", "Timing rounds", "Replays",
           "Host trials", "p2 trials"], rows)
    print("Trial counts are per shape and variant, including each applicable launch size. "
          "The reduced jobs test code paths, not speed. All jobs use the same GPU model and cap. "
          "Clock and power columns give the sampled median [p5, p95] during measurement.\n")
    rows = []
    for name, *_ in RECORDS:
        d = load(name)
        m, clocks = d["meta"], d["clocks"]

        def triple(key):
            lo, mid, hi = clocks[key]
            return f"{mid:.0f} [{lo:.0f}, {hi:.0f}]"
        rows.append([name, m["board"], m["gpu"], f'{m["power_cap_w"]:.0f}', clocks["samples"],
                     triple("sm_clock_mhz_p5_p50_p95"), triple("power_w_p5_p50_p95")])
    table(["Row", "Board", "GPU", "Cap, W", "Samples", "Clock, MHz", "Power, W"], rows)
    print(f'Last job software. vLLM `{m["vllm"]}`, torch `{m["torch"]}`, CUDA runtime '
          f'`{m["cuda_runtime"]}`, driver `{m["driver"]}`, compiler `{m["build"]["compiler"]}`. '
          f'FA3 `{m["build"]["source"]}` with CUTLASS `{m["build"]["cutlass"]}`.\n')


def direct(d):
    print("### Direct pairs with ungated attention\n")
    print("The new baseline for this comparison is the fastest plain schedule in the screening runs. "
          "It uses a single wave with staggered consumers, the same chunking, and no gate. "
          "Each other variant here has its own flanking measurements against this baseline. "
          "These timings come from a separate series in the same job.\n")
    data = []
    for c in d["cases"]:
        v = c["direct"]
        for n in d["plan"]["direct"]:
            data.append([f'{c["keys"]:,}', NAMES[n], spread(v["times_us"][n], 1e3, 3),
                         cost(v["ratios"][n]) if n in v["ratios"] else "reference"])
    table(["Keys", "Variant", "Attention, ms", "Change, %"], data)


def pause_details(d):
    p = d["plan"]
    data = []
    print("### GPU request timing, including the late triggers\n")
    print("The park distribution uses successful chunk parks. A terminal marker is counted separately. "
          "The last columns count absent acknowledgements, including cases where the GPU had already "
          "closed the span at the time of the request. The idle controls have no attention span.\n")
    for c in d["cases"]:
        for t in p.get("threads", [512]):
            for n in p["variants"]:
                trials = qtrials(c, n, t)
                parks = at_gate(trials, len(c["steps"]))
                missed = [r for r in trials if r["park_ns"] is None]
                times = field(parks, "park_ns")
                data.append([f'{c["keys"]:,}', t, NAMES[n], len(parks), spread(times, 1e3), tail(times, 1e3),
                             len(trials)-len(parks)-len(missed), len(missed),
                             sum(r["closed_ns"] <= 0 for r in missed)])
    table(["Keys", "Threads", "Attention", "Parks", "Delay, µs", "p99 / max, µs",
           "Last", "Missed", "Already closed"], data)


def main_result(d, candidate="combined"):
    m, p, g = d["meta"], d["plan"], d["challenge"]
    print(f'**{m["gpu"]}, {m["power_cap_w"]:.0f} W, {m["board"]}** · job `{m["job_id"]}`. '
          f'{p["rounds"]} paired timing rounds and {p["pauses"]} scheduled requests per shape, '
          'variant and request source. Values are medians [25th, 75th percentiles]. '
          'Tail columns show the empirical p99 and maximum.\n')
    print("### Uninterrupted attention\n")
    longest = max(d["cases"], key=lambda c: c["keys"])
    t = longest["times_us"]
    direct_r = longest["direct"]["ratios"]
    print(f'At {longest["keys"]:,} keys, **the interruptible build ran faster than stock FA3**. '
          f'Its median was {med(t[candidate], 1000, 2)} ms against {med(t["bare_uncut"], 1000, 2)} ms '
          f'for uncut vLLM without a gate. In the separate direct comparison the fastest custom '
          f'ungated schedule used {spread((1-1/vals(direct_r[candidate]))*100, digits=2)}% less time '
          'than the interruptible build. Adding just the chunk gates to that ungated schedule cost '
          f'{cost(direct_r["plain_stagger"])}%. The full difference includes the stop checks, replay '
          'machinery and a different warp schedule.\n')
    print(f'Each graph covers {p["shapes"][0][2]} query chunks, except the single uncut call. '
          'Stock chunking has a gate after each chunk. The one-wave hook checks each key block, '
          'parks on request and replays interrupted tiles. Fast plain uses staggered consumers with '
          'the same chunking and no gate. Uncut has no gate either.\n')
    data, contrasts = [], []
    for c in d["cases"]:
        t, k = c["times_us"], f'{c["keys"]:,}'
        data.append([k, f'{c["queries"]:,}', *[spread(t[n], 1e3, 2) for n in
                                              ("bare_uncut", "vllm", "step1", candidate, "bare_stagger")]])
        contrasts.append([k, cost(rel(c, candidate)), cost(rel(c, candidate, "bare_uncut")),
                          cost(rel(c, candidate, "step1")), cost(c["direct"]["ratios"][candidate])])
    table(["Keys", "Queries", "Uncut stock, ms", "Chunked stock, ms", "Old hook, ms", "One wave, ms", "Fast plain, ms"], data)
    print("A negative change means the one-wave hook finished sooner. Chunked stock and fast plain are "
          "direct paired comparisons. Other comparisons divide the two timings after each has "
          "been normalized to its flanking stock pair in the same round.\n")
    table(["Keys", "vs chunked stock, %", "vs uncut stock, %", "vs old hook, %", "vs fast plain, %"], contrasts)
    print("### Waiting for attention and getting the reply\n")
    print(f'The high-priority p2 graph uses {g["lanes"]:,} lanes, {g["rounds"]} rounds, '
          f'{p["threads"][0]} threads per block and an {g["image_mib"]//1024} GiB synthetic image. '
          'Park time runs from the GPU request to a chunk gate. Full replies run through keyed '
          'BLAKE3 root publication to host memory. All scheduled GPU trials count for replies. '
          'The idle control has no forward or gate.\n')
    data, replay = [], []
    for c in d["cases"]:
        k, chunks = f'{c["keys"]:,}', len(c["steps"])
        for n in ("idle", "vllm", candidate):
            ts = qtrials(c, n, p["threads"][0])
            at = at_gate(ts, chunks)
            times, root = field(at, "park_ns"), field(ts, "root_ns")
            data.append([k, "Chunked stock" if n == "vllm" else NAMES[n], len(at) if n != "idle" else "—", spread(times, 1e3), tail(times, 1e3),
                         spread(root, 1e6, 3), tail(root, 1e6, 3)])
        ints = field(at, "interrupted")
        host = choose(c["native"], name=candidate)
        h = field(host, "pause_us")
        sent = len(field(host, "trigger_us"))
        replay.append([k, len(ints), spread(field(ints, "aborted"), digits=0),
                       spread(vals(field(ints, "duplicated"))*100/sum(c["steps"]), digits=2),
                       f"{len(h)} / {sent} / {len(host)}", spread(h), tail(h)])
    table(["Keys", "Variant", "Parks", "Park, µs", "p99 / max, µs", "Reply, ms", "p99 / max, ms"], data)
    gpu = [r for c in d["cases"] for r in qtrials(c, candidate, p["threads"][0])]
    missed = [r for r in gpu if r["park_ns"] is None]
    terminal = sum(r["park_ns"] is not None and r["gate"] == 2000 for r in gpu)
    parks = at_gate(gpu, p["shapes"][0][2])
    print(f'Across all shapes {len(parks):,} of {len(gpu):,} requests to the one-wave hook parked '
          f'at a chunk gate. The longest of those waits was {max(field(parks, "park_ns"))/1e3:.1f} µs. '
          f'Another {terminal} reached the final marker. Of {len(missed)} requests with no park, '
          f'{sum(r["closed_ns"] <= 0 for r in missed)} arrived after the graph closed.\n')
    print("### Replay work and independent host requests\n")
    print("The first columns cover GPU requests that discarded a tile. Duplicated work counts discarded "
          "causal key-block iterations as a share of the entire graph. On separate trials, a native thread "
          "sets the flag and waits for acknowledgement. The host timing starts when the flag is set.\n")
    table(["Keys", "Interruptions", "Tiles replayed", "Duplicated, %", "Host parked / issued / scheduled",
           "Host park, µs", "p99 / max, µs"], replay)


def paired_final(d):
    print("### Paired full replies and p99 against idle\n")
    print("Each pair uses the same scheduled fraction of its own measured attention span. "
          "The paired savings use trials that both reached a chunk gate. The p99 difference "
          "uses all scheduled replies from each distribution, including requests that missed the span. "
          "The last column reports the observed maximum across both request sources, excluding misses.\n")
    data = []
    for c in d["cases"]:
        ts = {n: qtrials(c, n, d["plan"]["threads"][0]) for n in ["idle", *d["plan"]["variants"]]}
        parks = {n: at_gate(t, len(c["steps"])) for n, t in ts.items()}
        for name in d["plan"]["variants"]:
            savings = paired(parks["vllm"], parks[name], lambda r: r["root_ns"])
            h = field(choose(c["native"], name=name), "pause_us")
            worst = max(max(h), max(field(parks[name], "park_ns"))/1e3)
            diff = (np.percentile(field(ts[name], "root_ns"), 99) - np.percentile(field(ts["idle"], "root_ns"), 99))
            data.append([f'{c["keys"]:,}', NAMES[name], len(savings) if name != "vllm" else "—",
                         spread(savings, 1e3) if name != "vllm" else "—", f"{diff/1e3:+.1f}", f"{worst:.1f}"])
    table(["Keys", "Variant", "Pairs", "Saved vs stock, µs", "p99 minus idle, µs", "Worst park, µs"], data)


def extended():
    print("# FA3 prefill stops · supporting microbenchmark tables\n")
    print("Read the [study](README.md) for the controls and limitations. All timings below use synthetic "
          "attention inputs and a synthetic image. Unless stated otherwise, tables show median [p25, p75]. "
          "Tails are empirical p99 and maximum. The job ledger at the end lists the hardware, power, "
          "interleaved round counts, job IDs and the exact code revisions.\n")
    print("## Final all-chunk validation\n")
    d = load("q32d")
    main_result(d)
    direct(d)
    all_chunks(d)
    pause_details(d)
    paired_final(d)
    print("## First PV-first validation\n")
    d = load("q32c")
    comparison(d)
    all_chunks(d)
    pause_details(d)
    paired_final(d)
    print("## Original hook and p2 launch sizes\n")
    d = load("q32b")
    summary(d)
    all_chunks(d)
    pause_details(d)
    effect(d)
    print("## First all-chunk run, interior offsets only\n")
    d = load("q32a")
    all_chunks(d)
    pause_details(d)
    controls()
    isolated()
    handoffs()
    ledger()


def output(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()) as buff:
        fn(*args)
        return buff.getvalue().strip() + "\n"


def artifacts():
    import chart
    d = load("q32d")
    md = (HERE / "README.md").read_text()
    if md.count(BEGIN) != 1 or md.count(END) != 1 or md.index(BEGIN) >= md.index(END):
        raise ValueError("need a single measured section")
    prefix = md[:md.index(BEGIN) + len(BEGIN)]
    section = "\n\n" + output(main_result, d) + "\n"
    yield "README.md", prefix + section + md[md.index(END):]
    yield "TABLES.md", output(extended)
    yield from chart.render(d).items()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for opt in ("all", "write", "check"):
        mode.add_argument("--" + opt, action="store_true")
    args = parser.parse_args()
    if not (args.check or args.write):
        if args.all:
            extended()
        else:
            main_result(load("q32d"))
        return
    for name, content in artifacts():
        path = HERE / name
        if args.write:
            path.write_text(content)
        elif path.read_text() != content:
            raise ValueError(f"{name} needs regeneration")
        print("wrote" if args.write else "checked", name)


if __name__ == "__main__":
    main()
