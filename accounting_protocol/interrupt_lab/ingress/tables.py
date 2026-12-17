"""Reproduce the two ingress microbenchmarks using only Python and NumPy on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
os.environ.setdefault("POE_INTERRUPT_ROWS", str(BASE / "results/interrupt_lab/ingress"))
sys.path.insert(0, str(HERE.parent))
from method import ROWS, paired, read, spread, tail

SOURCES = {"prefill": "pq2", "decode": "dq2"}
QUIET = json.loads((BASE / "results/interrupt_lab/budget/quiet.json").read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_slots(root, unit, cases):
    """Optional independent reconstruction of full-step destinations from private data."""
    run = root / SOURCES[unit]
    offsets = np.fromfile(run / "index.bin", dtype="<u8")
    sha = hashlib.sha256
    with (run / "steps.bin").open("rb") as f:
        for c in cases:
            i = c["step"]
            start, end = map(int, offsets[i-1:i+1])
            f.seek(start)
            buf = f.read(end-start)
            t, release, bind, inject, reset, n = struct.unpack_from("<6I", buf)
            off = 24 + 4 * (release + 4*bind)
            lengths = np.frombuffer(buf, "<i4", inject*3, off)[2::3].tolist()
            off += 4 * (3*inject + reset)
            slots = np.frombuffer(buf, "<i4", n*4, off).reshape(n, 4)[:sum(lengths), 3].astype("<i8")
            require(t == i and lengths == c["lengths"] and len(np.unique(slots)) == len(slots)
                    and np.all(np.diff(slots.reshape(-1, 16)) == 1) and not (slots[::16] % 16).any()
                    and 16 <= slots.min() <= slots.max() < 393216, "invalid header placement")
            neighbors = np.setdiff1d(np.r_[slots-1, slots+1], slots)
            require(sha(slots).hexdigest() == c["slots_sha256"] and
                    (np.diff(slots) != 1).sum()+1 == c["runs"] and
                    (neighbors < 393216).sum() == c["checks"]["guard_slots"], "placement differs")


def cases_for(row, unit, role, root):
    key = SOURCES[unit]
    quiet = QUIET[key]
    ref = json.loads((BASE / "results/commit_time" / (key+".json")).read_bytes())
    require(role["window"] == (2 if unit == "prefill" else 0)
            and quiet["receipt"] == role["source_receipt"] == ref["receipt"], "wrong demo")
    cases = role["cases"]
    if row.get("check"):
        expected = [(2, 144)] if unit == "prefill" else [(1, 144)]
    elif row["pilot"]:
        expected = [(i, 1520) for i in ((2, 4) if unit == "prefill" else (1, 27))]
    else:
        expected = [(i, n) for i, n in zip(ref["steps"]["step"], ref["steps"]["incoming"], strict=True) if n]
        require(sum(-(-n // 256) for _, n in expected) == quiet["stages"]["ingress"]["gates"],
                "inconsistent stock groups")
        if root:
            verify_slots(root, unit, cases)
    require(expected == [(c["step"], c["rows"]) for c in cases], "wrong cases")
    return cases


def validate_trial(t, n_gates, r):
    requested, gate = t["request_ns"], t["gate"]
    require(t["submitted_ns"] > 0 and (requested is None or requested >= t["delay_ns"]),
            "bad request timestamp")
    if gate == -1:
        require(t["hold_ns"] is t["wait_ns"] is None, "incorrect missed request")
        return
    pos = gate if gate <= r["limit"] else gate - r["extra"]
    require(1 <= pos <= n_gates and (pos == gate or pos > r["limit"])
            and requested is not None and t["wait_ns"] > 0 and t["cpu_ns"] > 0
            and t["hold_ns"] >= r["hold_us"] * 1000, "bad native acknowledgment")


def validate(cases, r):
    keys = list(map(str, r["widths"]))
    for c in cases:
        lengths, n = c["lengths"], c["rows"]
        require(sum(lengths) == n and all(x > 0 and not x % 16 for x in lengths)
                and c["checks"]["guard_slots"] > 0, "missing guard or input length")
        partial = c["checks"]["prefix_rows"]
        require(set(partial) == set(keys) and partial["0"] == 0, "missing correctness check")
        for w in r["widths"][1:]:
            stop = min(n - 1, lengths[0]) if len(lengths) > 1 else n // 2
            want = max(1, stop // w) * w if w < n else 0
            require(partial[str(w)] == want and want < n, "incorrect interior validation point")
        if r.get("check"):
            continue
        require(len(c["slots_sha256"]) == 64 and 0 < c["runs"] <= n // 16, "bad fixture")
        require(len(c["order"]) == r["rounds"] and all(sorted(order) == sorted(r["widths"])
                and (not j % 2 or order == c["order"][j-1][::-1]) for j, order in enumerate(c["order"])),
                "unbalanced order")
        timings = c["timings_ns"]
        require(set(timings) == set(keys) and all(len(v) == r["rounds"] and min(v) > 0
                for v in timings.values()), "incomplete timing sweeps")
        require(set(c["trials"]) == set(keys[1:]) == set(c["intervals_ns"]), "missing probes")
        phases = []
        for k in keys[1:]:
            n_gates = -(-n // int(k))
            intervals, trials = c["intervals_ns"][k], c["trials"][k]
            require(len(intervals) == n_gates and min(intervals) > 0 and len(trials) == r["trials"],
                    "incorrect gate count or trial count")
            phases.append([t["delay_ns"]/np.median(timings[k]) for t in trials])
            for t in trials:
                validate_trial(t, n_gates, r)
        require(np.ptp(phases, axis=0).max() < 1e-6 and np.min(phases) >= .02499
                and np.max(phases) <= .95001, "mismatched phases")


def scenario(r, cases, timed, share):
    """Select existing measurements with the combined width rule and a lower minimum."""
    block, limit = 16, r["limit"]
    widths = [max(32, -(-c["rows"] // (block*limit))*block) for c in cases]
    if set(widths) != {32, 48} or not set(widths) <= set(timed):
        return
    selected = list(zip(cases, map(str, widths), strict=True))
    ns = np.sum([c["timings_ns"][k] for c, k in selected], axis=0)
    live = paired(timed[256], ns)
    pp = share * np.median(live)/100
    spans = [c["intervals_ns"][k] for c, k in selected]
    require(max(map(len, spans)) <= limit, "overflow in adaptive projection")
    trials = [t for c, k in selected for t in c["trials"][k]]
    waits = [t["wait_ns"]/1e3 for t in trials if t["wait_ns"] is not None]
    print(f"\nCPU projection with a 32-row minimum and {limit} IDs selected {widths.count(32)} steps at "
          f"32 and {widths.count(48)} at 48. Maximum gate count was {max(map(len, spans))}. "
          f"Estimated sweep {spread(ns/1e6)} ms, change vs bare {spread(paired(timed[0], ns))}%, "
          f"vs live {spread(live)}%, role change {pp:+.3f} pp. "
          f"Selected waits {tail(waits)} µs over {len(waits)} parks in {len(trials)} attempts. "
          f"Intervals {tail(np.concatenate(spans)/1e3)} µs.")


def table(r, unit, cases):
    timed = {w: np.sum([c["timings_ns"][str(w)] for c in cases], axis=0) for w in r["widths"]}
    quiet = QUIET[SOURCES[unit]]
    stage = quiet["stages"]["ingress"]
    share = 100 * (stage["exclusive_ns"] + stage["gate_ns"]) / quiet["wall_ns"]
    full = not r["pilot"]
    print(f"\n#### {unit.capitalize()} · {len(cases)} placements · {sum(c['rows'] for c in cases):,} rows\n")
    if full:
        spans = quiet["spans"]["ingress"]["total"]
        print(f"Quiet job `{quiet['job_id']}` attributed {share:.3f}% to copies and gates. "
              f"First copy to gate took {spans['median_ns']/1e3:.1f} / {spans['p99_ns']/1e3:.1f} / "
              f"{spans['max_ns']/1e3:.1f} µs, with {spans['ms']:,} of {spans['n']:,} at least 1 ms.\n")
    print("| Rows per gate | Sweep ms | vs bare % | vs 256 % | Projected Δ pp | New share % |")
    print("|---|---:|---:|---:|---:|---:|")
    for w, ns in timed.items():
        delta = paired(timed[256], ns)
        pp = share * np.median(delta) / 100
        projected = (share + pp) / (1 + pp/100)
        suffix = f"{pp:+.3f} | {projected:.3f}" if full and w else "— | —"
        print(f"| {w or 'bare'} | {spread(ns/1e6)} | {spread(paired(timed[0], ns))} "
              f"| {spread(delta)} | {suffix} |")
    if full and "geometries" in r:
        print("\n| Rows | Placement Δ vs live min / median / max % | Faster vs live | Faster vs bare |")
        print("|---|---:|---:|---:|")
        for w in r["widths"][2:]:
            changes = {}
            for ref in ("0", "256"):
                changes[ref] = np.array([np.median(paired(c["timings_ns"][ref], c["timings_ns"][str(w)]))
                                        for c in cases])
            delta = changes["256"]
            print(f"| {w} | {min(delta):+.2f} / {np.median(delta):+.2f} / {max(delta):+.2f} "
                  f"| {sum(delta < 0)} / {len(cases)} | {sum(changes['0'] < 0)} / {len(cases)} |")
    print("\n| Rows | First / parks / issued / trials | Native wait µs | Gates | Interval µs | "
          "First max µs | Later max µs | ≥200 µs | ≥1 ms | Steps >803 gates |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for w in r["widths"][1:]:
        spans = [c["intervals_ns"][str(w)] for c in cases]
        all_us = np.concatenate(spans) / 1e3
        first = max(s[0] for s in spans)/1e3
        later = max((x for s in spans for x in s[1:]), default=0)/1e3
        trials = [t for c in cases for t in c["trials"][str(w)]]
        waits = [t["wait_ns"] / 1e3 for t in trials if t["wait_ns"] is not None]
        sent = sum(t["request_ns"] is not None for t in trials)
        first_hits = sum(t["gate"] == 1 for t in trials)
        print(f"| {w} | {first_hits} / {len(waits)} / {sent} / {len(trials)} | {tail(waits)} | {len(all_us):,} | "
              f"{tail(all_us)} | {first:.1f} | {later:.1f} | {sum(all_us >= 200)} | "
              f"{sum(all_us >= 1000)} | {sum(len(s) > r['limit'] for s in spans)} |")
    if full and "geometries" in r:
        scenario(r, cases, timed, share)


def entry_table(r, root):
    require(r["arms"] == {"copy": [256, 48], "pull": [48, 32, 16]}
            and r["stripes"] == 1 and r["rounds"] > 0 and min(r["delays_us"]) >= 0,
            "wrong stress arms")
    require(r["pinned_bytes"] == 36864 * 131072 and set(r["roles"]) == set(SOURCES),
            "wrong host allocation or role")
    print(f"\n{r['rounds']} rounds with delays {r['delays_us']} µs and a target hold of {r['hold_us']} µs.")
    arms = [(path, width) for path, widths in r["arms"].items() for width in widths]
    for unit, steps in (("prefill", [19, 23, 27]), ("decode", [5, 13, 618])):
        role = r["roles"][unit]
        ref = json.loads((BASE / "results/commit_time" / (SOURCES[unit]+".json")).read_bytes())
        require(role["window"] == (2 if unit == "prefill" else 0)
                and role["source_receipt"] == ref["receipt"], "wrong source")
        cases = role["cases"]
        require([c["step"] for c in cases] == steps, "wrong stress steps")
        if root:
            verify_slots(root, unit, [dict(c, checks=c["checks"]["copy"]) for c in cases])
        for c in cases:
            n = c["rows"]
            require(n == sum(c["lengths"]) == ref["steps"]["incoming"][c["step"]-1], "wrong input")
            for path, widths in r["arms"].items():
                checks = c["checks"][path]
                require(checks["guard_slots"] > 0 and
                        checks["guard_slots"] == c["checks"]["copy"]["guard_slots"], "guard mismatch")
                expected = c["lengths"][0] if unit == "prefill" else n//2
                require(checks["prefix_rows"] == {str(w): expected//w*w for w in widths},
                        "stress prefix mismatch")
            require(len(c["trials"]) == len(arms) * r["rounds"] * len(r["delays_us"]), "short trials")
            for delay in r["delays_us"]:
                previous = []
                for i in range(r["rounds"]):
                    group = [t for t in c["trials"] if (t["round"], t["delay_ns"]) == (i, delay*1000)]
                    order = [(t["path"], t["width"]) for t in group]
                    require(sorted(order) == sorted(arms) and (not i%2 or order == previous[::-1]), "bad arms")
                    previous = order
            for t in c["trials"]:
                validate_trial(t, -(-n // t["width"]), r)
        print(f"\n#### {unit.capitalize()} entry · steps {steps}\n")
        print("| Arm | Rows | First / parks / issued / trials | Native wait µs |")
        print("|---|---:|---:|---:|")
        for path, w in arms:
            trials = [t for c in cases for t in c["trials"] if t["path"] == path and t["width"] == w]
            waits = [t["wait_ns"]/1e3 for t in trials if t["wait_ns"] is not None]
            counts = [sum(t["gate"] == 1 for t in trials), len(waits),
                      sum(t["request_ns"] is not None for t in trials), len(trials)]
            print(f"| {path} | {w} | {' / '.join(map(str, counts))} | {tail(waits)} |")


def report(path, root):
    original = path.stem in ("entry01", "pilot01", "pull01", "pullcheck01", "pullpilot01", "sweep01")
    sources = ("live/combined.py", "live/online.py", "live/transfer.py") if original else ()
    r = read(str(path.resolve().with_suffix("")), live_v1=sources)
    m = r["meta"]
    check = r.get("check", False)
    pull = "geometries" in r
    entry = r.get("entry", False)
    require(r["stock"] == 256 and r["limit"] == 803 and r["extra"] == 131072
            and r["capacity"] == 393216 and r["seed"] == 930571 and r["hold_us"] == 2000,
            "wrong constants")
    if not entry:
        require(r["widths"][:2] == [0, 256] and len(set(r["widths"])) == len(r["widths"])
                and all(0 < w < 256 and not w % 16 for w in r["widths"][2:]),
                "wrong widths")
    require(("compute-sanitizer" in m["command"]) == check and m["vllm"]
            and "<OUT>" in m["command"] and m["numpy"], "missing command or versions")
    print(f"\n## {path.name} · `{m['job_id']}` · {m['gpu']} · {m['power_cap_w']:g} W\n")
    print(f"`{m['command']}`\n")
    if pull or entry:
        require(r["numa"] == r["numa_end"] and sum(r["numa"].values()) == -(-r["pinned_bytes"]//2**21),
                "NUMA sampling incomplete or changed")
        print(f"Pinned page samples per check were {r['numa']['local']} local and {r['numa']['remote']} "
              "remote at both start and finish.\n")
    if entry:
        return entry_table(r, root)
    if not check:
        print(f"{r['rounds']} sweeps, {r['trials']} native attempts per placement and width, "
              f"{r['warm_s']:g} s warmup per role. Target hold {r['hold_us']} µs.")
    max_rows = 0
    for stripes, roles in (r["geometries"].items() if pull else [("copy", r["roles"])]):
        require(set(roles) == set(SOURCES), "missing role")
        if pull:
            require(int(stripes) in (1, 2, 4, 8), "wrong geometry")
            label = "stripe" if stripes == "1" else "stripes"
            print(f"\n### {stripes} {label} per layer block")
        for unit, role in roles.items():
            cases = cases_for(r, unit, role, root)
            validate(cases, r)
            max_rows = max(max_rows, max(c["rows"] for c in cases))
            if check:
                print(f"\n{unit} passed final, partial-progress and adjacent-slot checks on {cases[0]['rows']} rows "
                      f"at widths {r['widths'][1:]}.")
            else:
                table(r, unit, cases)
    require(r["pinned_bytes"] == max_rows * 131072, "host allocation mismatch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="*", type=Path, help="row files, default all ingress JSONs")
    p.add_argument("--ct", type=Path, help="optional private input root for full placement checks")
    args = p.parse_args()
    files = args.files or sorted(ROWS.glob("*.json"))
    require(files, "no ingress rows found")
    print("# Pinned KV ingress microbenchmarks\n")
    print("Costs are medians [quartiles] over matched sweep totals. Waits and gate intervals are "
          "median / p99 / maximum. Projected role changes hold the rest of each quiet trace fixed.")
    for path in files:
        report(path, args.ct)


if __name__ == "__main__":
    main()
