"""Audit the recorded FA3 experiments with Python's standard library.

Run from any directory. This checks recorded hashes, flags, counts and timings.
It cannot recompute attention outputs or proof digests from the JSON.
"""
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from statistics import median


HERE = Path(__file__).resolve().parent
ROWS = HERE.parent / "results" / "fa3_stop"
# In sanitizer order, starting at check02. check01 failed in the host comparison.
RUNS = ("timing01", "timing02", "timing03", "handoff01", "timing04", "timing05",
        "q32a", "handoff02", "handoff03", "q32b", "tune01", "tune02", "tune03", "q32c", "tune04", "tune05", "q32d")
CUTOFF = ["limit", "limit_turns", "ahead", "limit_ahead", "late_k"]
WAVE = ["single", "early", "combined", "stagger"]
STEP = [1, 2, 4, 8, 16]
THREADS = [512, 256, 128, 64, 32]
SHAPES = [[32768, 256], [40960, 256], [40952, 248]]
CHUNKS = [[32768, 8192, 32], [40960, 8192, 32], [40952, 8184, 32]]
MAIN = "mainloop_fwd_sm90_tma_gmma_ws.hpp"
GENERATED = {"launch.cu", "stop.cuh", "flash_fwd_launch_template.h", "flash_fwd_kernel_sm90.h", MAIN}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def hashes(values, names):
    check(set(values) == set(names) and all(re.fullmatch("[0-9a-f]{64}", v) for v in values.values()),
          f"missing or invalid SHA-256 in {list(values)}")


def plan_for(run, small):
    """Experimental design, independent of any observed outcome."""
    chunk = run.startswith("q32")
    timing = run.startswith("timing")
    shapes = ([[2040, 760, 3]] if small else CHUNKS) if chunk else ([[1024, 248]] if small else SHAPES)
    if run.startswith("tune"):
        p = dict(small=small, shapes=shapes, seed=6885, warm_s=0 if small else .75,
                 reps=1 if small else 5, rounds=1 if small else 31)
        if run == "tune05":
            return dict(p, modes=["combined", "stagger", *CUTOFF])
        if run == "tune04":
            return dict(p, modes=["both", *WAVE])
        if run == "tune03":
            return dict(p, modes=["pv_first", "no_turns", "both"])
        return dict(p, widths=[0, 16, 24, 32, 40, 48, 56])
    if run == "handoff03" and not small:
        shapes = [SHAPES[1]]
    p = dict(small=small, shapes=shapes, seed=6885, calibration=1 if small else 7 if chunk else 13)
    if timing or chunk:
        p.update(warm_s=0 if small else .75, hold_us=2000, rounds=1 if small else 25 if run == "q32a" else 31,
                 pauses=1 if small else 192 if run in ("q32b", "q32c") else 96)
    if timing:
        p.update(stop_variants=["vllm", "static", "step1", "step4", "step8"], gate_id=7,
                 intervals=STEP, replies=p["pauses"], reps=1 if small else 5)
        if run != "timing01":
            p.update(scheduler="persistent")
        if run == "timing03":
            p.update(stop="lookahead")
        if run in ("timing04", "timing05"):
            p.update(resume="persistent", fixed_intervals=[1, 4])
        if run == "timing05":
            p.update(per_step="descending")
    elif chunk:
        p.update(variants=["vllm", "step1", "step4"], seed=6887 if run == "q32a" else 6892)
        if run == "q32b":
            p.update(threads=THREADS[:2])
        elif run == "q32c":
            p.update(threads=[256], modes=["pv_first", "both"], variants=["vllm", "step1", "pv_first", "both"])
        elif run == "q32d":
            p.update(seed=6914, threads=[256], modes=["both", "combined", "stagger"],
                     variants=["vllm", "step1", "both", "combined", "stagger"],
                     direct=["bare_stagger", "plain_stagger", "bare_uncut", "both", "combined", "stagger"],
                     pauses=1 if small else 384)
    else:
        p.update(variants=["empty", "vllm", "step1", "step4"], replies=1 if small else 128)
        if run == "handoff02":
            p.update(placements=["ordinary", "one", "event"])
        if run == "handoff03":
            p.update(threads=THREADS, variants=p["variants"][:-1])
    return p


def tuning_builds(meta):
    base = meta["build"]
    for kind in ("stage", "compiler_control"):
        variant = meta[kind]
        extra = ["-Xptxas=--register-usage-level=3"] if kind == "compiler_control" else []
        hashes(variant["generated_sha256"], GENERATED)
        check(variant == dict(base, flags=base["flags"] + extra, generated_sha256=variant["generated_sha256"]),
              f"{kind} compiler or source mismatch")
        check(variant["generated_sha256"]["stop.cuh"] == base["generated_sha256"]["stop.cuh"],
              f"{kind} changed the stopping protocol")
    stage = meta["stage"]["generated_sha256"]
    control = meta["compiler_control"]["generated_sha256"]
    check({k for k in GENERATED if stage[k] != control[k]} == {"launch.cu", MAIN}
          and control[MAIN] == base["generated_sha256"][MAIN], "unexpected backup or compiler control")


def provenance(name, run, data):
    small = name.startswith("check")
    p, m, a = data["plan"], data["meta"], data["attributes"]
    check(p == plan_for(run, small), "unexpected plan")
    script = next((s for s in ("q32", "handoff", "tune") if run.startswith(s)), "bench")
    command = [f"fa3_stop/{script}.py", f"results/fa3_stop/{name}.json"]
    command += ["--small"] * small
    if "modes" in p:
        command += [{"tune04": "--wave", "tune05": "--cutoff", "q32d": "--wave"}.get(run, "--schedule")]
    check(m["command"].split() == command, "wrong command")
    check(m["job_id"] and not m["files_changed_during_run"] and m["gpu"] == "NVIDIA H100 NVL"
          and m["power_cap_w"] > 0 and all(m[k] for k in ("board", "driver", "torch", "cuda_runtime", "vllm")),
          "missing or changed job metadata")
    check(datetime.fromisoformat(m["date_utc"].removesuffix("Z")) <=
          datetime.fromisoformat(m["date_end_utc"].removesuffix("Z")), "job timestamps")
    build = m["build"]
    check(build["source"] == "506341a143fcabd4bb79052a7605ada727d6b3f5"
          and build["cutlass"] == "62750a2b75c802660e4894434dc55e839f322277"
          and build["compiler"] and build["flags"], "dependency or compiler metadata")
    hashes(build["generated_sha256"], GENERATED)
    hashes(m["vllm_sha256"], ["flash_attn_interface.py", "_vllm_fa3_C.abi3.so"])
    hashes({"p2": m["p2_sha256"]}, ["p2"])
    scripts = m["script_sha256"]
    sources = {"fa3_stop": "bench.py build.py launch.cu stop.cuh op.py p2.py",
               "pause_lab": "layer.py pause_host.py park.cpp prefill_runs.py rows.py",
               "src": "rowmeta.py b3k.py chal.py paths.py", "side_by_side": "chain.cu",
               "fast_start": "probe.py probe.cu probe_ext.py"}
    if script == "tune":
        sources["fa3_stop"] += " stage.py"
        if "modes" not in p:
            tuning_builds(m)
    if "modes" in p:
        sources["fa3_stop"] += " schedule.py"
        if run in ("tune04", "tune05", "q32d"):
            sources["fa3_stop"] += " one_wave.py"
        if run == "tune05":
            sources["fa3_stop"] += " cutoff.py"
        check(list(m["schedules"]) == p["modes"], "missing schedule")
        for key, abi in m["schedules"].items():
            dig = abi["generated_sha256"]
            hashes(dig, GENERATED)
            expected = {MAIN, "launch.cu"}
            if key in WAVE + CUTOFF and key != "early":
                expected.add("flash_fwd_kernel_sm90.h")
            check(abi == dict(build, generated_sha256=dig)
                  and {k for k in GENERATED if dig[k] != build["generated_sha256"][k]} == expected,
                  f"{key} schedule build")
    hashes(scripts, {f"{d}/{s}" for d, files in sources.items() for s in files.split()} | {command[0]})
    for file in ("launch.cu", "stop.cuh"):
        check(scripts["fa3_stop/" + file] == build["generated_sha256"][file], f"generated {file}")
    lanes, rounds, mib = (256, 24, 64) if small else (4224, 600, 81920)
    check(data["challenge"] == dict(lanes=lanes, rounds=rounds, image_mib=mib, prefix={"100": lanes},
          variant="p2", seed=5029, slices=16, page_bytes=2**21, checkpoint_every=1, contiguous=True,
          lanes_per_warp=2, threads_per_block=512, blocks=lanes // 32), "challenge geometry")
    check(a["sms"] == 132 and a["priorities"][0] > a["priorities"][1] and a["kernels"]["p2"]["threads"] == 512,
          "device geometry")
    if "threads" in p:
        check(all(a["max_p2_blocks_per_sm"][str(t)] > 0 for t in p["threads"]), "missing launch geometry")
    if "placements" in p:
        check(a["placement"]["max_blocks"] == 1, "one-block control")
    if name == "check01":
        check(data["complete"] is False and data["exception_type"] == "RuntimeError" and data["cases"] == [],
              "expected incomplete host comparison")
        return
    check(data["complete"] is True and "exception_type" not in data, "incomplete run")
    clocks = data["clocks"]
    if small:
        check(clocks is None, "unexpected clock sampling")
    else:
        check(clocks["samples"] > 0, "missing clock samples")
        for field in ("sm_clock_mhz_p5_p50_p95", "power_w_p5_p50_p95"):
            low, mid, high = clocks[field]
            check(0 < low <= mid <= high, field)


def tile_steps(keys, queries):
    # Eight KV heads, 16 query tokens per packed tile, causal bottom-right alignment.
    return [math.ceil((keys - queries + min(start + 16, queries)) / 192)
            for start in range(0, queries, 16)] * 8


def progress(row, totals, interval, forced=False):
    counts = row["counts"]
    check(len(counts) == len(totals) and all(type(x) is int and
          (x == n or (x < 0 and 0 < ~x < n and (~x) % interval == 0)) for x, n in zip(counts, totals)),
          "invalid tile count or polling interval")
    discarded = [(~x, n) for x, n in zip(counts, totals) if x < 0]
    check(row["aborted"] == len(discarded) and row["duplicated"] == sum(x for x, _ in discarded)
          and row["resume_steps"] == sum(n for _, n in discarded), "replay work")
    check(row["relay"] in (0, 1) and (forced or not discarded or row["relay"]), "aborted without relay")
    if forced:
        cut = math.ceil(row["force"] / interval) * interval
        check(not row["relay"] and counts == [~cut if 0 < cut < n else n for n in totals], "forced cutoff")
        check(row["partial_exact"] is True and row["resumed_exact"] is True
              and row["skip_canaries"] is (0 < len(discarded) < len(totals)), "forced output flags")


def case_geometry(c, shape, p, fingerprints):
    keys, queries = shape[:2]
    check([c["keys"], c["queries"]] == shape[:2] and c["inputs_exact"] is True, "shape or changed input")
    hashes(c["input_sha256"], ("q", "kv", "table"))
    identity = (p["seed"], keys, queries)
    inputs = c["input_sha256"]
    check(fingerprints.setdefault((identity, "input"), inputs) == inputs, "inconsistent input digest")
    if "trials" not in c:  # Handoff runs retained exact flags but no reference digest.
        ref = c.get("checks", c)["ref_sha256"]
        hashes(ref, ("o", "lse"))
        check(fingerprints.setdefault((identity, "reference"), ref) == ref, "inconsistent reference digest")
    if len(shape) == 3:
        pieces = shape[2]
        edges = [round(i * queries / pieces / 128) * 128 for i in range(pieces)] + [queries]
        check(c["edges"] == edges and c["stock_chunks_exact"] is True, "chunk coverage or stock comparison")
        check(len(c["head_groups"]) == pieces and all(g in (1, 2, 4, 8) for g in c["head_groups"]), "head groups")
        groups = [tile_steps(keys - queries + b, b - a) for a, b in zip(edges, edges[1:])]
        check(list(map(sum, groups)) == c["steps"], "per-chunk step totals")
        return dict(enumerate(groups))
    totals = tile_steps(keys, queries)
    check(c["tile_steps"] == totals, "per-tile step totals")
    if "stop_variants" in p:
        if "scheduler" in p:
            check(c["head_group"] in (1, 2, 4, 8), "head group")
        tests = c["checks"]
        top = max(totals)
        pairs = [(1, n) for n in (0, 1, 2, top // 2, top - 1, top)] + [(k, n) for k in STEP[1:] for n in (0, 1)]
        check(tests["controls_exact"] is True and [(r["interval"], r["force"]) for r in tests["forced"]] == pairs,
              "missing control or forced trial")
        for r in tests["forced"]:
            progress(r, totals, r["interval"], forced=True)
    return {7: totals}


def samples(values, names, count):
    check(set(values) == set(names) and all(len(v) == count and min(v) > 0 for v in values.values()),
          "sample count, names or duration")
    return {name: median(v) for name, v in values.items()}


def dry(record, p, names, baseline="vllm"):
    """Reconstruct each shuffled reference, test, test, reference ratio."""
    times, ratios = record["times_us"], record["ratios"]
    n = p["rounds"]
    samples(ratios, names, n)
    samples({k: v for k, v in times.items() if k != baseline}, names, 2 * n)
    base = times[baseline]
    check(len(base) == 2 * n * len(names) and min(base) > 0, "vLLM timing count")
    j = 0
    for i in range(n):
        order = names.copy()
        random.Random(p["seed"] + i).shuffle(order)
        for name in order:
            ratio = sum(times[name][2*i:2*i+2]) / sum(base[j:j+2])
            check(ratios[name][i] == ratio, f"dry ratio {name} round {i}")
            j += 2


def tuning(c, totals, p):
    order = ["bare", "empty", "first", "vllm", "rebuilt", "step1", "step4"]
    if "modes" in p:
        variants = p["modes"]
        for n in variants:
            order.extend(["plain_" + n, n])
    else:
        variants = ["reg3", *[f"save{n}" for n in p["widths"]]]
        order.extend(variants)
    check(c["order"] == order and c["outputs_exact"] is True, "screen order or output mismatch")
    dry(c, p, [n for n in order if n != "vllm"])
    check(set(c["forced"]) == set(variants), "missing forced backup control")
    top = max(totals)
    for name, tests in c["forced"].items():
        check([r["force"] for r in tests] == [0, 1, 2, top // 2, top - 1]
              and all(r["interval"] == 1 for r in tests), f"{name} cutoff series")
        for r in tests:
            progress(r, totals, 1, forced=True)
    return sum(map(len, c["forced"].values()))


def host(row, gate_ids, delay_us, hold_us):
    gate, trigger = row["gate_id"], row["trigger_us"]
    check(row["enqueued_us"] > 0 and row["delay_us"] == delay_us
          and (trigger is None or trigger >= delay_us - .001), "host request timing")
    if gate == -1:
        check(row["pause_us"] is None and row["held_us"] is None and row["cpu_us"] == 0, "missed host park")
    else:
        check(gate in gate_ids and trigger is not None and row["pause_us"] >= 0 and row["cpu_us"] >= 0
              and row["held_us"] >= hold_us, "host park timing")
    return gate


def response(r, gate_ids, lanes, threads, delay, split):
    """request_ns is relative to BEGIN. Other GPU timestamps are relative to the request."""
    check(all(v is None or type(v) is int for k, v in r.items() if k.endswith("_ns")), "GPU time units")
    blocks = lanes * 16 // threads
    if "threads" in r:
        check(r["blocks"] == blocks, "p2 block count")
    mask = r["sm_mask"]
    check(r["k"] == lanes and len(mask) == 3 and all(0 <= x < 2**64 for x in mask) and mask[-1] < 16
          and 0 < r["chain_sms"] == sum(x.bit_count() for x in mask) <= min(132, blocks), "SM bitmap")
    check(r["lead_mhz"] > 0 and 0 <= r["go_ns"] <= r["first_ns"] < r["last_ns"] <= r["root_ns"],
          "response ordering")
    if r["name"] == "idle":
        check("request_ns" not in r and "park_ns" not in r, "idle control")
        return None
    check(r["request_ns"] >= delay, "early GPU request")
    park, gate, closed = r["park_ns"], r["gate"], r["closed_ns"]
    if split:
        check(r["mode"] == "wait" and park is None and gate == 0 and r["previous"] == 2000
              and 0 <= closed == r["drain_ns"] <= r["go_ns"] and r["root_ns"] <= r["finish_ns"] == r["previous_ns"],
              "event handoff")
        return 7
    empty = r["name"] in ("empty", "park_only")
    check(r["mode"] == ("idle_park" if empty else "wait"), "response mode")
    if park is None:
        check(not empty and gate == 0 and r["previous"] == 2000
              and -r["request_ns"] < r["previous_ns"] <= closed <= r["go_ns"],
              "late request")
        return -1
    previous = {1: 0} if empty else dict(zip([*gate_ids, 2000], [1000, *gate_ids]))
    check(previous[gate] == r["previous"] and -r["request_ns"] <= r["previous_ns"] <= park
          and 0 <= park <= r["go_ns"] and r["root_ns"] <= closed, "resident park ordering")
    if empty or r["previous"] == 1000:
        check(r["previous_ns"] == -r["request_ns"], "wrong BEGIN timestamp")
    if "split" in r and not empty:
        check(r["drain_ns"] == park and r["finish_ns"] == closed, "resident handoff")
    return gate


def trials(run, data, c, tiles, stats, chunks):
    p = data["plan"]
    handoff, chunk = run.startswith("handoff"), run.startswith("q32")
    names = p["variants"] if handoff or chunk else p["stop_variants"]
    threads = p.get("threads", [512])
    if handoff:
        spans = samples(c["calibration_ns"], names[1:], p["calibration"])
        gpu = c["trials"]
        kinds = [(name, False, one, t) for name in ["idle", *names] for t in threads
                 for one in ([False, True] if "placements" in p else [False])]
        kinds += [(name, True, False, 512) for name in names]
    else:
        if chunk:
            dry_names = ["uncut", *names[1:], *["plain_" + n for n in p.get("modes", [])]]
            if "direct" in p:
                dry_names += ["bare_uncut", "bare_stagger"]
                dry(c["direct"], p, p["direct"][1:], p["direct"][0])
            dry(c, p, dry_names)
            native, gpu, shadow = c["native"], c["p2"], c["shadow_ns"]
        else:
            host_data = c["native"]
            dry(host_data, p, ["rebuilt", "static", *[f"step{i}" for i in STEP]])
            native, gpu, shadow = host_data["trials"], c["p2"]["trials"], c["p2"]["shadow_ns"]
            if run == "timing01":
                durations = {n: median(host_data["times_us"][n]) for n in names}
            else:
                durations = samples(host_data["calibration_us"], names, p["calibration"])
        spans = samples(shadow, names, p["calibration"])
        kinds = [(n, False, False, t) for n in ["idle", "park_only", *names] for t in threads]

    fractions = {}
    coverage = defaultdict(set)
    for device in ([True] if handoff else [False, True]):
        count = p["pauses"] if chunk or not device else p["replies"]
        expected = kinds if device else [(n, False, False, None) for n in names]
        seen = Counter()
        if not chunk:  # Only q32 reuses the same fraction across host and device.
            fractions.clear()
        for r in gpu if device else native:
            name, i, f = r["name"], r["pair"], r["fraction"]
            check(fractions.setdefault(i, f) == f, f"unmatched fraction in pair {i}")
            split = r["split"] if handoff else False
            one = r["one"] if "placements" in p else False
            t = (r["threads"] if "threads" in p else 512) if device else None
            check(type(split) is bool and type(one) is bool, "placement flags")
            seen[i, (name, split, one, t)] += 1
            control = name in ("idle", "empty", "park_only")
            if device:
                delay = 0 if control else int(f * (min(spans.values()) if handoff else spans[name]))
                if handoff or not control:
                    check(r["delay_ns"] == delay, "GPU calibration or units")
                gate = response(r, tiles, data["challenge"]["lanes"], t, delay, split)
                stats["responses"] += 1
                stats["missed"] += gate == -1
                stats["last"] += gate == 2000
                if control:
                    continue
            else:
                delay = int(f * spans[name]) / 1000 if chunk else f * durations[name]
                gate = host(r, tiles, delay, p["hold_us"])
                stats["native"] += 1
                stats["untriggered"] += r["trigger_us"] is None
                stats["late"] += gate == -1 and r["trigger_us"] is not None
            check(r["exact"] is True, "attention output mismatch")
            if chunk and gate in tiles:
                coverage[name, t].add(gate)
            if name.startswith("step") or name in p.get("modes", []):
                interval = int(name[4:]) if name.startswith("step") else 1
                if chunk:
                    relay, partial = r["relay_at"], r["interrupted"]
                    check(relay is None or (relay in tiles and relay == gate), "relay outside parked chunk")
                    if partial is not None:
                        check(relay is not None and partial["aborted"] > 0, "missing chunk interrupt")
                        progress(partial, tiles[relay], interval)
                else:
                    progress(r, tiles[7], interval)
                    check(not r["relay"] or gate == 7, "relay without attention park")
        check(seen == Counter((i, k) for i in range(count) for k in expected), "missing or duplicate trial")
        for i, f in enumerate(sorted(fractions.values())):
            if run in ("handoff02", "handoff03", "q32b", "q32c", "q32d"):
                check(f == (i + .5 * chunk) / count, "incorrect full-span offsets")
            else:
                check(i + .1 - 1e-8 <= (f - .04) * count / .9 <= i + .9 + 1e-8, "incorrect offset stratum")
    if chunk and not p["small"]:
        for n in names:
            for t in [None, *threads]:
                chunks.append(len(coverage[n, t]))


def audit(name, run, data, fingerprints):
    provenance(name, run, data)
    if name == "check01":
        return "expected incomplete host comparison (strided view)"
    stats, chunks = Counter(), []
    for shape, c in zip(data["plan"]["shapes"], data["cases"], strict=True):
        tiles = case_geometry(c, shape, data["plan"], fingerprints)
        if run.startswith("tune"):
            stats["forced"] += tuning(c, tiles[7], data["plan"])
        else:
            trials(run, data, c, tiles, stats, chunks)
    if stats["forced"]:
        return f'no-stop screen, {stats["forced"]} forced comparisons'
    result = (f'{stats["responses"]} responses, {stats["missed"]} missed gates, {stats["last"]} at LAST, '
              f'{stats["native"]} host trials, {stats["untriggered"]} untriggered, {stats["late"]} fired but missed')
    if chunks:
        observed = str(min(chunks)) if min(chunks) == max(chunks) else f"{min(chunks)}–{max(chunks)}"
        result += f", parked in {observed} chunks per shape and variant"
    return result


def fixed_meta(data):
    variable = {"job_id", "date_utc", "date_end_utc", "command"}
    return {k: v for k, v in data["meta"].items() if k not in variable}


def main():
    rows = {p.stem: json.loads(p.read_bytes(), parse_float=finite, parse_constant=finite)
            for p in ROWS.glob("*.json")}
    fingerprints, jobs, checked = {}, set(), set()
    summary_hash = sha256((HERE / "memcheck.py").read_bytes()).hexdigest()
    for j, run in enumerate(RUNS, 1):
        summary = f"memcheck{j:02}"
        reduced = f"check{j+1:02}"
        names = ["check01", reduced] if j == 1 else [reduced]
        report = rows[summary]
        check(report["script_sha256"] == summary_hash and set(report["runs"]) == {n + ".json" for n in names},
              f"{summary} source or jobs")
        for n in names:
            failed = n == "check01"
            expected = dict(job_id=rows[n]["meta"]["job_id"], tool="memcheck", errors=0,
                            host_error=failed, strided_view=failed, complete=not failed)
            check(report["runs"][n + ".json"] == expected, f"{summary} mismatch for {n}")
        checked.add(summary)
        names.append(run)
        for name in names:
            try:
                row = rows[name]
                job = row["meta"]["job_id"]
                check(job not in jobs, "duplicate job id")
                jobs.add(job)
                result = audit(name, run, row, fingerprints)
                print(name, result)
                checked.add(name)
            except (KeyError, ValueError, TypeError, IndexError) as e:
                raise ValueError(f"{name} failed audit ({e})") from e
        a, b = rows[reduced], rows[run]
        check(a["meta"]["date_end_utc"] <= b["meta"]["date_utc"] and fixed_meta(a) == fixed_meta(b)
              and a["attributes"] == b["attributes"], f"{run} differs from {reduced} build or device")
    # The correction after the first sanitizer run only changed the host comparison.
    before, after = fixed_meta(rows["check01"]), fixed_meta(rows["check02"])
    old, new = before.pop("script_sha256"), after.pop("script_sha256")
    check(before == after and {k for k in old if old[k] != new[k]} == {"fa3_stop/op.py"},
          "unexpected change after check01")
    for run, reference in (("handoff01", "timing02"), ("q32a", "timing05"), ("handoff02", "timing05"),
                           ("handoff03", "timing05"), ("check11", "timing05"), ("tune01", "timing05")):
        check(rows[run]["meta"]["build"] == rows[reference]["meta"]["build"],
              f"unexpected FA3 build for {run}")
    before, after = fixed_meta(rows["check12"]), fixed_meta(rows["check13"])
    old, new = before.pop("script_sha256"), after.pop("script_sha256")
    a = before.pop("stage")["generated_sha256"]
    b = after.pop("stage")["generated_sha256"]
    check(before == after and {k for k in old if old[k] != new[k]} == {"fa3_stop/stage.py"}
          and {k for k in a if a[k] != b[k]} == {MAIN}, "unexpected change between tuning runs")
    for n in ("check15", "q32c"):
        for k, meta in rows[n]["meta"]["schedules"].items():
            check(meta == rows["tune03"]["meta"]["schedules"][k], "schedule changed after screening")
    for n in ("check17", "tune05", "check18", "q32d"):
        for k, meta in rows[n]["meta"]["schedules"].items():
            if k not in CUTOFF:
                check(meta == rows["tune04"]["meta"]["schedules"][k], "single wave changed after screening")
    check(set(rows) == checked, f"unrecognized results {set(rows) - checked}")
    print(f"Checked {len(checked)} files from {len(jobs)} jobs")


def finite(value):
    number = float(value)
    check(math.isfinite(number), "nonfinite JSON value")
    return number


if __name__ == "__main__":
    main()
