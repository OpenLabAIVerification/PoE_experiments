"""Audit all live sizes, using matched control steps and one frozen set of thresholds."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
from analyze_kv import check_workloads, contributions, remaining_ns
from analyze_live_scope import KEYS, calibrate, inspect
from hbm32.image import PRIVATE, RESULTS
from hbm32.kv_study import KV_BYTES
from hbm32.online import load_log
from hbm32.placement import granules
from hbm32.routing import LABELS, route
from hbm32.runner import ROW, WEIGHT_BYTES
from hbm32.scale import (
    BLOCKS,
    LEVELS,
    MIB,
    SIZES,
    WIDTH,
    WINDOWS,
    intervals,
    matched_times,
    repeats,
    schedule,
    summarize,
)
from hbm32.service import NS, check_log, read

SLOTS = KV_BYTES // ROW


def check_backing(observations, pilot):
    prev = 0
    for (after, size), row in zip(schedule(pilot), observations, strict=True):
        target = size * MIB
        expected = {"local": KV_BYTES - target}
        if size:
            expected["host"] = target
        if (
            row["after_cut"] != after
            or row["mib"] != size
            or row["relocated"] != (size != prev)
            or row["backing"] != expected
            or row["elapsed_ns"] <= 0
            or (size != prev and row["free_before_buffer"] - row["free"] < target)
        ):
            raise ValueError("unconfirmed placement")
        prev = size
    if prev:
        raise ValueError("not returned to local memory")


def validate(root, pilot, pin=None):
    f = root / ("sizes_pilot" if pilot else "sizes")
    ref = read(root / "routed_reference/metadata.json")
    meta = read(f / "metadata.json")
    plan = read(f / "placements.json")
    record, replay = (read(f / (k + ".json")) for k in ("record", "replay"))
    observed = read(f / "observed.json")
    ev = record["evidence"]
    rec, totals = check_log(f, ev, ref["profile"], expect_image=ref["image"])
    fixed = {}
    if pilot:
        fixed = {i + j + 1: key for i, _ in schedule(True) for j, key in enumerate(LABELS)}
    if (
        len(bytes.fromhex(meta["plan"])) != 32
        or meta != {**ref, "plan": meta["plan"]}
        or plan["pilot"] != pilot
        or plan["calibration"] != pin
        or plan["phases"] != [list(x) for x in schedule(pilot)]
        or sorted(plan["physical_layer_order"]) != list(range(64))
        or rec.mode != "random"
        or rec.forced != fixed
        or rec.count != totals["random"] + len(fixed)
        or ev["steps"] <= observed[-1]["after_cut"]
        or record["rebuilt_dynamic_table"]
        or not replay["rebuilt_dynamic_table"]
        or replay["evidence"] != ev
        or replay["run"]["outputs"] != record["run"]["outputs"]
        or record["run"]["preemptions"]
        or record["run"]["resumes"]
        or read(f / "coverage.json")["evidence"] != ev
    ):
        raise ValueError("unsupported experiment or unmatched replay")
    check_backing(observed, pilot)
    for row in observed:
        i = row["after_cut"]
        if row["elapsed_ns"] >= rec.cuts[i + 1]["received_ns"] - rec.cuts[i]["received_ns"]:
            raise ValueError("overlapping or unconfirmed transition")
    for q, t in zip(
        (q for group in rec.receipts.values() for q in group),
        read(f / "service_times.json"),
        strict=True,
    ):
        if t["scope"] != route(bytes.fromhex(q["nonce"])) or t["label"] not in LABELS:
            raise ValueError("incorrect scope selection")
    return rec, record, observed


def page_weights():
    """For every slot count the displaced bytes over all layers, with nested subsets."""
    levels = np.zeros(64 * SLOTS, dtype=np.int16)
    for off, length, level in granules(KV_BYTES, LEVELS, "dispersed"):
        if (off | length) % 4096:
            raise ValueError("sub-row spill")
        if level:
            levels[off // 4096 : (off + length) // 4096] = level // MIB
    layers = levels.reshape(64, SLOTS)
    weights = np.array([4096 * np.sum((0 < layers) & (layers <= size), axis=0) for size in SIZES])
    if (
        weights.shape != (len(SIZES), SLOTS)
        or np.any(np.diff(weights, axis=0) < 0)
        or not np.array_equal(weights.sum(axis=1), np.array(SIZES) * MIB)
        or not np.array_equal(weights[SIZES.index(500)], contributions())
    ):
        raise ValueError("inconsistent nested placement")
    return weights


def occupancy(folder, private, rec, record):
    weights = page_weights()
    coverage = read(folder / "coverage.json")
    denom = record["series"][-1]["capacity"] - WEIGHT_BYTES
    if denom != coverage["windows"]["full"]["nonweight"]:
        raise ValueError("wrong non-weight denominator")
    events = load_log(private / "updates.bin")
    owner = {}
    present = np.zeros(SLOTS, dtype=bool)
    moved = np.zeros(len(SIZES), dtype=np.int64)
    by_size = {n: Counter() for n in SIZES}
    live = integral = output = 0
    change = dict(schedule())
    size = index = None
    stop = schedule()[-1][0]
    for i, cut in enumerate(rec.cuts[1:], 1):
        event, accepted, writes = next(events)
        if event["step"] != i:
            raise ValueError("unordered trace")
        dt = cut["received_ns"] - rec.cuts[i - 1]["received_ns"]
        integral += live * dt
        output += len(accepted)
        if i - 1 in change:
            size = None if i - 1 == stop else change[i - 1]
            index = None if size is None else SIZES.index(size)
        if size is not None:
            c = by_size[size]
            c.update(duration=dt, steps=1, output=len(accepted), demand=live * dt)
            if i - 1 not in change:
                c.update(held=dt, active=live * dt, displaced=int(moved[index]) * dt)
        for request in event["release"]:
            slots = owner.pop(request)
            if not np.all(present[slots]):
                raise ValueError("release of inactive rows")
            present[slots] = False
            moved -= weights[:, slots].sum(axis=1)
            live -= len(slots) * ROW
        slots = writes["slot"]
        if len(slots) != len(np.unique(slots)) or np.any(present[slots]):
            raise ValueError("overlapping owners")
        moved += weights[:, slots].sum(axis=1)
        present[slots] = True
        live += len(slots) * ROW
        p = 0
        for request, start, n in event["write"]:
            saved = owner.setdefault(request, [])
            if len(saved) != start:
                raise ValueError("shared prefixes unsupported")
            saved.extend(slots[p : p + n].tolist())
            p += n
        if p != len(slots) or not 0 <= moved.min() <= moved.max() <= live <= KV_BYTES:
            raise ValueError("inconsistent row counts")
    elapsed = rec.cuts[-1]["received_ns"] - rec.cuts[0]["received_ns"]
    check = coverage["windows"]["full"]["mean_bytes"]["active"]
    if (
        owner
        or live
        or np.any(moved)
        or np.any(present)
        or next(events, None) is not None
        or abs(integral / elapsed - check) > 0.1
        or output != record["run"]["outputs"]
    ):
        raise ValueError("unreconciled demand")
    stats = {}
    for size, v in by_size.items():
        if (
            v["steps"] != WIDTH * BLOCKS
            or not 0 < v["held"] < v["duration"]
            or not 0 <= v["displaced"] <= v["held"] * size * MIB
        ):
            raise ValueError("incomplete treatment")
        stats[str(size)] = dict(
            steps=v["steps"],
            duration_s=v["duration"] / NS,
            output=v["output"],
            held_s=v["held"] / NS,
            displaced_active_B=v["displaced"] / v["held"],
            active=v["demand"] / (v["duration"] * denom),
            confirmed_local_active=(v["active"] - v["displaced"]) / (v["duration"] * denom),
        )
    return stats


def evaluate(root, pin, private=None):
    path = root / "routed_limits.json"
    frozen = read(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin or frozen != calibrate(root):
        raise ValueError("changed calibration")
    limits = frozen["limits"]
    if set(limits) != set(KEYS):
        raise ValueError("missing limits")
    pilot, _, _ = validate(root, True)
    orig, baseline, switches, _, _ = inspect(root, True, validated=True)
    rec, record, observed = validate(root, False, pin)
    if (
        record["info"]["device_index"] != frozen["board"]
        or record["run"]["outputs"] != baseline["run"]["outputs"]
        or any(record["evidence"][k] != baseline["evidence"][k] for k in ("steps", "writes"))
        or record["evidence"]["steps"] != 53081
    ):
        raise ValueError("different workload, board or length")
    groups = {n: [] for n in SIZES}
    matched = {n: [] for n in SIZES}
    blocks = [{} for _ in range(BLOCKS)]
    for j, phase in enumerate(observed[:-1]):
        start, size = phase["after_cut"], phase["mib"]
        end = start + WIDTH
        times = defaultdict(list)
        row = dict(
            start=rec.cuts[start + 1]["received_ns"],
            end=rec.cuts[end]["received_ns"],
            eligible=[],
            late=[],
        )
        for i in range(start + 1, end + 1):
            for q in rec.receipts.get(i, []):
                k = route(bytes.fromhex(q["nonce"])) + "/" + q["label"]
                value = q["done_ns"] - q["issued_ns"]
                times[k].append(value)
                pair = (q["scheduled_ns"], q["done_ns"])
                row["eligible"].append(pair)
                if value > limits[k]["deadline_ns"]:
                    row["late"].append(pair)
        groups[size].append(times)
        blocks[j // len(SIZES)][size] = row
        control_pause = sum(x["elapsed_ns"] for x in switches if start <= x["after_cut"] < end)
        matched[size].append(
            (
                remaining_ns(rec, start, WIDTH) - phase["elapsed_ns"],
                remaining_ns(orig, start, WIDTH) - control_pause,
            )
        )
    counts = repeats(range(BLOCKS))
    samples = summarize(groups, limits, counts)
    scored = sum(v["n"] for v in samples.values())
    first, last = schedule()[0][0], schedule()[-1][0]
    if scored != sum(len(q) for i, q in rec.receipts.items() if first < i <= last):
        raise ValueError("incomplete sample")
    out = dict(
        calibration=pin,
        device_index=frozen["board"],
        receipt=rec.digest,
        reference=orig.digest,
        pilot=dict(receipt=pilot.digest, replayed=pilot.count),
        replayed=rec.count,
        scoring=dict(first_cut=first + 1, last_cut=last, n=scored),
        resamples=len(counts),
        samples=samples,
        windows={str(s): intervals(blocks, s) for s in WINDOWS},
        matched=matched_times(matched, counts),
    )
    if private is not None:
        plan = dict(name="extended", seed=8350, reps=32)
        src, dest = private / "routed_reference", private / "sizes"
        if any(read(d / "plan.json") != plan for d in (src, dest)) or not check_workloads(
            src / "updates.bin", dest / "updates.bin"
        ):
            raise ValueError("changed step contents")
        out["occupancy"] = occupancy(root / "sizes", dest, rec, record)
        out["workloads_match"] = True
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sha")
    p.add_argument("--pilot-only", action="store_true")
    args = p.parse_args()
    if args.pilot_only:
        rec, record, _ = validate(RESULTS, True)
        print("pilot", record["evidence"], "fixed", len(rec.forced))
    else:
        if not args.sha:
            p.error("main study requires --sha")
        data = evaluate(RESULTS, args.sha, PRIVATE)
        (RESULTS / "live_sizes.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print(data["replayed"], data["scoring"])
        for n, result in data["samples"].items():
            print(n, result["late"], result["n"], result["excess"], data["occupancy"][n])
