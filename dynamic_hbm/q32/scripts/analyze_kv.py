"""Audit the live placement experiment. Only aggregate outputs are public."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from hbm32.analysis import auc, bounds, desc, resample, wilson
from hbm32.image import PRIVATE, RESULTS
from hbm32.intervals import compare_windows
from hbm32.kv_study import BLOCKS, BYTES, KV_BYTES, PAIRS, STEPS, phases
from hbm32.online import load_log
from hbm32.placement import granules
from hbm32.randomization import assignment_family
from hbm32.runner import ROW, WEIGHT_BYTES
from hbm32.service import NS, check_log, read
from hbm32.witness import Record
from transfer import calibrated

N = BLOCKS * 16
TAGS = ("local", "host")
LABELS = ("bulk", "scatter", "chunk_c2")


def contributions():
    """Bytes per physical token inside the 250 designated pages of the KV pool."""
    ns = np.zeros(64 * N, dtype=np.int64)
    for offset, n, level in granules(KV_BYTES, [BYTES], "dispersed"):
        if offset % 4096 or n % 4096:
            raise ValueError("page size")
        if level:
            ns[offset // 4096 : (offset + n) // 4096] = 4096
    w = ns.reshape(64, N).sum(axis=0)
    if w.sum() != BYTES or w.max() > ROW:
        raise ValueError("incomplete mapping")
    return w


def declared(folder, sha):
    conf = read(folder / "placements.json")
    observed = read(folder / "observed.json")
    sched = phases()
    if (
        conf["calibration"] != sha
        or conf["pilot"]
        or sorted(conf["physical_layer_order"]) != list(range(64))
        or conf["phases"] != [list(x) for x in sched]
    ):
        raise ValueError("wrong experiment")
    prev = "local"
    for r, (step, place) in zip(observed, sched, strict=True):
        expected = (
            {"local": KV_BYTES - BYTES, "host": BYTES} if place == "host" else {"local": KV_BYTES}
        )
        if (
            r["after_cut"] != step
            or r["condition"] != place
            or r["relocated"] != (prev != place)
            or r["backing"] != expected
            or not r["elapsed_ns"] > 0
            or (prev != place == "host" and r["free_before_buffer"] - r["free"] < BYTES)
        ):
            raise ValueError("inconsistent allocations")
        prev = place
    return observed


def attribute(folder, private, r, record, coverage):
    """Track only per-slot liveness and page membership. Cross-check total byte time."""
    page = contributions()
    counts = defaultdict(Counter)
    owner = {}
    seen = np.zeros(N, bool)
    present = np.zeros(N, bool)
    active = never = live = total_active = 0
    never = BYTES
    meta = read(folder / "metadata.json")["image"]
    if meta["slots"] != N or meta["kv"] != KV_BYTES:
        raise ValueError("unexpected KV")
    log = load_log(private / "updates.bin")
    for i, cut in enumerate(r.cuts[1:], 1):
        event, accepted, writes = next(log)
        if event["step"] != i:
            raise ValueError("ordered private trace")
        dt = cut["received_ns"] - r.cuts[i - 1]["received_ns"]
        phase = (i - 1) // STEPS - 1
        g = counts[phase]
        g.update(
            duration=dt,
            outputs=len(accepted),
            active=active * dt,
            never=never * dt,
            live=live * dt,
            updates=len(writes),
            steps=1,
        )
        # Backing is confirmed no later than the next committed cut. Omit
        # the whole first step of each interval, even if placement repeats.
        if (i - 1) % STEPS:
            g.update(confirmed_ns=dt, confirmed_live=live * dt, confirmed_active=active * dt)
        total_active += live * dt
        for request in event["release"]:
            slots = owner.pop(request)
            if not np.all(present[slots]):
                raise ValueError("released inactive row")
            present[slots] = False
            active -= int(page[slots].sum())
            live -= len(slots) * ROW
        slots = writes["slot"]
        if present[slots].any():
            raise ValueError("overlapping active assignment")
        present[slots] = True
        active += int(page[slots].sum())
        live += len(slots) * ROW
        never -= int(page[slots[~seen[slots]]].sum())
        seen[slots] = True
        if not (0 <= active <= live <= KV_BYTES and 0 <= never <= BYTES - active):
            raise ValueError("invalid active fraction")
        p = 0
        for request, pos, n in event["write"]:
            s = owner.setdefault(request, [])
            if len(s) != pos:
                raise ValueError("possible shared prefix")
            s.extend(slots[p : p + n].tolist())
            p += n
        if p != len(slots):
            raise ValueError("missing write")
    duration = r.cuts[-1]["received_ns"] - r.cuts[0]["received_ns"]
    if (
        owner
        or active
        or live
        or next(log, None) is not None
        or not np.isclose(
            total_active / duration,
            coverage["windows"]["full"]["mean_bytes"]["active"],
            atol=0.1,
            rtol=0,
        )
        or sum(g["outputs"] for g in counts.values()) != record["run"]["outputs"]
    ):
        raise ValueError("mismatch with independent occupancy")
    return counts


def arm(pairs, tag, denom):
    rows = [p[tag] for p in pairs]
    metrics = {
        k: np.asarray([r["counts"][k] for r in rows], dtype=float)
        for k in ("duration", "outputs", "live", "active", "never", "steps", "updates")
    }
    metrics["placement"] = np.asarray([r["observed"]["elapsed_ns"] for r in rows], dtype=float)
    a = {k: float(v.sum()) for k, v in metrics.items()}
    active = a["active"] / a["duration"]
    never = a["never"] / a["duration"]
    local_live = a["live"] / a["duration"] - (active if tag == "host" else 0)
    if a["steps"] != PAIRS * STEPS or a["placement"] >= a["duration"]:
        raise ValueError("observation")
    result = dict(
        duration_s=a["duration"] / NS,
        steps=int(a["steps"]),
        updates=int(a["updates"]),
        outputs=int(a["outputs"]),
        generated_s=NS * a["outputs"] / a["duration"],
        step_ms=a["duration"] / a["steps"] / 1e6,
        placement_s=a["placement"] / NS,
        changes=sum(r["observed"]["relocated"] for r in rows),
        generated_s_excluding_placement=NS * a["outputs"] / (a["duration"] - a["placement"]),
        active_fraction=a["live"] / a["duration"] / denom,
        local_active_fraction=local_live / denom,
        selected_mean_B=dict(active=active, initial=never, stale=BYTES - active - never),
    )
    if "confirmed_ns" in rows[0]["counts"]:
        elapsed = sum(r["counts"]["duration"] for r in rows)
        held = sum(r["counts"]["confirmed_ns"] for r in rows)
        subset_byte_time = sum(r["counts"]["confirmed_active"] for r in rows)
        live_byte_time = sum(r["counts"]["confirmed_live"] for r in rows)
        if not (
            0 < held < elapsed
            and 0 <= subset_byte_time <= held * BYTES
            and subset_byte_time <= live_byte_time
        ):
            raise ValueError("unmatched stable durations")
        result["confirmed"] = dict(
            seconds=held / NS,
            fraction_time=held / elapsed,
            active_fraction_full_denominator=live_byte_time / (elapsed * denom),
            local_active_fraction_full_denominator=(
                live_byte_time - (subset_byte_time if tag == "host" else 0)
            )
            / (elapsed * denom),
            selected_active_mean_B=subset_byte_time / held,
        )
    return metrics, result


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def estimate(pairs, denom, limits):
    if len(pairs) != PAIRS:
        raise ValueError("incomplete comparison")
    order = np.array([p["first"] for p in pairs])
    ix = [np.where(order == k)[0] for k in TAGS]
    if any(len(g) != PAIRS // 2 for g in ix):
        raise ValueError("order strata")
    picks = np.concatenate([g[resample(len(g), seed=92015 + i)] for i, g in enumerate(ix)], axis=1)
    if denom is None:
        return dict(timing=timing(pairs, picks, limits))
    result = {}
    arms = {}
    for k in TAGS:
        arms[k], result[k] = arm(pairs, k, denom)

    def rates(k):
        a = arms[k]
        totals = {name: v[picks].sum(axis=1) for name, v in a.items()}
        return [
            totals["duration"] / totals["steps"] / 1e6,
            NS * totals["outputs"] / totals["duration"],
            NS * totals["outputs"] / (totals["duration"] - totals["placement"]),
        ]

    local_rates, h = map(rates, TAGS)
    out = {"arms": result, "step_delta_ms_block95": bounds(h[0] - local_rates[0]), "timing": {}}
    for i, name in enumerate(["generated_s", "generated_s_excluding_placement"], 1):
        out[name + "_loss_pct"] = 100 * (1 - result["host"][name] / result["local"][name])
        out[name + "_loss_pct_block95"] = bounds(100 * (1 - h[i] / local_rates[i]))
    out["timing"] = timing(pairs, picks, limits)
    return out


def timing(pairs, picks, limits):
    out = {}
    for key in limits:
        deadline = limits[key]["deadline_ns"]
        d = {"deadline_ms": deadline / 1e6}
        samples = {}
        estimates = {}
        for tag in TAGS:
            group = [np.array(p[tag]["times"].get(key, []), dtype=np.int64) for p in pairs]
            n = np.array([len(v) for v in group])
            hits = np.array([(v > deadline).sum() for v in group])
            all_values = samples[tag] = np.concatenate(group)
            if not n.sum():
                raise ValueError("no measurements for " + key)
            estimates[tag] = ratio(hits[picks].sum(axis=1), n[picks].sum(axis=1))
            d[tag] = dict(
                n=int(n.sum()),
                late=int(hits.sum()),
                fraction=float(hits.sum() / n.sum()),
                wilson95=wilson(int(hits.sum()), int(n.sum())),
                time_ms=desc(all_values, 1e6),
                blocks=int((n > 0).sum()),
            )
        delta = estimates["host"] - estimates["local"]
        d.update(
            paired_delta_block95=bounds(delta[np.isfinite(delta)]),
            delta=d["host"]["fraction"] - d["local"]["fraction"],
            auc=auc(samples["host"], samples["local"]),
        )
        out[key] = d
    return out


def check_workloads(source, target):
    """Compare step contents and all generated tokens, ignoring execution time."""
    from itertools import zip_longest

    for lhs, rhs in zip_longest(load_log(source), load_log(target)):
        if lhs is None or rhs is None:
            return False
        a, u, x = lhs
        b, v, y = rhs
        if (
            a["step"] != b["step"]
            or a["write"] != b["write"]
            or a["release"] != b["release"]
            or u != v
            or len(x) != len(y)
            or not np.array_equal(x["token"], y["token"])
        ):
            return False
    return True


def remaining_ns(r, start, steps):
    """End a clock when the last cut arrives. Drop pauses following preceding cuts."""
    a = r.cuts[start]["received_ns"]
    b = r.cuts[start + steps]["received_ns"]
    pause = 0
    for i in range(start, start + steps):
        q = r.receipts.get(i)
        if q:
            end = q[-1]["done_ns"]
            if not r.cuts[i]["received_ns"] < end <= r.cuts[i + 1]["received_ns"]:
                raise ValueError("pause crossed a release")
            pause += end - r.cuts[i]["received_ns"]
    if b - a <= pause:
        raise ValueError("no serving time")
    return b - a - pause


def contrast(pairs, r, ref):
    order = np.array([p["first"] for p in pairs])
    groups = [np.where(order == k)[0] for k in TAGS]
    samples = np.concatenate(
        [g[resample(len(g), seed=92015 + i)] for i, g in enumerate(groups)], axis=1
    )
    stats = {}
    bands = {}
    for tag in TAGS:
        epochs = [p[tag]["observed"] for p in pairs]
        base = np.asarray([remaining_ns(ref, e["after_cut"], STEPS) for e in epochs], dtype=float)
        duration = np.asarray(
            [remaining_ns(r, e["after_cut"], STEPS) - e["elapsed_ns"] for e in epochs], dtype=float
        )
        if np.any(duration <= 0):
            raise ValueError("larger measured transition than observation")
        bands[tag] = duration[samples].sum(axis=1) / base[samples].sum(axis=1)
        stats[tag] = dict(
            reference_s=float(base.sum() / NS),
            treatment_s=float(duration.sum() / NS),
            time_ratio=float(duration.sum() / base.sum()),
            relative_by_block=desc(duration / base),
        )
    stats["relative_time_increase_pct"] = 100 * (
        stats["host"]["time_ratio"] / stats["local"]["time_ratio"] - 1
    )
    stats["increase_pct_block95"] = bounds(100 * (bands["host"] / bands["local"] - 1))
    return stats


def evaluate(folder, private, sha):
    root = folder.parent
    if hashlib.sha256((root / "extended_limits.json").read_bytes()).hexdigest() != sha:
        raise ValueError("calibration hash")
    limits = calibrated(root, "extended")
    if limits != read(root / "extended_limits.json"):
        raise ValueError("not original long-context p99")
    observed = declared(folder, sha)
    record = read(folder / "record.json")
    evidence = record["evidence"]
    coverage = read(folder / "coverage.json")
    profile = read(root / "extended/metadata.json")
    r, totals = check_log(folder, evidence, profile["profile"], expect_image=profile["image"])
    if (
        r.mode != "random"
        or r.forced
        or r.count != totals["random"]
        or read(folder / "replay.json")["evidence"] != evidence
        or coverage["evidence"] != evidence
        or (
            private is not None
            and read(private / "plan.json") != dict(name="extended", seed=8350, reps=32)
        )
    ):
        raise ValueError("inconsistent reference")
    counts = attribute(folder, private, r, record, coverage) if private is not None else None
    denom = record["series"][-1]["capacity"] - WEIGHT_BYTES if counts is not None else None
    times = defaultdict(lambda: defaultdict(list))
    for q, t in zip(
        (q for g in r.receipts.values() for q in g),
        read(folder / "service_times.json"),
        strict=True,
    ):
        j = (q["i"] - 1) // STEPS - 1
        clock = dict(
            work=t["elapsed_ns"],
            witness=q["done_ns"] - q["issued_ns"],
            total=q["done_ns"] - q["scheduled_ns"],
        )
        times[j]["wait"].append(q["issued_ns"] - q["scheduled_ns"])
        for name, value in clock.items():
            times[j][q["label"] + "/" + name].append(value)
    pairs = []
    for i in range(PAIRS):
        pair = dict(first=observed[2 * i]["condition"])
        for j in (2 * i, 2 * i + 1):
            o = observed[j]
            if o["after_cut"] + STEPS >= len(r.cuts):
                raise ValueError("incomplete interval")
            if counts is not None and counts[j]["steps"] != STEPS:
                raise ValueError("incomplete private step count")
            pair[o["condition"]] = dict(
                counts=counts[j] if counts is not None else None, observed=o, times=times[j]
            )
        pairs.append(pair)
    d = estimate(pairs, denom, limits["limits"])
    d["windows"] = compare_windows(r, pairs, STEPS, limits["limits"])
    if private is not None:
        d["workloads_match"] = check_workloads(
            private.parent / "extended/updates.bin", private / "updates.bin"
        )
    if d.get("workloads_match", True):
        d["same_steps"] = contrast(pairs, r, Record(root / "extended/witness.jsonl"))
    d["assignment_test"] = assignment_family(pairs, limits["limits"], LABELS)
    for k, item in d["assignment_test"].items():
        if any(abs(item[name] - d["timing"][k][name]) > 1e-12 for name in ("auc", "delta")):
            raise ValueError("disagreement on rank or late rate")
    d.update(
        pairs=PAIRS,
        calibration=sha,
        receipt=r.digest,
        all_replayed=r.count,
        scored=sum(d["timing"]["wait"][k]["n"] for k in TAGS),
        outside_pair_evaluation=dict(
            leading=len(times[-1]["wait"]),
            trailing=sum(len(g["wait"]) for j, g in times.items() if j >= 2 * PAIRS),
        ),
        logical_gap_B=record["cuda_gap"],
        host_gap_B=record["cuda_gap"] + BYTES,
    )
    if d["all_replayed"] != d["scored"] + sum(d["outside_pair_evaluation"].values()):
        raise ValueError("reply attribution")
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=RESULTS)
    p.add_argument("--private", type=Path, default=PRIVATE)
    p.add_argument("--name", default="kv_service")
    p.add_argument("--sha", required=True)
    args = p.parse_args()
    d = evaluate(args.root / args.name, args.private / args.name, args.sha)
    (args.root / "kv_study.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    print("arms", d["arms"])
    print("step delta ms", d["step_delta_ms_block95"])
    for k, s in d["timing"].items():
        print(k, [s[t]["fraction"] for t in TAGS], s["paired_delta_block95"])
