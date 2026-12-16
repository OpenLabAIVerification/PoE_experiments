"""Public service and timing checks for matched runs."""

import json
import math
from collections import defaultdict

import numpy as np

from .analysis import bounds, desc, resample
from .witness import Record

NS = 10**9


def receipts(record, times, stop=None):
    """Lag includes waiting for the first cut after the witness's random timer."""
    rows = [r for group in record.receipts.values() for r in group]
    groups = defaultdict(list)
    scheduled = []
    summary = {}
    start = record.cuts[0]["received_ns"]
    end = record.cuts[-1]["received_ns"] if stop is None else stop
    if len(rows) != len(times):
        raise ValueError("receipt count mismatch")
    for r, t in zip(rows, times, strict=True):
        if (
            r["i"] != t["i"]
            or r["label"] != t["label"]
            or not 0 < t["main_ns"] <= t["gpu_ns"]
            or not t["elapsed_ns"] <= r["done_ns"] - r["issued_ns"]
        ):
            raise ValueError("receipt order or time mismatch")
        if r["law"] != "random" or r["scheduled_ns"] >= end:
            continue
        scheduled.append(r["scheduled_ns"])
        groups[r["label"]].append(
            dict(
                wait=r["issued_ns"] - r["scheduled_ns"],
                until_cut=record.cuts[t["i"]]["received_ns"] - r["scheduled_ns"],
                witness=r["done_ns"] - r["issued_ns"],
                total=r["done_ns"] - r["scheduled_ns"],
                work=t["elapsed_ns"],
                gpu=t["gpu_ns"],
                main=t["main_ns"],
            )
        )
    bylaw = [q for group in groups.values() for q in group]
    for label, group in [*groups.items(), ("all", bylaw)]:
        if group:
            summary[label] = {k + "_ms": desc([r[k] for r in group], 1e6) for k in group[0]}
    if not end > start:
        raise ValueError("invalid exposure")
    gaps = np.diff([start, *scheduled, end])
    cut_times = [r["received_ns"] for r in record.cuts if r["received_ns"] <= end]
    return dict(
        duration_s=(end - start) / NS,
        random=len(scheduled),
        scheduled_hz=len(scheduled) * NS / (end - start),
        scheduled_gaps_s=desc(gaps, NS),
        cuts=len(cut_times),
        intercut_ms=desc(np.diff(cut_times), 1e6),
        random_only=summary,
        answer_fraction=sum(r["witness"] for r in bylaw) / (end - start),
    )


def read(path):
    return json.loads(path.read_bytes())


def check_log(folder, evidence, profile, *, expect_image=None):
    """Match the chronological, sealed witness record to the terminal evidence."""
    rec = Record(folder / "witness.jsonl")
    last = rec.cuts[-1]
    meta = read(folder / "metadata.json")
    if (
        rec.count != evidence["answers"]
        or last["i"] != evidence["steps"]
        or rec.digest != evidence["receipt"]
        or last["end"] != evidence["terminal"]
        or not last["last"]
        or meta["profile"] != profile
        or (expect_image is not None and meta["image"] != expect_image)
    ):
        raise ValueError(f"{folder.name} does not match the recorded run")
    if any(bool(c["end"]) != (c["last"] or c["i"] % meta["window"] == 0) for c in rec.cuts):
        raise ValueError("directory cadence")
    summary = receipts(rec, read(folder / "service_times.json"))
    return rec, summary


def pooled(a, b):
    if not len(a) or len(a) != len(b) or np.any(a <= 0) or np.any(b <= 0):
        raise ValueError("invalid paired times")
    return 100 * (1 - float(a.sum() / b.sum()))


def compare(rows, labels, time, *, bootstrap=True, unpaired_order=False):
    """Equal output within pairs. Resample paired indices within order strata."""
    base, online = labels

    def times(k):
        return np.array([v[k][time] for v in rows], dtype=float)

    a, b = times(base), times(online)
    n = len(rows)
    loss = 100 * (1 - a / b)
    columns = [
        np.array([j for j, v in enumerate(rows) if v["order"] == [k, m]], dtype=int)
        for k, m in ((base, online), (online, base))
    ]
    if (
        not n
        or (not unpaired_order and any(len(c) * 2 != n for c in columns))
        or (unpaired_order and (n != 1 or bootstrap or sum(len(c) for c in columns) != 1))
        or any(
            not r["outputs_match"]
            or r[base]["outputs"] != r[online]["outputs"]
            or not r[base]["outputs"] > 0
            for r in rows
        )
        or not np.allclose(loss, [r["loss_pct"] for r in rows], rtol=0, atol=1e-10)
    ):
        raise ValueError("unbalanced comparisons, mismatched outputs or invalid loss")
    tokens = sum(r[base]["outputs"] for r in rows)
    out = dict(
        pairs=n,
        outputs_per_arm=tokens,
        loss_pct=desc(loss),
        pooled_loss_pct=pooled(a, b),
        base_s=float(a.sum()),
        online_s=float(b.sum()),
        base_tokens_s=tokens / float(a.sum()),
        online_tokens_s=tokens / float(b.sum()),
        over_two=int((loss > 2).sum()),
        first_leg_loss_pct={
            k: pooled(a[c], b[c]) for c, k in zip(columns, labels, strict=True) if len(c)
        },
        losses=loss.tolist(),
    )
    if bootstrap:
        if n < 4:
            raise ValueError("at least two pairs per order for resampling")
        picks = np.concatenate(
            [c[resample(len(c), seed=580411 + i)] for i, c in enumerate(columns)], axis=1
        )
        out["median95_pct"] = bounds(np.median(loss[picks], axis=1))
        out["pooled95_pct"] = bounds(100 * (1 - a[picks].sum(axis=1) / b[picks].sum(axis=1)))
    return out


def regular(root, names, *, long=False, extended=False):
    if extended and not long:
        raise ValueError("high-demand comparison requires one full pair per board")
    benchmark = read(root / "extended/record.json") if extended else None
    expected = read(root / "extended/metadata.json") if extended else None
    runs = []
    rows = []
    for name in names:
        folder = root / name
        d = read(folder / "pairs.json")
        runs.append(d)
        if (
            d["quiet"]
            or d["workload"] != ("extended" if extended else "compact")
            or d["window"] != 128
            or d.get("reps", 1) != (32 if extended else 72 if long else 1)
            or (
                extended
                and (
                    d["profile"] != expected["profile"]
                    or d["image"] != expected["image"]
                    or not d["bare"]
                )
            )
            or len(d["pairs"]) != (1 if long else 12)
            or d["profile"] != runs[0]["profile"]
            or d["image"] != runs[0]["image"]
            or not math.isclose(
                d["median_loss_pct"], np.median([v["loss_pct"] for v in d["pairs"]])
            )
        ):
            raise ValueError(f"unmatched service design {name}")
        for i, v in enumerate(d["pairs"]):
            if v["pair"] != i or v["seed"] != (8350 if extended else 8123 if long else 9126 + i):
                raise ValueError("pair identity")
            rec, stat = check_log(
                folder / str(i), v["online"]["evidence"], d["profile"], expect_image=d["image"]
            )
            if rec.mode != "random" or rec.forced or stat["random"] != rec.count:
                raise ValueError("unexpected challenge law")
            if d.get("bare") and not v["online_preallocated"] > v["base_preallocated"]:
                raise ValueError("inconsistent preallocation")
            if long:
                if (
                    d["info"]["device_index"] != int(name.split("_")[-1])
                    or v["order"][0] != d["order"]
                    or v["online"]["outputs"]
                    != (benchmark["run"]["outputs"] if extended else 792650)
                    or v["online"]["evidence"]["steps"]
                    != (benchmark["evidence"]["steps"] if extended else 56286)
                    or (
                        extended
                        and v["online"]["evidence"]["writes"] != benchmark["evidence"]["writes"]
                    )
                    or stat["duration_s"] < 1800
                ):
                    raise ValueError("inconsistent crossover")
            v["timing"] = stat
            rows.append(v)
    out = compare(
        rows,
        ("base", "online"),
        "seconds",
        bootstrap=not long,
        unpaired_order=long and len(rows) == 1,
    )
    online = [v["online"] for v in rows]
    exposure = sum(v["timing"]["duration_s"] for v in rows)
    out.update(
        profile=d["profile"],
        image=d["image"],
        bare=d.get("bare", False),
        devices=[v["info"]["device_index"] for v in runs],
        answers=sum(v["evidence"]["answers"] for v in online),
        online_setup_s=desc([v["initialize_s"] for v in online]),
        base_setup_s=desc([v["base"]["initialize_s"] for v in rows]),
        answer_fraction=sum(
            v["timing"]["duration_s"] * v["timing"]["answer_fraction"] for v in rows
        )
        / exposure,
    )
    out["observed_hz"] = out["answers"] / exposure
    if out["bare"]:
        out["added_preallocated_B"] = desc(
            [r["online_preallocated"] - r["base_preallocated"] for r in rows]
        )
        # Estimate output over a fixed wall budget under proportional work.
        # Both sessions begin with an already loaded model.
        delta = out["online_setup_s"]["median"] - out["base_setup_s"]["median"]
        out["estimate_loss_1800s_pct"] = 100 * (
            1 - (1 - delta / 1800) * out["base_s"] / out["online_s"]
        )

        def total(k, post=False):
            return np.array(
                [
                    v[k]["seconds"]
                    + v[k]["initialize_s"]
                    + (v[k].get("final_check_s", 0) if post else 0)
                    for v in rows
                ]
            )

        out["including_per_leg_setup_pct"] = pooled(total("base"), total("online"))
        if long:
            out["including_final_check_pct"] = pooled(total("base"), total("online", True))
            out["timings"] = [v["timing"] for v in rows]
            out["loss_with_setup_by_board_pct"] = (
                100 * (1 - total("base") / total("online"))
            ).tolist()
    return out


def elastic(root):
    folder = root / "loan"
    recorded = read(folder / "pairs.json")
    replay = read(folder / "replay.json")
    rows = recorded["pairs"]
    out = compare(rows, ("static", "elastic"), "service_s")
    if (
        not replay["timed_replay"]
        or recorded["timed_replay"]
        or len(rows) != 6
        or replay["profile"] != recorded["profile"]
        or replay["gap"] != recorded["gap"]
    ):
        raise ValueError("bad loan comparison")
    held = elapsed = all_replies = bonus = forced = 0
    fills = []
    drops = []
    extra = 240 << 20
    for i, (r, rp) in enumerate(zip(rows, replay["pairs"], strict=True)):
        if (
            r["pair"] != i
            or rp["pair"] != i
            or rp["order"] != r["order"]
            or not rp["outputs_match"]
        ):
            raise ValueError("unmatched loan pair")
        for label in r["order"]:
            v = r[label]
            w = rp[label]
            path = folder / f"{i}_{label}"
            size = extra if label == "elastic" else 0
            rec, _ = check_log(path, v["evidence"], recorded["profile"])
            image = read(path / "metadata.json")["image"]

            def life(u):
                return [(x["first"], x["last"]) for x in u["intervals"]]

            if (
                v["evidence"] != w["evidence"]
                or life(v) != life(w)
                or v["extra"] != size
                or image["elastic_bytes"] != size
                or image["policy"] != "after-two-v1"
                or v["extended_answers"] != w["extended_answers"]
                or v["reloads"] != len(v["intervals"])
                or rec.mode != "random"
                or rec.forced != ({3: "bulk", 4: "scatter", 5: "chunk_c2"} if i == 0 else {})
            ):
                raise ValueError("mismatched allocation or replay")
            all_replies += rec.count
            prev = prev_step = ns = answers = 0
            for x in v["intervals"]:
                if not (
                    size
                    and prev
                    <= x["fill_start"]
                    < x["ready"]
                    < x["release"]
                    <= x["released"]
                    <= v["elapsed_ns"]
                    and prev_step < x["first"] <= x["last"] < v["evidence"]["steps"]
                ):
                    raise ValueError("overlapping or invalid temporary allocation")
                prev = x["released"]
                prev_step = x["last"]
                ns += x["release"] - x["ready"]
                fills.append(x["ready"] - x["fill_start"])
                drops.append(x["released"] - x["release"])
                replies = [
                    q for j, g in rec.receipts.items() if x["first"] <= j <= x["last"] for q in g
                ]
                answers += len(replies)
                forced += sum(q["law"] == "fixed" for q in replies)
            if (
                ns != v["held_ns"]
                or answers != v["extended_answers"]
                or not math.isclose(v["mean_gap"], recorded["gap"] - ns / v["elapsed_ns"] * size)
            ):
                raise ValueError("wrong dynamic exposure")
            if label == "elastic":
                held += ns
                elapsed += v["elapsed_ns"]
                bonus += answers
    out.update(
        held_fraction=held / elapsed,
        additional_mean_B=extra * held / elapsed,
        gap_mean_B=recorded["gap"] - extra * held / elapsed,
        gap_idle_B=recorded["gap"],
        gap_extended_B=recorded["gap"] - extra,
        additional_peak_B=extra,
        load_ms=desc(fills, 1e6),
        withdrawal_ms=desc(drops, 1e6),
        extended_replies=bonus,
        extended_fixed=forced,
        replayed=all_replies,
    )
    return out


def service(root, name):
    folder = root / name
    d = read(folder / "record.json")
    meta = read(folder / "metadata.json")
    r, full = check_log(folder, d["evidence"], meta["profile"])
    if r.mode != "random":
        raise ValueError("unexpected challenge law")
    times = read(folder / "service_times.json")
    start = r.cuts[0]["received_ns"]
    horizon = 1800 * NS
    if name not in ("live", "history"):
        replay = read(folder / "replay.json")
        coverage = read(folder / "coverage.json")
        if (
            d["evidence"] != replay["evidence"]
            or coverage["evidence"] != d["evidence"]
            or full != coverage["windows"]["full"]["receipts"]
        ):
            raise ValueError("different replay or inventory")
        end = start + horizon
        summary = receipts(r, times, stop=end)
        if coverage["windows"]["evaluation"]["receipts"] != summary:
            raise ValueError("different evaluation horizon")
    else:
        end = r.cuts[-1]["received_ns"]
        summary = full
    volumes = dict(
        bulk=meta["image"]["total"], scatter=4224 * 600 * 2048, chunk_c2=4224 * 600 * 1024
    )
    speeds = {}
    for label, b in volumes.items():
        stats = summary["random_only"][label]
        speeds[label] = {
            k: 100 * b / (stats[k + "_ms"]["median"] * 3.9e9) for k in ("work", "witness", "total")
        }
    # This transfer check is deliberately descriptive. No tuning on serving outcomes.
    # Work uses a local call, the same clock interval as the original calibration.
    probes = [
        (q, t)
        for q, t in zip((z for group in r.receipts.values() for z in group), times, strict=True)
        if q["scheduled_ns"] < end and q["law"] == "random"
    ]
    transfer = {}
    for trial in ("real_host", "real_peer"):
        modes = read(root / (trial + "_analysis.json"))["comparisons"]
        control = next(c["calibration"] for c in modes if c["baseline"] == "indexed")
        transfer[trial] = {}
        for label in volumes:
            vals = [t["elapsed_ns"] for q, t in probes if q["label"] == label]
            limit = control[label]["deadline_ns"]
            transfer[trial][label] = dict(
                n=len(vals), late=sum(x > limit for x in vals), limit_ns=limit
            )
    return dict(
        replies=r.count,
        forced=len(r.forced),
        answered_random=full["random"],
        evaluation=summary,
        peak_pct=speeds,
        indexed_transfer=transfer,
        reply_bytes=(folder / "witness.jsonl").stat().st_size,
        output_tokens_per_s=d["run"]["outputs"] / d["run"]["seconds"],
    )


def analyze(root, *, with_live=True, with_long=True, with_extended=True):
    out = {k: regular(root, [k]) for k in ("pairs_safe", "pairs_eager", "pairs_expanded")}
    out["loan"] = elastic(root)
    names = ["steady", "eager_steady", "expanded"]
    if with_live:
        names.extend(["live", "history"])
    if with_extended:
        names.append("extended")
    if with_long:
        names_complete = [
            f"crossover_{i}" for i in (2, 6) if (root / f"crossover_{i}" / "pairs.json").exists()
        ]
        if not names_complete:
            raise ValueError("no complete long pair")
        out["crossover"] = regular(root, names_complete, long=True)
        out["crossover"]["orders_balanced"] = len(names_complete) == 2
    out["service"] = {name: service(root, name) for name in names}
    return out
