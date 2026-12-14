"""Cross-check the layer experiment and compare both clocks with settled service."""

import argparse
import json
from collections import Counter

from hbm32.analysis import desc
from hbm32.budget import observation_fraction
from hbm32.engine import RECIPES
from hbm32.image import PRIVATE, RESULTS, read
from hbm32.intervals import at_least
from hbm32.layer_clock import ANSWER, BEGIN, CUT, LABELS, LAW, NS, PARK, LayerLog
from hbm32.layer_service import ROW
from hbm32.online import load_log, request_stream
from hbm32.witness import FRAME, Record
from outputs import scores


def traffic(record, folder, private, seconds, layer):
    count = record.count
    cuts = len(record.cuts)
    if layer:
        forwards = len(record.begins)
        # Native ready, step announcements, cut roots, park messages and digests.
        sent = 1 + forwards * BEGIN.size + cuts * CUT.size + count * (PARK.size + ANSWER.size)
        received = 2 + count * (1 + 66)
        waits = 0
    else:
        forwards = cuts - 2
        sent = cuts * FRAME.size + count * 32
        # Ready byte, one completion per cut, 1-byte recipe and 32-byte nonce.
        received = 1 + cuts + count * 33
        waits = forwards
    return dict(
        forwards=forwards,
        cuts=cuts,
        queries=count,
        ordinary_waits=waits,
        service_s=seconds,
        to_witness_B=sent,
        from_witness_B=received,
        witness_log_B=(folder / "witness.jsonl").stat().st_size,
        private_updates_B=(private / "updates.bin").stat().st_size
        if private
        else read(folder / ("record.json" if layer else "coverage.json"))[
            "private_transition_log_bytes"
        ],
        total_B_per_s=(sent + received) / seconds,
    )


def clock(data, image, layer):
    if not data:
        return None

    def times(a, b):
        values = [q[b] - q[a] for q in data]
        if min(values) < 0:
            raise ValueError("negative interval")
        return desc(values, 1e6)

    result = dict(
        count=len(data),
        wait_ms=times("scheduled_ns", "issued_ns"),
        response_ms=times("issued_ns", "done_ns"),
        end_to_end_ms=times("scheduled_ns", "done_ns"),
        gpu_ms=desc([q["gpu_ns"] for q in data], 1e6),
        outside_gpu_ms=desc([q["done_ns"] - q["issued_ns"] - q["gpu_ns"] for q in data], 1e6),
    )
    if layer:
        result.update(
            dispatch_ms=times("scheduled_ns", "requested_ns"),
            to_gate_ms=times("requested_ns", "parked_ns"),
            pause_request_to_nonce_ms=times("requested_ns", "issued_ns"),
            known_gate_to_issue_ms=times("parked_ns", "issued_ns"),
            after_park_ms=times("parked_ns", "done_ns"),
            interior=sum(0 < q["k"] < 64 for q in data),
            positions=dict(
                sorted(Counter(str(q["k"]) for q in data).items(), key=lambda x: int(x[0]))
            ),
        )
    labels = {q["label"] for q in data}
    if len(labels) == 1:
        volume = RECIPES[next(iter(labels))].volume(image)
        result["requested_bytes"] = volume
        result["median_pct_3_9_TBs"] = {
            key: 100 * volume / (3.9e9 * result[key]["median"])
            for key in ("response_ms", "end_to_end_ms", "gpu_ms")
        }
    return result


def summarize(queries, start, stop, image, *, layer):
    chosen = [q for q in queries if start <= q["scheduled_ns"] < stop]
    if not chosen or len(set(q["id"] for q in chosen)) != len(chosen):
        raise ValueError("invalid timer window")
    whole = clock(chosen, image, layer)
    groups = {
        label: clock([q for q in chosen if q["label"] == label], image, layer) for label in LABELS
    }
    if sum(g["count"] for g in groups.values() if g) != len(chosen):
        raise ValueError("missing recipe")
    fraction = sum(q["done_ns"] - q["issued_ns"] for q in chosen) / (stop - start)
    windows = {}
    arrivals = [q["scheduled_ns"] for q in chosen]
    gap = max(b - a for a, b in zip([start] + arrivals, arrivals + [stop], strict=True))
    for ms in (10, 25, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 30000, 60000, 120000):
        length = ms * 10**6
        if length >= stop - start:
            continue
        win = windows[str(ms)] = {}
        for key in ("scheduled_ns", "issued_ns", "done_ns"):
            spans = [(q["scheduled_ns"], q[key]) for q in chosen]
            win[key] = at_least((start, stop), spans, length)
            if key == "issued_ns" and win[key] != observation_fraction(
                [(a - start, b - start) for a, b in spans], stop - start, length
            ):
                raise ValueError("timer overlap calculation disagrees")
        if not 0 <= win["done_ns"] <= win["issued_ns"] <= win["scheduled_ns"] <= 1:
            raise ValueError("inverted opportunity interval")
    return dict(
        seconds=(stop - start) / NS,
        all=whole,
        recipes=groups,
        nonce_time_fraction=fraction,
        largest_gap_s=gap / NS,
        observed_windows_ms=windows,
    )


def ordinary(public=RESULTS, private=PRIVATE):
    folder = public / "extended"
    record = Record(folder / "witness.jsonl")
    run = read(folder / "record.json")
    if (
        run["evidence"]["receipt"] != record.digest
        or run["evidence"] != read(folder / "replay.json")["evidence"]
    ):
        raise ValueError("unmatched reference")
    queries = []
    timeline = (q for group in record.receipts.values() for q in group)
    for q, t in zip(timeline, read(folder / "service_times.json"), strict=True):
        if q["label"] != t["label"] or q["i"] != t["i"]:
            raise ValueError("mismatched timeline")
        if q["law"] == "random":
            queries.append({**q, "gpu_ns": t["gpu_ns"]})
    start = record.cuts[0]["received_ns"]
    if record.cuts[-1]["received_ns"] - start < 1800 * NS:
        raise ValueError("short reference")
    return dict(
        board=run["info"]["device_index"],
        receipt=record.digest,
        traffic=traffic(
            record, folder, private / "extended" if private else None, run["run"]["seconds"], False
        ),
        evaluation=summarize(
            queries,
            start,
            start + 1800 * NS,
            read(folder / "metadata.json")["image"]["total"],
            layer=False,
        ),
    )


def compare_inputs(origin, second):
    """Compare two distinct services. A run's own replay still requires exact slot IDs."""
    count = outputs = writes = 0
    identity = 0
    forward, reverse = {}, {}
    for (a, x, rows), (b, y, updates) in zip(load_log(origin), load_log(second), strict=True):
        a.pop("us")
        b.pop("us")
        # A warmup can permute the allocator's initial free list. Require a
        # single bijection across the entire run, including every later reuse.
        for (rid, pos, src), (r, p, dst) in zip(a.pop("bind"), b.pop("bind"), strict=True):
            if (
                (rid, pos) != (r, p)
                or not (0 < src < 7968 and 0 < dst < 7968)
                or forward.setdefault(src, dst) != dst
                or reverse.setdefault(dst, src) != src
            ):
                raise ValueError(f"inconsistent block assignments at {count + 1}")
        if a != b or x != y or rows["token"].tolist() != updates["token"].tolist():
            raise ValueError(f"experiment differs from reference at {count + 1}")
        for src, dst in zip(rows["slot"].tolist(), updates["slot"].tolist(), strict=True):
            if forward.get(src // 16) != dst // 16 or src % 16 != dst % 16:
                raise ValueError(f"writes use different slots at {count + 1}")
            identity += src == dst
        count += 1
        outputs += len(x)
        writes += len(rows)
    return dict(steps=count, outputs=outputs, writes=writes), dict(
        blocks=len(forward),
        same_id_blocks=sum(src == dst for src, dst in forward.items()),
        identical_slot_writes=identity,
    )


def assess(pilot=False, public=RESULTS, private=PRIVATE, *, paired=True):
    name = "layers_pilot" if pilot else "layers"
    folder, logs = public / name, private / name if private else None
    trace = LayerLog(folder / "witness.jsonl")
    run, replay = (read(folder / f) for f in ("record.json", "replay.json"))
    diag = read(folder / "diagnostic.json")
    e = run["evidence"]
    stats = run["run"]
    meta = read(folder / "metadata.json")
    image = meta["image"]
    if (
        e != replay["evidence"]
        or trace.count != e["answers"]
        or trace.digest != e["receipt"]
        or e["steps"] + 1 != len(trace.cuts)
        or trace.cuts[-1]["end"] != e["terminal"]
        or e["steps"] != stats["events"]
        or image["layer_law"] != LAW
        or run["cuda_gap"] != run["series"][-1]["capacity"] - image["total"]
        or stats["outputs"] != replay["run"]["outputs"]
        or stats["preemptions"]
        or stats["resumes"]
    ):
        raise ValueError("unconfirmed experiment")
    duration = trace.cuts[-1]["received_ns"]
    stop = duration if pilot else 1800 * NS
    if not 0 < stop <= duration or diag["stop_ns"] != stop:
        raise ValueError("incomplete evaluation")
    nonweight = run["series"][-1]["capacity"] - image["big"] - image["small"]
    fraction = diag["active_slot_ns"] * ROW / (nonweight * stop)
    writer = diag["scheduled_slot_ns"] * ROW / stop
    if not 0 <= fraction <= 1 or not 0 <= writer <= 128 * ROW:
        raise ValueError("incorrect liveness integral")
    sections = diag["splits"]
    live = [q for q in trace.queries if q["i"] != e["steps"]]
    counts = Counter()
    interior_two_sided = 0
    for q, r in zip(live, sections, strict=True):
        n, rem = divmod(r["pieces"], 64)
        if (
            r["id"] != q["id"]
            or rem
            or not 0 < n <= 128
            or r["new"] != q["k"] * n
            or r["old"] != (64 - q["k"]) * n
            or not 0 <= r["distinct_new"] <= r["new"]
            or not 0 <= r["distinct_old"] <= r["old"]
            or r["pieces"] != r["same"] + r["distinct_new"] + r["distinct_old"]
        ):
            raise ValueError("invalid layer partition")
        counts.update({k: v for k, v in r.items() if k != "id"})
        interior_two_sided += int(r["distinct_new"] > 0 and r["distinct_old"] > 0)
    if not sections or not interior_two_sided:
        raise ValueError("no mixed rows observed")
    if any(not 0 < q["gpu_ns"] <= q["done_ns"] - q["issued_ns"] for q in trace.queries):
        raise ValueError("inconsistent GPU clock")
    data = dict(
        board=run["info"]["device_index"],
        replayed_on=replay["info"]["device_index"],
        evidence=e,
        nonweight=nonweight,
        active_fraction=fraction,
        writer_bytes=writer,
        terminal_questions=trace.count - len(live),
        positions=dict(Counter(str(q["k"]) for q in live)),
        interior=sum(0 < q["k"] < 64 for q in live),
        two_sided=interior_two_sided,
        pieces=dict(counts),
        traffic=traffic(trace, folder, logs, stats["seconds"], True),
        evaluation=summarize(trace.queries, 0, stop, image["total"], layer=True),
    )
    if not pilot:
        baseline = read(public / "extended/metadata.json")
        if (
            {k: v for k, v in image.items() if k != "layer_law"} != baseline["image"]
            or meta["profile"] != baseline["profile"]
            or meta["window"] != baseline["window"]
        ):
            raise ValueError("different declared service")
        data["reference"] = ordinary(public, private)
        if private:
            data["matching_inputs"], data["block_mapping"] = compare_inputs(
                logs / "updates.bin", private / "extended/updates.bin"
            )
            if data["block_mapping"]["blocks"] != meta["profile"]["blocks"] - 1:
                raise ValueError("unmatched non-null blocks")
            if data["matching_inputs"] != dict(
                steps=e["steps"], outputs=stats["outputs"], writes=e["writes"]
            ):
                raise ValueError("different request stream")
            plan = read(logs / "plan.json")
            if plan != read(private / "extended/plan.json"):
                raise ValueError("different request plans")
            data["from_outputs"] = scores(
                request_stream(**plan),
                [r["received_ns"] for r in trace.cuts],
                (a for _, a, _ in load_log(logs / "updates.bin")),
                nonweight,
            )
            if data["from_outputs"]["after_first_until_last"] > fraction + 1e-12:
                raise ValueError("allocated less than output-supported usage")
        if paired:
            comp = read(folder / "comparison.json")
            bare = comp["bare"]
            if (
                not comp["outputs_match"]
                or comp["device"] != data["board"]
                or comp["online"] != stats
                or bare["outputs"] != stats["outputs"]
                or comp["order"] != ["online", "bare"]
                or comp["loss_pct"] != 100 * (1 - bare["seconds"] / stats["seconds"])
            ):
                raise ValueError("unpaired service rates")
            data["comparison"] = dict(
                loss_pct=comp["loss_pct"],
                initialize_s=run["initialize_s"],
                final_check_s=run["final_check_s"],
                bare_tps=bare["outputs"] / bare["seconds"],
                online_tps=stats["outputs"] / stats["seconds"],
            )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--before-bare", action="store_true")
    args = p.parse_args()
    result = assess(args.pilot, paired=not args.before_bare)
    if not args.before_bare:
        out = RESULTS / ("layers_pilot" if args.pilot else "layers") / "analysis.json"
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        result["board"], result["evidence"], result["evaluation"]["all"], result.get("comparison")
    )
