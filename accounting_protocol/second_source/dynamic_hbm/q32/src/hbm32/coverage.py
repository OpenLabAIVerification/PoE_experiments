"""Private attribution oracle. Report aggregate coverage without per-request identifiers."""

from collections import Counter
from time import perf_counter

import numpy as np
from blake3 import blake3

from kvproof.ledger import derive
from kvproof.transcript import Transcript

from .image import read
from .online import load_log, request_stream
from .service import receipts
from .state import Session, init_table, setup
from .witness import Record

NS = 10**9
ROW = 1 << 18


def pad_hashes(path, blind, slots, issuer):
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    if blake3(buf, max_threads=8).hexdigest() != issuer:
        raise ValueError("unapproved initial pad")
    layers = buf[: slots * ROW].reshape(64, slots, 4096)
    key = derive("q32/v1/row", blind)
    table = np.empty(slots, dtype="V32")
    for start in range(0, slots, 64):
        block = layers[:, start : start + 64].transpose(1, 0, 2).copy()
        table[start : start + len(block)] = np.frombuffer(
            b"".join(blake3(slot, key=key).digest() for slot in block), "V32"
        )
    return table


def integrate(intervals, stop, image, capacity, *, bin_seconds=10):
    """Left-continuous inventory at settled cuts. Integer byte-time accumulation."""
    slots = image["slots"]
    weights = image["big"] + image["small"]
    extra = image["pad"]
    residual = capacity - weights - slots * ROW - extra
    if residual < 0 or image["total"] != capacity - residual:
        raise ValueError("inconsistent image geometry")
    bins = []
    total = Counter()
    maxima = Counter()
    count = 0
    elapsed = 0
    updates = 0
    first = None
    for start, end, active, stale, never, dup, busy, changed, overwritten in intervals:
        if start >= stop:
            break
        if (
            start != elapsed
            or min(active, stale, never, dup) < 0
            or active + stale + never != slots
        ):
            raise ValueError("invalid partition")
        end = min(end, stop)
        d = end - start
        if d < 0:
            raise ValueError("bad interval")
        if first is None and never <= 16:
            first = start / NS
        counts = dict(
            active=active * ROW,
            stale=stale * ROW,
            initial=never * ROW,
            pad=extra,
            other=residual,
            weights=weights,
        )
        if sum(counts.values()) != capacity:
            raise ValueError("overlap")
        # A writer may have been in flight only after all blocking questions
        # at this cut ended. Charge the whole next batch throughout that gap.
        t = max(0, end - max(start, busy))
        counts["duplicate_rows_bytes"] = dup * ROW
        for k, v in counts.items():
            total[k] += v * d
            maxima[k] = max(maxima[k], v)
        total["potentially_inflight"] += changed * ROW * t
        total["inflight_prior_kv"] += overwritten * ROW * t
        maxima["potentially_inflight"] = max(
            maxima["potentially_inflight"], changed * ROW if t else 0
        )
        if start + d == intervals[count][1]:
            updates += changed
        u = start
        while u < end:
            index = u // (bin_seconds * NS)
            if index == len(bins):
                bins.append(Counter())
            n = min(end, (index + 1) * bin_seconds * NS) - u
            for k in ("active", "stale", "initial", "duplicate_rows_bytes"):
                bins[index][k] += counts[k] * n
            bins[index]["ns"] += n
            u += n
        elapsed = end
        count += 1
    if elapsed != stop or not stop:
        raise ValueError("insufficient duration")
    avg = {k: v / stop for k, v in total.items()}
    avg["real_kv"] = avg["active"] + avg["stale"]
    avg["real_excluding_transitions"] = avg["real_kv"] - avg["inflight_prior_kv"]
    avg["prescribed"] = capacity - residual - weights
    avg["prescribed_excluding_transitions"] = avg["prescribed"] - avg["potentially_inflight"]
    avg["other_including_transitions"] = residual + avg["potentially_inflight"]
    non_weight = capacity - weights
    binned = [
        {k: v / b["ns"] for k, v in b.items() if k != "ns"} | dict(seconds=b["ns"] / NS)
        for b in bins
    ]
    return dict(
        duration_s=stop / NS,
        cuts=count,
        completed_writes=updates,
        capacity=capacity,
        nonweight=non_weight,
        mean_bytes=avg,
        max_bytes=dict(maxima),
        fraction_of_nonweight={k: n / non_weight for k, n in avg.items() if k != "weights"},
        first_at_most_one_block_initial_s=first,
        bin_seconds=bin_seconds,
        series=binned,
    )


def inspect(public, private, seconds=None, *, corpus=None):
    start = perf_counter()
    meta = read(public / "metadata.json")
    run = read(public / "record.json")
    evidence = run["evidence"]
    plan = read(private / "plan.json")
    req = request_stream(**plan)
    image = meta["image"]
    slots = image["slots"]
    blind = (private / "blind.bin").read_bytes()
    declared, root = setup(meta["profile"], image, blind, req, meta["window"])
    if declared != meta or slots != 16 * meta["profile"]["blocks"]:
        raise ValueError("undeclared plan")
    if corpus is None:
        corpus = private.parent / "corpus.bin"
    table = init_table(pad_hashes(corpus, blind, slots, image["issuer"]))
    state = Session(meta, blind, req, table)
    record = Record(public / "witness.jsonl")
    record.check(0, root, state.root)
    reference = Transcript(
        dict(
            format="kvtrace1",
            blocks=slots // 16,
            block_size=16,
            layers=64,
            kv_heads=8,
            head_dim=128,
            element_bytes=2,
        ),
        [r.public() for r in req],
    )
    log = load_log(private / "updates.bin")
    lengths = Counter()
    usage = Counter()
    active = stale = dup = 0
    never = slots
    steps = 0
    t0 = record.cuts[0]["received_ns"]
    freeze_time = 0
    intervals = []
    for i, cut in enumerate(record.cuts[1:], 1):
        previous = record.cuts[i - 1]
        event, accepted, writes = next(log)
        if event["step"] != i or not writes.size and not cut["last"]:
            raise ValueError("unmatched or empty event")
        last = max(
            [previous["received_ns"]] + [r["done_ns"] for r in record.receipts.get(i - 1, [])]
        )
        freeze_time += last - previous["received_ns"]
        # Never charge stale bytes twice after an allocator rebind.
        prev = table[writes["slot"]]
        replaced = prev["step"] != 0
        old = int(np.count_nonzero(replaced))
        intervals.append(
            (
                previous["received_ns"] - t0,
                cut["received_ns"] - t0,
                active,
                stale,
                never,
                dup,
                last - t0,
                len(writes),
                old,
            )
        )
        for h in prev["kv"][replaced].tolist():
            lengths[h] -= 1
            if lengths[h] <= 0:
                del lengths[h]
        lengths.update(writes["kv"].tolist())
        never -= len(writes) - old
        reference.apply(event, accepted)
        settled, boundary = state.advance(event, accepted, writes, final=cut["last"])
        record.check(i, settled, boundary)
        # These synthetic workloads have no shared live prefixes, including
        # when caching is enabled. Fail if that assumption ever changes.
        active = sum(r.computed for r in state.active.values())
        stale = slots - never - active
        dup = slots - never - len(lengths)
        if (
            active != np.count_nonzero(reference.replay.active)
            or stale < 0
            or dup < 0
            or active + stale + never != slots
        ):
            raise ValueError("liveness mismatch")
        if boundary != bytes(32):
            # A second, independently maintained physical last-writer table.
            mask = table["step"] != 0
            owners = reference.replay.owners
            if (
                np.count_nonzero(mask) != slots - never
                or not np.array_equal(table["step"], owners[:, 0])
                or not np.array_equal(table["rid"][mask], owners[mask, 1])
                or not np.array_equal(table["pos"][mask], owners[mask, 2])
            ):
                raise ValueError("incorrect writer or release history")
            usage["boundaries"] += 1
        usage.update(
            writes=len(writes),
            overwrites=old,
            outputs=len(accepted),
            releases=len(event["release"]),
            bindings=len(event["bind"]),
        )
        steps += 1
        if i % 10000 == 0:
            print("audited", i, round(perf_counter() - start, 1))
    reference.finish()
    if (
        next(log, None) is not None
        or state.active
        or steps != evidence["steps"]
        or usage["outputs"] != run["run"]["outputs"]
        or usage["writes"] != evidence["writes"]
        or state.root.hex() != evidence["terminal"]
        or record.count != evidence["answers"]
        or record.digest != evidence["receipt"]
    ):
        raise ValueError("terminal evidence")
    capacity = run["series"][-1]["capacity"]
    nvml = run["series"][-1]["nvml_total"]
    if capacity - run["cuda_gap"] != image["total"] or nvml - run["nvml_gap"] != image["total"]:
        raise ValueError("wrong denominator")
    duration = record.cuts[-1]["received_ns"] - t0
    timed = read(public / "service_times.json")
    horizons = {"full": duration}
    if seconds is not None:
        horizons["evaluation"] = int(seconds * NS)
    windows = {}
    for name, length in horizons.items():
        data = integrate(intervals, length, image, capacity)
        data["receipts"] = receipts(record, timed, t0 + length)
        data["nvml_nonweight"] = data["nonweight"] + nvml - capacity
        data["nvml_real_fraction"] = data["mean_bytes"]["real_kv"] / data["nvml_nonweight"]
        data["nvml_gap"] = nvml - image["total"]
        windows[name] = data
    return dict(
        evidence=evidence,
        private_transition_log_bytes=(private / "updates.bin").stat().st_size,
        public_receipt_bytes=record.path.stat().st_size,
        steps=steps,
        usage=dict(usage),
        weights=image["big"] + image["small"],
        windows=windows,
        paused_ns=freeze_time,
        audit_s=perf_counter() - start,
    )
