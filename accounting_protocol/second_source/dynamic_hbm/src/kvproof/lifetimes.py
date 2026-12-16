"""Measure which individual versions were included in later live readbacks."""

from __future__ import annotations

import numpy as np

from .history import SlotAudit
from .ledger import Selector


def _partition(counts, times):
    result = {}
    for i, group in enumerate(("kv", "initial")):
        x = counts[4 * i : 4 * i + 4].tolist()
        u = times[4 * i : 4 * i + 4].tolist()
        result[group] = dict(versions=sum(x), slot_us=sum(u))
        for name, ids in (
            ("never", [0]),
            ("sparse", [1, 3]),
            ("bulk", [2, 3]),
            ("both", [3]),
            ("either", [1, 2, 3]),
        ):
            n = sum(x[j] for j in ids)
            total = sum(u[j] for j in ids)
            result[group][name] = dict(
                versions=n,
                slot_us=total,
                fraction_of_versions=n / sum(x) if sum(x) else None,
                fraction_of_time=total / sum(u) if sum(u) else None,
            )
    return result


def lifetimes(manifest, events, probes, window=1_800_000_000):
    """One generation lasts from its write until the next overwrite or horizon.

    A readback of that generation at any point marks the generation as
    observed. It does not certify continuous residency throughout the interval.
    """
    header = manifest["header"]
    if (
        header["format"] != "kvtrace1"
        or manifest["mode"] != "write"
        or manifest["padding"] != "start"
        or window < 1
    ):
        raise ValueError("use retained writes with initialized slots")
    selector = Selector.from_manifest(manifest)
    placement = SlotAudit(header)
    started = np.zeros(selector.capacity, dtype=np.int64)
    # Bits 0 and 1 mark sparse and full reads. Bit 2 marks initialization.
    marks = np.full(selector.capacity, 4, dtype=np.uint8)
    counts = np.zeros(8, dtype=np.int64)
    times = np.zeros_like(counts)
    horizon = None
    last = step = updates = 0
    receipts = iter(probes)
    probe = next(receipts, None)

    def retire(ids, tick, counts, times):
        states = marks[ids]
        counts += np.bincount(states, minlength=8)
        np.add.at(times, states, tick - started[ids])

    def summary(tick):
        n = counts.copy()
        u = times.copy()
        retire(slice(None), tick, n, u)
        report = _partition(n, u)
        if (
            report["kv"]["versions"] != updates
            or report["initial"]["versions"] != selector.capacity
            or int(u.sum()) != tick * selector.capacity
        ):
            raise ValueError("incomplete generation accounting")
        report.update(settled_us=tick, steps=step)
        return report

    for event in events:
        now = event["us"]
        if now < last or event["step"] != step + 1 or event["restore"] or event["clear"]:
            raise ValueError("unsupported event for generation statistics")
        if horizon is None and now > window:
            horizon = summary(window)
        last = now
        step += 1
        ids = placement.destinations(event)
        if ids:
            if len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= selector.capacity:
                raise ValueError("invalid generation destinations")
            ids = np.asarray(ids, dtype=np.intp)
            retire(ids, now, counts, times)
            started[ids] = now
            marks[ids] = 0
            updates += len(ids)
        if probe is not None and probe["step"] == step:
            if probe["kind"] == "sample" and probe["count"] == selector.width:
                _, sample = selector.draw(
                    bytes.fromhex(probe["root"]), bytes.fromhex(probe["nonce"])
                )
                marks[sample] |= 1
            elif probe["kind"] == "bulk" and probe["count"] == selector.capacity:
                marks |= 2
            else:
                raise ValueError("unknown query")
            probe = next(receipts, None)
    if probe is not None or not step or placement.tables:
        raise ValueError("incomplete readback history")
    complete = summary(last)
    if last == window:
        horizon = complete
    return dict(first_window=horizon, entire_run=complete)
