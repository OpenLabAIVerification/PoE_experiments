"""Price three retention policies on the original placement and probe schedule."""

from __future__ import annotations

from collections import Counter

from .history import SlotAudit
from .ledger import Selector
from .opening import index_bytes


def retention(manifest, events, probes):
    if (
        manifest["mode"] != "write"
        or manifest["padding"] != "start"
        or manifest["header"]["format"] != "kvtrace1"
    ):
        raise ValueError("the retention model requires the startup-fill write profile")
    selector = Selector.from_manifest(manifest)
    placement = SlotAudit(manifest["header"])
    owners = [0] * selector.capacity
    sizes = [0]
    references = {}
    sampled = set()
    queries = {q["step"]: q for q in probes if q["kind"] == "sample"}
    if len(queries) != sum(q["kind"] == "sample" for q in probes):
        raise ValueError("duplicate sparse probe")
    live = deferred = archive = 0
    peak_updates = peak_live = peak_deferred = peak_transient = 0
    live_time = deferred_time = time = 0
    written = 0
    for event in events:
        step = event["step"]
        if event["clear"] or event["restore"] or step != len(sizes) or event["us"] < time:
            raise ValueError("invalid event for this model")
        dt = event["us"] - time
        live_time += dt * live
        deferred_time += dt * (live + deferred)
        time = event["us"]
        slots = placement.destinations(event)
        if len(set(slots)) != len(slots):
            raise ValueError("duplicate physical address in update")
        size = index_bytes(len(slots))
        sizes.append(size)
        written += len(slots)
        archive += size
        peak_transient = max(peak_transient, live + size)
        if slots:
            for prev, n in Counter(map(owners.__getitem__, slots)).items():
                if prev:
                    references[prev] -= n
                    if references[prev] == 0:
                        del references[prev]
                        live -= sizes[prev]
                        if prev in sampled:
                            deferred += sizes[prev]
            for slot in slots:
                owners[slot] = step
            references[step] = len(slots)
            live += size
        q = queries.pop(step, None)
        if q:
            _, ids = selector.draw(bytes.fromhex(q["root"]), bytes.fromhex(q["nonce"]))
            sampled.update(owners[i] for i in ids if owners[i])
        peak_live = max(peak_live, live)
        peak_updates = max(peak_updates, len(references))
        peak_deferred = max(peak_deferred, live + deferred)
    if queries or time <= 0 or written <= 0 or placement.tables:
        raise ValueError("unfinished trace")
    current = set(references)
    if (
        Counter(v for v in owners if v) != references
        or sum(sizes[g] for g in current) != live
        or sum(sizes[g] for g in sampled - current) != deferred
    ):
        raise ValueError("incorrect final retention counts")
    return dict(
        steps=len(sizes) - 1,
        rows=written,
        duration_us=time,
        archival_bytes=archive,
        archival_bytes_per_row=archive / written,
        archival_bytes_per_second=1e6 * archive / time,
        last_writer_peak_bytes=peak_live,
        last_writer_before_eviction_peak_bytes=peak_transient,
        last_writer_mean_bytes=live_time / time,
        last_writer_end_bytes=live,
        last_writer_peak_source_steps=peak_updates,
        sample_pinned_peak_bytes=peak_deferred,
        sample_pinned_mean_bytes=deferred_time / time,
        sample_pinned_end_bytes=live + deferred,
        sampled_steps=len(sampled),
        only_sampled_end_bytes=sum(sizes[g] for g in sampled),
    )
