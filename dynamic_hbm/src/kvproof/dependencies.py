"""KV layer dependencies of a retrospective check under dense causal attention.

The unit is one version of a token's K and V in one layer. This counts
dependencies in the recorded forward graph. It gives no runtime bound.
"""

from array import array
from bisect import bisect_left, bisect_right

import numpy as np

from .history import SlotAudit
from .ledger import Selector
from .opening import CV_PER_ROW


def _siblings(count, ids):
    """Count omitted subtrees for the sorted unique rows of one forward."""

    def visit(start, end):
        first = start // CV_PER_ROW
        last = (end - 1) // CV_PER_ROW
        present = bisect_right(ids, last) - bisect_left(ids, first)
        if not present:
            return 1
        if present == last - first + 1:
            return 0
        middle = start + (1 << ((end - start - 1).bit_length() - 1))
        return visit(start, middle) + visit(middle, end)

    return visit(0, count * CV_PER_ROW)


def _opening_size(bits, mask, ends):
    """One 12-byte header per selected source followed by 32-byte siblings."""
    steps = siblings = start = stop = 0
    ids = []
    for row in np.flatnonzero(bits[1:] & mask).tolist():
        if row >= stop:
            if ids:
                siblings += _siblings(stop - start, ids)
                ids.clear()
            i = bisect_right(ends, row)
            start = ends[i - 1] if i else 0
            stop = ends[i]
            steps += 1
        ids.append(row - start)
    if ids:
        siblings += _siblings(stop - start, ids)
    return dict(opened_writer_steps=steps, framed_bytes=12 * steps + 32 * siblings)


def _include_prefixes(runs, direct, layers, ends, capture=None):
    """Propagate depth backwards from observed rows to their actual inputs.

    A run appends positions in order while the original bindings remain valid.
    Its inherited prefix always refers to runs started earlier. Runs may
    overlap in time but their start order is topological for these edges.
    """
    depth = np.zeros(len(direct), dtype=np.int16)
    depth[direct] = layers
    requests = set()
    touched = set()
    for rid, prefix, written in reversed(runs):
        if written[0] >= len(direct):
            continue
        ids = np.frombuffer(written, dtype=np.uintc)
        if ids[-1] >= len(direct):
            ids = ids[: ids.searchsorted(len(direct))]
        requests.add(rid)
        local = depth[ids]
        peak = int(local.max())
        if not peak:
            continue
        touched.add(rid)
        # A later position needed through layer d reads every preceding
        # position through layer d-1. Further hops within this same run can
        # only decrease d. One suffix maximum suffices for all such paths.
        if peak > 1:
            suffix = np.maximum.accumulate(local[::-1])[::-1]
            depth[ids] = np.maximum(local, suffix - 1)
            if len(prefix):
                depth[prefix] = np.maximum(depth[prefix], peak - 1)
    hist = np.bincount(depth[1:], minlength=layers + 1)
    count = len(depth) - 1
    needed = count - int(hist[0])
    units = int(hist @ np.arange(layers + 1))
    if hist[-1] != np.count_nonzero(direct) or depth[0]:
        raise ValueError("dependency accounting changed a direct observation")
    # Preserve the original batch dimensions by rounding up a needed row to
    # its complete forward. Only count real writes, excluding graph padding.
    stops = np.asarray(ends, dtype=np.int64)
    stops = stops[: stops.searchsorted(count, side="right")]
    lengths = np.diff(stops, prepend=0)
    actual = np.flatnonzero(lengths)
    first = stops[actual] - lengths[actual]
    keep = actual[np.maximum.reduceat(depth[1:], first) > 0] if count else actual
    if capture is not None:
        capture.update((keep + 1).tolist())
    return dict(
        direct_versions=int(hist[-1]),
        versions_with_dependencies=needed,
        kv_layer_positions=units,
        fraction_layer_positions=units / (layers * count) if count else None,
        versions_by_required_depth=hist.tolist(),
        requests_with_writes=len(requests),
        requests_with_dependencies=len(touched),
        nonempty_forwards=len(actual),
        forwards_with_dependencies=len(keep),
        rows_in_those_forwards=int(lengths[keep].sum()),
    )


def _trace(manifest, events, probes, rows, window):
    """Analyze an already validated append-only kvtrace1 recording.

    A generation ID is the ordinal of the write in the whole stream.
    ID zero is the initialized filler and never counts as a model input.
    """
    h = manifest["header"]
    layers, size = h["layers"], h["block_size"]
    if (
        h["format"] != "kvtrace1"
        or manifest["mode"] != "write"
        or manifest["padding"] != "start"
        or not 1 <= layers <= 32767
        or not 0 <= rows < 2**32
        or window < 1
    ):
        raise ValueError("expected retained, initialized KV and a valid layer and write count")
    sampler = Selector.from_manifest(manifest)
    alternative = (
        not sampler.sweep
        and not sampler.whole_block
        and sampler.width == size == 16
        and not manifest["probe"].get("every_bulk")
    )
    placement = SlotAudit(h)
    slots = np.zeros(sampler.capacity, dtype=np.uint32)
    marks = np.zeros(rows + 1, dtype=np.uint8)
    runs = []
    ends = []
    current = {}
    cutoff = None
    receipts = iter(probes)
    q = next(receipts, None)
    step = last = written = 0

    for e in events:
        if e["step"] != step + 1 or e["us"] < last or e["restore"] or e["clear"]:
            raise ValueError("unsupported event for dependency analysis")
        if cutoff is None and e["us"] > window:
            cutoff = marks[: written + 1].copy()
        step, last = e["step"], e["us"]
        for rid in e["release"]:
            current.pop(rid, None)
        destinations = placement.destinations(e)
        before = written
        for rid, pos, count in e["write"]:
            if rid not in current:
                # Only complete, already populated blocks can be inherited.
                pages = placement.tables[rid][: pos // size]
                prefix = slots.reshape(-1, size)[pages].reshape(-1)
                if len(prefix) != pos or (len(prefix) and not prefix.all()):
                    raise ValueError("invalid or uninitialized cached prefix")
                new = array("I")
                current[rid] = (pos, new)
                runs.append((rid, prefix, new))
            base, new = current[rid]
            if pos != base + len(new) or count < 1 or written + count > rows:
                raise ValueError("noncontiguous generation range or incorrect write count")
            if count == 1:
                new.append(written + 1)
            else:
                new.extend(range(written + 1, written + count + 1))
            written += count
        ends.append(written)
        if destinations:
            slots[destinations] = np.arange(before + 1, written + 1, dtype=np.uint32)
        if q is not None and q["step"] == step:
            if q["kind"] == "sample" and q["count"] == sampler.width:
                _, ids = sampler.draw(bytes.fromhex(q["root"]), bytes.fromhex(q["nonce"]))
                selected = slots[ids]
                marks[selected[0]] |= 1
                marks[selected[:4]] |= 2
                marks[selected] |= 4
                if alternative:
                    first = ids[0] // size * size
                    marks[slots[first : first + size]] |= 16
            elif q["kind"] == "bulk" and q["count"] == sampler.capacity:
                marks[slots] |= 8
            else:
                raise ValueError("unexpected challenge")
            q = next(receipts, None)
    if q is not None or not step or placement.tables or written != rows:
        raise ValueError("incomplete dependency history")
    if last == window:
        cutoff = marks
    marks[0] = 0
    return runs, marks, ends, layers, cutoff, alternative


def forward_plan(manifest, events, probes, rows):
    """Mark complete original forwards needed to reproduce all challenged KV."""
    runs, marks, ends, layers, _, _ = _trace(manifest, events, probes, rows, 2**63)
    plan = set()
    stats = _include_prefixes(runs, (marks & 12) != 0, layers, ends, plan)
    return plan, stats


def dependencies(manifest, events, probes, rows, window=1_800_000_000):
    """Compare sparse targets, full reads, and alternative choices of addresses."""
    runs, marks, ends, layers, cutoff, alternative = _trace(manifest, events, probes, rows, window)

    def report(bits):
        bits[0] = 0
        policies = {"first": 1, "first_four": 2, "sparse": 4, "bulk": 8, "either": 12}
        if alternative:
            policies.update(aligned=16, aligned_with_bulk=24)
        proofs = {
            name: _opening_size(bits, mask, ends)
            for name, mask in policies.items()
            if name in ("sparse", "aligned")
        }
        return {
            "versions": len(bits) - 1,
            "layers": layers,
            "openings": proofs,
            "policies": {
                name: _include_prefixes(runs, (bits & mask) != 0, layers, ends)
                for name, mask in policies.items()
            },
        }

    return dict(
        first_window=report(cutoff) if cutoff is not None else None,
        entire_run=report(marks),
    )
