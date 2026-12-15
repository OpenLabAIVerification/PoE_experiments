"""Independent, metadata-only CPU replay of settled kvtrace1 and kvtrace2 events.

Same-step prefix sharing: vLLM hashes a block when it allocates it (kv_cache_manager.allocate_slots caches blocks
up to num_computed + num_new tokens), so a request scheduled later in the same step can take a prefix hit on a block
that its one writer fills in that step. A shared block that is not complete before the step is accepted if exactly
one holder writes it in this step, every other holder bound it in this step and does not write it, and the writer
completes it; the writer may write it although it is shared; prefix checks run after all writes of the step.
Test: scripts/replay_test.py.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable

import numpy as np


class TraceError(ValueError):
    """The input is malformed or outside the supported replay profile."""


_HEADER = {"format", "blocks", "block_size", "layers", "kv_heads", "head_dim", "element_bytes"}
_EVENT = {"step", "us", "release", "bind", "clear", "restore", "write"}
_OFFLOAD_EVENT = _EVENT | {"load", "store"}
_MAX = (1 << 63) - 1


def _integer(value: int, field: str, minimum: int = 0) -> int:
    if type(value) is not int or not minimum <= value <= _MAX:
        raise TraceError(f"invalid {field}, expected an integer in [{minimum}, {_MAX}]")
    return value


def _entries(event: dict, name: str, width: int):
    rows = event[name]
    if not isinstance(rows, list):
        raise TraceError(f"{name} must be a list")
    for row in rows:
        if width == 1:
            yield _integer(row, name)
        else:
            if not isinstance(row, list) or len(row) != width:
                raise TraceError(f"{name} entries must be lists of {width} integers")
            for value in row:
                _integer(value, name)
            if name in ("bind", "restore", "write") and not row[0]:
                raise TraceError(f"{name} requires a positive request id")
            yield row


class _WriteLog:
    """Ordered ranges for one request. Keep long decode runs in packed storage."""

    __slots__ = ("steps", "starts", "stops")

    def __init__(self):
        self.steps = array("q")
        self.starts = array("q")
        self.stops = array("q")

    def add(self, step: int, start: int, stop: int) -> None:
        if self.steps and self.steps[-1] == step and self.stops[-1] == start:
            self.stops[-1] = stop
            return
        self.steps.append(step)
        self.starts.append(start)
        self.stops.append(stop)

    def covers(self, source: int, start: int, stop: int) -> bool:
        # A step can have disjoint writes separated by restored ranges.
        lo = bisect_left(self.steps, source)
        hi = bisect_right(self.steps, source, lo)
        index = bisect_right(self.starts, start, lo, hi) - 1
        return index >= lo and self.stops[index] >= stop


class Replay:
    """Track physical last writers and liveness. See docs/replay.md for assumptions.

    The public arrays are updated in place. Copy them to keep a snapshot.
    """

    def __init__(self, header: dict):
        if not isinstance(header, dict) or header.keys() != _HEADER:
            raise TraceError("invalid KV trace header fields")
        if header["format"] not in ("kvtrace1", "kvtrace2"):
            raise TraceError("expected a kvtrace1 or kvtrace2 header")
        self._offload = header["format"] == "kvtrace2"
        for field in _HEADER - {"format"}:
            _integer(header[field], field, 1)
        self.blocks = header["blocks"]
        self.block_size = header["block_size"]
        slots = self.blocks * self.block_size
        if slots > np.iinfo(np.intp).max // 24:
            raise TraceError("owner table exceeds addressable size")
        self.owners = np.zeros((slots, 3), dtype=np.int64)
        self.owners[:, 2] = np.arange(slots, dtype=np.int64)
        self.active = np.zeros(slots, dtype=np.bool_)
        self.step = self.us = 0
        self._offsets = np.arange(self.block_size, dtype=np.int64)
        self._maps: dict[int, list[int]] = {}
        self._end: dict[int, int] = {}  # exclusive end of each resident prefix
        self._started: set[int] = set()  # wrote or restored since the last release
        self._refs: dict[int, tuple[int, set[int]]] = {}  # block -> logical index, holders
        self._full = [-1] * self.blocks  # logical index of a complete cached block
        self._cpu: dict[int, tuple[int, np.ndarray]] = {}
        self._writes: dict[int, _WriteLog] = defaultdict(_WriteLog)

    @property
    def has_mappings(self) -> bool:
        """Include allocated blocks even when no token in them is live."""
        return bool(self._maps)

    def apply(
        self,
        event: dict,
        *,
        check: Callable[[dict, list[tuple[int, int, int, np.ndarray]]], None] | None = None,
    ) -> None:
        """Validate one event, then publish its effects. TraceError leaves state intact."""
        fields = _OFFLOAD_EVENT if self._offload else _EVENT
        if not isinstance(event, dict) or event.keys() != fields:
            raise TraceError("event fields do not match the trace version")
        step = _integer(event["step"], "step", 1)
        us = _integer(event["us"], "us")
        if step != self.step + 1 or us < self.us:
            raise TraceError("steps must be consecutive and time nondecreasing")
        size = self.block_size

        # Stage changed mappings only. A release followed by a bind can reuse
        # either the request id, the physical block, or both in the same step.
        removed: set[int] = set()
        vacated: set[int] = set()
        maps: dict[int, list[int]] = {}
        refs: dict[int, tuple[int, set[int]]] = {}

        def holders(block: int, logical: int) -> set[int]:
            if block not in refs:
                old_index, old_ids = self._refs.get(block, (logical, set()))
                refs[block] = (old_index, old_ids.copy())
            index, ids = refs[block]
            if index != logical:
                if ids:
                    raise TraceError("shared block has conflicting logical indices")
                refs[block] = (logical, ids)
            return ids

        for req in _entries(event, "release", 1):
            if req in removed or req not in self._maps:
                raise TraceError("duplicate or unmapped release")
            removed.add(req)
            for logical, block in enumerate(self._maps[req]):
                ids = holders(block, logical)
                ids.remove(req)
                if not ids:
                    vacated.add(block)

        # Load the previous CPU generation before binding. No data moves
        # until the entire event passes validation, including prefix checks.
        loads: dict[int, np.ndarray] = {}
        complete: dict[int, int] = {}
        if self._offload:
            for cpu, block in _entries(event, "load", 2):
                if cpu not in self._cpu:
                    raise TraceError("load from an unstored CPU block")
                if block >= self.blocks or block in loads:
                    raise TraceError("duplicate or out-of-pool load destination")
                if block in self._refs and block not in vacated:
                    raise TraceError("load would overwrite a referenced GPU block")
                complete[block], loads[block] = self._cpu[cpu]

        for req, logical, block in _entries(event, "bind", 3):
            if block >= self.blocks:
                raise TraceError("bind block outside pool")
            if req not in maps:
                maps[req] = [] if req in removed else self._maps.get(req, []).copy()
            if logical != len(maps[req]):
                raise TraceError("logical block indices must append densely")
            holders(block, logical).add(req)
            maps[req].append(block)

        cleared: set[int] = set()
        for block in _entries(event, "clear", 1):
            if block >= self.blocks or block in cleared:
                raise TraceError("duplicate or out-of-pool clear")
            if block not in vacated and self.active[block * size]:
                raise TraceError("clear discards live KV")
            if block in loads:
                raise TraceError("cannot clear a load destination")
            cleared.add(block)
            complete[block] = -1

        ranges: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        for req, start, count, source in _entries(event, "restore", 4):
            stop = start + count
            history = self._writes.get(req)
            if not count or history is None or not history.covers(source, start, stop):
                raise TraceError("restore has no matching earlier write by this request")
            ranges[req].append((start, stop, source))
        for req, start, count in _entries(event, "write", 3):
            if not count:
                raise TraceError("write count must be positive")
            ranges[req].append((start, start + count, step))

        # A shared binding is explicit evidence of a complete prefix, even
        # when one of the holders has no writes in this step. Same-step
        # sharing (see the module docstring): one writer, which completes the
        # block in this step, and sharers that all bound it in this step.
        shared: dict[int, int] = {}
        filling: dict[int, tuple[int, int]] = {}  # block -> (logical, writer)
        for block, (logical, ids) in refs.items():
            if len(ids) > 1:
                if complete.get(block, self._full[block]) != logical:
                    lo, hi = logical * size, (logical + 1) * size
                    writers = [r for r in ids if any(a < hi and lo < b for a, b, _ in ranges.get(r, ()))]
                    earlier = self._refs.get(block, (logical, set()))[1] - removed
                    if len(writers) != 1 or earlier - set(writers):
                        raise TraceError("only a complete existing prefix can be shared")
                    filling[block] = (logical, writers[0])
                for req in ids:
                    if filling.get(block, (None, None))[1] != req:
                        shared[req] = max(shared.get(req, 0), (logical + 1) * size)

        prefixes: list[tuple[int, int, int]] = []
        updates: list[tuple[int, int, int, int, int]] = []
        ends: dict[int, int] = {}
        for req in ranges.keys() | shared.keys():
            table = maps.get(req, None if req in removed else self._maps.get(req))
            if not table:
                raise TraceError("unmapped request")
            end = 0 if req in removed else self._end.get(req, 0)
            spans = sorted(ranges.get(req, ()))
            # The first nonzero offset identifies reuse of whole cached pages.
            hit = shared.get(req, 0)
            if spans and (req in removed or req not in self._started):
                hit = max(hit, spans[0][0])
            if hit > end:
                if end % size or hit % size or hit > len(table) * size:
                    raise TraceError("prefix reuse requires whole mapped blocks")
                for logical in range(end // size, hit // size):
                    prefixes.append((req, logical, table[logical]))   # checked after all writes
                end = hit
            for start, stop, source in spans:
                if start != end or stop > len(table) * size:
                    raise TraceError("range must append contiguously within mapped blocks")
                while end < stop:
                    logical, offset = divmod(end, size)
                    block = table[logical]
                    _, ids = refs[block] if block in refs else self._refs[block]
                    if len(ids) != 1 and filling.get(block, (None, None))[1] != req:
                        raise TraceError("cannot modify a shared block")
                    if block in loads:
                        raise TraceError("cannot write or restore to a load destination")
                    count = min(stop - end, size - offset)
                    complete[block] = logical if offset + count == size else -1
                    updates.append((block * size + offset, count, source, req, end))
                    end += count
            ends[req] = end
        for req, logical, block in prefixes:
            if complete.get(block, self._full[block]) != logical:
                raise TraceError("missing cached prefix")
        for block, (logical, _) in filling.items():
            if complete.get(block) != logical:
                raise TraceError("only a complete existing prefix can be shared")

        stores: dict[int, int] = {}
        if self._offload:
            for block, cpu in _entries(event, "store", 2):
                if block >= self.blocks or cpu in stores:
                    raise TraceError("out-of-pool store source or duplicate CPU destination")
                if complete.get(block, self._full[block]) < 0:
                    raise TraceError("store requires a complete GPU block")
                stores[cpu] = block

        if check is not None:
            hits = []
            for req, logical, block in prefixes:
                rows = (
                    loads[block]
                    if block in loads
                    else self.owners[block * size : (block + 1) * size]
                )
                hits.append((req, logical, block, rows))
            check(event, hits)

        # No possible trace validation failure past this point. Only last
        # release changes liveness. Releasing never changes the owner bytes.
        for req in removed:
            del self._maps[req]
            self._end.pop(req, None)
        self._maps.update(maps)
        self._end.update(ends)
        self._started.difference_update(removed)
        self._started.update(ranges)
        for block, ref in refs.items():
            if ref[1]:
                self._refs[block] = ref
            else:
                del self._refs[block]
        for block in vacated:
            self.active[block * size : (block + 1) * size] = False
        for block, rows in loads.items():
            self.owners[block * size : (block + 1) * size] = rows
        for block, logical in complete.items():
            self._full[block] = logical
        for block in cleared:
            slot = block * size
            rows = self.owners[slot : slot + size]
            rows[:, :2] = 0
            rows[:, 2] = slot + self._offsets
        for _, _, block in prefixes:
            self.active[block * size : (block + 1) * size] = True
        for slot, count, source, req, pos in updates:
            if source == step:
                self._writes[req].add(step, pos, pos + count)
            if count == 1:
                self.owners[slot] = (source, req, pos)
                self.active[slot] = True
            else:
                rows = self.owners[slot : slot + count]
                rows[:, 0] = source
                rows[:, 1] = req
                rows[:, 2] = pos + self._offsets[:count]
                self.active[slot : slot + count] = True
        for cpu, block in stores.items():
            rows = self.owners[block * size : (block + 1) * size]
            self._cpu[cpu] = (self._full[block], rows.copy())
        self.step, self.us = step, us
