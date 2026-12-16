"""Controlled off-device memory for timing tests, always at fixed virtual addresses.

Only allocations created by this object can be remapped. Do not pass an address
from vLLM or the PyTorch allocator to the VMM driver.
"""

from collections import Counter
from dataclasses import dataclass

import torch
from cuda.bindings import driver as cu

PAGE = 2 << 20


def driver(result):
    code, *rest = result
    if code != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver {code.name}: {cu.cuGetErrorString(code)[1]!r}")
    return None if not rest else (rest[0] if len(rest) == 1 else rest)


def granules(nbytes, shortfalls, layout):
    """Split at all treatment boundaries. Lower ranks move first."""
    if nbytes <= 0 or nbytes % PAGE or any(x < 0 or x > nbytes or x % PAGE for x in shortfalls):
        raise ValueError("use whole 2 MiB pages")
    levels = sorted(set(x // PAGE for x in shortfalls if x))
    end = nbytes // PAGE
    if not levels:
        return [(0, nbytes, 0)]
    changes = {}
    low = 0
    # Bit reversal would bias non-power-of-two populations. Instead assign
    # successive pages to midpoints of the largest remaining uncovered gaps.
    if layout == "dispersed":
        import heapq

        queue = [(-end, 0)]
        for rank in range(1, levels[-1] + 1):
            size, start = heapq.heappop(queue)
            stop = start - size
            mid = (start + stop) // 2
            changes[mid] = next(lev for lev in levels if lev >= rank)
            if start < mid:
                heapq.heappush(queue, (start - mid, start))
            if mid + 1 < stop:
                heapq.heappush(queue, (mid + 1 - stop, mid + 1))
    elif layout in ("tail", "front"):
        for level in levels:
            for rank in range(low, level):
                changes[rank if layout == "front" else end - rank - 1] = level
            low = level
    else:
        raise ValueError(layout)
    runs = []
    previous = changes.get(0, 0)
    start = 0
    for i in range(1, end + 1):
        v = changes.get(i, 0)
        if i == end or v != previous:
            runs.append((start * PAGE, (i - start) * PAGE, previous * PAGE))
            start, previous = i, v
    for limit in shortfalls:
        if sum(n for _, n, r in runs if 0 < r <= limit) != limit:
            raise ValueError("page schedule")
    return runs


@dataclass
class Segment:
    offset: int
    size: int
    level: int
    location: str = "local"
    handle: object | None = None


class MappedImage:
    """One linear GPU-visible range with independently located physical segments."""

    def __init__(self, nbytes, shortfalls, layout, *, allow_peer=False, peer_can_read=False):
        if torch.cuda.current_device() != 0:
            raise ValueError("use device zero within CUDA_VISIBLE_DEVICES")
        torch.cuda.current_stream()
        self.plan = granules(nbytes, shortfalls, layout)
        self.nbytes = nbytes
        self.levels = set(shortfalls) | {0}
        self.parts = [Segment(*entry) for entry in self.plan]
        self.layout = layout
        self.numa = driver(cu.cuDeviceGetAttribute(cu.CUdevice_attribute(134), 0))
        self.placements = {"local": (1, 0), "host": (3, max(self.numa, 0))}
        if allow_peer:
            if torch.cuda.device_count() < 2 or not torch.cuda.can_device_access_peer(0, 1):
                raise ValueError("no P2P GPU available")
            self.placements["peer"] = (1, 1)
        if peer_can_read and not allow_peer:
            raise ValueError("peer must be available")
        self.access = []
        for device in range(1 + int(peer_can_read)):
            d = cu.CUmemAccessDesc()
            d.location.type = cu.CUmemLocationType(1)
            d.location.id = device
            d.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            self.access.append(d)
        self.base = int(driver(cu.cuMemAddressReserve(nbytes, 0, 0, 0)))
        self.temp = None
        try:
            self.temp_bytes = (
                max(p.size for p in self.parts if p.level) if any(self.levels) else PAGE
            )
            self.temp = int(driver(cu.cuMemAddressReserve(self.temp_bytes, 0, 0, 0)))
            for p in self.parts:
                h = self._make(p.size, "local")
                self._map(self.base + p.offset, p.size, h)
                p.handle = h
            self._set(self.base, nbytes)
        except Exception:
            self.close()
            raise

    def _make(self, n, where):
        k, index = self.placements[where]
        prop = cu.CUmemAllocationProp()
        prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cu.CUmemLocationType(k)
        prop.location.id = index
        return driver(cu.cuMemCreate(n, prop, 0))

    def _map(self, base, n, h):
        driver(cu.cuMemMap(base, n, 0, h, 0))

    def _set(self, base, n):
        driver(cu.cuMemSetAccess(base, n, self.access, len(self.access)))

    def relocate(self, where, nbytes):
        """Move before issuing any nonce. Release every old backing, including peer copies."""
        if (
            where not in self.placements
            or nbytes not in self.levels
            or (where == "local") != (nbytes == 0)
        ):
            raise ValueError((where, nbytes))
        torch.cuda.synchronize()
        for p in self.parts:
            new = where if 0 < p.level <= nbytes else "local"
            if new == p.location:
                continue
            # The address in the challenged image never changes. The copy
            # through the staging VA is complete before releasing the old page.
            addr = self.base + p.offset
            h = self._make(p.size, new)
            self._map(self.temp, p.size, h)
            self._set(self.temp, p.size)
            driver(cu.cuMemcpy(self.temp, addr, p.size))
            driver(cu.cuCtxSynchronize())
            driver(cu.cuMemUnmap(self.temp, p.size))
            driver(cu.cuMemUnmap(addr, p.size))
            driver(cu.cuMemRelease(p.handle))
            p.handle = None
            self._map(addr, p.size, h)
            p.handle = h
            p.location = new
            self._set(addr, p.size)
        loc = self.inventory()
        if loc.get("host", 0) + loc.get("peer", 0) != nbytes:
            raise RuntimeError("actual displacement differs")
        return loc

    def inventory(self):
        rev = {x: y for y, x in self.placements.items()}
        counts = Counter()
        for p in self.parts:
            h = driver(cu.cuMemRetainAllocationHandle(self.base + p.offset))
            try:
                prop = driver(cu.cuMemGetAllocationPropertiesFromHandle(h))
                loc = rev[(int(prop.location.type), prop.location.id)]
                if loc != p.location:
                    raise RuntimeError("physical placement mismatch")
                counts[loc] += p.size
            finally:
                driver(cu.cuMemRelease(h))
        if sum(counts.values()) != self.nbytes:
            raise RuntimeError("incomplete accounting")
        return dict(counts)

    def close(self):
        if self.base is None:
            return
        torch.cuda.synchronize()
        for p in self.parts:
            if p.handle is not None:
                driver(cu.cuMemUnmap(self.base + p.offset, p.size))
                driver(cu.cuMemRelease(p.handle))
                p.handle = None
        if self.temp is not None:
            driver(cu.cuMemAddressFree(self.temp, self.temp_bytes))
        driver(cu.cuMemAddressFree(self.base, self.nbytes))
        self.base = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
