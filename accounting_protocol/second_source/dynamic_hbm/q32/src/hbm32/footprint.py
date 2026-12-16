"""Private, untimed accounting of sparse addresses at one frozen image."""

from collections import Counter

import numpy as np

from .placement import PAGE


class Footprint:
    """Track coverage using the native layer-major order of 4 KiB token pieces."""

    def __init__(self, total, start, live, untouched, pages, recipe):
        self.r = recipe
        self.unit = 128 if recipe.pattern == "scatter" else 1024
        if recipe.pattern not in {"scatter", "chunk"} or total % self.unit or start % self.unit:
            raise ValueError("sparse geometry")
        self.units = total // self.unit
        self.lo = start // self.unit
        self.per_piece = 4096 // self.unit
        self.per_page = PAGE // self.unit
        self.hi = self.lo + len(pages) * self.per_page
        if (
            self.lo < 0
            or self.hi > self.units
            or not len(live)
            or len(untouched) != len(live)
            or (self.hi - self.lo) % (len(live) * self.per_piece)
            or np.any(live & untouched)
            or pages.dtype != bool
        ):
            raise ValueError("invalid KV placement")
        self.pages = pages
        self.page_num = np.cumsum(pages, dtype=np.int32) - 1
        self.seen = np.zeros(int(pages.sum()) * self.per_page, dtype=bool)
        self.live = live
        self.untouched = untouched

    def draw_units(self, sector_ids):
        r = self.r
        if sector_ids.dtype != np.uint32 or len(sector_ids) != r.volume(0) // 128:
            raise ValueError("incomplete trace")
        ids = sector_ids.reshape(r.lanes, r.steps, r.width)
        if self.unit == 128:
            return ids
        first = ids[:, :, :1]
        if np.any(first % 8) or any(np.any(ids[:, :, j : j + 1] != first + j) for j in range(1, 8)):
            raise ValueError("incomplete or misaligned 1 KiB draw")
        return first // 8

    def _count(self, ids, totals, *, accumulate):
        """Return a mask of draws intersecting selected pages in the original shape."""
        out = np.zeros(ids.shape, dtype=bool) if not accumulate else None
        totals["scope"] += ids.size
        in_kv = (ids >= self.lo) & (ids < self.hi)
        if not in_kv.any():
            return out
        offset = ids[in_kv] - self.lo
        slots = (offset // self.per_piece) % len(self.live)
        active = self.live[slots]
        initial = self.untouched[slots]
        page = offset // self.per_page
        subset = self.pages[page]
        totals.update(
            kv=offset.size,
            active=int(active.sum()),
            initial=int(initial.sum()),
            selected=int(subset.sum()),
            selected_active=int((active & subset).sum()),
            selected_initial=int((initial & subset).sum()),
        )
        if accumulate:
            # Compact bitmap holds only the displaced pieces. Nothing leaves the process.
            dest = self.page_num[page[subset]] * self.per_page + offset[subset] % self.per_page
            self.seen[dest] = True
        else:
            out[in_kv] = subset
        return out

    def add(self, sector_ids):
        """Each draw is disjoint from all other slices, permitting local deduplication."""
        ids = self.draw_units(sector_ids)
        r = self.r
        requested, distinct = Counter(), Counter()
        per_slice = []
        rounds = 0
        for sl in range(r.slices):
            u = ids[sl :: r.slices]
            if (
                u.min() < self.units * sl // r.slices
                or u.max() >= self.units * (sl + 1) // r.slices
            ):
                raise ValueError("address outside logical slice")
            hit = self._count(u, requested, accumulate=False).any(axis=2)
            per_slice.append(int(hit.any(axis=1).sum()))
            rounds += int(hit.sum())
            ordered = np.sort(u, axis=None)
            keep = np.empty(ordered.size, dtype=bool)
            keep[0] = True
            np.not_equal(ordered[:-1], ordered[1:], out=keep[1:])
            self._count(ordered[keep], distinct, accumulate=True)

        def sizes(counts):
            names = (
                "scope",
                "kv",
                "active",
                "initial",
                "selected",
                "selected_active",
                "selected_initial",
            )
            return {k: counts[k] * self.unit for k in names}

        return dict(
            requested_B=sizes(requested),
            distinct_B=sizes(distinct),
            lanes_by_slice=per_slice,
            lanes_with_hits=sum(per_slice),
            rounds_with_hits=rounds,
            selected_covered_B=int(self.seen.sum()) * self.unit,
        )
