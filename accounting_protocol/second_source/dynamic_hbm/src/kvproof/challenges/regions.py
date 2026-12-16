"""Two fixed, disjoint allocations under a single nonce and one ordered reply."""

from dataclasses import dataclass
from struct import pack

from ..ledger import derive
from .spec import Recipe


def disjoint(a, b):
    if a.device != b.device or a.stream != b.stream:
        raise ValueError("the two regions must share a device and stream")
    intervals = sorted(
        (int(addr), int(addr) + region.slots * 4096)
        for region in (a, b)
        for addr in region.input.base
    )
    if any(x[1] > y[0] for x, y in zip(intervals, intervals[1:], strict=False)):
        raise ValueError("the two regions must be disjoint")


def schedule(pattern, slots):
    if pattern == "bulk":
        return Recipe("bulk")
    if pattern == "cover":
        n = min(slots, 4224)
        return Recipe("cover", 8, (slots + n - 1) // n, n)
    for name, k in (("pages", 4), ("layers", 2)):
        if pattern == name:
            n = min(slots // k, 4224)
            return Recipe(name, 16, 9 * ((slots // k + n - 1) // n), n)
    raise ValueError("unexpected two-region profile")


@dataclass(frozen=True)
class Bundle:
    kv_slots: int
    pad_slots: int
    root: bytes

    @classmethod
    def commit(cls, kv_slots, kv_root, pad_slots, pad_digest, pad_blind):
        for slots in (kv_slots, pad_slots):
            Recipe("bulk").payload(slots)
        if any(type(x) is not bytes or len(x) != 32 for x in (kv_root, pad_digest, pad_blind)):
            raise ValueError("invalid commitment component")
        descriptor = pack("<2I", kv_slots, pad_slots)
        cap = derive("arena/v1/kv+pad", descriptor, kv_root, pad_digest, pad_blind)
        return cls(kv_slots, pad_slots, cap)

    def plan(self, pattern):
        return tuple(
            (schedule(pattern, n), n, derive("arena/v1/region", self.root, label))
            for label, n in ((b"kv", self.kv_slots), (b"pad", self.pad_slots))
        )

    def combine(self, pattern, nonce, kv, pad):
        if any(type(x) is not bytes or len(x) != 32 for x in (kv, pad, nonce)):
            raise ValueError("need exactly two complete answers and a nonce")
        headers = [r.header(n) for r, n, _ in self.plan(pattern)]
        return derive("arena/v1/kv+pad reply", self.root, *headers, nonce, kv, pad)
