"""Public parameters. The challenger pins them before any nonce is released."""

from dataclasses import dataclass
from struct import pack

from ..ledger import derive

NAMES = ("bulk", "scatter", "chunk", "cover", "layers", "pages")
ROW = 36 * 4096
MAX_SLOTS = (2**32 - 1) // (36 * 32)


@dataclass(frozen=True)
class Recipe:
    pattern: str
    width: int = 16
    steps: int = 0
    lanes: int = 4224

    def __post_init__(self):
        if self.pattern not in NAMES:
            raise ValueError("unknown pattern")
        if not all(type(v) is int for v in (self.width, self.steps, self.lanes)):
            raise ValueError("noninteger geometry")
        if self.width not in (8, 16) or not 1 <= self.lanes <= 65536:
            raise ValueError("unsupported lane geometry")
        if self.pattern == "bulk":
            if self.steps or self.width != 16:
                raise ValueError("bulk covers the entire image in 2 KiB tiles")
        elif not 1 <= self.steps <= 65536:
            raise ValueError("positive bounded chain length required")
        if self.pattern == "cover" and self.width != 8:
            raise ValueError("cover takes one complete KiB per round")
        if self.pattern == "pages" and self.width != 16:
            raise ValueError("pages takes one K and one V chunk per round")

    def payload(self, slots):
        if type(slots) is not int or not 16 <= slots <= MAX_SLOTS or slots % 16:
            raise ValueError("invalid KV capacity")
        if self.pattern == "cover" and not (
            self.lanes <= slots <= min(160, self.steps) * self.lanes
        ):
            raise ValueError("cover requires one to 160 slots per lane and a complete sweep")
        if self.pattern == "layers" and not (
            self.lanes <= slots // 2 <= min(160, self.steps // 9) * self.lanes
        ):
            raise ValueError("layers needs nine complete sweeps with 1 to 160 pairs per lane")
        if self.pattern == "pages" and not (
            self.lanes <= slots // 4 <= min(160, self.steps // 9) * self.lanes
        ):
            raise ValueError("pages needs nine sweeps with 1 to 160 groups of four per lane")
        return slots * ROW if self.pattern == "bulk" else self.lanes * self.steps * self.width * 128

    def header(self, slots):
        self.payload(slots)
        return pack("<5I", NAMES.index(self.pattern), self.width, self.steps, self.lanes, slots)

    def key(self, slots, root, nonce):
        if any(type(x) is not bytes or len(x) != 32 for x in (root, nonce)):
            raise ValueError("need a checkpoint and nonce of 32 bytes each")
        return derive("arena/v1/seed", self.header(slots), root, nonce)
