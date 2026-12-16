"""Private state and public roots. Only settled, homogeneous placements are accepted."""

import functools
import struct
from dataclasses import dataclass

import msgspec
import numpy as np
from blake3 import blake3

from kvproof.ledger import derive, encode

from .rows import OUT

# Entries are little-endian. The last writer survives a release. Active
# membership is recovered from the authenticated request maps and lengths.
ENTRY = np.dtype(
    [(k, "<u4") for k in ("slot", "step", "rid", "pos", "token", "r0", "r1", "r2")]
    + [("kv", "V32")]
)
NULL = (1 << 32) - 1
ZERO = bytes(32)
SER = msgspec.json.Encoder(order="sorted").encode


@functools.cache
def tag(name):
    return blake3(b"q32/v1/" + name.encode("ascii")).digest()


def fixed(domain, *words):
    if any(not isinstance(w, bytes) or len(w) != 32 for w in words):
        raise ValueError(f"{domain}: expected 32-byte fields")
    return blake3(b"".join(words), key=tag(domain)).digest()


def init_table(hashes):
    if (
        hashes.dtype != np.dtype("V32")
        or hashes.ndim != 1
        or not 0 < len(hashes) < NULL
        or len(hashes) % 16
    ):
        raise ValueError("directory geometry")
    a = np.zeros(len(hashes), dtype=ENTRY)
    a["slot"] = np.arange(len(a), dtype="<u4")
    a["kv"] = hashes
    return a


def digest_directory(table, blind):
    return blake3(table.view(np.uint8), key=derive("q32/v1/directory", blind)).digest()


def scope(profile, image, blind, request_commit, window):
    meta = dict(
        format="hbm32-window-v1",
        profile=profile,
        image=image,
        window=window,
        plan=request_commit.hex(),
    )
    public = blake3(encode(meta)).digest()
    return meta, fixed("setup", public, blind)


def setup(profile, image, blind, requests, window):
    plan = blake3(SER([q.public() for q in requests]), key=derive("q32/v1/plan", blind)).digest()
    return scope(profile, image, blind, plan, window)


def entries(event, batch):
    n = len(batch)
    if batch.dtype != OUT or n != sum(w[2] for w in event["write"]):
        raise ValueError("wrong write count")
    result = np.zeros(max(16, (n + 15) // 16 * 16), dtype=ENTRY)
    result["slot"][n:] = NULL
    result["slot"][:n] = batch["slot"]
    result["step"][:n] = event["step"]
    result["token"][:n] = batch["token"]
    result["kv"][:n] = batch["kv"]
    if n:
        if n == len(event["write"]):
            result["rid"][:n] = [r for r, _, _ in event["write"]]
            result["pos"][:n] = [p for _, p, _ in event["write"]]
        else:
            i = 0
            for r, p, count in event["write"]:
                result["rid"][i : i + count] = r
                result["pos"][i : i + count] = np.arange(p, p + count, dtype="<u4")
                i += count
    return result


def event_meta(event, accepted, batch, key):
    msg = SER([event, accepted])
    # Explicit length prevents any JSON/binary boundary ambiguity.
    return blake3(struct.pack("<Q", len(msg)) + msg + batch["hidden"].tobytes(), key=key).digest()


@dataclass
class Active:
    blocks: list
    computed: int
    tokens: list
    goal: int

    def snapshot(self):
        return [self.blocks, self.computed, self.tokens, self.goal]


class Session:
    """Bounded online state. A separate transcript checker validates prefix semantics offline."""

    def __init__(
        self,
        metadata,
        blind,
        requests,
        table,
        *,
        previous=ZERO,
        step=0,
        active=None,
        on_commit=None,
    ):
        if len(blind) != 32 or table.dtype != ENTRY or len(table) != metadata["image"]["slots"]:
            raise ValueError("wrong profile for directory")
        if not np.array_equal(table["slot"], np.arange(len(table))):
            raise ValueError("directory not in physical order")
        if not 0 <= step < NULL or not 1 <= metadata["window"] < NULL or step % metadata["window"]:
            raise ValueError("window boundary")
        if np.any(table["step"] > step) or any(np.any(table[k]) for k in ("r0", "r1", "r2")):
            raise ValueError("directory metadata")
        self.table = table
        self.meta = metadata
        self.blind = blind
        self.setup = fixed("setup", blake3(encode(metadata)).digest(), blind)
        self.batch_key = derive("q32/v1/entries", blind)
        self.context_key = derive("q32/v1/context", blind)
        self.meta_key = derive("q32/v1/meta", blind)
        self.requests = {r.rid: r for r in requests}
        if len(self.requests) != len(requests):
            raise ValueError("duplicate request")
        self.active = {r: Active(*d) for r, d in (active or [])}
        self.step = step
        self.on_commit = on_commit
        self.root = previous
        self.boundary()

    def context(self):
        return [self.step, [[r, self.active[r].snapshot()] for r in sorted(self.active)]]

    def boundary(self):
        self.previous = self.root
        self.directory = digest_directory(self.table, self.blind)
        self.state = blake3(SER(self.context()), key=self.context_key).digest()
        self.root = fixed(
            "boundary", self.setup, self.previous, self.directory, self.state, self.blind
        )
        return self.root

    def _apply(self, event, accepted, batch):
        if event["step"] != self.step + 1 or event["step"] >= NULL:
            raise ValueError("out-of-order state transition")
        if (
            event["clear"]
            or event["restore"]
            or event.keys() != {"step", "us", "release", "bind", "clear", "restore", "write"}
        ):
            raise ValueError("unsupported implicit write or transfer")
        for r in event["release"]:
            del self.active[r]
        for r, logical, block in event["bind"]:
            if r not in self.active:
                req = self.requests[r]
                self.active[r] = Active([], 0, list(req.prompt), len(req.prompt) + req.limit)
            a = self.active[r]
            if logical != len(a.blocks) or not 0 <= block < len(self.table) // 16:
                raise ValueError("invalid binding")
            a.blocks.append(block)
        expected = []
        tokens = []
        due = set()
        for r, pos, n in event["write"]:
            a = self.active[r]
            if (
                n < 1
                or pos < a.computed
                or pos + n > len(a.tokens)
                or (
                    pos != a.computed
                    and (not self.meta["profile"]["prefix"] or a.computed or pos % 16)
                )
            ):
                raise ValueError("invalid write positions")
            if n == 1:
                expected.append(16 * a.blocks[pos // 16] + pos % 16)
                tokens.append(a.tokens[pos])
            else:
                expected.extend(16 * a.blocks[x // 16] + x % 16 for x in range(pos, pos + n))
                tokens.extend(a.tokens[pos : pos + n])
            a.computed = pos + n
            if a.computed == len(a.tokens):
                due.add(r)
        if len(batch) != len(expected) or len(expected) != len(set(expected)):
            raise ValueError("duplicate or missing worker rows")
        if expected != batch["slot"].tolist() or tokens != batch["token"].tolist():
            raise ValueError("worker disagrees with placement or declared inputs")
        for r, token in accepted:
            if (
                r not in due
                or not 0 <= token < 151936
                or len(self.active[r].tokens) >= self.active[r].goal
            ):
                raise ValueError("unexpected accepted token")
            due.remove(r)
            self.active[r].tokens.append(token)
        if due:
            raise ValueError("missing output")
        self.step = event["step"]

    def advance(self, event, accepted, batch, *, final=False):
        # On an exception the session is terminal. Callers must never retry a nonce.
        self._apply(event, accepted, batch)
        rows = entries(event, batch)
        if len(batch):
            self.table[batch["slot"]] = rows[: len(batch)]
        batch_root = blake3(rows.view(np.uint8), key=self.batch_key).digest()
        aux = event_meta(event, accepted, batch, self.meta_key)
        prior = self.root
        self.root = fixed("step", prior, batch_root, aux, self.blind)
        if self.on_commit is not None:
            self.on_commit(self.step, prior, self.root, rows, aux)
        settled = self.root
        boundary = self.boundary() if final or self.step % self.meta["window"] == 0 else ZERO
        return settled, boundary
