"""One announcement and one commit per engine step. No local prefix-cache hits."""
from dataclasses import dataclass
import struct

import blake3
import numpy as np

import engine as e
import verify as spec

# The request bound also bounds the lookback for rebuilding the starting ledger.
LIFE = {"prefill": 8, "decode": 1536}
_HEADER = struct.Struct("<6I")


@dataclass
class Step:
    t: int
    release: np.ndarray
    bind: np.ndarray
    inject: np.ndarray
    rs: np.ndarray
    rows: np.ndarray
    records: bytes = b""

    @property
    def ni(self):
        return int(self.inject[:, 2].sum()) if len(self.inject) else 0

    def announcement(self, kp, prev):
        return spec.sched_commitment(kp["keys"]["chain"], prev, self.t, 0,
            self.rows[:, 3].astype("<i8").tobytes(), self.rs.astype("<i8").tobytes(), b"")

    def commit(self, kp, prev, ledger_hash):
        d = blake3.blake3(self.records, key=kp["keys"]["dstep"]).digest()
        events = spec.events_hash(kp, dict(release=self.release, bind=self.bind, inject=self.inject))
        return spec.chain_value(kp, prev, self.t, len(self.rows), d, ledger_hash, spec.stair_hash(kp, []), events)

    def write(self, f):
        arrays = (self.release, self.bind, self.inject, self.rs, self.rows)
        f.write(_HEADER.pack(self.t, *map(len, arrays)))
        for arr in arrays:
            if len(arr):
                f.write(arr.astype("<i4", copy=False))
        f.write(self.records)
        return f.tell()

    @classmethod
    def decode(cls, t, data):
        number, *counts = _HEADER.unpack_from(data)
        widths = (1, 4, 3, 1, 4)
        offset = _HEADER.size
        if number != t or len(data) != offset + sum(w*n*4 for w, n in zip(widths, counts)) + 32*counts[-1]:
            raise ValueError(f"invalid evidence length or step at {t}")
        arrays = []
        for width, n in zip(widths, counts):
            part = np.frombuffer(data, "<i4", n * width, offset)
            arrays.append(part.reshape(n, width) if width > 1 else part)
            offset += part.nbytes
        return cls(t, *arrays, data[offset:])


class Schedule:
    """Expiry buckets implement SPEC §3.2 at slot granularity, including stale tails.

    A scheduled reset becomes inert when its slot is rewritten. A block can be
    reused immediately. Only its new writer's actual positions clear deadlines.
    """
    def __init__(self, unit, age, blocks=e.BLOCKS):
        self.life = LIFE[unit]
        self.age = age
        self.blocks = blocks
        self.tables, self.lengths, self.starts, self.buckets = {}, {}, {}, {}
        self.owner = np.full(blocks, -1, np.int32)
        self.deadline = np.zeros(blocks * e.BS, np.int32)
        self.active = self.inactive = self.reset = self.t = 0

    def make(self, ev, sessions, tokens):
        t = ev["step"]
        if t != self.t + 1 or any(ev["obs"]["hit"]) or ev["obs"]["preempted"] or ev["restore"]:
            raise ValueError("unexpected step, cache hit, preemption or restore")
        self.t = t
        for q in ev["release"]:
            blocks, n = self.tables.pop(q), self.lengths.pop(q)
            self.starts.pop(q)
            self.owner[blocks] = -1
            due = t + self.age + 1
            pos = np.arange(n, dtype=np.int32)
            stale = np.asarray(blocks, np.int32)[pos // e.BS] * e.BS + pos % e.BS
            self.buckets.setdefault(due, []).append(stale)
            self.deadline[stale] = due
            self.inactive += n
            self.active -= n
        bind = np.zeros((len(ev["bind"]), 4), dtype="<i4")
        if len(bind):
            bind[:, :3] = ev["bind"]
            for q, logical, b in ev["bind"]:
                if not 0 < b < self.blocks or self.owner[b] != -1:
                    raise ValueError("invalid physical binding")
                self.owner[b] = q
                table = self.tables.setdefault(q, [])
                if logical != len(table):
                    raise ValueError("non-consecutive logical binding")
                table.append(b)
                self.starts.setdefault(q, t)
        fills = ev["obs"]["fill"]
        writes = ev["write"]
        if len(writes) != len(self.tables):
            raise ValueError("a request was skipped")
        ni = sum(n for q, pos, n in fills)
        rows = np.empty((ni + len(tokens), 4), dtype="<i4")
        rows[ni:, 2] = tokens
        i = 0
        for q, pos, n in fills + writes:
            if (self.lengths.get(q, 0) != pos or t - self.starts[q] >= self.life or
                    n <= 0 or pos + n > e.CONTEXT):
                raise ValueError("invalid request position or lifetime")
            self.lengths[q] = pos + n
            table = self.tables[q]
            if n == 1:
                rows[i, 0] = q
                rows[i, 1] = pos
                rows[i, 3] = table[pos // e.BS] * e.BS + pos % e.BS
            else:
                p = np.arange(pos, pos+n, dtype=np.int32)
                rows[i:i+n, 0] = q
                rows[i:i+n, 1] = p
                rows[i:i+n, 3] = np.asarray(table, np.int32)[p // e.BS] * e.BS + p % e.BS
            if i < ni:
                if pos or n != sessions[q].prior:
                    raise ValueError("invalid injection")
                rows[i:i+n, 2] = sessions[q].prompt[:n]
            i += n
        if i != len(rows):
            raise ValueError("incorrect input size")
        sl = rows[:, 3]
        self.active += len(rows)
        self.inactive -= np.count_nonzero(self.deadline[sl])
        self.deadline[sl] = 0
        rs = np.empty(0, "<i4")
        if t in self.buckets:
            cand = np.concatenate(self.buckets.pop(t))
            rs = np.sort(cand[self.deadline[cand] == t])
            self.deadline[rs] = 0
            self.inactive -= len(rs)
            self.reset += len(rs)
        return Step(t, np.asarray(ev["release"], "<i4"), bind, np.asarray(fills, "<i4").reshape(-1, 3), rs, rows)
