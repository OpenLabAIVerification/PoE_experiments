"""Settled-state accounting for homogeneous, dense kvtrace1 schedules.

The reference layout is retained independently from the policies. A policy
that erases a future prefix hit must buy that hit back to follow the trace.
"""

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field

Writer = tuple[int, int]  # producer request and position, immutable across replays


@dataclass
class _History:
    """Distinct causal prefixes, allowing multiple physical copies of one token."""

    positions: dict[int, Counter] = field(default_factory=lambda: defaultdict(Counter))
    lengths: dict[int, int] = field(default_factory=dict)
    tokens: int = 0

    def add(self, writer: Writer):
        rid, pos = writer
        self.positions[rid][pos] += 1
        length = self.lengths.get(rid, 0)
        if pos + 1 > length:
            self.lengths[rid] = pos + 1
            self.tokens += pos + 1 - length

    def discard(self, writer: Writer):
        rid, pos = writer
        counts = self.positions[rid]
        counts[pos] -= 1
        if counts[pos]:
            return
        del counts[pos]
        if self.lengths[rid] == pos + 1:
            if counts:
                self.lengths[rid] = max(counts) + 1
                self.tokens -= pos + 1 - self.lengths[rid]
            else:
                self.tokens -= self.lengths.pop(rid)
                del self.positions[rid]


@dataclass
class _Policy:
    name: str
    # Insertion order is deadline order for a constant TTL.
    stale: OrderedDict = field(default_factory=OrderedDict)
    history: _History = field(default_factory=_History)
    peak: Counter = field(default_factory=Counter)
    integral: Counter = field(default_factory=Counter)
    final: dict = field(default_factory=dict)
    refill: int = 0
    refill_while_bound: int = 0
    recover: int = 0
    burst: int = 0
    burst_time: int = -1
    max_burst: int = 0

    def retire(self, slot, writer, now):
        self.stale[slot] = (now, writer)
        self.history.add(writer)

    def forget(self, slot):
        entry = self.stale.pop(slot, None)
        if entry is not None:
            self.history.discard(entry[1])
        return entry is not None

    def charge(self, now, refill=0, recover=0):
        self.refill += refill
        self.recover += recover
        if now != self.burst_time:
            self.burst_time = now
            self.burst = 0
        self.burst += refill + recover
        self.max_burst = max(self.max_burst, self.burst)

    def sample(self, dt, capacity, active, live_history):
        slack = capacity - active - len(self.stale)
        # Shared prefixes still require the *producer's* transcript. Only
        # charge the part of its stale history beyond that live prefix.
        overlap = (
            sum(
                min(length, self.history.lengths.get(rid, 0))
                for rid, length in live_history.lengths.items()
            )
            if self.stale
            else 0
        )
        self.final = dict(
            active=active,
            stale=len(self.stale),
            filler=0 if self.name == "ordinary" else slack,
            unexplained=slack if self.name == "ordinary" else 0,
            stale_producers=len(self.history.lengths),
            stale_prefix_tokens=self.history.tokens,
            extra_prefix_tokens=self.history.tokens - overlap,
        )
        for key, value in self.final.items():
            self.integral[key] += value * dt
            self.peak[key] = max(value, self.peak[key])

    def report(self, scale, capacity):
        keys = ("active", "stale", "filler", "unexplained")

        def sizes(row):
            return {k: scale * row[k] for k in keys}

        return {
            "byte_us": sizes(self.integral),
            "peak_bytes": sizes(self.peak),
            "final_bytes": sizes(self.final),
            "history": {
                key: {
                    "peak": self.peak[key],
                    "integral_us": self.integral[key],
                    "final": self.final[key],
                }
                for key in ("stale_producers", "stale_prefix_tokens", "extra_prefix_tokens")
            },
            "initial_fill_bytes": 0 if self.name == "ordinary" else scale * capacity,
            "refill_bytes": scale * self.refill,
            "refill_while_bound_bytes": scale * self.refill_while_bound,
            "recover_prefix_bytes": scale * self.recover,
            "extra_write_bytes": scale * (self.refill + self.recover),
            "max_extra_bytes_at_one_timestamp": scale * self.max_burst,
        }


def analyze(header, events, ttl_us=1_000_000, tail_us=0):
    """Stream ordered kvtrace1 events, returning a JSON-serializable comparison.

    Assumes a validated placement trace and immutable request token histories.
    Time starts at zero and ends tail_us after the last settled event.
    """
    if header["format"] != "kvtrace1" or ttl_us <= 0 or tail_us < 0:
        raise ValueError("Expected kvtrace1, positive ttl_us and nonnegative tail_us")
    blocks, size = header["blocks"], header["block_size"]
    capacity = blocks * size
    scale = 2 * header["layers"] * header["kv_heads"] * header["head_dim"] * header["element_bytes"]
    if min(blocks, size, scale) <= 0:
        raise ValueError("Pool geometry must be positive")
    policies = {name: _Policy(name) for name in ("ordinary", "retain", "reset", "ttl")}
    retain, reset, ttl = policies["retain"], policies["reset"], policies["ttl"]
    bindings = {}
    refs = [set() for _ in range(blocks)]
    ends = {}
    live = [0] * blocks  # active prefix length per physical block
    writers = [None] * capacity
    live_history = _History()
    now = active = steps = new = restored = cleared = 0
    hit = shared = whole_reset = 0

    def advance(end):
        nonlocal now
        for pol in policies.values():
            pol.sample(end - now, capacity, active, live_history)
        now = end

    def expire(end):
        # Split intervals at deadlines even if no engine step took place.
        while ttl.stale:
            slot = next(iter(ttl.stale))
            due = ttl.stale[slot][0] + ttl_us
            if due > end:
                break
            if due > now:
                advance(due)
            ttl.forget(slot)
            ttl.charge(due, refill=1)
            if refs[slot // size]:
                ttl.refill_while_bound += 1

    for event in events:
        steps += 1
        t = event["us"]
        if event["step"] != steps or t < now:
            raise ValueError("Steps must be consecutive and timestamps nondecreasing")
        expire(t)
        advance(t)
        clear = set(event["clear"])
        for rid in event["release"]:
            ends.pop(rid)
            for block in bindings.pop(rid):
                refs[block].remove(rid)
                if refs[block]:
                    continue
                count = live[block]
                if block not in clear and count:
                    # Only written slots need a reset. Also price block-granular stores.
                    reset.charge(now, refill=count)
                    whole_reset += size
                for slot in range(block * size, block * size + count):
                    writer = writers[slot]
                    live_history.discard(writer)
                    if block not in clear:
                        retain.retire(slot, writer, now)
                        ttl.retire(slot, writer, now)
                active -= count
                live[block] = 0

        # A first write at nonzero offset or a shared binding makes an
        # existing prefix live. A reservation alone does not.
        changes = sorted(event["restore"] + event["write"])
        hits = {}
        for rid, start, *_ in changes:
            if ends.get(rid, 0) == 0:
                hits.setdefault(rid, start)
        for rid, logical, block in event["bind"]:
            mapping = bindings.setdefault(rid, [])
            if logical != len(mapping) or not 0 <= block < blocks:
                raise ValueError("Invalid binding")
            mapping.append(block)
            ends.setdefault(rid, 0)
            refs[block].add(rid)
            if len(refs[block]) > 1:
                shared += size
                for holder in refs[block]:
                    hits[holder] = max(hits.get(holder, 0), (logical + 1) * size)
        for rid, target in hits.items():
            if target <= ends[rid]:
                continue
            if target % size or ends[rid] % size:
                raise ValueError("Only full, read-only prefix blocks may be reused")
            for logical in range(ends[rid] // size, target // size):
                block = bindings[rid][logical]
                if live[block] == size:
                    continue
                if block in clear or live[block]:
                    raise ValueError("Cannot reuse a cleared or partial prefix block")
                for slot in range(block * size, (block + 1) * size):
                    writer = writers[slot]
                    if writer is None or writer[1] != logical * size + slot % size:
                        raise ValueError("Cached prefix lacks a previous writer at this position")
                    live_history.add(writer)
                    retain.forget(slot)
                    if not ttl.forget(slot):
                        ttl.charge(now, recover=1)
                reset.charge(now, recover=size)
                hit += size
                live[block] = size
                active += size
            ends[rid] = target

        for block in event["clear"]:
            if not 0 <= block < blocks or live[block]:
                raise ValueError("Invalid clear of an active or nonexistent block")
            for slot in range(block * size, (block + 1) * size):
                writers[slot] = None
                ttl.forget(slot)
                retain.forget(slot)
            cleared += size

        for rid, start, count, *source in changes:
            if source:
                restored += count
            else:
                new += count
            if start != ends[rid]:
                raise ValueError("Changes must append contiguously to the request")
            for pos in range(start, start + count):
                logical, offset = divmod(pos, size)
                block = bindings[rid][logical]
                if len(refs[block]) != 1 or offset != live[block]:
                    raise ValueError("Write to a shared block or gap in active token positions")
                slot = block * size + offset
                active += 1
                live[block] += 1
                ttl.forget(slot)
                retain.forget(slot)
                writers[slot] = (rid, pos)
                live_history.add(writers[slot])
            ends[rid] += count

    end = now + tail_us
    expire(end)
    advance(end)
    return {
        "geometry": header,
        "steps": steps,
        "duration_us": now,
        "tail_us": tail_us,
        "ttl_us": ttl_us,
        "slot_bytes": scale,
        "pool_bytes": scale * capacity,
        "new_kv_write_bytes": new * scale,
        "restore_bytes": restored * scale,
        "explicit_clear_bytes": cleared * scale,
        "idle_prefix_hit_bytes": hit * scale,
        "shared_prefix_bind_bytes": shared * scale,
        "reset_if_whole_block_refill_bytes": whole_reset * scale,
        "policies": {name: pol.report(scale, capacity) for name, pol in policies.items()},
    }
