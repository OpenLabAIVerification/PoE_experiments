"""The KV age limit (SPEC 3.2) as one rule that the prover follows and the verifier recomputes from the committed
events: which slots a step resets to filler, and which it restores.

    pol = AgePolicy(nblocks, kv_age)
    resets, restores = pol.step(t, release, binds, rows)       # rows: the commit's (request, position, slot) rows

Inputs per step (commit t; one commit per engine step): the scheduler's events (release: request codes whose blocks
were freed; binds: request code, logical block, physical block, prefix-cache hit 0/1) and the rows the step writes,
in row order (a decode unit's injected prompt KV first, then the forward's). They drive src/vllm_obs/replay.py's
Replay, which knows which slots a live request holds (Replay.active: written by a live request, or reached through
a prefix-cache hit) and who wrote each slot (Replay.owners).

The rule, decided at the boundary before step t's forward, from the state after step t's events:
  - a slot is inactive from the step whose events took its last holder (its since); a slot of a block that is bound
    again keeps its since until the new holder writes it (stale tail);
  - resets: every slot that holds content, that no live request holds after step t's events, and whose since is more
    than kv_age steps back (t - since > kv_age). kv_age = 0: a slot released in step t's events stays through step
    t's forward and is reset before step t+1's;
  - restores: a prefix-cache hit in step t on a slot whose content a reset removed (and that step t does not write)
    gets that content back: (slot, commit u, row i) of the write the reset removed. vLLM still holds the block as
    cached; the content comes back from host memory (in the emulation: regenerated, a stand-in).
Content: per slot the write (commit u, row i) it holds, or none (filler: never written since setup, or reset).

For the verifier also: per request its first step and the requests whose blocks it reached through prefix-cache hits
(hit_sources), so that the replay set of a challenge (SPEC 8.2) can be closed under them.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vllm_obs.replay import Replay  # noqa: E402

BS = 16


def header(nblocks):
    """Replay's header for the emulation's KV pool (Qwen3-32B geometry, 16-token blocks)."""
    return dict(format="kvtrace1", blocks=int(nblocks), block_size=BS, layers=64, kv_heads=8, head_dim=128,
                element_bytes=2)


def ranges_of(rows):
    """A step's rows (request, position, slot) as Replay's write ranges: [request + 1, first position, count] for each
    run of rows of one request at consecutive positions, in row order."""
    out = []
    for q, p, _ in rows.tolist():
        if out and out[-1][0] == q + 1 and out[-1][1] + out[-1][2] == p:
            out[-1][2] += 1
        else:
            out.append([q + 1, p, 1])
    return out


def injected_rows(fill, binds, tables):
    """A decode unit's injected prompt KV as rows (request, position, slot): fill rows (request, first position,
    tokens); the request's block table is its earlier blocks (tables: request code -> physical blocks) and this step's
    binds for it, in logical order."""
    out = []
    for q, p0, c in np.asarray(fill).reshape(-1, 3).tolist():
        tb = list(tables.get(q + 1, [])) + [int(b) for r, lb, b, _ in sorted(np.asarray(binds).reshape(-1, 4).tolist(),
                                                                             key=lambda x: x[1]) if r == q]
        pos = np.arange(p0, p0 + c, dtype=np.int64)
        sl = np.asarray(tb, dtype=np.int64)[pos // BS] * BS + pos % BS
        out.append(np.stack([np.full(c, q, dtype=np.int64), pos, sl], 1))
    return np.concatenate(out) if out else np.zeros((0, 3), dtype=np.int64)


class AgePolicy:
    def __init__(self, nblocks, kv_age):
        self.kv_age, self.nslots = int(kv_age), int(nblocks) * BS
        self.rp = Replay(header(nblocks))
        S = self.nslots
        self.content_u = np.full(S, -1, dtype=np.int64)      # commit of the write the slot holds (-1: filler)
        self.content_i = np.full(S, -1, dtype=np.int64)      # its row in that commit
        self.reset_u = np.full(S, -1, dtype=np.int64)        # the write the slot's last reset removed
        self.reset_i = np.full(S, -1, dtype=np.int64)
        self.since = np.full(S, -1, dtype=np.int64)          # step its content became inactive (-1: held or filler)
        self.first = {}                                       # request code -> its first step (bind or write)
        self.hit_sources = {}                                 # request code -> codes whose writes it reached by a hit
        self.writer = {}                                      # commit u -> its rows' request codes
        self.t = 0
        self.stats = dict(reset_slots=0, restore_slots=0, steps_with_resets=0, steps_with_restores=0,
                          same_step_shared_slots=0)

    def tables(self):
        """request code + 1 -> its physical blocks (Replay's view; read before the step's events)."""
        return self.rp._maps

    def step(self, t, release, binds, rows):
        """Step t (= commit t): its events and rows. Returns (resets: sorted int64 slots, restores: int64 rows
        (slot, commit, row) sorted by slot)."""
        assert t == self.t + 1, "steps in order"
        self.t = t
        binds = np.asarray(binds, dtype=np.int64).reshape(-1, 4)
        rows = np.asarray(rows, dtype=np.int64).reshape(-1, 3)
        for q in np.unique(np.concatenate([binds[:, 0], rows[:, 0]])).tolist():
            self.first.setdefault(q, t)
        hits = []
        ev = dict(step=t, us=t, release=[int(r) + 1 for r in np.asarray(release).reshape(-1)],
                  bind=[[int(q) + 1, int(lb), int(b)] for q, lb, b, _ in binds.tolist()], clear=[], restore=[],
                  write=ranges_of(rows))
        act0 = self.rp.active.copy()
        self.rp.apply(ev, check=lambda _, found: hits.extend(found))
        act1 = self.rp.active
        self.since[act0 & ~act1] = t
        self.since[act1] = -1
        sl = rows[:, 2]
        sl = sl[sl >= 0]
        written = np.zeros(self.nslots, dtype=bool)
        written[sl] = True
        # restores: hit slots whose content a reset removed
        rst = []
        for req, _, block, own in hits:
            q = req - 1
            bs_ = np.arange(block * BS, block * BS + BS)
            if written[bs_].all():           # same-step sharing: another request fills the block in this step
                src = set(rows[np.isin(rows[:, 2], bs_), 0].tolist())
            else:
                src = {int(r) - 1 for s_, r, _ in own.tolist() if s_ > 0}
            self.hit_sources.setdefault(q, set()).update(src - {q})
            for s in bs_.tolist():
                if written[s]:
                    self.stats["same_step_shared_slots"] += 1
                    continue
                if self.content_u[s] < 0:
                    if self.reset_u[s] < 0:
                        raise AssertionError(f"step {t}: a prefix hit on slot {s}, which holds no write")
                    rst.append((s, int(self.reset_u[s]), int(self.reset_i[s])))
        rst = np.array(sorted(set(rst)), dtype=np.int64).reshape(-1, 3)
        if len(rst):
            self.content_u[rst[:, 0]], self.content_i[rst[:, 0]] = rst[:, 1], rst[:, 2]
            self.stats["restore_slots"] += len(rst)
            self.stats["steps_with_restores"] += 1
        # resets: content, not held after the step's events, inactive more than kv_age steps
        due = (self.content_u >= 0) & ~act1 & (self.since >= 0) & (t - self.since > self.kv_age) & ~written
        rs = np.nonzero(due)[0].astype(np.int64)
        if len(rs):
            self.reset_u[rs], self.reset_i[rs] = self.content_u[rs], self.content_i[rs]
            self.content_u[rs], self.content_i[rs] = -1, -1
            self.since[rs] = -1
            self.stats["reset_slots"] += len(rs)
            self.stats["steps_with_resets"] += 1
        # the step's writes
        ok = rows[:, 2] >= 0
        self.content_u[rows[ok, 2]] = t
        self.content_i[rows[ok, 2]] = np.nonzero(ok)[0]
        self.writer[t] = rows[:, 0].copy()
        return rs, rst

    def live(self):
        """Request codes that hold blocks now."""
        return {r - 1 for r in self.rp._maps}

    def content_writers(self, slots=None):
        """Request codes of the writes the given slots (all: None) hold."""
        u = self.content_u if slots is None else self.content_u[slots]
        i = self.content_i if slots is None else self.content_i[slots]
        out = set()
        for uu in np.unique(u[u >= 0]).tolist():
            out.update(np.unique(self.writer[uu][i[u == uu]]).tolist())
        return out

    def replay_set(self, extra=()):
        """SPEC 8.2: the requests whose writes the memory holds now, those that hold slots, the extra ones (a step in
        flight), closed under prefix-cache hit sources. Returns (set of request codes, first step among them)."""
        R = self.content_writers() | self.live() | set(extra)
        todo = list(R)
        while todo:
            q = todo.pop()
            for s in self.hit_sources.get(q, ()):
                if s not in R:
                    R.add(s)
                    todo.append(s)
        return R, min((self.first[q] for q in R if q in self.first), default=self.t + 1)
