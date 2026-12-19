"""Private, bounded replay window for the no-sharing profile (SPEC §§8.1–8.2)."""
import struct

import blake3
import numpy as np

import combined
import engine as e
from image import AGES, N, STRIDE
from state import LIFE, Step
from verify import Reject
import witness
import witness_log


def require(ok, message):
    if not ok:
        raise Reject(message)


def read_witness(path, receipt, gates=None):
    """The sealed public transcript is small. Only read the selected window of private evidence.

    gates: the legal gate ids of the run's dispatch settings (cut.legal_gates); None: a layer gate every STRIDE
    layers, as without a decode attention cut."""
    require(isinstance(receipt, str) and len(receipt) == 64, "missing witness receipt")
    entries = witness_log.read(path, receipt)
    st = witness_log.state(entries)
    p = st["plan"]
    require(st["chain"] and p["kind"] == "lane128" and not p["m"] and not p["test"]
            and p["reply_timeout_ns"] is None and p["rate_hz"] > 0, "unexpected witness plan")
    require(not st["open"] and not st["pending"] and len(st["sched"]) == st["T"]
            and all(line["type"] != "stray" for line in entries), "incomplete witness exchange")
    for c in st["challenges"]:
        require(c["reply"] is not None, "missing challenge reply")
        t, g = struct.unpack_from("<Qq", c["reply"])
        gate = None if g == witness.NO_GATE else g
        c.update(t=t, gate=gate, kind=p["kind"], m=p["m"], reply_kind=c["reply"][16:32],
                 response=c["reply"][32:], response_ms=(c["time_reply"]-c["time_issue"])/1e6)
        witness_log.check_reply(c)
        # Layer gates (or the decode cut's, cut.py); incoming-KV gates (positions 1..999 before the first layer,
        # engine.py) are checked against the running step (Window).
        require(gate in (None, -1) or (gate in gates if gates is not None
                                         else gate in range(STRIDE*1000, (e.LAYERS+1)*1000, STRIDE*1000))
                or 0 < gate <= e.INGRESS_GATES, "impossible gate")
    return st


def check_bounds(s):
    """Before indexing any tensors. Nonnegative slot/header values are mandatory."""
    ni, n = s.ni, len(s.rows)
    require(0 <= ni < n <= N and n-ni <= e.STEP and len(s.release) <= e.BATCH
            and len(s.bind) <= e.BLOCKS and len(s.inject) <= e.BATCH, "invalid step dimensions")
    require((s.rows >= 0).all() and s.rows[:, 3].max() < N and s.rows[:, 2].max() < 151936
            and s.rows[:, 1].max() < e.CONTEXT, "invalid row")
    require((s.bind >= 0).all() and (s.bind[:, 1] < e.CONTEXT // e.BS).all()
            and (s.bind[:, 2] > 0).all() and (s.bind[:, 2] < e.BLOCKS).all()
            and not s.bind[:, 3].any(), "invalid bind or unexpected local hit")
    require((s.rs >= 0).all() and (s.rs < N).all() and (np.diff(s.rs) > 0).all()
            and (s.release >= 0).all() and (np.diff(s.release) > 0).all(), "invalid reset or release list")
    require((s.inject[:, 0] >= 0).all() and not s.inject[:, 1].any()
            and (s.inject[:, 2] > 0).all() and (s.inject[:, 2] % e.BS == 0).all(), "invalid injection")
    require(len(np.unique(s.rows[:, 3])) == n, "duplicate slot")


def window_files(path, lo, end, total):
    """Index and saved roots are untrusted. Recheck step numbers, roots and chain against the witness."""
    if not end:
        return
    require((path / "index.bin").stat().st_size == (total+1)*8 and
            (path / "roots.bin").stat().st_size == total*32, "invalid index or root count")
    offsets = np.fromfile(path / "index.bin", dtype="<u8", offset=8*(lo-1), count=end-lo+2).tolist()
    with (path / "steps.bin").open("rb") as f, (path / "roots.bin").open("rb") as roots:
        f.seek(offsets[0])
        roots.seek(32*(lo-1))
        for t, left, right in zip(range(lo, end+1), offsets[:-1], offsets[1:], strict=True):
            require(0 < right-left < 64*N, "invalid step size")
            s = Step.decode(t, f.read(right-left))
            check_bounds(s)
            yield s, roots.read(32)


class Occupancy:
    """Independent verifier. Recover holders and inactive writers from events.

    At the left edge a running request may have unobserved, earlier blocks.
    Unknowns can only occur during the initial lookback. No request in this
    profile can survive more than LIFE consecutive forwards and there are no
    prefix hits. At the anchor even its last stale slot must be gone.
    """
    def __init__(self, unit, lo):
        self.lo, self.life, self.age = lo, LIFE[unit], AGES[unit]
        self.last = np.full(N, -1, np.int32)
        self.until = np.zeros(N, np.int32)
        self.owner = np.full(e.BLOCKS, -1, np.int32)
        self.tables, self.starts, self.ends = {}, {}, {}
        self.cold = set()
        self.ledger = np.zeros((N, 32), np.uint8)

    def update(self, s, anchored):
        t, sl = s.t, s.rows[:, 3]
        left = t == self.lo and t != 1
        for q in s.release.tolist():
            require(left or q in self.tables, "unknown release")
            self.until[self.last == q] = t+self.age+1
            self.owner[self.owner == q] = -1
            self.tables.pop(q, None)
        for q, logical, b, _ in s.bind.tolist():
            if q not in self.tables:
                require(q not in self.starts and (logical == 0 or left), "unexpected request restart")
                self.tables[q] = [0]*logical
            table = self.tables[q]
            require(logical == len(table) and self.owner[b] < 0, "block table conflict")
            self.owner[b] = q
            table.append(b)

        ni = s.ni
        fw = s.rows[ni:]
        ends = np.r_[0, np.flatnonzero(np.diff(fw[:, 0])) + 1, len(fw)].tolist()
        ids = fw[ends[:-1], 0].tolist()
        require(len(set(ids)) == len(ids) <= e.BATCH, "incorrect request grouping")
        cursor = 0
        for q, _, n in s.inject.tolist():
            require(q in ids and q not in self.starts, "unexpected injection")
            self.positions(s.rows[cursor:cursor+n], q, t, left)
            cursor += n
        for q, a, b in zip(ids, ends[:-1], ends[1:]):
            self.positions(fw[a:b], q, t, left)
        require(set(ids) == set(self.tables), "missing active request")

        self.until[sl] = 0
        due = np.flatnonzero(self.until == t)
        if anchored:
            require(np.array_equal(due, s.rs), f"step {t}: age rule")
        else:
            require(np.array_equal(s.rs[self.last[s.rs] >= 0], due), f"step {t}: known expiries")
        self.last[s.rs] = -1
        self.until[s.rs] = 0
        self.ledger[s.rs] = 0
        self.last[sl] = s.rows[:, 0]
        self.ledger[sl] = np.frombuffer(s.records, np.uint8).reshape(-1, 32)

    def positions(self, rows, q, t, left):
        first, stop = int(rows[0, 1]), int(rows[-1, 1])+1
        require(stop-first == len(rows) and (rows[:, 0] == q).all() and (np.diff(rows[:, 1]) == 1).all(),
                "invalid token order")
        if q not in self.starts:
            if first:
                require(left, "missing request prefix")
                self.cold.add(q)
                self.tables.setdefault(q, [0]*((stop + e.BS-1)//e.BS))
            self.starts[q] = t
            self.ends[q] = first
        require(q in self.tables and self.ends[q] == first and t-self.starts[q] < self.life,
                "discontinuous context or exceeded lifetime")
        self.ends[q] = stop
        table = self.tables[q]
        require(len(table)*e.BS >= stop, "missing binding")
        if left and first and not table[first // e.BS]:
            b = int(rows[0, 3]) // e.BS
            require(b and self.owner[b] < 0, "conflict with running request")
            self.owner[b] = q
            table[first // e.BS] = b
        if len(rows) == 1:
            ok = int(rows[0, 3]) == e.BS*table[first // e.BS] + first % e.BS
        else:
            block = np.asarray(table, np.int32)[rows[:, 1] // e.BS]
            ok = (block > 0).all() and np.array_equal(rows[:, 3], e.BS*block + rows[:, 1] % e.BS)
        require(ok, "slot does not agree with committed block table")


class Window:
    def __init__(self, path, st, c, kp, unit, ingress_chunk=0, plan=None):
        if combined.enabled(plan):
            try:
                combined.validate(plan, unit)
                combined.check_ingress(plan, ingress_chunk)
            except ValueError as exc:
                raise Reject("invalid replay schedule") from exc
        T = c["T"]
        end = T+c["pending"]
        horizon = LIFE[unit]+AGES[unit]+1
        lo = max(1, T-2*horizon)
        anchor = max(1, T-horizon)
        require(end <= st["T"], "missing commit for in-flight step")
        history = Occupancy(unit, lo)
        self.steps, self.keep = [], set()
        self.ledger_root = None
        for s, root in window_files(path, lo, end, st["T"]):
            t, chain = s.t, st["chain"]
            require(s.announcement(kp, chain[t-1]) == st["sched"][t, 0], f"step {t}: announcement")
            require(s.commit(kp, chain[t-1], root) == chain[t], f"step {t}: commit")
            history.update(s, t >= anchor or lo == 1)
            if t >= anchor:
                actual = blake3.blake3(history.ledger, key=kp["keys"]["led"], max_threads=4).digest()
                require(actual == root, f"step {t}: ledger root")
                self.steps.append(s)
            if t == T:
                self.ledger_root = root
                self.keep.update(np.unique(history.last).tolist())
                self.keep.discard(-1)
            if t > T:
                self.keep.update(np.unique(s.rows[:, 0]).tolist())
            if t > T:
                gate = c["gate"]
                require(gate is not None, "pending step without a gate")
                if combined.enabled(plan):
                    try:
                        self.resets_done, self.incoming_done = combined.before_layer(gate, len(s.rs), s.ni,
                                                                                    ingress_chunk)
                    except ValueError as exc:
                        raise Reject("impossible gate") from exc
                else:
                    self.resets_done, self.incoming_done = len(s.rs), s.ni
                    qkv = gate == 804 and plan and plan.get("gemm_gates")
                    if 0 < gate < 1000 and not qkv:
                        require(gate in e.ingress_gates(s.ni, ingress_chunk), "impossible gate")
                        self.incoming_done = min(s.ni, gate * ingress_chunk)
        require(c["gate"] is None or end > T, "impossible gate")
        require(not self.keep.intersection(history.cold), "source older than lookback")
        self.first = min((history.starts[q] for q in self.keep), default=end+1)
        require(self.first >= anchor, "record older than lifetime and expiry bound")
        self.steps = [s for s in self.steps if s.t >= self.first]
        self.active = sum(history.ends[q] for q in history.tables)
        self.stale = int(np.count_nonzero(history.until))
        require(self.active + self.stale == np.count_nonzero(history.last >= 0), "inconsistent labels")
        self.lo, self.end = lo, end
