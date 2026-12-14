"""The witness: the online party that receives the prover's per-step commitments, issues challenges and draws the
offline sample. In deployment it is the verifier's agent next to the prover (honest, sees no plaintext); the offline
verifier trusts its log, not the prover's.

What it receives, all 32-byte commitments, logged with arrival times:
  - R_0 at setup; R_t after every commit t (t = 1, 2, ... in order);
  - S_{t,j} before the forward of every engine step: the slot list of the j-th step that commit t will cover
    (unbatched: j = 0 only; batched decode: j = 0 .. k-1).
What it sends: a challenge (nonce from its own secret, challenge kind). What it takes back: the reply (commit index
T it refers to, parked gate, response root). The ledger root and the workspace's last-writer map at T are in R_T. Only after binding the reply does it draw nonce2, from its
secret and the reply; the elements the prover must open are draw(nonce2, m, ...), in that order, with repeats.

State at the moment of the nonce, as the witness saw it (the prover cannot choose it):
  T_issue = last commit received; pending = how many steps S_{T_issue+1, j} were announced without their commit.
A reply may refer to T_issue, or to T_issue + 1 if that commit arrived between nonce and reply and its steps were all
announced before the nonce (a batched prover committing its pending decode steps at the challenge). With T_issue and
pending > 0, the announced steps are in flight: their slots read as old (ledger at T) or new (record in commit T+1),
the layer fixed by the gate for the running step.
"""
import hashlib
import struct
import time


class ProtocolError(Exception):
    """A message the witness refuses (out of order, wrong commit index, reply without challenge)."""


def draw(nonce2: bytes, m: int, nlanes: int, G: int, nck: int):
    """The offline sample: m elements (lane, segment); element i comes from slice i mod G so every slice gets its
    share. Shared by prover (which elements to open) and verifier (which elements it must receive)."""
    picks = []
    for i in range(m):
        d = int.from_bytes(hashlib.blake2b(nonce2 + struct.pack("<I", i), digest_size=8).digest(), "little")
        picks.append(((d % (nlanes // G)) * G + i % G, (d // nlanes) % nck))
    return picks


def draw_commits(nonce2: bytes, mt: int, lo: int, hi: int):
    """The commits whose update (ledger, last-writer map) the prover must open: mt of the commits lo+1 .. hi (since the
    previous challenge), all of them if there are fewer, in increasing order. mt = 0: every one of them (the ledger
    root is then shown to be built only from chained, announced steps, and the prover keeps no older step lists)."""
    import random
    pool = list(range(lo + 1, hi + 1))
    if mt == 0 or len(pool) <= mt:
        return pool
    rng = random.Random(int.from_bytes(hashlib.blake2b(nonce2 + b"commits", digest_size=16).digest(), "little"))
    return sorted(rng.sample(pool, mt))


NO_GATE = -(1 << 63)          # a reply between steps: no forward running, no gate


def reply_bytes(t: int, gate, kind: str, response: bytes) -> bytes:
    """Canonical encoding of a reply: what the witness binds before it draws (gate None: between steps)."""
    assert len(response) == 32
    return struct.pack("<Qq", t, NO_GATE if gate is None else gate) + kind.encode().ljust(16, b"\0") + response


class Witness:
    def __init__(self, secret: bytes, genesis: bytes, m: int, kind: str = "lane128", clock=time.perf_counter, mt: int = 8):
        self._key = hashlib.blake2b(secret, digest_size=32, person=b"witness".ljust(16, b"\0")).digest()
        self.m, self.mt, self.kind, self.clock = m, mt, kind, clock
        self.chain, self.chain_time = [genesis], [clock()]
        self.sched = {}                     # (t, j) -> S_{t,j}
        self.sched_time = {}
        self.challenges = []
        self._open = None

    # ---- online messages from the prover ----
    def commit(self, t: int, R: bytes):
        if t != len(self.chain):
            raise ProtocolError(f"commit {t} out of order (next is {len(self.chain)})")
        if len(R) != 32:
            raise ProtocolError("commit size")
        self.chain.append(R)
        self.chain_time.append(self.clock())

    def schedule(self, t: int, j: int, S: bytes):
        """Slot-list commitment of the j-th step of commit t, before that step's forward."""
        if t != len(self.chain):
            raise ProtocolError(f"schedule for commit {t}, but the next commit is {len(self.chain)}")
        if (t, j) in self.sched or (j > 0 and (t, j - 1) not in self.sched) or len(S) != 32:
            raise ProtocolError(f"schedule ({t}, {j}) out of order")
        self.sched[(t, j)] = S
        self.sched_time[(t, j)] = self.clock()

    def pending(self, t: int) -> int:
        j = 0
        while (t, j) in self.sched:
            j += 1
        return j

    # ---- challenges ----
    def issue(self):
        """A new challenge: (challenge id, nonce). The witness notes the state it saw when sending it."""
        if self._open is not None:
            raise ProtocolError("previous challenge still open")
        cid = len(self.challenges)
        nonce = hashlib.blake2b(b"nonce" + struct.pack("<Q", cid), key=self._key, digest_size=32).digest()
        T = len(self.chain) - 1
        t_prev = self.challenges[-1]["t"] if self.challenges else 0
        rec = dict(cid=cid, nonce=nonce, kind=self.kind, m=self.m, mt=self.mt, t_issue=T, t_prev=t_prev,
                   pending=self.pending(T + 1), time_issue=self.clock())
        self.challenges.append(rec)
        self._open = rec
        return cid, nonce

    def reply(self, cid: int, t: int, gate, response: bytes) -> bytes:
        """Bind the reply, then draw nonce2 from the witness's secret and the reply. Returns nonce2."""
        now = self.clock()
        rec = self._open
        if rec is None or rec["cid"] != cid:
            raise ProtocolError("reply without an open challenge")
        T = rec["t_issue"]
        if t == T + 1:
            # the commit after T must have arrived after the nonce, covering only steps announced before it
            if rec["pending"] == 0 or len(self.chain) - 1 < T + 1 or self.chain_time[T + 1] < rec["time_issue"]:
                raise ProtocolError("reply refers to a commit not announced before the nonce")
            if self.pending(T + 1) != rec["pending"]:
                raise ProtocolError("steps announced after the nonce")
        elif t != T:
            raise ProtocolError(f"reply refers to commit {t}; the challenge saw {T}")
        rb = reply_bytes(t, gate, rec["kind"], response)
        nonce2 = hashlib.blake2b(b"draw" + struct.pack("<Q", cid) + rb, key=self._key, digest_size=32).digest()
        rec.update(t=t, gate=gate, response=response, nonce2=nonce2, time_reply=now,
                   response_ms=1e3 * (now - rec["time_issue"]),
                   inflight=T + 1 if (t == T and rec["pending"] > 0) else None)
        self._open = None
        return nonce2

    # ---- for the offline verifier ----
    def record(self, cid: int) -> dict:
        """The challenge as the witness logged it: nonce, kind, m, commit index, reply, nonce2, whether steps were in
        flight (and how many), the schedule commitments the verifier needs to check their slot lists, and the previous
        challenge's response root (the checkpoints that challenge left in the buffer this one reads)."""
        rec = dict(self.challenges[cid])
        T = rec["t_issue"]
        rec["sched"] = [self.sched[(T + 1, j)] for j in range(rec["pending"])]
        rec["prev_response"] = self.challenges[cid - 1].get("response") if cid > 0 else None
        return rec

    def log(self) -> dict:
        """Everything the offline verifier receives from the witness (no secret)."""
        return dict(chain=list(self.chain), sched=dict(self.sched), challenges=[self.record(c) for c in
                                                                                range(len(self.challenges))])
