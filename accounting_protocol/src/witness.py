"""The witness: the online party that receives the prover's per-step commitments, issues challenges and draws the
offline sample. In deployment it is the verifier's agent next to the prover (honest, sees no plaintext), a separate
process (witness_proc.py); the offline verifier trusts its log, not the prover's.

What it receives, all 32-byte commitments, logged with arrival times:
  - at setup, R_0 and the layout commitment C_L (SPEC 4; logged in the genesis line as opaque bytes: the witness checks
    its length only, interprets nothing and keeps no layout); R_t after every commit t (t = 1, 2, ... in order);
  - S_{t,j} before the forward of every engine step: the slot list of the j-th step that commit t will cover
    (unbatched: j = 0 only; batched decode: j = 0 .. k-1).
What it sends: a challenge (nonce from its own secret, challenge kind). What it takes back: the reply (commit index T it refers to, parked gate, response root). The ledger root and
the workspace's last-writer map at T are in R_T. Only after logging the reply does it draw nonce2, from its secret and
the reply; the elements the prover must open are draw(nonce2, m, ...), in that order, with repeats.

It checks framing only (lengths and types, SPEC 6.1) and logs every message in the format of SPEC 6.5 (entries; or,
in the separate process, sink): indices, order and whether the reply fits its view are checked offline, from the log
(witness_log.py, SPEC 8.1). One challenge is open at a time; a reply that fits no open challenge is logged as stray;
with reply_timeout_ns, a challenge without a reply in time is logged as missed.

State at the reply, as the witness logged it (SPEC 8.1; amendment 3): T = commits logged before the reply; pending =
how many steps S_{T+1, j} were announced before it without their commit. The reply refers to T, never to a commit not
yet logged; the prover answers for its own state (the commits it has sent, the steps announced since). With pending > 0, the announced steps are in flight: their slots read as old (ledger at T) or new (record in
commit T+1), the layer fixed by the gate for the running step.
"""
import hashlib
import json
import struct
import time

VERSION = "accounting-witness/2"      # 2: the genesis line carries the layout commitment L
# messages on the wire (SPEC 6.2): a type byte, then a body of fixed size
FRAMES = {b"G": struct.Struct("<32s32s"),       # prover -> witness: R_0, C_L
          b"S": struct.Struct("<QI32s"),        #   announcement: t, j, S_{t,j}
          b"C": struct.Struct("<Q32s"),         #   commit: t, R_t
          b"R": struct.Struct("<Q64s")}         #   reply: challenge id, reply_bytes
NONCE = struct.Struct("<Q32s16s")               # witness -> prover, after b"N": challenge id, nonce, kind
DRAW = struct.Struct("<Q32s")                   #   after b"D": challenge id, nonce2


class ProtocolError(Exception):
    """A message the witness refuses: wrong length or type (framing only), or a second challenge while one is open."""


def encoded(entry):
    """One log line: JSON, ASCII, keys sorted, no spaces."""
    return json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"


def draw(nonce2: bytes, m: int, nlanes: int, G: int, nck: int):
    """The offline sample: m elements (lane, segment); element i comes from slice i mod G so every slice gets its
    share. Shared by prover (which elements to open) and verifier (which elements it must receive)."""
    picks = []
    for i in range(m):
        d = int.from_bytes(hashlib.blake2b(nonce2 + struct.pack("<I", i), digest_size=8).digest(), "little")
        picks.append(((d % (nlanes // G)) * G + i % G, (d // nlanes) % nck))
    return picks


def draw_commits(lo: int, hi: int):
    """The commits whose update (ledger, last-writer map) the prover must open: every one of the commits lo+1 .. hi
    (since the previous challenge), in increasing order (v1, mt = 0: the ledger root is then shown to be built only
    from chained, announced steps, and the prover keeps no older step lists). Nothing is drawn any more; the name
    stays from when a sample of them was."""
    return list(range(lo + 1, hi + 1))


NO_GATE = -(1 << 63)          # a reply between steps: no forward running, no gate


def reply_bytes(t: int, gate, kind: str, response: bytes) -> bytes:
    """Canonical encoding of a reply: what the witness binds before it draws (gate None: between steps)."""
    assert len(response) == 32
    return struct.pack("<Qq", t, NO_GATE if gate is None else gate) + kind.encode().ljust(16, b"\0") + response


class Witness:
    def __init__(self, secret: bytes, genesis, m: int, kind: str = "lane128", clock=time.monotonic_ns, mt: int = 0,
                 rate_hz: float = 1.0, reply_timeout_ns=None, test: bool = True, sink=None, send=None, layout=None):
        """clock: nanoseconds (times are logged since the witness started). genesis: R_0, with layout: C_L (None: they
        arrive as a message). mt: 0, every commit's update is checked (v1). test: the schedule is not the Poisson process (in
        process, the caller issues). sink(entry): every entry as it is logged (else kept in entries). send(frame):
        the messages to the prover (nonce, draw) on the wire; in process, issue and reply return them."""
        if mt:
            raise ValueError("v1 checks every commit's update (mt = 0)")
        self._key = hashlib.blake2b(secret, digest_size=32, person=b"witness".ljust(16, b"\0")).digest()
        self.m, self.mt, self.kind, self.clock = m, mt, kind, clock
        self.reply_timeout_ns, self.sink, self.send = reply_timeout_ns, sink, send
        self.origin = clock()
        self.entries, self.ncid, self.open = [], 0, None     # open: (challenge id, nonce time)
        self._state = (None, None)
        self._log(dict(type="plan", version=VERSION, rate_hz=rate_hz, kind=kind, m=m, reply_timeout_ns=reply_timeout_ns,
                       test=test))
        if genesis is not None:
            self.genesis(genesis, layout)

    def now(self):
        return self.clock() - self.origin

    def _log(self, entry):
        self.sink(entry) if self.sink is not None else self.entries.append(entry)

    def _arrival(self, entry, now):
        """A prover message, logged with its arrival time."""
        now = self.now() if now is None else now
        self.expire(now)
        entry["t_ns"] = now
        self._log(entry)

    # ---- online messages from the prover: framing only; order and indices are checked offline (witness_log) ----
    def genesis(self, R: bytes, L: bytes, now=None):
        """R_0 and the layout commitment C_L (SPEC 4): both 32 bytes, logged as they are (L is never interpreted)."""
        if not isinstance(R, bytes) or not isinstance(L, bytes) or len(R) != 32 or len(L) != 32:
            raise ProtocolError("genesis size")
        self._arrival(dict(type="genesis", R=R.hex(), L=L.hex()), now)

    def commit(self, t: int, R: bytes, now=None):
        if not 0 <= t < 1 << 64 or len(R) != 32:
            raise ProtocolError("commit framing")
        self._arrival(dict(type="commit", t=t, R=R.hex()), now)

    def schedule(self, t: int, j: int, S: bytes, now=None):
        """Slot-list commitment of the j-th step of commit t, before that step's forward."""
        if not 0 <= t < 1 << 64 or not 0 <= j < 1 << 32 or len(S) != 32:
            raise ProtocolError("announcement framing")
        self._arrival(dict(type="sched", t=t, j=j, S=S.hex()), now)

    def receive(self, frame: bytes, now=None):
        """One prover message as framed on the wire (FRAMES): what the separate process reads."""
        st = FRAMES.get(frame[:1])
        if st is None or len(frame) != 1 + st.size:
            raise ProtocolError("framing: unknown type or wrong length")
        f = st.unpack(frame[1:])
        on = dict(G=self.genesis, S=self.schedule, C=self.commit, R=self.receive_reply)[frame[:1].decode()]
        return on(*f, now=now)

    # ---- challenges ----
    def issue(self, scheduled_ns=None):
        """A new challenge: (challenge id, nonce). The nonce depends on the witness's key and the challenge id only,
        not on anything received. scheduled_ns: the arrival it serves."""
        now = self.now()
        self.expire(now)
        if self.open is not None:
            raise ProtocolError("previous challenge still open")
        cid = self.ncid
        nonce = hashlib.blake2b(b"nonce" + struct.pack("<Q", cid), key=self._key, digest_size=32).digest()
        t = self.now()
        if self.send is not None:
            self.send(b"N" + NONCE.pack(cid, nonce, self.kind.encode().ljust(16, b"\0")))
        self._log(dict(type="nonce", cid=cid, nonce=nonce.hex(), scheduled_ns=t if scheduled_ns is None else scheduled_ns,
                       t_ns=t))
        self.ncid, self.open = cid + 1, (cid, t)
        return cid, nonce

    def reply(self, cid: int, t: int, gate, response: bytes, now=None):
        """Log the reply, then draw nonce2 from the witness's secret and the reply. Returns nonce2 (None: the reply
        fits no open challenge and is logged as stray; b"" with m = 0: no draw, nothing follows the reply)."""
        if len(response) != 32 or not 0 <= t < 1 << 64 or not (gate is None or -(1 << 63) < gate < 1 << 63):
            raise ProtocolError("reply framing")
        return self.receive_reply(cid, reply_bytes(t, gate, self.kind, response), now)

    def receive_reply(self, cid: int, rb: bytes, now=None):
        now = self.now() if now is None else now
        self.expire(now)
        if self.open is None or self.open[0] != cid:
            self._arrival(dict(type="stray", raw=(b"R" + FRAMES[b"R"].pack(cid, rb)).hex()), now)
            return None
        self._arrival(dict(type="reply", cid=cid, reply=rb.hex()), now)
        self.open = None
        if not self.m:                     # m = 0 (SPEC 6.4, since 2026-12-15 night): no draw; nothing follows the reply
            return b""
        nonce2 = hashlib.blake2b(b"draw" + struct.pack("<Q", cid) + rb, key=self._key, digest_size=32).digest()
        t = self.now()
        if self.send is not None:
            self.send(b"D" + DRAW.pack(cid, nonce2))
        self._log(dict(type="draw", cid=cid, nonce2=nonce2.hex(), t_ns=t))
        return nonce2

    def expire(self, now=None):
        """The open challenge is closed and logged as missed once reply_timeout_ns has passed since its nonce."""
        if self.open is not None and self.reply_timeout_ns is not None:
            now = self.now() if now is None else now
            if now - self.open[1] > self.reply_timeout_ns:
                self._log(dict(type="missed", cid=self.open[0], t_ns=now))
                self.open = None

    def deadline(self):
        return None if self.open is None or self.reply_timeout_ns is None else self.open[1] + self.reply_timeout_ns

    # ---- for the offline verifier: the rules over the log (witness_log, SPEC 8.1) ----
    def _view(self):
        import witness_log
        if self._state[0] != len(self.entries):
            self._state = (len(self.entries), witness_log.state(self.entries))
        return self._state[1]

    @property
    def chain(self):
        """Chain values as logged, index t (0: genesis), after the order rules."""
        return self._view()["chain"]

    @property
    def sched(self):
        """(t, j) -> S_{t,j} as logged, after the order rules."""
        return self._view()["sched"]

    def record(self, cid: int) -> dict:
        """The challenge as the witness logged it, after the order and reply rules (witness_log.challenge_record):
        nonce, kind, m, commit index, reply, nonce2, whether steps were in flight (and how many), the schedule
        commitments the verifier needs to check their slot lists, and t_prev (the commit the previous challenge's
        reply stated: the window of commit updates starts after it)."""
        import witness_log
        return witness_log.challenge_record(self.entries, cid)

    def log(self) -> dict:
        """Everything the offline verifier receives from the witness (no secret): witness_log.log_view."""
        import witness_log
        return witness_log.log_view(self.entries)
