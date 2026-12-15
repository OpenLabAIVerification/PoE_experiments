"""CPU test of the witness, the rules over its log (SPEC 6.1, 6.2, 8.1), the witness process and the sample check (no
GPU)."""
import hashlib
import itertools
import json
import os
import sys
import tempfile
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np  # noqa: E402
import verify  # noqa: E402
import witness  # noqa: E402
import witness_log  # noqa: E402
import witness_proc  # noqa: E402
import rowmeta  # noqa: E402

FILES = rowmeta.src_files()
M0 = rowmeta.meta(__file__, extra_files=FILES)      # hashes at the start; checked again when the row is written

K = b"k" * 32
LAY = b"l" * 32                                           # the prover's layout commitment C_L (opaque to the witness)
clock = itertools.count(0, 1000).__next__                 # nanoseconds
w = witness.Witness(b"s", b"g" * 32, layout=LAY, m=16, clock=clock)
pub = dict(nlanes=4224, G=16, S=600, C=1, keys=dict(chain=K))


def raises(f, exc):
    try:
        f()
    except exc:
        return True
    return False


assert raises(lambda: witness.Witness(b"s", b"g" * 32, m=16), witness.ProtocolError), "genesis without C_L"
assert raises(lambda: witness.Witness(b"s", b"g" * 32, layout=b"l" * 31, m=16), witness.ProtocolError), "C_L size"
assert witness_log.state(w.entries)["layout"] == LAY, "C_L as logged"


def rejected(f):
    return raises(f, verify.Reject)


# the witness refuses framing errors only (order and indices: offline, below)
w.schedule(1, 0, b"S" * 32); w.commit(1, b"R" * 32)
assert raises(lambda: w.commit(2, b"x" * 31), witness.ProtocolError), "commit size"
assert raises(lambda: w.receive(b"Q" + bytes(40)), witness.ProtocolError), "unknown message type"
assert raises(lambda: w.receive(b"C" + bytes(39)), witness.ProtocolError), "frame length"
# between steps: reply for T
cid, n = w.issue()
assert raises(lambda: w.issue(), witness.ProtocolError), "two open challenges"
n2 = w.reply(cid, 1, None, b"r" * 32)
r0 = w.record(cid)
assert r0["inflight"] is None and r0["t_prev"] == 0 and r0["t"] == 1 and "prev_response" not in r0
# the draw depends on the reply: another reply gives another nonce2
w2 = witness.Witness(b"s", b"g" * 32, layout=LAY, m=16, clock=clock)
w2.schedule(1, 0, b"S" * 32); w2.commit(1, b"R" * 32)
c2, _ = w2.issue()
assert w2.reply(c2, 1, None, b"q" * 32) != n2, "nonce2 must depend on the reply"
# mid-step: announced step in flight
w.schedule(2, 0, b"T" * 32)
cid, n = w.issue()
n2b = w.reply(cid, 1, 7003, b"s" * 32)
r1 = w.record(cid)
assert r1["inflight"] == 2 and r1["gate"] == 7003 and r1["t_prev"] == 1 and r1["sched"] == [b"T" * 32]
w.commit(2, b"U" * 32)
# batched: two decode steps announced and waiting for their commit: the reply states T, gate -1, and the commit follows
# the reply (amendment 3)
w.schedule(3, 0, b"A" * 32); w.schedule(3, 1, b"B" * 32)
cid, n = w.issue()
w.reply(cid, 2, -1, b"t" * 32)
w.commit(3, b"V" * 32)
r2 = w.record(cid)
assert r2["inflight"] == 3 and r2["pending"] == 2 and r2["sched"] == [b"A" * 32, b"B" * 32] and r2["gate"] == -1
# the log is read at the reply (SPEC 8.1): a step announced and committed between nonce and reply counts like any other
cid, n = w.issue()
w.schedule(4, 0, b"C" * 32)
w.commit(4, b"W" * 32)
assert w.reply(cid, 4, None, b"u" * 32) is not None
r3 = w.record(cid)
assert (r3["t"], r3["pending"], r3["inflight"], r3["gate"]) == (4, 0, None, None), "announced and committed before the reply"

# sample check: exact draw, order and count
rec = dict(nonce2=n2b, m=16)
picks = witness.draw(n2b, 16, 4224, 16, 600)
els = [dict(lane=l, seg=s) for l, s in picks]
verify.check_sample(pub, rec, els)
for bad in (els[:-1], els[1:] + els[:1], [dict(lane=els[0]["lane"] ^ 16, seg=els[0]["seg"])] + els[1:],
            [dict(lane=l, seg=s) for l, s in witness.draw(b"other", 16, 4224, 16, 600)]):
    assert raises(lambda: verify.check_sample(pub, rec, bad), verify.Reject)
assert all(l % 16 == i % 16 for i, (l, s) in enumerate(picks)), "element i from slice i mod G"

# challenge record: slot lists checked against the schedule commitments
R0 = b"g" * 32
sl = np.array([5, 9, 11], dtype="<i8").tobytes()
S = verify.sched_commitment(K, R0, 1, 0, sl)
pub.update(nled=64, keys=dict(chain=K, led=b"L" * 32))
wrec = dict(nonce=b"n" * 32, kind="lane128", t=0, t_issue=0, response=b"r" * 32, inflight=1,
            gate=5001, pending=1, sched=[S])
ex = dict(last_step=[], announced=[sl],
          head=dict(n=0, D=bytes(32), L=verify.ledger_root0(pub), W=verify.stair_hash(pub, []), stair=[]))
cr = verify.challenge_record(pub, wrec, ex, [R0])
assert cr["inflight_set"] == {5, 9, 11} and cr["gate"] == 5001 and cr["finished_set"] == set()
# the gate must be one of the running step's forward (3 tokens: 1 GEMM piece; gates k = 0, 1 and 999 in a layer, and
# 64000 after the last layer)
for g_, ok_ in ((0, True), (63999, True), (64000, True), (-1, True), (5002, False), (5004, False), (64001, False),
                (65000, False), (-1000, False)):
    assert (not raises(lambda: verify.challenge_record(pub, dict(wrec, gate=g_), ex, [R0]), verify.Reject)) == ok_, g_
assert raises(lambda: verify.challenge_record(pub, wrec, dict(ex, announced=[sl[:16]]), [R0]), verify.Reject)
# batched decode steps announced before the reply (amendments 3, 4): the reply states T with a gate (-1: all of them
# finished); every announced list must match, in order, and the lists must be disjoint
sl2 = np.array([1, 2], dtype="<i8").tobytes()
D1, L1, W1 = b"d" * 32, b"m" * 32, verify.stair_hash(pub, [])
R1 = verify.chain_value(pub, R0, 1, 3, D1, L1, W1)
S0, S1 = verify.sched_commitment(K, R1, 2, 0, sl), verify.sched_commitment(K, R1, 2, 1, sl2)
wl = dict(wrec, t=1, t_issue=1, inflight=2, pending=2, gate=-1, sched=[S0, S1])
ex = dict(ex, head=dict(n=3, D=D1, L=L1, W=W1, stair=[]))
cr = verify.challenge_record(pub, wl, dict(ex, announced=[sl, sl2]), [R0, R1])
assert cr["ledger_root"] == L1 and cr["inflight_set"] == {5, 9, 11, 1, 2} and cr["finished_set"] == {5, 9, 11}
assert raises(lambda: verify.challenge_record(pub, wl, dict(ex, announced=[sl, sl2], head=dict(ex["head"], L=b"x" * 32)),
                                              [R0, R1]), verify.Reject), "ledger root not the chain's"
assert raises(lambda: verify.challenge_record(pub, wl, dict(ex, announced=[sl]), [R0, R1]), verify.Reject)
assert raises(lambda: verify.challenge_record(pub, wl, dict(ex, announced=[sl2, sl]), [R0, R1]), verify.Reject)
assert raises(lambda: verify.challenge_record(pub, dict(wl, t=2), dict(ex, announced=[sl, sl2]), [R0, R1]),
              verify.Reject), "a reply for a commit not logged (amendment 3)"
assert raises(lambda: verify.challenge_record(pub, dict(wl, gate=None), dict(ex, announced=[sl, sl2]), [R0, R1]),
              verify.Reject), "announced steps, no gate"
S1b = verify.sched_commitment(K, R1, 2, 1, sl)
assert raises(lambda: verify.challenge_record(pub, dict(wl, sched=[S0, S1b]), dict(ex, announced=[sl, sl]), [R0, R1]),
              verify.Reject), "two announced steps write the same slots"
# last-writer map: owner lookup and update (latest first; covered entries drop out)
st = verify.stair_update(verify.stair_update(verify.stair_update([], 4096, 1), 1024, 2), 8192, 3)
assert st == [(8192, 3)], st
st = verify.stair_update(verify.stair_update([], 8192, 1), 2048, 2)
assert [verify.stair_owner(st, c) for c in (0, 1, 2, 7, 8)] == [2, 2, 1, 1, -1]
# the commits to check: every one since the previous challenge, in order (v1, mt = 0); the witness refuses mt != 0
assert witness.draw_commits(10, 14) == [11, 12, 13, 14] and witness.draw_commits(10, 500) == list(range(11, 501))
assert witness.draw_commits(3, 3) == []
assert raises(lambda: witness.Witness(b"s", b"g" * 32, layout=LAY, m=16, mt=8), ValueError), "mt != 0 refused"


# ---------------- the witness logs, the verifier rejects (SPEC 6.1, 6.2, 8.1; R2, R6, R7, G2) ----------------
def steps(n, secret=b"s", **kw):
    """A witness after R_0 and n steps, each announced (j = 0) and committed."""
    w_ = witness.Witness(secret, b"g" * 32, layout=LAY, m=16, clock=itertools.count(0, 1000).__next__, **kw)
    for t in range(1, n + 1):
        w_.schedule(t, 0, bytes([t]) * 32)
        w_.commit(t, bytes([100 + t]) * 32)
    return w_


def answered(w_, t, gate, *between):
    """A challenge; prover messages logged between nonce and reply (ordinary entries: they count); the reply. Returns
    its id."""
    cid_, _ = w_.issue()
    for f in between:
        f(w_)
    w_.reply(cid_, t, gate, b"r" * 32)
    return cid_


def S(t, j=0):
    return lambda w_: w_.schedule(t, j, bytes([t, j]) * 16)


def C(t):
    return lambda w_: w_.commit(t, bytes([100 + t]) * 32)


# R7: out-of-order messages are logged, not refused, and rejected offline; a challenge answered before the violation
# keeps its record, one after it is rejected
for what, bad in (("commit out of order", lambda w_: w_.commit(3, b"x" * 32)),
                  ("announcement for a past commit", S(1)),
                  ("announcement j=1 before j=0", S(2, 1)),
                  ("announcement repeated", lambda w_: (S(2)(w_), S(2)(w_))),
                  ("commit not announced", C(2)),
                  ("a second genesis", lambda w_: w_.genesis(b"g" * 32, LAY))):
    w_ = steps(1)
    c0 = answered(w_, 1, None)
    n0 = len(w_.entries)
    bad(w_)
    assert len(w_.entries) > n0, what
    assert rejected(lambda: witness_log.state(w_.entries)) and rejected(lambda: w_.chain), what
    assert w_.record(c0)["t"] == 1, what
    assert rejected(lambda: w_.record(answered(w_, 1, None))), what
w_ = steps(1)                                              # batched: (2, 0), (2, 1), then commit 2
for f in (S(2), S(2, 1), C(2)):
    f(w_)
assert sorted(w_.sched) == [(1, 0), (2, 0), (2, 1)] and len(w_.chain) == 3
# R7: the nonce depends on the witness's key and the challenge id only
a_, b_ = steps(0), steps(5)
assert a_.issue() == b_.issue(), "nonce independent of what was received"
assert set(b_.entries[-1]) == {"type", "cid", "nonce", "scheduled_ns", "t_ns"}, "the nonce entry"
# R6: the timed exchange is nonce then reply. Ordinary steps get no bytes from the witness; one challenge gets the
# nonce, then (after the reply is logged) the draw
sent = []
wt = witness.Witness(b"s", b"g" * 32, layout=LAY, m=16, clock=itertools.count(0, 1000).__next__,
                     send=lambda f: sent.append((f, wt.entries[-1]["type"])))
for t in range(1, 51):
    S(t)(wt)
    C(t)(wt)
assert sent == [], "ordinary steps: no witness bytes"
iss = wt.issue()
assert len(sent) == 1 and sent[0][0][:1] == b"N"
c_, n_, k_ = witness.NONCE.unpack(sent[0][0][1:])
assert (c_, n_, k_.rstrip(b"\0")) == (iss[0], iss[1], b"lane128")
S(51)(wt)
assert len(sent) == 1, "a message between nonce and reply gets no answer"
n2_ = wt.reply(iss[0], 50, -1, b"r" * 32)                 # step 51 announced before the reply
assert len(sent) == 2 and sent[1] == (b"D" + witness.DRAW.pack(iss[0], n2_), "reply"), \
    "the draw only after the reply is logged"
ty = [e["type"] for e in wt.entries]
assert ty[ty.index("nonce"):] == ["nonce", "sched", "reply", "draw"]
rt = wt.record(iss[0])
assert rt["response_ms"] == (wt.entries[-2]["t_ns"] - wt.entries[-4]["t_ns"]) / 1e6 and rt["nonce2"] == n2_
# SPEC 6.4 (since 2026-12-15, night): with m = 0 there is no draw. The witness sends the nonce and nothing after the
# reply; the record has no nonce2; a draw line in such a log is rejected
sent0 = []
w0 = witness.Witness(b"s", b"g" * 32, layout=LAY, m=0, clock=itertools.count(0, 1000).__next__,
                     send=lambda f: sent0.append(f))
for t in range(1, 4):
    S(t)(w0)
    C(t)(w0)
i0 = w0.issue()
assert w0.reply(i0[0], 3, None, b"r" * 32) == b"" and len(sent0) == 1 and sent0[0][:1] == b"N", "m = 0: no draw sent"
assert [e["type"] for e in w0.entries][-2:] == ["nonce", "reply"], "m = 0: no draw logged"
r0 = w0.record(i0[0])
assert r0["nonce2"] is None and r0["m"] == 0 and r0["t"] == 3
w0.entries.append(dict(type="draw", cid=i0[0], nonce2="ab" * 32, t_ns=w0.entries[-1]["t_ns"] + 1))
assert rejected(lambda: witness_log.state(w0.entries)), "m = 0: a draw line is rejected"
assert w0.record(i0[0])["t"] == 3, "the challenge answered before the violation keeps its record"
print("no draw (m = 0): nonce only on the wire, the reply last in the log, a draw line rejected")
# G2, SPEC 8.1: the state is read at the reply. An announcement logged between nonce and reply is an announced step
# (a gate or -1); a commit logged there raises T (the reply states it); the order rules are unchanged
for pre, between, t, gate, want in (
        ((), (S(3),), 2, 4003, 1), ((), (S(3),), 2, -1, 1), ((), (S(3),), 2, None, None),
        ((), (S(3), S(3, 1)), 2, -1, 2), ((), (S(3), C(3)), 3, None, 0), ((), (S(3), C(3)), 2, -1, None),
        ((), (S(3), C(3)), 3, -1, None), ((), (S(3), C(3), S(4)), 3, 2001, 1), ((), (S(3), C(3), S(4)), 3, None, None),
        ((S(3),), (), 2, -1, 1), ((S(3),), (), 2, 5004, 1), ((S(3),), (), 2, None, None), ((S(3),), (S(3, 1),), 2, 5004, 2),
        ((S(3),), (C(3),), 3, None, 0), ((S(3),), (C(3),), 2, -1, None), ((S(3),), (C(3), S(4)), 3, -1, 1),
        ((S(3),), (C(3), S(4), C(4)), 4, None, 0), ((S(3),), (C(3), S(4), C(4)), 3, -1, None)):
    w_ = steps(2)
    for f in pre:                                          # announced before the nonce
        f(w_)
    c_ = answered(w_, t, gate, *between)
    if want is None:
        assert rejected(lambda: w_.record(c_)), (len(pre), len(between), t, gate)
    else:
        r_ = w_.record(c_)
        assert (r_["t"], r_["gate"], r_["pending"], r_["inflight"], len(r_["sched"])) == \
            (t, gate, want, t + 1 if want else None, want), (len(pre), len(between), t, gate)
# amendment 3: the reply never names a commit not yet logged (the source's reply for T+1 before its commit)
for gate in (None, -1):
    w_ = steps(2)
    S(3)(w_)
    S(3, 1)(w_)
    assert rejected(lambda: w_.record(answered(w_, 3, gate))), gate
# missed: no reply within reply_timeout_ns; the late reply is stray; a reply for another challenge is stray too;
# the next challenge's previous response root skips the missed one
now = [0]
wm = witness.Witness(b"s", b"g" * 32, layout=LAY, m=16, clock=lambda: now[0], reply_timeout_ns=10 ** 6)
S(1)(wm)
C(1)(wm)
c0, _ = wm.issue()
wm.reply(c0, 1, None, b"a" * 32)
c1, _ = wm.issue()
now[0] += 2 * 10 ** 6
assert wm.reply(c1, 1, None, b"b" * 32) is None and [e["type"] for e in wm.entries[-2:]] == ["missed", "stray"]
assert rejected(lambda: wm.record(c1)), "missed challenge"
c2, _ = wm.issue()
assert wm.reply(c2 + 5, 1, None, b"x" * 32) is None and wm.entries[-1]["type"] == "stray" and wm.open is not None
wm.reply(c2, 1, None, b"c" * 32)
r_ = wm.record(c2)
assert r_["t_prev"] == 1
c3, _ = wm.issue()
now[0] += 2 * 10 ** 6
c4, _ = wm.issue()                                         # the open one timed out: missed, then the next nonce
assert c4 == c3 + 1 and [e["type"] for e in wm.entries[-2:]] == ["missed", "nonce"]
lv = witness_log.log_view(wm.entries)
assert [("t" in c) for c in lv["challenges"]] == [True, False, True, False, False]

# ---------------- the witness as a separate process (witness_proc), a deterministic schedule ----------------
with tempfile.TemporaryDirectory() as tmp:
    # R6: ordinary steps get no witness bytes (no challenge due)
    p = os.path.join(tmp, "quiet.log")
    link = witness_proc.Link(p, b"g" * 32, layout=LAY, m=16, gaps=[])
    for t in range(1, 258):
        link.schedule(t, 0, bytes([t % 256]) * 32)
        link.commit(t, bytes([(t + 7) % 256]) * 32)
    link.close()
    st = witness_log.state(witness_log.read(p))
    assert link.received == 0 and len(st["chain"]) == 258 and not st["challenges"] and st["plan"]["test"]
    # R6, R7: two challenges at 200 ms and 350 ms after the witness started; the prover answers for its own state (the
    # commits it has sent, the steps it has announced since): the channel is ordered, so the log before the reply has
    # them
    G = [200_000_000, 150_000_000]
    p = os.path.join(tmp, "witness.log")
    link = witness_proc.Link(p, b"g" * 32, layout=LAY, m=16, gaps=G, secret=b"s")
    for t in range(1, 4):
        link.schedule(t, 0, bytes([t]) * 32)
        link.commit(t, bytes([100 + t]) * 32)
    cid, nonce, kind = link.nonces.get(timeout=30)
    assert (cid, kind) == (0, "lane128") and link.draws.empty(), "nothing but the nonce"
    assert link.received == 1 + witness.NONCE.size
    link.reply(cid, 3, None, b"r" * 32)
    d0 = link.draw(cid, 30)
    link.schedule(4, 0, b"\4" * 32)
    cid, nonce1, kind = link.nonces.get(timeout=30)
    link.reply(cid, 3, 4000, b"s" * 32)                    # commit 3 sent, step 4 announced
    d1 = link.draw(cid, 30)
    link.commit(4, b"\x68" * 32)
    link.close()
    raw = open(p, "rb").read()
    receipt = json.loads(raw.splitlines()[-1])["sha256"]
    E = witness_log.read(p, receipt)
    nonces = [e for e in E if e["type"] == "nonce"]
    assert [e["scheduled_ns"] for e in nonces] == [200_000_000, 350_000_000], "the schedule is the gaps"
    r0, r1 = witness_log.challenge_record(E, 0), witness_log.challenge_record(E, 1)
    assert (r0["t"], r0["nonce2"], r1["nonce2"], r1["t"], r1["pending"]) == (3, d0, d1, 3, 1) and r1["nonce"] == nonce1
    for i, e in enumerate(E):
        if e["type"] == "draw":
            assert E[i - 1]["type"] == "reply" and E[i - 1]["cid"] == e["cid"] and E[i - 1]["t_ns"] <= e["t_ns"]
    # the same message sequence through the in-process witness gives the same log (times aside)
    wi = witness.Witness(b"s", None, m=16, clock=itertools.count().__next__)
    for e in E[1:]:
        if e["type"] == "genesis":
            wi.genesis(bytes.fromhex(e["R"]), bytes.fromhex(e["L"]))
        elif e["type"] == "sched":
            wi.schedule(e["t"], e["j"], bytes.fromhex(e["S"]))
        elif e["type"] == "commit":
            wi.commit(e["t"], bytes.fromhex(e["R"]))
        elif e["type"] == "nonce":
            wi.issue(e["scheduled_ns"])
        elif e["type"] == "reply":
            wi.receive_reply(e["cid"], bytes.fromhex(e["reply"]))

    def untimed(E_):
        return [{k: v for k, v in e.items() if k != "t_ns"} for e in E_]
    assert untimed(wi.entries) == untimed(E), "sealed file = in-process log"
    # R7: same key and schedule, no steps at all: the same arrival times and nonces
    p2 = os.path.join(tmp, "witness2.log")
    link2 = witness_proc.Link(p2, b"g" * 32, layout=LAY, m=16, gaps=G, secret=b"s")
    for _ in range(2):
        c_, _, _ = link2.nonces.get(timeout=30)
        link2.reply(c_, 0, None, b"q" * 32)
        link2.draw(c_, 30)
    link2.close()
    n2s = [e for e in witness_log.read(p2) if e["type"] == "nonce"]
    assert [(e["nonce"], e["scheduled_ns"]) for e in n2s] == [(e["nonce"], e["scheduled_ns"]) for e in nonces]
    # the seal and the receipt: any edit, cut, addition or reordering is caught
    lines = raw.splitlines(keepends=True)

    def reseal(ls):
        body = b"".join(ls)
        return body + witness.encoded(dict(type="close", entries=len(ls), sha256=hashlib.sha256(body).hexdigest()))

    def tampered(data, rc=receipt):
        q = os.path.join(tmp, "tampered.log")
        open(q, "wb").write(data)
        try:
            witness_log.state(witness_log.read(q, rc))
            return False
        except verify.Reject:
            return True
    i = next(i for i, ln in enumerate(lines) if b'"type":"commit"' in ln)
    e_ = json.loads(lines[i])
    edit = witness.encoded(dict(e_, R=("0" if e_["R"][0] != "0" else "1") + e_["R"][1:]))
    assert not tampered(raw)
    assert tampered(b"".join(lines[:i] + [edit] + lines[i + 1:])), "an edited line"
    assert tampered(reseal(lines[:i] + [edit] + lines[i + 1:-1])), "edited and resealed: not the receipt's file"
    assert not tampered(reseal(lines[:i] + [edit] + lines[i + 1:-1]), None), "(without the receipt it parses)"
    for bad in (dict(e_, R=e_["R"][:-2]), dict(e_, t=-1), dict(e_, extra=0), dict(e_, type="cut")):
        assert tampered(reseal(lines[:i] + [witness.encoded(bad)] + lines[i + 1:-1]), None), f"malformed entry {bad}"
    assert tampered(b"".join(lines[:-1])), "close line cut off"
    assert tampered(raw[:-1]) and tampered(raw + b"{}\n"), "truncated, or data after the close line"
    assert tampered(raw.replace(b'"type":"plan"', b'"type": "plan"')), "noncanonical line"
    sw = list(lines[:-1])
    sw[i - 1], sw[i] = sw[i], sw[i - 1]                    # a commit before its announcement, resealed
    assert tampered(reseal(sw)) and tampered(reseal(sw), None), "reordered: receipt and order rules"

    # ---------------- C5: the witness's log file holds only commitments ----------------
    # A session through the process with every line type of SPEC 6.5: plan, genesis, sched, commit, a challenge
    # answered (nonce, reply, draw), one not answered in time (missed) and its late reply (stray), close. Every field of
    # every line must be a commitment, nonce or reply (a stray's: the framed reply) of its fixed size, an index, a time,
    # a declared plan field or the seal (witness_log.CLASS); nothing else.
    p5 = os.path.join(tmp, "c5.log")
    link = witness_proc.Link(p5, b"g" * 32, layout=LAY, m=16, gaps=[100_000_000, 50_000_000], reply_timeout_ns=40_000_000,
                             secret=b"s")
    link.schedule(1, 0, b"\1" * 32)
    link.commit(1, b"\x65" * 32)
    link.schedule(2, 0, b"\2" * 32)
    c_, _, _ = link.nonces.get(timeout=30)
    link.reply(c_, 1, 3001, b"r" * 32)                     # commit 1 sent, step 2 parked at gate 3001
    assert link.draw(c_, 30) is not None
    c_, _, _ = link.nonces.get(timeout=30)
    time.sleep(0.15)                                       # past reply_timeout_ns: missed; the late reply is a stray
    link.reply(c_, 1, 3001, b"s" * 32)
    link.commit(2, b"\x66" * 32)
    link.close()
    seen = witness_log.commitments_only(p5)
    types = {"plan", "genesis", "sched", "commit", "nonce", "reply", "draw", "missed", "stray", "close"}
    assert set(seen) == types, seen
    E5 = witness_log.read(p5)
    witness_log.state(E5)
    fields = {}
    for ln in open(p5, "rb"):
        e = json.loads(ln)
        fields.setdefault(e["type"], sorted(e))
    print("C5: every line of the sealed log, by type (count) and field classes:")
    for ty in ("plan", "genesis", "sched", "commit", "nonce", "reply", "draw", "missed", "stray", "close"):
        print(f"  {ty} ({seen[ty]}): " + ", ".join(f"{k} = {witness_log.CLASS[k]}" for k in fields[ty] if k != "type"))
    L5 = open(p5, "rb").read().splitlines(keepends=True)

    def c5_both(ls, rc=None):
        """(the C5 check rejects, the strict reader with the order rules rejects) for these lines."""
        q = os.path.join(tmp, "c5_bad.log")
        open(q, "wb").write(b"".join(ls))
        return rejected(lambda: witness_log.commitments_only(q)), rejected(lambda: witness_log.state(witness_log.read(q, rc)))

    def swapped(ty, f):
        """The body with the first line of type ty replaced by f(entry), resealed (the seal then holds: only the
        content can catch it)."""
        k_ = next(k for k, ln in enumerate(L5) if json.loads(ln)["type"] == ty)
        return reseal(L5[:k_] + [witness.encoded(f(json.loads(L5[k_])))] + L5[k_ + 1:-1])
    assert c5_both(L5) == (False, False), "the honest file"
    # a forbidden field added to a line (resealed): a slot list, a label, a record, a key, a token, tensor bytes
    sl5 = np.array([5, 9, 11, 12, 40], dtype="<i8").tobytes().hex()
    for ty, extra in (("sched", dict(slots=sl5)), ("commit", dict(label="active")), ("reply", dict(record="ab" * 32)),
                      ("genesis", dict(key="6b" * 32)), ("draw", dict(tok=17)), ("nonce", dict(kv="00" * 1024)),
                      ("missed", dict(slot=5)), ("stray", dict(note="x")), ("plan", dict(slots=sl5))):
        bad = swapped(ty, lambda e: dict(e, **extra))
        assert c5_both([bad]) == (True, True), (ty, extra)
    # an allowed field with other content: a slot list in a commitment's place, a short or long commitment, free text
    # in a plan field, an index that is not an integer, a stray whose raw bytes are not a framed reply
    for ty, k, v in (("sched", "S", sl5), ("commit", "R", "ab" * 33), ("genesis", "R", "ab" * 31), ("genesis", "L", "ab" * 33),
                     ("plan", "kind", "lane128 slots 5,9,11"), ("plan", "version", "x"), ("plan", "m", -1),
                     ("nonce", "t_ns", "12"), ("reply", "cid", 1.0), ("sched", "t", True), ("draw", "nonce2", "AB" * 32),
                     ("stray", "raw", "53" + "00" * 72), ("reply", "reply", {"t": 1})):
        bad = swapped(ty, lambda e: dict(e, **{k: v}))
        assert c5_both([bad]) == (True, True), (ty, k, v)
    # the close line itself: only the count and the seal
    close5 = json.loads(L5[-1])
    for extra in (dict(note="x"), dict(sha256=close5["sha256"][:-2])):
        assert c5_both(L5[:-1] + [witness.encoded(dict(close5, **extra))])[0], extra
    print("C5: 10 line types, every field classified; 9 forbidden fields, 12 wrong contents and 2 close-line edits "
          "rejected (by the C5 check and by the strict reader)")
print("witness test: all checks passed")
if len(sys.argv) > 1:                  # result file (every assert above passed)
    json.dump(dict(passed=True, meta=rowmeta.recheck(M0, __file__, FILES)), open(sys.argv[1], "w"), indent=1)
