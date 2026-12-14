"""CPU test of the witness's rules and the sample check (no GPU)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np  # noqa: E402
import verify  # noqa: E402
import witness  # noqa: E402

K = b"k" * 32
clock = iter(np.arange(0, 1000, 1.0)).__next__
w = witness.Witness(b"s", b"g" * 32, m=16, clock=clock)
pub = dict(nlanes=4224, G=16, S=600, C=1, keys=dict(chain=K))


def raises(f, exc):
    try:
        f()
    except exc:
        return True
    return False


# order of commits and schedule messages
w.schedule(1, 0, b"S" * 32); w.commit(1, b"R" * 32)
assert raises(lambda: w.commit(3, b"x" * 32), witness.ProtocolError), "commit out of order"
assert raises(lambda: w.schedule(1, 0, b"x" * 32), witness.ProtocolError), "schedule for a past commit"
assert raises(lambda: w.schedule(2, 1, b"x" * 32), witness.ProtocolError), "schedule j=1 before j=0"
# between steps: reply for T
cid, n = w.issue()
assert raises(lambda: w.issue(), witness.ProtocolError), "two open challenges"
assert raises(lambda: w.reply(cid, 2, None, b"r" * 32), witness.ProtocolError), "reply for a commit not announced"
n2 = w.reply(cid, 1, None, b"r" * 32)
r0 = w.record(cid)
assert r0["inflight"] is None and r0["prev_response"] is None and r0["t"] == 1
# the draw depends on the reply: another reply gives another nonce2
w2 = witness.Witness(b"s", b"g" * 32, m=16, clock=clock)
w2.schedule(1, 0, b"S" * 32); w2.commit(1, b"R" * 32)
c2, _ = w2.issue()
assert w2.reply(c2, 1, None, b"q" * 32) != n2, "nonce2 must depend on the reply"
# mid-step: announced step in flight; announcing after the nonce does not count
w.schedule(2, 0, b"T" * 32)
cid, n = w.issue()
n2b = w.reply(cid, 1, 7003, b"s" * 32)
r1 = w.record(cid)
assert r1["inflight"] == 2 and r1["gate"] == 7003 and r1["prev_response"] == b"r" * 32 and r1["sched"] == [b"T" * 32]
w.commit(2, b"U" * 32)
# batched: two decode steps announced, committed between nonce and reply
w.schedule(3, 0, b"A" * 32); w.schedule(3, 1, b"B" * 32)
cid, n = w.issue()
w.commit(3, b"V" * 32)
w.reply(cid, 3, None, b"t" * 32)
assert w.record(cid)["inflight"] is None and w.record(cid)["pending"] == 2
# ... but a commit whose steps were announced after the nonce is refused
cid, n = w.issue()
w.schedule(4, 0, b"C" * 32)
w.commit(4, b"W" * 32)
assert raises(lambda: w.reply(cid, 4, None, b"u" * 32), witness.ProtocolError), "late announcement"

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
            gate=5004, pending=1, sched=[S], prev_response=None)
ex = dict(last_step=[], inflight_slots=sl,
          head=dict(n=0, D=bytes(32), L=verify.ledger_root0(pub), W=verify.stair_hash(pub, []), stair=[]))
cr = verify.challenge_record(pub, wrec, ex, [R0])
assert cr["inflight_set"] == {5, 9, 11} and cr["gate"] == 5004
assert raises(lambda: verify.challenge_record(pub, wrec, dict(ex, inflight_slots=sl[:16]), [R0]), verify.Reject)
# late commit: the announced lists (two steps) must match
sl2 = np.array([1, 2], dtype="<i8").tobytes()
S0, S1 = verify.sched_commitment(K, R0, 1, 0, sl), verify.sched_commitment(K, R0, 1, 1, sl2)
wl = dict(wrec, t=1, inflight=None, pending=2, sched=[S0, S1])
D1, L1, W1 = b"d" * 32, b"m" * 32, verify.stair_hash(pub, [])
R1 = verify.chain_value(pub, R0, 1, 3, D1, L1, W1)
ex = dict(ex, head=dict(n=3, D=D1, L=L1, W=W1, stair=[]))
cr = verify.challenge_record(pub, wl, dict(ex, announced=[sl, sl2]), [R0, R1])
assert cr["ledger_root"] == L1
assert raises(lambda: verify.challenge_record(pub, wl, dict(ex, announced=[sl, sl2], head=dict(ex["head"], L=b"x" * 32)),
                                              [R0, R1]), verify.Reject), "ledger root not the chain's"
assert cr["late_slots"] == {5, 9, 11, 1, 2}
assert raises(lambda: verify.challenge_record(pub, wl, dict(ex, announced=[sl]), [R0, R1]), verify.Reject)
assert raises(lambda: verify.challenge_record(pub, wl, dict(ex, announced=[sl2, sl]), [R0, R1]), verify.Reject)
# last-writer map: owner lookup and update (latest first; covered entries drop out)
st = verify.stair_update(verify.stair_update(verify.stair_update([], 4096, 1), 1024, 2), 8192, 3)
assert st == [(8192, 3)], st
st = verify.stair_update(verify.stair_update([], 8192, 1), 2048, 2)
assert [verify.stair_owner(st, c) for c in (0, 1, 2, 7, 8)] == [2, 2, 1, 1, -1]
# commit draw: since the previous challenge, sorted, all of them if few
assert witness.draw_commits(b"x", 8, 10, 14) == [11, 12, 13, 14]
d = witness.draw_commits(b"x", 8, 10, 500)
assert len(d) == 8 and d == sorted(set(d)) and all(10 < u <= 500 for u in d)
assert witness.draw_commits(b"x", 0, 10, 500) == list(range(11, 501))      # mt = 0: every commit since the last one
print("witness test: all checks passed")
if len(sys.argv) > 1:                  # result file (every assert above passed)
    import json
    import rowmeta
    json.dump(dict(passed=True, meta=rowmeta.meta(__file__, extra_files=rowmeta.src_files())), open(sys.argv[1], "w"), indent=1)
