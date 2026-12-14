"""Attribution test (the review's cases): partial reuse of a 16-slot block, a superseded writer with identical bytes
(KV and workspace), a partly overwritten workspace with a forward parked between layers. A small image without the
model's weights (one pair of stand-in MLP weights shared by all 64 layers), the witness attached, option meta_chain
and ws_chain on.

The verifier's attribution must equal an independent reference: last writer per slot from the committed write lists
in order, last writer per 1 KiB of workspace by painting each commit's forward footprint in order (prover.act_layout,
not the verifier's footprint list), the parked step painted up to its gate. Cheats that name a superseded writer
whose bytes are identical to the current ones must be rejected; with the root or owner map the prover used to state
(the protocol before the ledger root and the last-writer map went into the chain), they are accepted.

    python scripts/attribution_test.py"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b3k  # noqa: E402
import prover  # noqa: E402
import verify  # noqa: E402
import witness  # noqa: E402
from run_harness import ActOracle  # noqa: E402

KB = 1024
LAYER = 7                                   # KV layer the aimed elements read
BLOCK = 5                                   # the 16-slot block of the partial-reuse case
keys = prover.Keys(b"prover secret (attribution test)", b"verifier secret (attribution test)")
fkeys = dict(kvfill=keys.kvfill, pad=keys.pad)
NB, WS = 128, 256 << 20                     # 2,048 slots; 256 MiB workspace
free0 = torch.cuda.mem_get_info()[0]
kvb = NB * 16 * prover.L * prover.SLOT
img = prover.Image(NB, keys, WS, margin_bytes=free0 - kvb - WS - (1536 << 20), load_weights=False, ws_chain=True,
                   meta_chain=True)
g = torch.Generator(device="cuda").manual_seed(7)
Wg = (torch.randn(25600, 5120, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
Wd = (torch.randn(5120, 25600, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
for l_ in range(prover.L):
    img.wmap[f"model.layers.{l_}.mlp.gate_proj.weight"] = Wg
    img.wmap[f"model.layers.{l_}.mlp.down_proj.weight"] = Wd
WIT = witness.Witness(b"witness secret (attribution test)", img.chainlog[0], m=16, kind="lane128")
img.link = WIT
ORACLE = ActOracle(img)
fails = []


CHECKS = []


def check(cond, what):
    CHECKS.append(dict(ok=bool(cond), what=what))
    print(("  ok    " if cond else "  FAIL  ") + what)
    if not cond:
        fails.append(what)


def writes(req, pos, slots):
    return np.stack([np.full(len(slots), req), np.asarray(pos), np.asarray(slots)], 1).astype(np.int64)


# ---------------- the independent reference ----------------
def ref_slots(T):
    """slot -> (commit, request) of its last write, from the committed write lists in order."""
    own = {}
    for t in range(1, T + 1):
        for req, _, s in img.wlog[t]:
            if s >= 0:
                own[int(s)] = (t, int(req))
    return own


def ref_workspace(T, parked=None):
    """Owner per 1 KiB of workspace (forward ids): each forward's footprint painted in order (commit by commit, step by
    step within a commit, token counts from the committed write lists' lengths per announced step); the parked step
    (t, n, gate) painted up to what it had written at its gate (x0, plus the gate GEMM pieces before the gate in
    layer 0)."""
    own = np.full(WS // KB, -1, dtype=np.int64)
    for t in range(1, T + 1):
        j = 0
        while (t, j) in img.schedslots:
            n = len(img.schedslots[(t, j)]) // 8
            own[:prover.act_layout(n, prover.act_pieces(n))["end"] // KB] = verify.fid(t, j)
            j += 1
    if parked is not None:
        t, n, gate = parked
        t = verify.fid(t)
        lay = prover.act_layout(n, prover.act_pieces(n))
        k = lay["npieces"] if gate // 1000 >= 1 else min(gate % 1000, lay["npieces"])
        own[:lay["x0_bytes"] // KB] = t
        for a in lay["pieces"][:k]:
            own[a // KB:(a + lay["piece_bytes"]) // KB] = t
    return own


# ---------------- challenge plumbing ----------------
def challenge_between(targets, per=2):
    cid, nonce = WIT.issue()
    ch = img.challenge(nonce, 1, "lane128")
    nonce2 = WIT.reply(cid, ch["t"], None, ch["response"])
    found = img.find_elements(ch, targets, per, seed=cid)
    picks = sorted({p for v in found.values() for p in v})
    ev = img.evidence(ch, nonce2, 0, picks=picks)
    chrec = verify.challenge_record(img.proof_view(), WIT.record(cid), ch, WIT.chain, WIT.sched)
    return ch, ev, chrec, found


def verify_all(chrec, ev, inflight=frozenset(), labels_from=None):
    """labels_from: the challenge record whose last commit gives the active requests (the old protocol's
    comparisons: the honest one)."""
    pub = img.proof_view()
    labinfo = verify.active_requests(pub, labels_from or chrec, WIT.chain)
    stats, ok, bad = {}, [], []
    for el in ev["elements"]:
        try:
            verify.verify_element(pub, chrec, fkeys, el, stats, WIT.chain, labinfo, inflight, act_oracle=ORACLE)
            ok.append(el)
        except verify.Reject as e:
            bad.append(((el["lane"], el["seg"]), str(e)))
    ORACLE.restore()
    return ok, bad, stats


def attributions(els):
    """(kind, slot or chunk) -> the writer the accepted evidence named."""
    out = {}
    for el in els:
        for rd in el["reads"]:
            if rd["kind"] == "act":
                out[("act", rd["c"])] = rd["owner"]
            elif rd["kind"] == "kv" and "write_t" in rd:
                out[("kv", rd["slot"])] = (rd["write_t"], rd["hdr"]["req"])
    return out


def kv_target(s):
    lo = LAYER * img.layer_bytes + s * prover.SLOT
    return ("kv", lo, lo + prover.SLOT)


# ---------------- commits ----------------
A, B, C, D = 1, 2, 3, 4
blk = list(range(16 * BLOCK, 16 * BLOCK + 16))
reuse = blk[:5]
t0 = time.time()
# commit 1: request A fills the block (positions 0..15), request C 1,008 tokens elsewhere (a large forward)
img.step(np.concatenate([writes(A, range(16), blk), writes(C, range(1008), range(1024, 2032))]))
# request A is finished; commit 2: request B reuses the block's first five slots (positions 0..4). Its KV rows are left
# as they were, so the five slots hold bytes identical to A's: only the ledger can tell the two writers apart
orig = img.forward_proxy
img.forward_proxy = lambda *a, **k: orig(*a, **dict(k, write_kv=False))
img.step(writes(B, range(5), reuse))
del img.forward_proxy
T = img.t
e1 = prover.act_layout(1024, prover.act_pieces(1024))["end"]
e2 = prover.act_layout(5, prover.act_pieces(5))["end"]
print(f"commits 1, 2 done ({time.time() - t0:.1f} s); workspace footprints {e1 / 2**20:.2f} MiB, {e2 / 2**20:.2f} MiB")

# ---------------- 1. between steps: partial reuse, two writers in the workspace ----------------
print("1. challenge between steps (after commit 2)")
rs, rw = ref_slots(T), ref_workspace(T)
acts = [("act", 0, e2), ("act", e2, e1), ("act", e1, WS)]
ch, ev, chrec, found = challenge_between([kv_target(s) for s in blk] + acts)
ok, bad, stats = verify_all(chrec, ev)
check(not bad, f"honest: {len(ok)}/{len(ev['elements'])} aimed elements accepted {bad[:2]}")
att = attributions(ok)
hit = {s for (k, s) in att if k == "kv" and s in blk}
check(len(hit) >= 12, f"elements reached {len(hit)}/16 slots of the block")
check(all(att[("kv", s)] == rs[s] for s in hit), "every slot of the block: the writer the verifier accepted = reference")
check(all(att[("kv", s)] == (2, B) for s in hit if s in reuse) and
      all(att[("kv", s)] == (1, A) for s in hit if s not in reuse), "five reused slots -> commit 2 (B), eleven -> commit 1 (A)")
ac = [c for (k, c) in att if k == "act"]
check(all(att[("act", c)] == rw[c] for c in ac), f"{len(ac)} workspace reads: the writer accepted = reference "
      f"({sorted(set(rw[c] for c in ac))} seen)")
st = chrec["stair"]
check(all(verify.stair_owner(st, c) == rw[c] for c in range(WS // KB)), "chained last-writer map = painted reference, all 262,144 KiB")
led = img.ledger_at(T).reshape(-1, 32)
check(all(led[s].tobytes() == img.dmsg[t][32 * i:32 * i + 32]
          for s, (t, _) in rs.items() for i in [int(np.nonzero(img.wlog[t][:, 2] == s)[0][-1])]),
      "ledger at T names the reference's last record for every written slot")

# 1a. superseded KV writer, identical bytes: the prover names A's records (commit 1) for the five reused slots and
# keeps A's entries in the ledger; record, KV path and ledger path are all valid, only the ledger root differs
print("1a. cheat: A's superseded records for the five reused slots (KV bytes identical)")
save_led, save_hid = img.ledger[reuse].clone(), img.hiddig[reuse].clone()
save_t, save_i = img.last_t[reuse].copy(), img.last_i[reuse].copy()
save_tab = img.slot_rows(reuse)


def name_A(slots):
    """A's ledger entry, output digest and record contents back for these slots: A named as the writer."""
    for s in slots:
        i = idx1[s]
        img.ledger[s] = torch.from_numpy(np.frombuffer(img.dmsg[1][32 * i:32 * i + 32], dtype=np.int32).copy())
        img.hiddig[s] = torch.from_numpy(np.frombuffer(img.hidlog[1][32 * i:32 * i + 32], dtype=np.int32).copy())
        img.last_t[s], img.last_i[s] = 1, i
        img.slot_kvd[s] = np.frombuffer(img.kvdlog[1][32 * i:32 * i + 32], dtype=np.uint8)
        img.slot_hid[s] = np.frombuffer(img.hidlog[1][32 * i:32 * i + 32], dtype=np.uint8)
        img.slot_rp[s], img.slot_step[s] = img.wlog[1][i, :2], img.wstep[1][i]


def restore_tab(tab):
    for s, (kvd, hid, rq, ps, stp) in tab.items():
        img.slot_kvd[s] = np.frombuffer(kvd, dtype=np.uint8)
        img.slot_hid[s] = np.frombuffer(hid, dtype=np.uint8)
        img.slot_rp[s], img.slot_step[s] = (rq, ps), stp
idx1 = {int(s): i for i, s in enumerate(img.wlog[1][:, 2])}
name_A(reuse)
cid, nonce = WIT.issue()
ch = img.challenge(nonce, 1, "lane128")
nonce2 = WIT.reply(cid, ch["t"], None, ch["response"])
picks = sorted({p for v in img.find_elements(ch, [kv_target(s) for s in reuse], 3, seed=cid).values() for p in v})
ev = img.evidence(ch, nonce2, 0, picks=picks)
chrec = verify.challenge_record(img.proof_view(), WIT.record(cid), ch, WIT.chain, WIT.sched)
ok, bad, _ = verify_all(chrec, ev)
check(len(picks) > 0 and len(bad) == len(picks), f"rejected {len(bad)}/{len(picks)} ({sorted({r for _, r in bad})})")
# the old protocol: the prover stated the ledger root (and a label array); a consistent cheater states the root of the
# ledger it keeps
stated = dict(chrec, ledger_root=img.ledger_root_now())
ok2, bad2, st2 = verify_all(stated, ev, labels_from=chrec)
named = attributions(ok2)
check(not bad2 and any(named.get(("kv", s)) == (1, A) for s in reuse),
      f"with the prover-stated ledger root: {len(ok2)}/{len(picks)} accepted, attributed to A (labelled "
      f"{ {k: v for k, v in st2.items() if k.startswith('label_')} }) {sorted({r for _, r in bad2})}")
img.ledger[reuse], img.hiddig[reuse] = save_led, save_hid
img.last_t[reuse], img.last_i[reuse] = save_t, save_i
restore_tab(save_tab)

# 1b. superseded workspace writer, identical bytes: in the first 256 KiB (commit 2's), the bytes commit 1's forward
# had left there are put back and the owner map names commit 1; its replay matches those bytes
print("1b. cheat: commit 1 named for workspace bytes commit 2 overwrote (bytes put back: identical to commit 1's)")
R = 256 * KB
save_ws = img.workspace[:R].clone()
save_own = img.act_owner[:R // KB].copy()
rep1 = ORACLE(verify.fid(1), img.fwdlog[verify.fid(1)], None)
ORACLE.restore()
img.workspace[:R].copy_(torch.frombuffer(bytearray(rep1[:R]), dtype=torch.uint8))
img.act_owner[:R // KB] = verify.fid(1)
cid, nonce = WIT.issue()
ch = img.challenge(nonce, 1, "lane128")
nonce2 = WIT.reply(cid, ch["t"], None, ch["response"])
picks = sorted({p for v in img.find_elements(ch, [("act", 0, R)], 6, seed=cid).values() for p in v})
ev = img.evidence(ch, nonce2, 0, picks=picks)
chrec = verify.challenge_record(img.proof_view(), WIT.record(cid), ch, WIT.chain, WIT.sched)
ok, bad, _ = verify_all(chrec, ev)
check(len(picks) > 0 and len(bad) == len(picks), f"rejected {len(bad)}/{len(picks)} ({sorted({r for _, r in bad})})")
old = {k: v for k, v in chrec.items() if k != "stair"}          # owner map as the prover stated it, no chained map
ok2, bad2, _ = verify_all(old, ev, labels_from=chrec)
check(not bad2, f"without the chained last-writer map: {len(ok2)}/{len(picks)} accepted")
img.workspace[:R].copy_(save_ws)
img.act_owner[:R // KB] = save_own

# ---------------- 2. a forward parked between layers ----------------
print("2. challenge during a step: request D (300 tokens), forward parked between layers")
w3 = writes(D, range(300), range(300, 600))
n3 = 300
targets = None


def parked_targets(gate):
    lay = prover.act_layout(n3, prover.act_pieces(n3))
    k = lay["npieces"] if gate // 1000 >= 1 else min(gate % 1000, lay["npieces"])
    pe = lay["x0_bytes"] + k * lay["piece_bytes"]
    return pe, [("act", 0, lay["x0_bytes"]), ("act", lay["x0_bytes"], pe), ("act", pe, e1), ("act", e1, WS)]


ch, snap = img.step_with_pause(w3, None, delay_s=0.003, pieces=prover.act_pieces(n3), kind="lane128",
                               issue=WIT.issue, reply=WIT.reply)
gate = ch["gate"] if "gate" in ch else WIT.record(ch["cid"])["gate"]
pe, targets = parked_targets(gate)
print(f"  parked at gate {gate} (layer {gate // 1000}); parked footprint {pe / 2**20:.2f} MiB")
found = img.find_elements(ch, targets, 3, seed=ch["cid"])
picks = sorted({p for v in found.values() for p in v})
ev = img.evidence(ch, ch["nonce2"], 0, snap, picks=picks)
chrec = verify.challenge_record(img.proof_view(), WIT.record(ch["cid"]), ch, WIT.chain, WIT.sched)
inflight = chrec["inflight_set"]
ok, bad, stats = verify_all(chrec, ev, inflight)
check(not bad, f"honest: {len(ok)}/{len(picks)} aimed elements accepted {bad[:2]}")
rw = ref_workspace(T, parked=(T + 1, n3, gate))
att = attributions(ok)
ac = [c for (k, c) in att if k == "act"]
check(all(att[("act", c)] == rw[c] for c in ac),
      f"{len(ac)} workspace reads: writer accepted = reference ({sorted(set(int(rw[c]) for c in ac))} seen)")
check(verify.fid(T + 1) in {att[("act", c)] for c in ac} and verify.fid(1) in {att[("act", c)] for c in ac},
      "reads on both sides of the parked boundary (parked step, commit 1)")
# 2a. the parked step's range claimed by commit 1 (as if the forward had not got that far)
print("2a. cheat: part of the parked step's footprint attributed to commit 1")
lo = prover.act_layout(n3, prover.act_pieces(n3))["x0_bytes"] // KB
snap["act_owner"][lo:pe // KB] = verify.fid(1)
picks = sorted({p for v in img.find_elements(ch, [("act", lo * KB, pe)], 6, seed=ch["cid"] + 7).values() for p in v})
ev = img.evidence(ch, ch["nonce2"], 0, snap, picks=picks)
ok, bad, _ = verify_all(chrec, ev, inflight)
check(len(picks) > 0 and len(bad) == len(picks), f"rejected {len(bad)}/{len(picks)} ({sorted({r for _, r in bad})})")

# ---------------- 3. every commit's update on its own ----------------
print("3. ledger and last-writer-map updates, commit by commit")
for t in range(1, img.t + 1):
    op = img.transition_opening(t)
    try:
        verify.verify_transition(img.proof_view(), op, WIT.chain, WIT.sched)
        check(True, f"commit {t}: {op['n']} records, {len(op['chunks'])} ledger chunks, map {op['stair']}")
    except verify.Reject as e:
        check(False, f"commit {t}: {e}")
op = img.transition_opening(2)
bad_op = dict(op, chunks=[(c, bytes(1024), p) for c, _, p in op["chunks"]])      # as if A had never written there
try:
    verify.verify_transition(img.proof_view(), bad_op, WIT.chain, WIT.sched)
    check(False, "commit 2 opened against a ledger without A's entries: accepted")
except verify.Reject as e:
    check(True, f"commit 2 opened against a ledger without A's entries: rejected ({e})")
bad_op = dict(op, stair=[(e2, verify.fid(2))])                                     # commit 1's range dropped
try:
    verify.verify_transition(img.proof_view(), bad_op, WIT.chain, WIT.sched)
    check(False, "commit 2 with commit 1's workspace range dropped from the map: accepted")
except verify.Reject as e:
    check(True, f"commit 2 with commit 1's workspace range dropped from the map: rejected ({e})")

# ---------------- 3b. decode steps committed together, the workspace attributed forward by forward ----------------
print("3b. two decode steps in one commit: request E (200 tokens), then request F (16 tokens)")
img.set_batching(8)
TB = img.t + 1
img.step(writes(5, range(200), range(700, 900)), decode_only=True)
img.step(writes(6, range(16), range(900, 916)), decode_only=True)
eb0 = prover.act_layout(200, prover.act_pieces(200))["end"]
eb1 = prover.act_layout(16, prover.act_pieces(16))["end"]
e3 = prover.act_layout(n3, prover.act_pieces(n3))["end"]
check(img.t == TB - 1 and img.pend_steps == 2, "both steps pending, one commit to come")
acts = [("act", 0, eb1), ("act", eb1, eb0), ("act", eb0, e3), ("act", e3, e1)]
ch, ev, chrec, found = challenge_between(acts, per=3)       # the challenge commits them (announced before the nonce)
check(chrec["t"] == TB and img.t == TB, f"reply names commit {chrec['t']} (the batch, committed after the nonce)")
ok, bad, _ = verify_all(chrec, ev)
check(not bad, f"honest: {len(ok)}/{len(ev['elements'])} aimed elements accepted {bad[:2]}")
rw = ref_workspace(img.t)
att = attributions(ok)
ac = [c for (k, c) in att if k == "act"]
seen = {att[("act", c)] for c in ac}
check(all(att[("act", c)] == rw[c] for c in ac), f"{len(ac)} workspace reads: writer accepted = reference")
check({verify.fid(TB, 0), verify.fid(TB, 1)} <= seen, "reads by both forwards of the commit (step 0 beyond step 1's end)")
check(all(verify.stair_owner(chrec["stair"], c) == rw[c] for c in range(WS // KB)), "chained map = painted reference")
op = img.transition_opening(TB)
try:
    verify.verify_transition(img.proof_view(), op, WIT.chain, WIT.sched)
    check(True, f"commit {TB}: {len(op['fwd_slots'])} steps, map {op['stair'][:3]}")
except verify.Reject as e:
    check(False, f"commit {TB}: {e}")
for name, bad_op in (("steps' slot lists swapped", dict(op, fwd_slots=op["fwd_slots"][::-1])),
                     ("the second step left out", dict(op, fwd_slots=op["fwd_slots"][:1])),
                     ("one forward for the whole commit", dict(op, stair=verify.stair_update(op["stair_prev"], eb0, verify.fid(TB, 0))))):
    try:
        verify.verify_transition(img.proof_view(), bad_op, WIT.chain, WIT.sched)
        check(False, f"commit {TB} with {name}: accepted")
    except verify.Reject as e:
        check(True, f"commit {TB} with {name}: rejected ({e})")
# 3c. step 1 named for bytes only step 0 wrote; step 0 named for bytes step 1 overwrote (bytes put back)
print("3c. cheats: the commit's other forward named as the writer")
save_ws, save_own = img.workspace[:eb0].clone(), img.act_owner[:eb0 // KB].copy()
f0, f1 = verify.fid(TB, 0), verify.fid(TB, 1)
img.act_owner[eb1 // KB:eb0 // KB] = f1
rep0 = ORACLE(f0, 200, None)
ORACLE.restore()
img.workspace[:eb1].copy_(torch.frombuffer(bytearray(rep0[:eb1]), dtype=torch.uint8))
img.act_owner[:eb1 // KB] = f0
cid, nonce = WIT.issue()
ch = img.challenge(nonce, 1, "lane128")
nonce2 = WIT.reply(cid, ch["t"], None, ch["response"])
for name, lo_, hi_ in (("step 1 named beyond its footprint", eb1, eb0), ("step 0 named where step 1 overwrote (bytes put back)", 0, eb1)):
    picks = sorted({p for v in img.find_elements(ch, [("act", lo_, hi_)], 6, seed=cid + lo_).values() for p in v})
    ev = img.evidence(ch, nonce2, 0, picks=picks)
    chrec = verify.challenge_record(img.proof_view(), WIT.record(cid), ch, WIT.chain, WIT.sched)
    ok, bad, _ = verify_all(chrec, ev)
    check(len(picks) > 0 and len(bad) == len(picks), f"{name}: rejected {len(bad)}/{len(picks)} ({sorted({r for _, r in bad})})")
img.workspace[:eb0].copy_(save_ws)
img.act_owner[:eb0 // KB] = save_own
img.set_batching(0)

# ---------------- 5. every commit checked: the prover drops older step lists ----------------
print("5. every commit's update checked at each challenge; the prover drops what no later proof needs")
WIT.mt, img.every_commit = 0, True
A_led = {s: img.dmsg[1][32 * idx1[s]:32 * idx1[s] + 32] for s in reuse}
A_hid = {s: img.hidlog[1][32 * idx1[s]:32 * idx1[s] + 32] for s in reuse}
A_tab = {s: (img.kvdlog[1][32 * idx1[s]:32 * idx1[s] + 32], A_hid[s], int(img.wlog[1][idx1[s], 0]),
             int(img.wlog[1][idx1[s], 1]), int(img.wstep[1][idx1[s]])) for s in reuse}


def challenge_every(targets, tag):
    cid, nonce = WIT.issue()
    ch = img.challenge(nonce, 1, "lane128")
    nonce2 = WIT.reply(cid, ch["t"], None, ch["response"])
    wrec, pub = WIT.record(cid), img.proof_view()
    ops = [img.transition_opening(u) for u in witness.draw_commits(wrec["nonce2"], wrec["mt"], wrec["t_prev"], wrec["t"])]
    verify.check_transitions(pub, wrec, ops)
    bad_t = []
    for op in ops:
        try:
            verify.verify_transition(pub, op, WIT.chain, WIT.sched)
        except verify.Reject as e:
            bad_t.append((op["t"], str(e)))
    check(len(ops) == wrec["t"] - wrec["t_prev"] and not bad_t,
          f"{tag}: every commit since the previous challenge ({wrec['t_prev'] + 1}..{wrec['t']}): {len(ops)} updates ok {bad_t}")
    picks = sorted({p for v in img.find_elements(ch, targets, 3, seed=cid).values() for p in v})
    ev = img.evidence(ch, nonce2, 0, picks=picks)
    chrec = verify.challenge_record(pub, wrec, ch, WIT.chain, WIT.sched)
    return ch, ev, chrec


ch, ev, chrec = challenge_every([kv_target(s) for s in blk] + [("act", 0, e1)], "5a")
ok, bad, stats = verify_all(chrec, ev)
kvr = [rd for el in ev["elements"] for rd in el["reads"] if rd["kind"] == "kv" and not rd.get("inflight")]
check(chrec["every_commit"] and not bad, f"honest: {len(ok)}/{len(ev['elements'])} aimed elements accepted {bad[:2]}")
check(kvr and all("write_t" not in rd for rd in kvr) and all(not el["steps"] for el in ev["elements"]),
      f"{len(kvr)} KV reads opened without any step list")
h0 = img.history_bytes()
img.prune(ch["t"])
h1 = img.history_bytes()
stair_commits = {verify.fid_split(f)[0] for _, f in img.stairlog[ch["t"]]}
check(set(img.dmsg) <= stair_commits | {ch["t"]} and 2 not in img.dmsg,
      f"pruned at commit {ch['t']}: per-commit logs kept for commits {sorted(img.dmsg)} (the workspace map names "
      f"{sorted(stair_commits)}); history {h0['bytes'] / 1e6:.2f} -> {h1['bytes'] / 1e6:.2f} MB")
img.step(writes(7, range(8), range(2032, 2040)))      # one more step, then a challenge reading old records again
ch, ev, chrec = challenge_every([kv_target(s) for s in blk] + [("act", 0, e1)], "5b")
ok, bad, stats = verify_all(chrec, ev)
hit = {rd["slot"] for el in ok for rd in el["reads"] if rd["kind"] == "kv" and rd["slot"] in blk}
check(not bad and len(hit) >= 8, f"after pruning: {len(ok)}/{len(ev['elements'])} accepted, {len(hit)} block slots "
      f"read (records from commits 1 and 2, whose step lists are gone from the prover)")
# 5c. A's superseded records named again for the reused slots (ledger entry, output digest, record contents): the
# record matches its (cheated) ledger entry, but the entry is not under Λ_T
print("5c. cheat: A's superseded records for the five reused slots, every commit checked")
sv_led, sv_hid, sv_tab = img.ledger[reuse].clone(), img.hiddig[reuse].clone(), img.slot_rows(reuse)
for s in reuse:
    img.ledger[s] = torch.from_numpy(np.frombuffer(A_led[s], dtype=np.int32).copy())
    img.hiddig[s] = torch.from_numpy(np.frombuffer(A_hid[s], dtype=np.int32).copy())
restore_tab(A_tab)
ch, ev, chrec = challenge_every([kv_target(s) for s in reuse], "5c")
ok, bad, _ = verify_all(chrec, ev)
check(ev["elements"] and len(bad) == len(ev["elements"]), f"rejected {len(bad)}/{len(ev['elements'])} ({sorted({r for _, r in bad})})")
img.ledger[reuse], img.hiddig[reuse] = sv_led, sv_hid
restore_tab(sv_tab)
img.prune(ch["t"])

print("4. public record and witness log")
try:
    verify.check_public(img.public(), WIT.log())
    check(True, f"only {sorted(verify.PUBLIC_FIELDS)} public; witness log: chain values, slot-list commitments, replies")
except verify.Reject as e:
    check(False, f"public record: {e}")
check(img.public()["key_commitment"] == verify.key_commitment(img.private_inputs()["keys"]), "keys match the commitment")
try:
    verify.statement(img.public(), dict(img.private_inputs(), keys=dict(img.private_inputs()["keys"], chain=bytes(32))))
    check(False, "other keys accepted")
except verify.Reject as e:
    check(True, f"other keys: rejected ({e})")
print(f"attribution test: {'all checks passed' if not fails else f'{len(fails)} FAILED'} ({time.time() - t0:.0f} s)")
if len(sys.argv) > 1:                  # result file: every check, its outcome, how it was made
    import json
    import rowmeta
    json.dump(dict(passed=not fails, checks=CHECKS, seconds=round(time.time() - t0, 1),
                   meta=rowmeta.meta(__file__, extra_files=rowmeta.src_files())), open(sys.argv[1], "w"), indent=1)
sys.exit(1 if fails else 0)
