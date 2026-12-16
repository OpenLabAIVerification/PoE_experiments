"""Attribution test (the review's cases): partial reuse of a 16-slot block, a superseded writer with identical bytes
(KV and workspace), a partly overwritten workspace with a forward parked between layers. A small image without the
model's weights (one pair of stand-in MLP weights shared by all 64 layers), the witness attached, option meta_chain
and ws_chain on.

The verifier's attribution must equal an independent reference: last writer per slot from the committed write lists
in order, last writer per 1 KiB of workspace by painting each commit's forward footprint in order (prover.act_layout,
not the verifier's footprint list), the parked step painted up to its gate. Cheats that name a superseded writer
whose bytes are identical to the current ones must be rejected; with the root or owner map the prover used to state
(the protocol before the ledger root and the last-writer map went into the chain), they are accepted.

Every challenge checks every commit's update since the previous one (v1). Batched decode steps waiting for their
commit are announced steps whose forward has finished (SPEC 6.3): a challenge between steps states T and gate -1, one
during a step the parked gate, with several steps in flight; a challenge at every gate of a small step, with and without
a batched step pending; a cheat only the rule for finished steps catches; the boundary of the memory checks (slots
declared after the nonce, records over other data: accepted); malformed evidence at every entry point of the verifier;
a challenge that arrives as a forward ends (gate -1), held until the draw with the drawn reads copied out (SPEC 6.4),
whose commit must take the forward's output rows.
Requirement G1: sampled reads of KV filler, the pad and workspace filler get no credit (each read's class from the
reference: the slot from its address and the committed write lists, the workspace's painted owner), and a prover's
claim cannot turn them into credit.

    python scripts/attribution_test.py"""
import os
import sys
import time

import blake3
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b3k  # noqa: E402
import chal  # noqa: E402
import chal_kb  # noqa: E402
import prover  # noqa: E402
import verify  # noqa: E402
import witness  # noqa: E402
from run_harness import ActOracle  # noqa: E402
import rowmeta  # noqa: E402

FILES = rowmeta.src_files()                 # src/*.py and the scripts imported (run_harness.py, verify_offline.py)
M0 = rowmeta.meta(__file__, extra_files=FILES)      # hashes at the start; checked again when the row is written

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
WIT = witness.Witness(b"witness secret (attribution test)", img.chainlog[0], m=16, kind="lane128",
                      layout=img.layout_commitment)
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
    (t, n, gate, j: step j of commit t; the steps before it in that commit painted whole) painted up to what it had
    written at its gate (x0, plus the gate GEMM pieces before the gate in layer 0)."""
    own = np.full(WS // KB, -1, dtype=np.int64)
    for t in range(1, T + 1):
        j = 0
        while (t, j) in img.schedslots:
            n = len(img.schedslots[(t, j)]) // 8
            own[:prover.act_layout(n, prover.act_pieces(n))["end"] // KB] = verify.fid(t, j)
            j += 1
    if parked is not None:
        t, n, gate, j = (*parked, 0)[:4]
        for j_ in range(j):
            n_ = len(img.schedslots[(t, j_)]) // 8
            own[:prover.act_layout(n_, prover.act_pieces(n_))["end"] // KB] = verify.fid(t, j_)
        t = verify.fid(t, j)
        lay = prover.act_layout(n, prover.act_pieces(n))
        if gate < 0:                                      # -1: that forward has finished too
            own[:lay["end"] // KB] = t
            return own
        k = lay["npieces"] if gate // 1000 >= 1 else min(gate % 1000, lay["npieces"])
        own[:lay["x0_bytes"] // KB] = t
        for a in lay["pieces"][:k]:
            own[a // KB:(a + lay["piece_bytes"]) // KB] = t
    return own


# ---------------- challenge plumbing ----------------
CHECKED, LAST_T = set(), [0]                 # commits whose update a challenge checked; the last challenge's T


def checked(ch):
    """What the verifier does before the elements of challenge ch: every commit's update since the previous challenge
    (v1: a record the ledger names under Λ_T then needs nothing more than its entry), then the challenge record from
    the witness's log."""
    wrec, pub = WIT.record(ch["cid"]), img.proof_view()
    ops = [img.transition_opening(u) for u in witness.draw_commits(wrec["t_prev"], wrec["t"])]
    try:
        verify.check_transitions(pub, wrec, ops)
        for op in ops:
            verify.verify_transition(pub, op, WIT.chain, WIT.sched)
            CHECKED.add(op["t"])
    except verify.Reject as e:
        check(False, f"challenge {ch['cid']}: commit updates {wrec['t_prev'] + 1}..{wrec['t']}: {e}")
    LAST_T[0] = max(LAST_T[0], wrec["t"])
    return verify.challenge_record(pub, wrec, ch, WIT.chain, WIT.sched)


def challenge_now(reply=None):
    """A challenge through the witness: the reply states T (and gate -1 when batched decode steps are pending: their
    commit follows the reply), then the draw."""
    cid, nonce = WIT.issue()
    return img.challenge(nonce, 1, "lane128", cid=cid, reply=reply or WIT.reply)


def challenge_between(targets, per=2):
    ch = challenge_now()
    found = img.find_elements(ch, targets, per, seed=ch["cid"])
    picks = sorted({p for v in found.values() for p in v})
    ev = img.evidence(ch, ch["nonce2"], 0, picks=picks)
    chrec = checked(ch)
    return ch, ev, chrec, found


def verify_all(chrec, ev, inflight=None, labels_from=None):
    """labels_from: the challenge record whose last commit gives the active requests (the old protocol's
    comparisons: the honest one). inflight: default the announced steps' slots."""
    pub = img.proof_view()
    inflight = chrec.get("inflight_set", frozenset()) if inflight is None else inflight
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
    """(kind, slot or chunk) -> the writer the accepted evidence named (KV: the record's request; the record is the
    one the ledger names under Λ_T)."""
    out = {}
    for el in els:
        for rd in el["reads"]:
            if rd["kind"] == "act":
                out[("act", rd["c"])] = rd["owner"]
            elif rd["kind"] == "kv" and "hdr" in rd:
                out[("kv", rd["slot"])] = rd["hdr"]["req"]
    return out


def kv_target(s, layer=LAYER):
    lo = layer * img.layer_bytes + s * prover.SLOT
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
check(all(att[("kv", s)] == rs[s][1] for s in hit), "every slot of the block: the writer the verifier accepted = reference")
check(all(att[("kv", s)] == B for s in hit if s in reuse) and
      all(att[("kv", s)] == A for s in hit if s not in reuse), "five reused slots -> B (commit 2), eleven -> A (commit 1)")
ac = [c for (k, c) in att if k == "act"]
check(all(att[("act", c)] == rw[c] for c in ac), f"{len(ac)} workspace reads: the writer accepted = reference "
      f"({sorted(set(rw[c] for c in ac))} seen)")
st = chrec["stair"]
check(all(verify.stair_owner(st, c) == rw[c] for c in range(WS // KB)), "chained last-writer map = painted reference, all 262,144 KiB")
led = img.ledger_at(T).reshape(-1, 32)
check(all(led[s].tobytes() == img.dmsg[t][32 * i:32 * i + 32]
          for s, (t, _) in rs.items() for i in [int(np.nonzero(img.wlog[t][:, 2] == s)[0][-1])]),
      "ledger at T names the reference's last record for every written slot")

# ---------------- 1g. filler and pad: no credit (requirement G1) ----------------
print("1g. G1: sampled reads of KV filler, the pad and workspace filler get no credit")
head = [s_ for s_ in range(NB * 16) if s_ not in rs][:8]                   # never written: the KV filler
g1_ch, g1_ev, g1_rec, _ = challenge_between([kv_target(s_) for s_ in head] + [kv_target(s_) for s_ in blk[:4]] +
                                            [("pad", 0, 64 << 20), ("act", e1, WS), ("act", 0, e2)], per=2)
g1_pub, RB = img.proof_view(), chal_kb.kind("lane128").RB
g1_inflight = g1_rec.get("inflight_set", frozenset())
g1_lab = verify.active_requests(g1_pub, g1_rec, WIT.chain)
CREDIT = ("kv_record", "kv_inflight", "act_replay", "act_replay_parked")


def ref_class(rd):
    """A read's class from the public layout, the committed write lists (rs) and the painted workspace owners (rw)."""
    reg = max((r for r in g1_pub["regions"] if r["first"] <= rd["page"]), key=lambda r: r["first"])
    off = (rd["page"] - reg["first"]) * chal.PAGE + rd["blk"] * RB
    if reg["kind"] == "kv":
        s_ = (off % g1_pub["layer_bytes"]) // prover.SLOT
        return "kv_inflight" if s_ in g1_inflight else "kv_record" if s_ in rs else "kv_filler"
    if reg["kind"] == "act":
        return "act_filler" if rw[off // KB] < 0 else "act_replay"
    return reg["kind"]


def g1_verify(el_):
    """(outcome, the element's read counts) as the verifier labels them."""
    st_ = {}
    try:
        verify.verify_element(g1_pub, g1_rec, fkeys, el_, st_, WIT.chain, g1_lab, g1_inflight, act_oracle=ORACLE)
        return "accepted", st_
    except verify.Reject as e:
        return f"Reject: {e}", None
    finally:
        ORACLE.restore()


tot, same, seen = {}, 0, {}
for el in g1_ev["elements"]:
    _, st_ = g1_verify(el)
    st_ = st_ or {}
    ref = {}
    for rd in el["reads"]:
        c_ = ref_class(rd)
        ref[c_] = ref.get(c_, 0) + 1
        seen.setdefault(c_, (el, rd))
    same += (st_.get("label_headroom", 0) == st_.get("kv_filler", 0) == ref.get("kv_filler", 0) and
             st_.get("label_active", 0) + st_.get("label_inactive", 0) == ref.get("kv_record", 0) + ref.get("kv_inflight", 0)
             and st_.get("pad", 0) == ref.get("pad", 0) and st_.get("act_filler", 0) == ref.get("act_filler", 0) and
             sum(st_.get(k, 0) for k in CREDIT) == sum(ref.get(k, 0) for k in CREDIT))
    for k, v in st_.items():
        tot[k] = tot.get(k, 0) + v
check(all(k in seen for k in ("kv_filler", "pad", "act_filler", "kv_record")),
      f"the aimed elements read KV filler, the pad, workspace filler and records ({sorted(seen)})")
check(same == len(g1_ev["elements"]), f"{same}/{len(g1_ev['elements'])} elements: KV filler reads labelled headroom, "
      f"pad and workspace filler unlabelled, credit (records, replayed workspace) only where the reference has a "
      f"writer; reads {tot}")


def forged(el, rd, **kw):
    """el with read rd changed (the rest of the element as the prover sent it)."""
    return dict(el, reads=[dict(r, **kw) if r is rd else r for r in el["reads"]])


(elf, rdf), (elr, rdr) = seen["kv_filler"], seen["kv_record"]
claim = dict(hdr=rdr["hdr"], record_path=rdr["record_path"], hiddig=rdr["hiddig"])
r0_, r_ = g1_verify(elf), g1_verify(forged(elf, rdf, **claim))
check(r0_[0] == r_[0] == "accepted" and r0_[1] == r_[1], f"a KV filler read sent with another slot's record (header, "
      f"path, output digest): labels unchanged ({r_[0]}, headroom {r_[1].get('label_headroom') if r_[1] else None})")
r_ = g1_verify(forged(elf, rdf, chunk=rdr["chunk"], **claim))
check(r_[0].startswith("Reject"), f"the same with the record's bytes in place of the filler: {r_[0]}")
elp, rdp = seen["pad"]
r_ = g1_verify(forged(elp, rdp, kind="kv"))
check(r_[0].startswith("Reject"), f"a pad read declared a KV read: {r_[0]}")
r_ = g1_verify(forged(elp, rdp, chunk=rdr["chunk"]))
check(r_[0].startswith("Reject"), f"a pad read with a record's bytes: {r_[0]}")
ela, rda = seen["act_filler"]
r_ = g1_verify(forged(ela, rda, owner=verify.fid(1, 0)))
check(r_[0].startswith("Reject"), f"a workspace filler read attributed to a forward (credit): {r_[0]}")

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
ch = challenge_now()
picks = sorted({p for v in img.find_elements(ch, [kv_target(s) for s in reuse], 3, seed=ch["cid"]).values() for p in v})
ev = img.evidence(ch, ch["nonce2"], 0, picks=picks)
chrec = checked(ch)
ok, bad, _ = verify_all(chrec, ev)
check(len(picks) > 0 and len(bad) == len(picks), f"rejected {len(bad)}/{len(picks)} ({sorted({r for _, r in bad})})")
# the old protocol: the prover stated the ledger root (and a label array); a consistent cheater states the root of the
# ledger it keeps
stated = dict(chrec, ledger_root=img.ledger_root_now())
ok2, bad2, st2 = verify_all(stated, ev, labels_from=chrec)
named = attributions(ok2)
check(not bad2 and any(named.get(("kv", s)) == A for s in reuse),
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
ch = challenge_now()
picks = sorted({p for v in img.find_elements(ch, [("act", 0, R)], 6, seed=ch["cid"]).values() for p in v})
ev = img.evidence(ch, ch["nonce2"], 0, picks=picks)
chrec = checked(ch)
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
chrec = checked(ch)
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
# both steps announced and finished, waiting for their commit: the reply states T = TB-1 and gate -1 (SPEC 6.3); the
# commit follows the reply
ch, ev, chrec, found = challenge_between(acts + [kv_target(750), kv_target(905)], per=3)
check(chrec["t"] == TB - 1 and chrec.get("gate") == -1 and len(chrec["announced"]) == 2 and img.t == TB,
      f"reply names commit {chrec['t']}, gate {chrec.get('gate')}, {len(chrec.get('announced', []))} announced steps; "
      f"commit {TB} after the reply")
ok, bad, stats = verify_all(chrec, ev)
check(not bad, f"honest: {len(ok)}/{len(ev['elements'])} aimed elements accepted {bad[:2]}")
fin = [rd for el in ok for rd in el["reads"] if rd["kind"] == "kv" and rd.get("inflight")]
check(fin and all("new" in rd and "old" not in rd for rd in fin),
      f"{len(fin)} KV reads in the finished steps' slots: the new record (commit {TB})")
rw = ref_workspace(TB - 1, parked=(TB, 16, -1, 1))
check(np.array_equal(rw, ref_workspace(TB)), "reference: the map the reply answers for = the map after commit TB")
att = attributions(ok)
ac = [c for (k, c) in att if k == "act"]
seen = {att[("act", c)] for c in ac}
check(all(att[("act", c)] == rw[c] for c in ac), f"{len(ac)} workspace reads: writer accepted = reference")
check({verify.fid(TB, 0), verify.fid(TB, 1)} <= seen, "reads by both forwards of the commit (step 0 beyond step 1's end)")
check(all(verify.stair_owner(verify.stair_at_reply(chrec), c) == rw[c] for c in range(WS // KB)),
      "chained map at T plus the announced forwards = painted reference")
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
ch = challenge_now()
for name, lo_, hi_ in (("step 1 named beyond its footprint", eb1, eb0), ("step 0 named where step 1 overwrote (bytes put back)", 0, eb1)):
    picks = sorted({p for v in img.find_elements(ch, [("act", lo_, hi_)], 6, seed=ch["cid"] + lo_).values() for p in v})
    ev = img.evidence(ch, ch["nonce2"], 0, picks=picks)
    chrec = checked(ch) if lo_ == eb1 else chrec
    ok, bad, _ = verify_all(chrec, ev)
    check(len(picks) > 0 and len(bad) == len(picks), f"{name}: rejected {len(bad)}/{len(picks)} ({sorted({r for _, r in bad})})")
img.workspace[:eb0].copy_(save_ws)
img.act_owner[:eb0 // KB] = save_own
img.set_batching(0)

# ---------------- 6. several announced steps in flight (SPEC 6.3, 8.3; C1) ----------------
print("6. challenge during a decode step with two batched decode steps pending: three announced steps in flight")
kv3 = img.kv.view(prover.L, img.nslots, prover.SLOT)
img.set_batching(8)
T6 = img.t
img.step(writes(8, range(40), range(96, 136)), decode_only=True)
img.step(writes(9, range(24), range(136, 160)), decode_only=True)
ch, snap = img.step_with_pause(writes(10, range(16), range(1024, 1040)), None, delay_s=0.004, pieces=prover.act_pieces(16),
                               kind="lane128", issue=WIT.issue, reply=WIT.reply, decode_only=True)
gate, pl = ch["gate"], ch["paused_layers"]
e16, e24, e40 = (prover.act_layout(n, prover.act_pieces(n))["end"] for n in (16, 24, 40))
pe = verify.parked_end(16, gate)
print(f"  the third step parked at gate {gate} ({pl} layers written); C's records in its slots below the gate replaced")
targets = [kv_target(100), kv_target(150), kv_target(1030, max(pl - 1, 0)), kv_target(1030, min(pl, prover.L - 1)),
           ("act", 0, pe), ("act", pe, e24), ("act", e24, e40), ("act", e40, e1)]
picks = sorted({p for v in img.find_elements(ch, targets, 3, seed=ch["cid"]).values() for p in v})
ev = img.evidence(ch, ch["nonce2"], 0, snap, picks=picks)
chrec = checked(ch)
check(chrec["t"] == T6 and len(chrec["announced"]) == 3 and chrec["finished_set"] == set(range(96, 160))
      and chrec["inflight_set"] == set(range(96, 160)) | set(range(1024, 1040)) and img.t == T6 + 1 and not img.pend_n,
      f"reply names commit {chrec['t']} and gate {gate}; 3 announced steps, 2 finished; commit {T6 + 1} after the reply")
ok, bad, stats = verify_all(chrec, ev)
check(not bad, f"honest: {len(ok)}/{len(picks)} aimed elements accepted {bad[:2]}")
kvr = [rd for el in ok for rd in el["reads"] if rd["kind"] == "kv" and rd.get("inflight")]
ver = [(rd["slot"] in chrec["finished_set"] or rd["layer"] < pl) == ("new" in rd) for rd in kvr]
check(kvr and all(ver),
      f"{len(kvr)} KV reads in announced slots: new record in the finished steps' slots and below the gate, the old one "
      f"(C's, commit 1) above it {stats}")
rw = ref_workspace(T6, parked=(T6 + 1, 16, gate, 2))
att = attributions(ok)
ac = [c for (k, c) in att if k == "act"]
seen = {att[("act", c)] for c in ac}
check(all(att[("act", c)] == rw[c] for c in ac) and {verify.fid(T6 + 1, j) for j in (0, 1)} <= seen,
      f"{len(ac)} workspace reads: writer accepted = reference ({sorted(seen)} seen: both finished forwards)")
check(all(verify.stair_owner(verify.stair_at_reply(chrec), c) == rw[c] for c in range(WS // KB)),
      "chained map at T, the finished forwards, the parked one = painted reference, all 262,144 KiB")

# 6a. a finished step's slots hold their old content when challenged (at and above the running step's gate, layer 2):
# the cheater puts the step's KV back after the reply (before the commit), and opens what memory held. The gate's layer
# count applies to the running step only.
print("6a. cheat: a finished batched step's slots hold their old content at the challenge (its KV put back after the reply)")
s6 = slice(1040, 1056)
old_rows = kv3[:, s6].clone()                        # C's rows (commit 1)
img.step(writes(11, range(16), range(1040, 1056)), decode_only=True)
new_rows = kv3[:, s6].clone()
kv3[2:, s6] = old_rows[2:]
torch.cuda.synchronize()


def put_back(cid, t, gate, resp):
    nonce2 = WIT.reply(cid, t, gate, resp)
    kv3[:, s6] = new_rows                           # before the commit: its records are the step's
    torch.cuda.synchronize()
    return nonce2


ch, snap = img.step_with_pause(writes(12, range(8), range(160, 168)), None, 0, pieces=prover.act_pieces(8),
                               kind="lane128", issue=WIT.issue, reply=put_back, decode_only=True, at_gate=2999)
chrec = checked(ch)
snap["run"] = snap["slots"]                          # the cheater opens the old content in step 0's slots too
picks = sorted({p for v in img.find_elements(ch, [kv_target(s) for s in range(1040, 1056)], 2, seed=ch["cid"]).values()
                for p in v})
ev = img.evidence(ch, ch["nonce2"], 0, snap, picks=picks)
ok, bad, _ = verify_all(chrec, ev)
check(chrec["gate"] == 2999 and len(picks) > 0 and len(bad) == len(picks),
      f"gate {chrec['gate']} ({ch['paused_layers']} layers), reads at layer {LAYER}: rejected {len(bad)}/{len(picks)} "
      f"({sorted({r for _, r in bad})})")
ok2, bad2, _ = verify_all(dict(chrec, finished_set=set()), ev)
check(not bad2, f"with the gate's layer count applied to every announced step: {len(ok2)}/{len(picks)} accepted "
      f"{sorted({r for _, r in bad2})}")

# ---------------- 7. a challenge at every gate (G2) ----------------
pc8 = prover.act_pieces(8)
gates = [l * 1000 + p for l in range(prover.L) for p in list(range(2 * pc8)) + [999]] + [prover.L * 1000]
print(f"7. a challenge at every gate of an 8-token step ({len(gates)} gates), without and with a batched step pending")
t7 = time.time()
for pend in (False, True):
    img.set_batching(8 if pend else 0)
    nel, bad7, wrong, vers, miss = 0, [], 0, {}, []
    for i, g in enumerate(gates):
        if pend:
            img.step(writes(400 + i, range(4), range(616, 620)), decode_only=True)
        T7 = img.t
        w7 = writes(200 + i + (1000 if pend else 0), range(8), range(608, 616) if pend else range(600, 608))
        ch, snap = img.step_with_pause(w7, None, 0, pieces=pc8, kind="lane128", issue=WIT.issue, reply=WIT.reply,
                                       decode_only=pend, at_gate=g)
        chrec = checked(ch)
        pl, pe = ch["paused_layers"], verify.parked_end(8, g)
        if (chrec["gate"], chrec["t"], len(chrec["announced"]), img.t) != (g, T7, 1 + pend, T7 + 1):
            miss.append(g)
        s0 = int(w7[i % 8, 2])
        targets = ([kv_target(s0, pl - 1)] if pl else []) + ([kv_target(s0, pl)] if pl < prover.L else []) + \
            ([kv_target(616 + i % 4)] if pend else []) + [("act", 0, pe), ("act", pe, e1)]
        picks = sorted({p for v in img.find_elements(ch, targets, 1, seed=ch["cid"]).values() for p in v})
        ev = img.evidence(ch, ch["nonce2"], 0, snap, picks=picks)
        ok, bad, st = verify_all(chrec, ev)
        nel += len(picks)
        bad7 += [(g, r) for _, r in bad]
        for k_ in ("inflight_new", "inflight_old", "kv_record", "act_replay_parked"):
            vers[k_] = vers.get(k_, 0) + st.get(k_, 0)
        rw = ref_workspace(T7, parked=(T7 + 1, 8, g, 1 if pend else 0))
        att = attributions(ok)
        wrong += sum(att[("act", c)] != rw[c] for (k, c) in att if k == "act")
    check(not bad7 and not wrong and not miss and vers["inflight_new"] and vers["inflight_old"],
          f"{'with' if pend else 'without'} a step pending: {len(gates)} gates, reply = gate stated, {nel} aimed elements, "
          f"{len(bad7)} rejected {bad7[:2]}, workspace attributions != reference: {wrong}, reads {vers}")
print(f"  ({time.time() - t7:.0f} s)")

# ---------------- 8. boundary: slots declared after the nonce (SPEC 8.1: the log is read at the reply) ----------------
# Not a caught cheat: the limit of the memory checks. After the nonce and before the reply the prover announces a step
# over slots that hold other data (its forward runs, writes no KV), replies for that state (gate -1: the step
# "finished"), and commits records computed over whatever the slots hold. The records are consistent with memory and
# with the chain, so every memory check accepts them; whether they are inference is left to sampled inference proofs
# on the chained records, outside this study.
print("8. boundary: a step announced after the nonce over slots that hold other data; records over whatever is there")
s8 = np.arange(920, 928)
b3k.ext().fill_rows(img.kv.data_ptr(), img.layer_bytes, prover.L, prover.SLOT, torch.from_numpy(s8).cuda(),
                    img.kt["sim"], 0xD47A, 0)                  # other data, in slots the ledger names as headroom
img.set_batching(8)
orig = img.forward_proxy
img.forward_proxy = lambda *a, **k: orig(*a, **dict(k, write_kv=False))     # no KV written: the slots keep the data
cid, nonce = WIT.issue()
T8 = img.t
img.step(writes(14, range(len(s8)), s8), decode_only=True)                 # announced after the nonce
ch = img.challenge(nonce, 1, "lane128", cid=cid, reply=WIT.reply)          # (T, gate -1); the commit after the reply
del img.forward_proxy
E = WIT.entries
i_n = next(k for k, e in enumerate(E) if e["type"] == "nonce" and e["cid"] == cid)
after = [e["type"] for e in E[i_n + 1:] if e["type"] in ("sched", "commit", "reply")]
picks = sorted({p for v in img.find_elements(ch, [kv_target(s) for s in s8], 2, seed=cid).values() for p in v})
ev = img.evidence(ch, ch["nonce2"], 0, picks=picks)
chrec = checked(ch)
check((chrec["t"], chrec.get("gate"), len(chrec.get("announced") or []), after[:3]) == (T8, -1, 1, ["sched", "reply", "commit"]),
      f"the witness's log after the nonce {after[:3]}; the reply states commit {chrec['t']}, gate {chrec.get('gate')}: "
      f"valid for the state at the reply")
ok, bad, stats = verify_all(chrec, ev)
check(len(picks) > 0 and not bad and stats.get("inflight_new", 0) > 0,
      f"boundary: slots declared after the nonce, records over other data: {len(ok)}/{len(picks)} accepted by the memory "
      f"checks ({stats.get('inflight_new', 0)} reads opened the new records); left to sampled inference proofs, outside "
      f"this study {sorted({r for _, r in bad})}")
img.set_batching(0)
img.step(writes(16, range(len(s8)), s8))                 # the slots written again by an honest step

# ---------------- 10. hold at gate -1 (SPEC 6.4) ----------------
# The nonce is seen once the step's forward has finished (gate -1). The prover holds until the draw and copies out
# what the drawn elements read (prover.copy_reads), then commits the step. The commit must take the output rows the
# forward wrote: the copy-out may not use memory the step still needs.
print("10. hold at gate -1: the forward finished before the nonce is seen; the drawn reads copied out, then the commit")
img.set_batching(0)
s10 = np.arange(1100, 1116)
held = {}


def arrival10():
    """The witness's nonce, seen only after the forward has ended (gate -1)."""
    if "cid" in held:
        return None
    torch.cuda.synchronize()
    held["cid"], nonce_ = WIT.issue()
    return held["cid"], nonce_


def reply10(cid_, t_, gate_, resp_):
    held["nonce2"] = WIT.reply(cid_, t_, gate_, resp_)
    return held["nonce2"]


def hold10(cid_, part):
    held["rows"] = img.hidden[:len(s10)].view(torch.uint8).cpu().numpy().tobytes()   # the forward's output rows
    held["chunks"], held["fold_bad"] = img.copy_reads(part, held["nonce2"], WIT.m)


T10 = img.t
ch, snap = img.step_with_pause(writes(19, range(len(s10)), s10), None, 0, pieces=prover.act_pieces(len(s10)),
                               kind="lane128", reply=reply10, arrival=arrival10, hold=hold10)
check(ch is not None and ch["parked_gate"] == -1 and ch["gate"] == -1 and img.t == T10 + 1,
      f"the challenge came after the forward's end: reply states commit {T10}, gate {None if ch is None else ch['gate']}; "
      f"commit {T10 + 1} after the hold")
HB = prover.HID * 2
want = b"".join(blake3.blake3(held["rows"][HB * i:HB * (i + 1)], key=keys.rec).digest() for i in range(len(s10)))
check(img.hidlog[T10 + 1] == want, f"commit {T10 + 1}'s output-row digests are those of the forward's output rows "
      f"({len(s10)} rows), after a copy-out of {len(held['chunks'])} chunks")
ev = img.evidence(ch, ch["nonce2"], WIT.m, snap)
same = [held["chunks"].get((rd["kind"], rd["idx"], rd["c"])) == rd["chunk"] for el in ev["elements"]
        for rd in el["reads"] if rd.get("chunk") is not None]
chrec = checked(ch)
ok, bad, stats = verify_all(chrec, ev)
check(held["fold_bad"] == 0 and same and all(same) and not bad,
      f"copied chunks = the openings' chunks ({sum(same)}/{len(same)}), {held['fold_bad']} elements whose copied rounds "
      f"missed their checkpoint; {len(ok)}/{len(ev['elements'])} drawn elements accepted {sorted({r for _, r in bad})}")

# ---------------- 5. every commit checked: the prover drops older step lists ----------------
print("5. every commit's update checked at each challenge; the prover drops what no later proof needs")
A_led = {s: img.dmsg[1][32 * idx1[s]:32 * idx1[s] + 32] for s in reuse}
A_hid = {s: img.hidlog[1][32 * idx1[s]:32 * idx1[s] + 32] for s in reuse}
A_tab = {s: (img.kvdlog[1][32 * idx1[s]:32 * idx1[s] + 32], A_hid[s], int(img.wlog[1][idx1[s], 0]),
             int(img.wlog[1][idx1[s], 1]), int(img.wstep[1][idx1[s]])) for s in reuse}


def challenge_every(targets, tag):
    ch, ev, chrec, _ = challenge_between(targets, per=3)
    wrec = WIT.record(ch["cid"])
    check(set(range(wrec["t_prev"] + 1, wrec["t"] + 1)) <= CHECKED,
          f"{tag}: every commit since the previous challenge ({wrec['t_prev'] + 1}..{wrec['t']}) checked")
    return ch, ev, chrec


ch, ev, chrec = challenge_every([kv_target(s) for s in blk] + [("act", 0, e1)], "5a")
ok, bad, stats = verify_all(chrec, ev)
kvr = [rd for el in ev["elements"] for rd in el["reads"] if rd["kind"] == "kv" and not rd.get("inflight")]
check(not bad, f"honest: {len(ok)}/{len(ev['elements'])} aimed elements accepted {bad[:2]}")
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

# ---------------- 9. malformed evidence (SPEC 8, amendment 6) ----------------
print("9. malformed evidence: a rejection at every entry point of the verifier, never another exception")
img.step(writes(17, range(8), range(2040, 2048)))       # a commit since the last challenge, for its update's opening
ch, ev, chrec, _ = challenge_between([kv_target(s) for s in blk[:4]] + [("act", 0, e1)], per=1)
pub, wrec, el = img.proof_view(), WIT.record(ch["cid"]), ev["elements"][0]
op = img.transition_opening(ch["t"])
cid, _ = WIT.issue()
WIT.reply(cid, img.t + 5, None, b"r" * 32)              # breaks a reply rule: log_view keeps only the nonce's fields
partial = WIT.log()["challenges"][cid]
labinfo = verify.active_requests(pub, chrec, WIT.chain)


def outcome(f):
    try:
        f()
        return "accepted"
    except verify.Reject as e:
        return f"Reject: {e}"
    except Exception as e:                                # noqa: BLE001  (what the amendment forbids)
        return f"EXCEPTION {type(e).__name__}: {e}"


cases = [
    ("challenge_record: a partial witness record from log_view",
     lambda: verify.challenge_record(pub, partial, ch, WIT.chain, WIT.sched)),
    ("challenge_record: commit T's opening without its map", lambda: verify.challenge_record(
        pub, wrec, dict(ch, head={k: v for k, v in ch["head"].items() if k != "stair"}), WIT.chain, WIT.sched)),
    ("check_sample: elements without their segment", lambda: verify.check_sample(pub, wrec, [{"lane": 0}] * wrec["m"])),
    ("check_transitions: the witness record without t_prev", lambda: verify.check_transitions(
        pub, {k: v for k, v in wrec.items() if k != "t_prev"}, [])),
    ("verify_transition: ledger chunks cut to 10 bytes", lambda: verify.verify_transition(
        pub, dict(op, chunks=[(c, d[:10], q) for c, d, q in op["chunks"]]), WIT.chain, WIT.sched)),
    ("verify_transition: no slot lists", lambda: verify.verify_transition(pub, dict(op, fwd_slots=None), WIT.chain, WIT.sched)),
    ("verify_element: a read without its kind", lambda: verify.verify_element(
        pub, chrec, fkeys, dict(el, reads=[{k: v for k, v in el["reads"][0].items() if k != "kind"}] + el["reads"][1:]),
        {}, WIT.chain, labinfo, act_oracle=ORACLE)),
    ("verify_element: a record chunk of 10 bytes", lambda: verify.verify_element(
        pub, chrec, fkeys, dict(el, reads=[dict(rd, chunk=rd["chunk"][:10]) if rd.get("chunk") else rd for rd in el["reads"]]),
        {}, WIT.chain, labinfo, act_oracle=ORACLE)),
    ("active_requests: a last-step record without its output digest", lambda: verify.active_requests(
        pub, dict(chrec, last_step=[{"kvdig": bytes(32)}]), WIT.chain)),
    ("check_public: a witness log whose challenge is not a record", lambda: verify.check_public(
        img.public(), dict(WIT.log(), challenges=[None]))),
    ("statement: private inputs without keys", lambda: verify.statement(
        img.public(), {k: v for k, v in img.private_inputs().items() if k != "keys"})),
]
check(outcome(lambda: verify.verify_element(pub, chrec, fkeys, el, {}, WIT.chain, labinfo, act_oracle=ORACLE))
      == "accepted", "control: the element unmodified is accepted")
ORACLE.restore()
for name, f in cases:
    r = outcome(f)
    check(r.startswith("Reject"), f"{name}: {r[:110]}")
ORACLE.restore()
check(CHECKED >= set(range(1, LAST_T[0] + 1)),
      f"every commit up to the last challenge's T ({LAST_T[0]}) had its update checked by a challenge")
print(f"attribution test: {'all checks passed' if not fails else f'{len(fails)} FAILED'} ({time.time() - t0:.0f} s)")
if len(sys.argv) > 1:                  # result file: every check, its outcome, how it was made
    import json
    json.dump(dict(passed=not fails, checks=CHECKS, seconds=round(time.time() - t0, 1),
                   meta=rowmeta.recheck(M0, __file__, FILES)), open(sys.argv[1], "w"), indent=1)
sys.exit(1 if fails else 0)
