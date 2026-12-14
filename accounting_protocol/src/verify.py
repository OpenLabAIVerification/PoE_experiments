"""Offline verifier: each element (one lane segment of C rounds × 16 reads) is checked on its own.

Inputs: the public record (layout, weights digests, keys for the plaintext check), the challenge record (nonce words,
response root, ledger root Λ_T), the verifier's own filler keys, and the element's evidence. No history, no GPU.
For every read: the address follows from the lane state; the 128 bytes come from the opened 1-KiB chunk; the chunk is
checked against the commitment of the region it lies in:
  weights  — chunk → tensor digest (path) → W root (the digest list hashes to it)
  KV       — slot's ledger leaf → Λ_T (path); leaf 0: chunk = verifier filler; else chunk → KV subtree (path)
             → record = parent(KV subtree, rest CV, ROOT) = leaf
  pad      — chunk = verifier filler
  (option meta_chain, the prover's own buffers)
  led      — ledger entries: chunk → Λ_T (path), entries past the last slot zero; page tail: verifier filler
  hid      — per slot in the read: the slot's ledger leaf (ledger chunk with the same index → Λ_T); leaf zero or past
             the last slot: verifier filler; else the 32 bytes are the output digest of the record the leaf names:
             H(KV digest ‖ these bytes ‖ header naming the slot) = leaf (KV digest and header from the evidence)
  ckp      — the previous challenge's checkpoints: chunk → that challenge's response root (path; the witness has the
             root: it is the reply it received before), the page tail and, before any challenge, verifier filler
Then the fold gives the next state; after C rounds it must equal the checkpoint opened under the response root.
"""
import functools
import struct

import blake3
import numpy as np

import b3k
import chal
import chal_kb
import witness as witness_mod

SLOT = 4096


class Reject(Exception):
    pass


def _malformed(f):
    """SPEC 8, amendment 6: anything malformed or missing in what an entry point is given (a missing key, a wrong type,
    a short byte string, a witness record that has only its nonce) is a rejection, never an exception."""
    @functools.wraps(f)
    def g(*a, **k):
        try:
            return f(*a, **k)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError, ArithmeticError, struct.error) as e:
            raise Reject(f"malformed evidence ({type(e).__name__}: {e})") from None
    return g


HID, BS = 5120, 16


def chain_value(pub, R_prev, t, n, D, L, W):
    """R_t = H_chain(R_{t-1} ‖ t ‖ n ‖ D_t ‖ Λ_t ‖ W_t): commit t's records (D_t), the ledger after it (Λ_t) and the
    workspace's last-writer map after it (W_t)."""
    return blake3.blake3(R_prev + struct.pack("<QI", t, n) + D + L + W, key=pub["keys"]["chain"]).digest()


def ledger_root0(pub):
    """Λ_0: the ledger at setup, every entry zero."""
    return blake3.blake3(bytes(pub["nled"] * 32), key=pub["keys"]["led"]).digest()


FID_BITS = 16


def fid(t, j=0):
    """A forward's id: commit t, step j within it (decode steps can be committed several at a time)."""
    return (t << FID_BITS) | j


def fid_split(f):
    return f >> FID_BITS, f & ((1 << FID_BITS) - 1)


def stair_hash(pub, stair):
    """W_t: the workspace's last-writer map, a list of (footprint end in bytes, forward id) with the latest forward
    first. Every forward overwrites a prefix of the workspace, so the owner of byte b is the first entry with
    end > b."""
    return blake3.blake3(b"stair" + b"".join(struct.pack("<QQ", e, u) for e, u in stair), key=pub["keys"]["chain"]).digest()


def stair_update(stair, end, f):
    return [(end, f)] + [(e, u) for e, u in stair if e > end]


def stair_owner(stair, c):
    """Owner of workspace chunk c (1 KiB): the latest forward that reached past it, or -1 (setup filler)."""
    for e, u in stair:
        if c * 1024 < e:
            return u
    return -1


def act_end(n, k_written=None):
    """End of a forward's workspace footprint (prover.act_layout): x0 rows, then the gate-GEMM pieces; k_written:
    only that many pieces written (a forward parked at a gate)."""
    pieces = act_pieces(n)
    m = -(-n // 16) * 16
    x0b, pb = m * HID * 2, m * (25600 // pieces) * 2
    return x0b + (pieces if k_written is None else k_written) * pb


def parked_end(n, gate):
    """Footprint of the parked step at gate (prover.act_mark): x0, plus the pieces written before the gate."""
    if gate is None or gate < 0 or gate // 1000 >= 1:
        return act_end(n)
    return act_end(n, min(gate % 1000, act_pieces(n)))


def announced_forwards(chrec):
    """The forwards of the steps announced before the reply (SPEC 6.3): fid(T+1, j) -> (tokens, gate to replay to).
    All but the last have finished (None); the last one stopped at the stated gate (None: gate -1, finished too)."""
    lists, g = chrec.get("announced") or [], chrec.get("gate")
    last = g if g is not None and g >= 0 else None
    return {fid(chrec["t"] + 1, j): (len(sl) // 8, last if j == len(lists) - 1 else None) for j, sl in enumerate(lists)}


def stair_at_reply(chrec):
    """The workspace's last-writer map the reply answers for (SPEC 8.3): the map at T, then the footprint of each
    announced forward in order (as verify_transition applies a commit's forwards), the last one's up to its gate."""
    st = chrec["stair"]
    for f, (n, stop) in sorted(announced_forwards(chrec).items()):
        st = stair_update(st, parked_end(n, stop), f)
    return st


def check_record(pub, el, witness, s, ci, cand, leaf, t_new=None):
    """One record opening: chunk → KV digest (path) → record = H(KV ‖ output digest ‖ header naming slot s). A record
    the ledger names (leaf: its entry under Λ_T) must equal the leaf; with every commit's update checked that is all,
    every entry of Λ_T was set by a checked commit. A new record of an announced step (leaf None) must be entry write_i
    of the record list of commit t_new (T+1), chained by the witness."""
    K = pub["keys"]["rec"]
    if not isinstance(cand["chunk"], bytes) or len(cand["chunk"]) != 1024:
        raise Reject("record opening: not a 1 KiB chunk")
    cv = b3k.chunk_cv_ref(K, cand["chunk"], ci)
    kvdig = b3k.root_from_path(K, cv, ci, cand["record_path"], root=True)
    h = cand["hdr"]
    if h["slot"] != s:
        raise Reject("record names another slot")
    rec = b3k.record_from_digests(K, kvdig, cand["hiddig"], b3k.header(h["req"], h["pos"], h["tok"], h["slot"]))
    if leaf is not None:
        if rec != leaf:
            raise Reject("record opening")
    else:
        t_, i_ = cand["write_t"], cand["write_i"]
        if t_new is None or t_ != t_new:
            raise Reject("new record not from the commit of the announced steps")
        st = el["steps"][t_]
        if st["msg"][32 * i_:32 * i_ + 32] != rec:
            raise Reject("record not in its step's list")
        D = blake3.blake3(st["msg"], key=pub["keys"]["dstep"]).digest()
        R = chain_value(pub, st["R_prev"], t_, st["n"], D, st["L"], st["W"])
        if R != witness[t_] or st["R_prev"] != witness[t_ - 1]:
            raise Reject("step not in the witness's chain")
    return h


def sched_commitment(chain_key: bytes, R_prev: bytes, t: int, j: int, slot_bytes: bytes) -> bytes:
    """S_{t,j}: the slot list of the j-th step of commit t, bound to the chain value before it."""
    return blake3.blake3(R_prev + b"sched" + struct.pack("<QI", t, j) + blake3.blake3(slot_bytes, key=chain_key).digest(),
                         key=chain_key).digest()


def _slot_set(sl):
    import numpy as np
    return set(np.frombuffer(sl, dtype="<i8").tolist())


@_malformed
def check_sample(pub, wrec, elements):
    """The elements must be exactly the witness's draw from nonce2: same count, same (lane, segment) in the same
    order, repeats included. Otherwise the prover chose what gets checked."""
    picks = witness_mod.draw(wrec["nonce2"], wrec["m"], pub["nlanes"], pub["G"], pub["S"] // pub["C"])
    if len(elements) != len(picks):
        raise Reject(f"sample: {len(elements)} elements, the draw has {len(picks)}")
    for i, (el, p) in enumerate(zip(elements, picks)):
        if (el["lane"], el["seg"]) != p:
            raise Reject(f"sample: element {i} is not the drawn one")


@_malformed
def challenge_record(pub, wrec, extras, chain, sched=None):
    """The challenge as the verifier uses it. Every field the witness logged comes from the witness: nonce, kind, the
    commit index and reply it bound (response root, gate), whether steps were announced before the reply, the
    previous challenge's response root. extras: the prover's private openings behind the witness's commitments
    (inputs of the proof, never shown to the verifier): commit T's opening (n, D_T, Λ_T, W_T and the last-writer map;
    checked here against R_T), the announced slot lists (checked here against the schedule commitments), the last
    commit's records (checked by active_requests).
    The reply states T, the last commit the witness logged before the reply (SPEC 8.1; t_issue). Steps announced for
    commit T+1 before the reply (SPEC 6.3; batched decode steps waiting for their commit are announced steps whose forward has
    finished): every one's slot list (extras["announced"], in order), the lists disjoint (a batch is committed before
    any of its slots is written again), and the gate of the last one (-1: it has finished too)."""
    K = pub["keys"]["chain"]
    t = wrec["t"]
    if t != wrec["t_issue"]:
        raise Reject("the reply states another commit than the last one the witness logged before it")
    rec = dict(nonce=wrec["nonce"], kind=wrec["kind"], t=t, t_issue=t, response=wrec["response"],
               inflight=wrec["inflight"], prev_response=wrec["prev_response"],
               last_step=extras["last_step"])
    # the ledger root Λ_T and the workspace's last-writer map W_T come from commit T in the witness's chain
    hd = extras["head"]
    if t == 0:
        if hd["L"] != ledger_root0(pub) or hd["stair"]:
            raise Reject("ledger before any commit")
    elif chain_value(pub, chain[t - 1], t, hd["n"], hd["D"], hd["L"], hd["W"]) != chain[t]:
        raise Reject("commit T's opening is not the chain's")
    if stair_hash(pub, hd["stair"]) != hd["W"]:
        raise Reject("last-writer map")
    rec.update(ledger_root=hd["L"], W=hd["W"], stair=[tuple(x) for x in hd["stair"]], sched_log=sched or {})
    if wrec["inflight"] is not None:
        k, lists, g = wrec["pending"], list(extras["announced"]), wrec["gate"]
        if wrec["inflight"] != t + 1 or k < 1 or len(lists) != k or len(wrec["sched"]) != k:
            raise Reject("announced steps: count")
        if g is None or g < -1:
            raise Reject("announced steps: the reply states no gate")
        sets = []
        for j, sl in enumerate(lists):
            if wrec["sched"][j] != sched_commitment(K, chain[t], t + 1, j, sl):
                raise Reject("announced slot list")
            sets.append({s for s in _slot_set(sl) if s >= 0})
        if sum(map(len, sets)) != len(set().union(*sets)):
            raise Reject("announced steps write the same slot (a batch is committed before its slots are written again)")
        rec.update(gate=g, announced=lists, inflight_slots=lists[-1], inflight_set=set().union(*sets),
                   finished_set=set().union(*sets[:-1]))
    rec["n0"], rec["n1"] = challenge_words(rec)
    return rec


@_malformed
def check_transitions(pub, wrec, ops):
    """Every commit since the previous challenge, in order (v1: mt = 0, witness.draw_commits gives all of them). The
    element checks rely on it: a record the ledger names under Λ_T needs nothing more than its ledger entry."""
    if wrec["mt"] != 0:
        raise Reject("v1 checks every commit's update (mt = 0)")
    if [op["t"] for op in ops] != witness_mod.draw_commits(wrec["nonce2"], 0, wrec["t_prev"], wrec["t"]):
        raise Reject("transitions: not every commit since the previous challenge")


@_malformed
def verify_transition(pub, op, chain, sched):
    """One commit on its own: its records (→ D_t) name the slots they went to; the ledger chunks those slots lie in,
    opened one after the other in the trees from Λ_{t-1} to Λ_t, must turn Λ_{t-1} into Λ_t when each entry is set to
    its record; the last-writer map W_{t-1} must turn into W_t by the forward's footprint (ws_chain). Λ_{t-1}, W_{t-1}
    come from R_{t-1}, Λ_t, W_t from R_t, both as the witness logged them. Then every ledger entry at any later
    challenge names the latest record for its slot, and every workspace chunk its last writer."""
    K = pub["keys"]
    t, n = op["t"], op["n"]
    if t == 1:
        L0, W0 = ledger_root0(pub), stair_hash(pub, [])
    else:
        p = op["prev"]
        if chain_value(pub, chain[t - 2], t - 1, p["n"], p["D"], p["L"], p["W"]) != chain[t - 1]:
            raise Reject("transition: previous state not the chain's")
        L0, W0 = p["L"], p["W"]
    # the commit's steps: their slot lists, each committed to the witness before its forward (sched), in order, none
    # left out; the records' slots must be exactly those lists, step after step
    fs = op["fwd_slots"]
    for j, sl in enumerate(fs):
        if sched_commitment(K["chain"], chain[t - 1], t, j, sl) != sched.get((t, j)):
            raise Reject(f"transition: slot list of step {j}")
    if not fs or (t, len(fs)) in sched:
        raise Reject("transition: a step of this commit left out")
    sp, sn = [tuple(x) for x in op["stair_prev"]], [tuple(x) for x in op["stair"]]
    if stair_hash(pub, sp) != W0:
        raise Reject("transition: previous last-writer map")
    if len(op["recs"]) != n:
        raise Reject("transition: record count")
    recs = [b3k.record_from_digests(K["rec"], r["kvdig"], r["hiddig"], b3k.header(r["hdr"]["req"], r["hdr"]["pos"],
                                                                                 r["hdr"]["tok"], r["hdr"]["slot"]))
            for r in op["recs"]]
    D = blake3.blake3(b"".join(recs), key=K["dstep"]).digest()
    if chain_value(pub, chain[t - 1], t, n, D, op["L"], op["W"]) != chain[t]:
        raise Reject("transition: commit not the chain's")
    announced = np.concatenate([np.frombuffer(sl, dtype=np.int64) for sl in fs]).tolist()
    if announced != [r["hdr"]["slot"] for r in op["recs"]]:
        raise Reject("transition: records' slots differ from the announced slot lists")
    upd = {}
    for r, rec in zip(op["recs"], recs):
        if r["hdr"]["slot"] >= 0:
            upd[r["hdr"]["slot"]] = rec
    chunks = sorted({s * 32 // 1024 for s in upd})
    if [c for c, _, _ in op["chunks"]] != chunks:
        raise Reject("transition: touched ledger chunks")
    rho = L0
    for c, old, path in op["chunks"]:
        if b3k.root_from_path(K["led"], b3k.chunk_cv_ref(K["led"], old, c), c, path) != rho:
            raise Reject("transition: ledger chunk before the commit")
        new = bytearray(old)
        for s, rec in upd.items():
            if s * 32 // 1024 == c:
                new[(32 * s) % 1024:(32 * s) % 1024 + 32] = rec
        rho = b3k.root_from_path(K["led"], b3k.chunk_cv_ref(K["led"], bytes(new), c), c, path)
    if rho != op["L"]:
        raise Reject("transition: ledger update")
    want = sp
    if pub.get("ws_chain"):                                  # every step's forward, in order
        for j, sl in enumerate(fs):
            want = stair_update(want, act_end(len(sl) // 8), fid(t, j))
    if sn != want or stair_hash(pub, sn) != op["W"]:
        raise Reject("transition: last-writer map update")


def check_ck(pub, resp_root, op, L_, k):
    NCK = pub["S"] // pub["C"]
    off = (L_ * NCK + k) * 8
    if op["c"] != off // 1024:
        raise Reject("checkpoint chunk index")
    cv = b3k.chunk_cv_ref(pub["keys"]["resp"], op["chunk"], op["c"])
    if b3k.root_from_path(pub["keys"]["resp"], cv, op["c"], op["path"]) != resp_root:
        raise Reject("checkpoint opening")
    return struct.unpack_from("<Q", op["chunk"], off % 1024)[0]


def challenge_words(chrec):
    """The verifier derives the nonce words itself: from the witness's nonce and, for a challenge during a step, the
    parked gate stated in the reply. (Records without a nonce come from older runs.)"""
    if "nonce" not in chrec:
        return chrec["n0"], chrec["n1"]
    eff = chal_kb.gate_nonce(chrec["nonce"], chrec["gate"]) if "gate" in chrec else chrec["nonce"]
    return chal.nonce_words(eff)


def paused_layers(chrec):
    if "gate" in chrec:
        return chal_kb.layers_of_gate(chrec["gate"])
    return chrec.get("paused_layers")


def act_pieces(n):
    return 1 if n <= 256 else 4 if n <= 1024 else 16 if n <= 2048 else 32


def _label(stats, active, lab):
    if active is not None:
        stats["label_" + lab] = stats.get("label_" + lab, 0) + 1


@_malformed
def verify_element(pub, chrec, fkeys, el, stats, witness, active=None, inflight=frozenset(), act_oracle=None):
    """witness: the chain values the witness logged, index = step (0 = genesis). active: active_requests' result; if
    given, every KV read is labelled from what it opened (counted in stats as label_*): headroom (the ledger has no
    record for the slot), active (its record's request wrote in commit T, or the slot is being written by an announced
    step), inactive (any other request). Nothing the prover states enters a label. inflight: the announced steps' slots
    (chrec["inflight_set"])."""
    G, C, npages = pub["G"], pub["C"], pub["npages"]
    L_, k = el["lane"], el["seg"]
    n0, n1 = challenge_words(chrec)
    pl = paused_layers(chrec)
    cm = chal_kb.kind(chrec.get("kind"))
    x = chal.lane_x0(n0, L_) if k == 0 else check_ck(pub, chrec["response"], el["open_in"], L_, k - 1)
    if x != el["x_in"]:
        raise Reject("x_in")
    K = cm.fold_keys(n1)
    g = L_ % G
    regs = pub["regions"]
    starts = [r["first"] for r in regs]
    ri = 0
    for r_ in range(C):
        blocks = []
        for j, (page, blk) in enumerate(cm.round_addrs(x, g, G, npages, 1)):
            rd = el["reads"][r_ * cm.NB + j]
            if (rd["page"], rd["blk"]) != (page, blk):
                raise Reject("address")
            reg = max((r for r in regs if r["first"] <= page), key=lambda r: r["first"])
            off = (page - reg["first"]) * chal.PAGE + blk * cm.RB
            c = off // 1024
            if rd["kind"] != reg["kind"] or rd["idx"] != reg["idx"] or rd["c"] != c or \
                    (not rd.get("inflight") and rd["chunk"] is not None and len(rd["chunk"]) != 1024) or \
                    (rd["chunk"] is None and reg["kind"] != "act" and not rd.get("inflight")):
                raise Reject("region")
            ch = rd["chunk"]
            if reg["kind"] == "w":
                cv = b3k.chunk_cv_ref(pub["keys"]["w"], ch, c)
                if b3k.root_from_path(pub["keys"]["w"], cv, c, rd["path"]) != pub["wdig"][reg["idx"]]:
                    raise Reject("weights opening")
                stats["w"] = stats.get("w", 0) + 1
            elif reg["kind"] == "act":
                # workspace read, attributed to the forward that last wrote this 1 KiB (commit, step within it), or to
                # the setup filler. The attribution fixes the bytes: the verifier computes them and folds them; the
                # output checkpoint decides whether memory held them. If the prover also sent bytes, they must agree.
                f_ = rd["owner"]
                ann = announced_forwards(chrec)
                if "stair" in chrec:                                 # deterministic: the last writer the reply answers for
                    if f_ != stair_owner(stair_at_reply(chrec), c):
                        raise Reject("activation attribution (not the last writer)")
                if f_ < 0:
                    exp = b3k.fill_ref(fkeys["pad"], b3k.TAG_ACT, c * 1024, 1024)
                    if ch is not None and ch != exp:
                        raise Reject("activation attribution (filler)")
                    ch = exp
                    stats["act_filler"] = stats.get("act_filler", 0) + 1
                else:
                    if f_ in ann:                                    # an announced step: its slot list fixes n; the last
                        n_, stop = ann[f_]                           # one is replayed to its gate
                    else:                                            # a finished forward, tied to the witness's chain
                        b = rd["bind"]
                        t_, j_ = fid_split(f_)
                        if not 0 < t_ <= chrec["t"]:
                            raise Reject("activation attribution (step)")
                        R = chain_value(pub, b["R_prev"], t_, b["n"], b["D"], b["L"], b["W"])
                        if R != witness[t_] or b["R_prev"] != witness[t_ - 1]:
                            raise Reject("activation attribution (chain)")
                        # the forward's own slot list, sent to the witness before it ran: its length is its token count
                        if sched_commitment(pub["keys"]["chain"], b["R_prev"], t_, j_, b["slots"]) != \
                                chrec.get("sched_log", {}).get((t_, j_)):
                            raise Reject("activation attribution (slot list)")
                        n_, stop = len(b["slots"]) // 8, None
                        if "stair" in chrec and (act_end(n_), f_) not in chrec["stair"]:
                            raise Reject("activation attribution (footprint)")
                    rep = act_oracle(f_, n_, stop)
                    if (c + 1) * 1024 > len(rep):
                        raise Reject("activation attribution (outside the step's footprint)")
                    exp = rep[c * 1024:(c + 1) * 1024]
                    if ch is not None and ch != exp:
                        raise Reject("activation attribution (replay)")
                    ch = exp
                    k_ = "act_replay_parked" if stop is not None else "act_replay"
                    stats[k_] = stats.get(k_, 0) + 1
            elif reg["kind"] == "pad":
                if ch != b3k.fill_ref(fkeys["pad"], b3k.TAG_BUF, c * 1024, 1024):
                    raise Reject("pad filler")
                stats["pad"] = stats.get("pad", 0) + 1
            elif reg["kind"] in ("led", "hid", "ckp"):
                blocks.append(_meta_read(pub, chrec, fkeys, rd, reg["kind"], off, c, cm.RB, stats))
                continue
            else:
                l, rem = divmod(off, pub["layer_bytes"])
                s, within = divmod(rem, SLOT)
                if (s in inflight) != bool(rd.get("inflight")):
                    raise Reject("slot being written: marked wrongly")
                lc = s * 32 // 1024
                lcv = b3k.chunk_cv_ref(pub["keys"]["led"], rd["ledger_chunk"], lc)
                if b3k.root_from_path(pub["keys"]["led"], lcv, lc, rd["ledger_path"]) != chrec["ledger_root"]:
                    raise Reject("ledger opening")
                leaf = rd["ledger_chunk"][(s * 32) % 1024:(s * 32) % 1024 + 32]
                ci = l * (SLOT // 1024) + within // 1024
                if rd.get("inflight") and pl is not None:
                    # announced steps: exactly one version per read. A finished forward's slots hold its new record at
                    # every layer (as at gate -1); the last step's, below its gate's layer count; the content at T above
                    if l < (chal_kb.layers_of_gate(-1) if s in chrec.get("finished_set", ()) else pl):
                        if rd.get("new") is None:
                            raise Reject("announced step's slot: the new record is required here (a finished step, or "
                                         "below the gate)")
                        check_record(pub, el, witness, s, ci, rd["new"], None, chrec["inflight"])
                        ch_ = rd["new"]["chunk"]
                        stats["inflight_new"] = stats.get("inflight_new", 0) + 1
                    else:
                        if leaf == bytes(32):
                            if not rd["old"].get("filler"):
                                raise Reject("old version: ledger says filler")
                            ch_ = b3k.fill_ref(fkeys["kvfill"], b3k.TAG_KV, c * 1024, 1024)
                        else:
                            check_record(pub, el, witness, s, ci, rd["old"], leaf)
                            ch_ = rd["old"]["chunk"]
                        stats["inflight_old"] = stats.get("inflight_old", 0) + 1
                    _label(stats, active, "active")                 # being written by the running step
                    stats["kv_inflight"] = stats.get("kv_inflight", 0) + 1
                    blocks.append(ch_[off % 1024:off % 1024 + cm.RB])
                    continue
                if rd.get("inflight"):
                    # old: what the slot held at T (filler, or the record the ledger names); new: the running step's
                    # record for this slot (chained right after the step)
                    if leaf == bytes(32):
                        if not rd["old"].get("filler"):
                            raise Reject("old version: ledger says filler")
                        old_ch = b3k.fill_ref(fkeys["kvfill"], b3k.TAG_KV, c * 1024, 1024)
                    else:
                        check_record(pub, el, witness, s, ci, rd["old"], leaf)
                        old_ch = rd["old"]["chunk"]
                    check_record(pub, el, witness, s, ci, rd["new"], None, chrec["inflight"])
                    _label(stats, active, "active")                 # being written by the running step
                    stats["kv_inflight"] = stats.get("kv_inflight", 0) + 1
                    blocks.append((old_ch[off % 1024:off % 1024 + 128], rd["new"]["chunk"][off % 1024:off % 1024 + 128]))
                    continue
                if leaf == bytes(32):
                    if ch != b3k.fill_ref(fkeys["kvfill"], b3k.TAG_KV, c * 1024, 1024):
                        raise Reject("KV filler")
                    _label(stats, active, "headroom")
                    stats["kv_filler"] = stats.get("kv_filler", 0) + 1
                else:
                    # the chunk lies in the slot's record: KV digest (path), record = H(KV ‖ output-row digest ‖ header)
                    ci = l * (SLOT // 1024) + within // 1024
                    cv = b3k.chunk_cv_ref(pub["keys"]["rec"], ch, ci)
                    kvdig = b3k.root_from_path(pub["keys"]["rec"], cv, ci, rd["record_path"], root=True)
                    h = rd["hdr"]
                    if h["slot"] != s:
                        raise Reject("record names another slot")
                    rec = b3k.record_from_digests(pub["keys"]["rec"], kvdig, rd["hiddig"], b3k.header(h["req"], h["pos"], h["tok"], h["slot"]))
                    if rec != leaf:
                        raise Reject("record opening")
                    # every commit's update is checked (this challenge: the commits since the previous one; earlier
                    # ones by earlier challenges): every entry of Λ_T is a record a chained, announced step wrote
                    if active is not None:
                        _label(stats, active, "active" if h["req"] in active else "inactive")
                    stats["kv_record"] = stats.get("kv_record", 0) + 1
            blocks.append(ch[off % 1024:off % 1024 + cm.RB])
        cand = [i for i, b in enumerate(blocks) if isinstance(b, tuple)]
        if not cand:
            x = cm.round_fold(x, blocks, K)
            continue
        if C != 1:
            raise Reject("slots being written need one round per element")
        x_out = check_ck(pub, chrec["response"], el["open_out"], L_, k)
        x = _assign(x, blocks, cand, K, x_out, stats)
    if x != check_ck(pub, chrec["response"], el["open_out"], L_, k):
        raise Reject("x_out")
    return True


def _meta_read(pub, chrec, fkeys, rd, kind, off, c, RB, stats):
    """A read in one of the prover's own buffers (option meta_chain). off: byte offset of the read in the region, c its
    1-KiB chunk. Returns the RB bytes to fold, after checking them."""
    def inc(k, n=1):
        stats[k] = stats.get(k, 0) + n
    ch, w = rd["chunk"], off % 1024
    if kind == "led":
        if (c + 1) * 1024 <= pub["nled"] * 32:
            K = pub["keys"]["led"]
            if b3k.root_from_path(K, b3k.chunk_cv_ref(K, ch, c), c, rd["path"]) != chrec["ledger_root"]:
                raise Reject("ledger region opening")
            lo = max(pub["nslots"] * 32 - c * 1024, 0)        # entries past the last slot stay empty
            if lo < 1024 and ch[lo:] != bytes(1024 - lo):
                raise Reject("ledger padding entries")
            inc("led")
        else:
            if ch != b3k.fill_ref(fkeys["pad"], b3k.TAG_LED, c * 1024, 1024):
                raise Reject("ledger tail filler")
            inc("led_tail")
        return ch[w:w + RB]
    if kind == "hid":
        exp = bytearray(b3k.fill_ref(fkeys["pad"], b3k.TAG_HID, off, RB))
        slots = [s for s in range(off // 32, (off + RB) // 32) if s < pub["nslots"]]
        if slots:
            K = pub["keys"]["led"]
            lch = rd["ledger_chunk"]                            # ledger chunk c holds the leaves of slots 32c … 32c+31
            if b3k.root_from_path(K, b3k.chunk_cv_ref(K, lch, c), c, rd["ledger_path"]) != chrec["ledger_root"]:
                raise Reject("ledger opening (digest array)")
            for s in slots:
                p = (32 * s) % 1024
                leaf = lch[p:p + 32]
                if leaf == bytes(32):
                    inc("hid_filler_entries")
                    continue
                op = rd["open"].get(s)
                if op is None:
                    raise Reject("digest array: no record opening")
                h = op["hdr"]
                if h["slot"] != s:
                    raise Reject("digest array: record names another slot")
                dig = ch[p:p + 32]
                if b3k.record_from_digests(pub["keys"]["rec"], op["kvdig"], dig,
                                           b3k.header(h["req"], h["pos"], h["tok"], h["slot"])) != leaf:
                    raise Reject("digest array: record opening")
                exp[32 * s - off:32 * s - off + 32] = dig
                inc("hid_digest_entries")
        if ch[w:w + RB] != bytes(exp):
            raise Reject("digest array filler")
        inc("hid" if slots else "hid_tail")
        return bytes(exp)
    # ckp: the previous challenge's checkpoints
    prev = chrec.get("prev_response")
    if prev is not None and (c + 1) * 1024 <= pub["resp_bytes"]:
        K = pub["keys"]["resp"]
        if b3k.root_from_path(K, b3k.chunk_cv_ref(K, ch, c), c, rd["path"]) != prev:
            raise Reject("previous checkpoints opening")
        inc("ckp")
    else:
        if ch != b3k.fill_ref(fkeys["pad"], b3k.TAG_CKP, c * 1024, 1024):
            raise Reject("checkpoint buffer filler")
        inc("ckp_filler")
    return ch[w:w + RB]


def check_prev_response(chrec, replies):
    """meta_chain: the root the ckp region is checked against must be the reply the witness received just before this
    challenge (replies: the witness's log of response roots, in order); none before the first challenge."""
    if "seq" not in chrec:
        return
    want = replies[chrec["seq"] - 1] if chrec["seq"] > 0 else None
    if chrec.get("prev_response") != want:
        raise Reject("previous response root")


def _assign(x, blocks, cand, K, x_out, stats):
    """Find old/new for each read of a slot being written (whole blocks first, then 16-byte pieces: a read can catch
    a row half-written) such that the round's fold gives the opened checkpoint."""
    import itertools
    for combo in itertools.product((0, 1), repeat=len(cand)):
        bl = list(blocks)
        for i, v in zip(cand, combo):
            bl[i] = blocks[i][v]
        if chal.round_fold(x, bl, K) == x_out:
            for v in combo:
                stats["inflight_" + ("new" if v else "old")] = stats.get("inflight_" + ("new" if v else "old"), 0) + 1
            return x_out
    if len(cand) <= 2:
        for combo in itertools.product(range(256), repeat=len(cand)):
            bl = list(blocks)
            for i, m in zip(cand, combo):
                o, n = blocks[i]
                bl[i] = b"".join((n if (m >> p) & 1 else o)[16 * p:16 * p + 16] for p in range(8))
            if chal.round_fold(x, bl, K) == x_out:
                stats["inflight_torn"] = stats.get("inflight_torn", 0) + len(cand)
                return x_out
    raise Reject("slot being written: neither old nor new content")


@_malformed
def active_requests(pub, chrec, witness):
    """The requests that wrote in commit T (its records, opened privately, must give the chained step digest D_T):
    the 'active' label of a sampled slot. Returns a set of request ids."""
    t = chrec["t"]
    if t == 0:
        return set()
    recs = b"".join(b3k.record_from_digests(pub["keys"]["rec"], r["kvdig"], r["hiddig"],
                                            b3k.header(r["hdr"]["req"], r["hdr"]["pos"], r["hdr"]["tok"], r["hdr"]["slot"]))
                    for r in chrec["last_step"])
    D = blake3.blake3(recs, key=pub["keys"]["dstep"]).digest()
    if chain_value(pub, witness[t - 1], t, len(chrec["last_step"]), D, chrec["ledger_root"], chrec["W"]) != witness[t]:
        raise Reject("last step's records")
    return {r["hdr"]["req"] for r in chrec["last_step"]}


KEY_NAMES = ("rec", "led", "resp", "w", "dstep", "chain")

# what an untrusted verifier sees (the proof's public inputs): the layout and sizes, the model's tensor names and sizes,
# the weights root and the commitment to the prover's keys; the witness's log: chain values, slot-list commitments, per
# challenge the nonce, the reply (commit index, gate, kind, response root), the draw's seed and times. Everything else
# (keys, per-tensor digests, every opening, every byte read) is a private input of the proof.
PUBLIC_FIELDS = {"wroot", "wnames", "wbytes", "regions", "npages", "nslots", "ws_chain", "layer_bytes", "G", "S", "C",
                 "nlanes", "resp_bytes", "nled", "key_commitment"}
WITNESS_FIELDS = {"cid", "nonce", "kind", "m", "mt", "t_issue", "t_prev", "pending", "time_issue", "t", "gate",
                  "response", "nonce2", "time_reply", "response_ms", "inflight", "sched", "prev_response"}


def key_commitment(keys):
    """Published at setup; the keys stay with the prover (inputs of the proof)."""
    return blake3.blake3(b"prover keys" + b"".join(keys[k] for k in KEY_NAMES)).digest()


@_malformed
def check_public(public, wlog):
    """Nothing in the public record or the witness's log beyond the fields above (no slot list, label, record,
    token or key)."""
    if set(public) != PUBLIC_FIELDS:
        raise Reject(f"public record fields {sorted(set(public) ^ PUBLIC_FIELDS)}")
    if set(wlog) != {"chain", "sched", "challenges"}:
        raise Reject("witness log fields")
    for c in wlog["challenges"]:
        if not set(c) <= WITNESS_FIELDS:
            raise Reject(f"witness record fields {sorted(set(c) - WITNESS_FIELDS)}")
    if not all(isinstance(R, bytes) and len(R) == 32 for R in wlog["chain"]):
        raise Reject("chain values")
    if not all(isinstance(S, bytes) and len(S) == 32 for S in wlog["sched"].values()):
        raise Reject("schedule commitments")


@_malformed
def statement(public, private):
    """The proof's view: public inputs plus the private ones (keys checked against the published commitment, per-tensor
    weight digests against the weights root)."""
    if key_commitment(private["keys"]) != public["key_commitment"]:
        raise Reject("keys do not match the published commitment")
    pub = dict(public, keys=private["keys"], wdig=private["wdig"])
    verify_setup(pub)
    return pub


def verify_setup(pub):
    if blake3.blake3(b"".join(pub["wdig"]), key=pub["keys"]["w"]).digest() != pub["wroot"]:
        raise Reject("weights digest list")
    if sum(r["pages"] for r in pub["regions"]) != pub["npages"] or pub["npages"] % pub["G"]:
        raise Reject("layout")
