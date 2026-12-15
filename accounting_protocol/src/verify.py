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
  (the checkpoint buffer is not challenged: the challenge's own working memory, overwritten by every challenge; until
  2026-12-15 the previous challenge's checkpoints were, as a region ckp)
Then the fold gives the next state; after C rounds it must equal the checkpoint opened under the response root.
"""
import functools
import hashlib
import json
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
        except (KeyError, IndexError, TypeError, ValueError, AttributeError, ArithmeticError, struct.error,
                RecursionError) as e:
            raise Reject(f"malformed evidence ({type(e).__name__}: {e})") from None
    return g


HID, BS = 5120, 16
HDR_FIELDS = ("req", "pos", "tok", "slot")
HDR_RANGE = (-2 ** 31, 2 ** 31)


def record_header(h):
    """b3k.header of a record's header {req, pos, tok, slot}, each field checked first. The header holds each field as
    a 32-bit word (b3k.header, the record kernel), so a value and the same value plus a multiple of 2**32 give the
    same record; the verifier compares the fields themselves (the request for the label, the slot for the address).
    Each must therefore lie in the one range a word stands for here, [-2**31, 2**31) (the kernel takes request and
    token as int32; slot -1 is a padding token); any other value is malformed evidence."""
    for k in HDR_FIELDS:
        v = h[k]
        if not isinstance(v, (int, np.integer)) or isinstance(v, (bool, np.bool_)) or \
                not HDR_RANGE[0] <= v < HDR_RANGE[1]:
            raise Reject(f"malformed evidence (header field {k} outside its 32-bit range)")
    return b3k.header(*(int(h[k]) for k in HDR_FIELDS))


def chain_value(pub, R_prev, t, n, D, L, W, E=None):
    """R_t = H_chain(R_{t-1} ‖ t ‖ n ‖ D_t ‖ Λ_t ‖ W_t): commit t's records (D_t), the ledger after it (Λ_t) and the
    workspace's last-writer map after it (W_t). With the revision of 2026-12-15, night (a public record with
    `replay`, SPEC 5): ‖ E_t, the hash of the step's scheduler events (events_hash)."""
    return blake3.blake3(R_prev + struct.pack("<QI", t, n) + D + L + W + (b"" if E is None else E),
                         key=pub["keys"]["chain"]).digest()


def _arr(a, width):
    """An int64 array of rows of width columns as little-endian bytes, with its row count first."""
    a = np.asarray(a, dtype="<i8").reshape(-1, width) if len(a) else np.zeros((0, width), dtype="<i8")
    return struct.pack("<Q", a.shape[0]) + a.tobytes()


def events_bytes(ev):
    """The canonical bytes of one step's scheduler events (SPEC 5): releases (request codes, sorted), binds (request,
    logical block, physical block, prefix-cache hit 0/1; in the scheduler's order), restores (slot, the commit and the
    row of the write it restores; sorted by slot) and, on a decode unit, injected prompt KV (request, first position,
    tokens; the stand-in for a transfer from a prefill unit, SPEC 14)."""
    rel = sorted(int(r) for r in ev.get("release", ()))
    rst = sorted((tuple(int(x) for x in r) for r in ev.get("restore", ())))
    return (b"rel" + _arr(rel, 1) + b"bind" + _arr(ev.get("bind", ()), 4) + b"rest" + _arr(rst, 3)
            + b"inj" + _arr(ev.get("inject", ()), 3))


def events_hash(pub, ev):
    """E_t = H_chain("events" ‖ events_bytes)."""
    return blake3.blake3(b"events" + events_bytes(ev), key=pub["keys"]["chain"]).digest()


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


def stair_expire(stair, t, M):
    """The age limit on the workspace (SPEC 3.2): after commit t, forwards more than M commits old leave the map (their
    bytes hold filler). The map lists the latest forward first, with increasing ends, so the expired ones are a tail."""
    return [(e, u) for e, u in stair if fid_split(u)[0] >= t - M]


def stair_owner(stair, c):
    """Owner of workspace chunk c (1 KiB): the latest forward that reached past it, or -1 (setup filler)."""
    for e, u in stair:
        if c * 1024 < e:
            return u
    return -1


# The stand-in engine's fixed dispatch settings (SPEC 4): a step of n tokens runs on n rounded up to row_pad rows (as
# vLLM pads batches to its CUDA-graph sizes) and its gate GEMM in act_pieces(n) pieces. With n, which every commit
# carries, they fix the kernels a step ran, so a replay (here act_oracle; an inference proof in deployment) reproduces
# its bytes without the other steps. Part of the public record the prover commits (prover.Image.public()["engine"],
# with its largest step, max_tokens); check_layout accepts the settings this verifier's replay implements.
ENGINE = dict(row_pad=16, gemm_pieces=[[256, 1], [1024, 4], [2048, 16]], gemm_pieces_above=32)


def act_end(n, k_written=None):
    """End of a forward's workspace footprint (prover.act_layout): x0 rows, then the gate-GEMM pieces; k_written:
    only that many pieces written (a forward parked at a gate)."""
    pieces = act_pieces(n)
    m = -(-n // ENGINE["row_pad"]) * ENGINE["row_pad"]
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


def gate_ok(gate, n):
    """SPEC 6.3: gate is a gate of the stand-in forward of an n-token step (prover.forward_proxy, cut into
    act_pieces(n) GEMM pieces), or -1 (finished): layer * 1000 + k for a layer below L with k < 2 * act_pieces(n)
    (before each piece of the layer's two GEMMs) or k = 999 (before its KV write), or L * 1000 (after the last layer).
    L: the layer count the verifier uses for the gate's layers (chal_kb.layers_of_gate). n: the length of the last
    announced step's slot list, which the witness's announcement binds."""
    L_ = chal_kb.layers_of_gate(-1)
    if gate == -1:
        return True
    l, k = divmod(gate, 1000)
    if l == L_:
        return k == 0
    return 0 <= l < L_ and (k < 2 * act_pieces(n) or k == 999)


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
    rec = b3k.record_from_digests(K, kvdig, cand["hiddig"], record_header(h))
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


def sched_commitment(chain_key: bytes, R_prev: bytes, t: int, j: int, slot_bytes: bytes, reset_bytes=None,
                     restore_bytes=None) -> bytes:
    """S_{t,j}: the slot list of the j-th step of commit t, bound to the chain value before it. With the revision of
    2026-12-15, night (SPEC 5; reset_bytes and restore_bytes given, possibly empty): ‖ "reset" ‖ H(the slots the step
    resets to filler, int64 sorted) ‖ "restore" ‖ H(its restores: slot, commit, row, int64 sorted by slot)."""
    h = R_prev + b"sched" + struct.pack("<QI", t, j) + blake3.blake3(slot_bytes, key=chain_key).digest()
    if reset_bytes is not None or restore_bytes is not None:
        h += b"reset" + blake3.blake3(reset_bytes or b"", key=chain_key).digest() + \
            b"restore" + blake3.blake3(restore_bytes or b"", key=chain_key).digest()
    return blake3.blake3(h, key=chain_key).digest()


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
    commit index and reply it bound (response root, gate), whether steps were announced before the reply. extras: the prover's private openings behind the witness's commitments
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
               inflight=wrec["inflight"],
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
        if not gate_ok(g, len(lists[-1]) // 8):
            raise Reject(f"announced steps: gate {g} is not a gate of the running step's forward "
                         f"({len(lists[-1]) // 8} tokens)")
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
    if [op["t"] for op in ops] != witness_mod.draw_commits(wrec["t_prev"], wrec["t"]):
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
    recs = [b3k.record_from_digests(K["rec"], r["kvdig"], r["hiddig"], record_header(r["hdr"])) for r in op["recs"]]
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
    """The verifier derives the nonce words itself: from the witness's nonce and, when steps were announced before the
    reply, the gate stated in the reply (-1: they have all finished)."""
    eff = chal_kb.gate_nonce(chrec["nonce"], chrec["gate"]) if "gate" in chrec else chrec["nonce"]
    return chal.nonce_words(eff)


def paused_layers(chrec):
    """KV layers the last announced step had written at its gate (all of them at gate -1); None: no step announced."""
    return chal_kb.layers_of_gate(chrec["gate"]) if "gate" in chrec else None


def act_pieces(n):
    """GEMM pieces of an n-token step's gate GEMM (ENGINE)."""
    return next((p for upto, p in ENGINE["gemm_pieces"] if n <= upto), ENGINE["gemm_pieces_above"])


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
            elif reg["kind"] in ("led", "hid"):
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
                if rd.get("inflight"):
                    # announced steps: exactly one version per read. A finished forward's slots hold its new record at
                    # every layer (as at gate -1); the last step's, below its gate's layer count; the content at T above
                    if pl is None:
                        raise Reject("slot being written, but the reply states no gate")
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
                    rec = b3k.record_from_digests(pub["keys"]["rec"], kvdig, rd["hiddig"], record_header(h))
                    if rec != leaf:
                        raise Reject("record opening")
                    # every commit's update is checked (this challenge: the commits since the previous one; earlier
                    # ones by earlier challenges): every entry of Λ_T is a record a chained, announced step wrote
                    if active is not None:
                        _label(stats, active, "active" if h["req"] in active else "inactive")
                    stats["kv_record"] = stats.get("kv_record", 0) + 1
            blocks.append(ch[off % 1024:off % 1024 + cm.RB])
        x = cm.round_fold(x, blocks, K)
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
                if b3k.record_from_digests(pub["keys"]["rec"], op["kvdig"], dig, record_header(h)) != leaf:
                    raise Reject("digest array: record opening")
                exp[32 * s - off:32 * s - off + 32] = dig
                inc("hid_digest_entries")
        if ch[w:w + RB] != bytes(exp):
            raise Reject("digest array filler")
        inc("hid" if slots else "hid_tail")
        return bytes(exp)
    raise Reject(f"no rule for region kind {kind}")


@_malformed
def active_requests(pub, chrec, witness):
    """The requests that wrote in commit T (its records, opened privately, must give the chained step digest D_T):
    the 'active' label of a sampled slot. Returns a set of request ids."""
    t = chrec["t"]
    if t == 0:
        return set()
    recs = b"".join(b3k.record_from_digests(pub["keys"]["rec"], r["kvdig"], r["hiddig"], record_header(r["hdr"]))
                    for r in chrec["last_step"])
    D = blake3.blake3(recs, key=pub["keys"]["dstep"]).digest()
    if chain_value(pub, witness[t - 1], t, len(chrec["last_step"]), D, chrec["ledger_root"], chrec["W"]) != witness[t]:
        raise Reject("last step's records")
    return {r["hdr"]["req"] for r in chrec["last_step"]}


KEY_NAMES = ("rec", "led", "resp", "w", "dstep", "chain")

# the public record (SPEC 3, 4): the layout and sizes, the model's tensor names and sizes, the weights root, the
# commitment to the prover's keys, the engine's dispatch settings (ENGINE, with the largest step), where the verifier's filler lies with a digest of the filler bytes the prover
# received (filler), and the prover's declared software profile for the account check (account_profile). The prover
# holds it and commits it at setup (layout_commitment, C_L in the witness's genesis line); the evidence file opens it
# (the public record and the salt). In this emulation the verifier sees it in the clear, a stand-in for zero-knowledge
# proofs of its properties (the account check, the filler digests). The witness's log: chain values, slot-list
# commitments, per challenge the nonce, the reply (commit index, gate, kind, response root), the draw's seed and times.
# Everything else (keys, per-tensor digests, every opening, every byte read) is a private input of the proof.
PUBLIC_FIELDS = {"wroot", "wnames", "wbytes", "regions", "npages", "nslots", "ws_chain", "layer_bytes", "G", "S", "C",
                 "nlanes", "resp_bytes", "nled", "key_commitment", "engine", "filler", "account_profile"}
# The revision of 2026-12-15, night (SPEC 3.2, 4, 5): replay = dict(unit, kv_age, ws_age). With it, announcements
# cover resets and restores, chain values bind the step's events (E_t), and the statement is checked by replay.
PUBLIC_OPTIONAL = {"replay"}
UNITS = ("colocated", "prefill", "decode")


def check_replay_fields(public):
    """The revision's fields (SPEC 3.2): the unit's role and its age limits, in steps (one commit per step)."""
    r = public.get("replay")
    if r is None:
        return
    if not isinstance(r, dict) or set(r) != {"unit", "kv_age", "ws_age"} or r["unit"] not in UNITS or \
            any(type(r[k]) is not int or r[k] < 0 for k in ("kv_age", "ws_age")) or not public["ws_chain"]:
        raise Reject("public record: the replay fields (unit, kv_age, ws_age; ws_chain needed)")


def derive(secret: bytes, tag: str) -> bytes:
    """A 32-byte key from a secret and a tag (BLAKE2b personalised by the tag): the prover's keys (prover.Keys) and
    the verifier's filler keys (filler_keys)."""
    return hashlib.blake2b(secret, digest_size=32, person=tag.encode()[:16].ljust(16, b"\0")).digest()


def filler_keys(verifier_secret: bytes):
    """The verifier's filler keys (SPEC 4: the prover receives filler bytes, never these keys). The harness derives
    them from a fixed string on both sides, an emulation stand-in: the verifier side (verify_offline.py
    --verifier-secret) derives them the same way; a deployment's verifier draws its key and keeps it."""
    return dict(kvfill=derive(verifier_secret, "kvfill"), pad=derive(verifier_secret, "pad"))


# ---------------- the layout commitment (SPEC 4, 6.5): C_L = SHA-256(LAYOUT_TAG ‖ salt ‖ canonical public record) ----
LAYOUT_TAG = b"accounting-layout/1\n"


def encode(o):
    """o (dicts, lists, tuples, bytes, ints, floats, str, bool, None; numpy scalars as numbers) as plain JSON values:
    bytes as {"$hex": lowercase hex}, a dict whose keys are not all plain strings as {"$items": [[key, value], ...]},
    tuples as lists (the evidence file's encoding, verify_offline.save)."""
    if isinstance(o, (bytes, bytearray)):
        return {"$hex": bytes(o).hex()}
    if isinstance(o, dict):
        if all(isinstance(k, str) and not k.startswith("$") for k in o):
            return {k: encode(v) for k, v in o.items()}
        return {"$items": [[encode(k), encode(v)] for k, v in o.items()]}
    if isinstance(o, (list, tuple)):
        return [encode(x) for x in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o)
    if o is None or isinstance(o, str):
        return o
    raise TypeError(f"cannot encode a {type(o).__name__}")


def canonical(public):
    """The public record as committed: canonical JSON of encode(public) (keys sorted, no spaces, ASCII)."""
    return json.dumps(encode(public), sort_keys=True, separators=(",", ":")).encode("ascii")


def layout_commitment(public, salt: bytes) -> bytes:
    """C_L = SHA-256(LAYOUT_TAG ‖ salt ‖ canonical(public)): the prover's commitment to its public record, sent in its
    genesis message and logged by the witness as opaque bytes. salt: 32 bytes from the prover's secret; it makes the
    commitment hiding (a layout has low entropy: a plain hash could be found by trying layouts)."""
    if not isinstance(salt, bytes) or len(salt) != 32:
        raise Reject("layout opening: the salt is not 32 bytes")
    return hashlib.sha256(LAYOUT_TAG + salt + canonical(public)).digest()


# ---------------- where the verifier's filler lies at setup, and a digest of its bytes (SPEC 4) ----------------
# region kind -> (the verifier's filler key, tag); the byte offset in the region is the filler's offset (b3k.fill_ref)
FILLER = {"kv": ("kvfill", b3k.TAG_KV), "pad": ("pad", b3k.TAG_BUF), "act": ("pad", b3k.TAG_ACT),
          "led": ("pad", b3k.TAG_LED), "hid": ("pad", b3k.TAG_HID)}
FILLER_DIGEST_KEY = hashlib.blake2b(b"accounting filler digest/1", digest_size=32).digest()   # public, fixed
FILLER_SEG = 16 << 20         # the digest of a filler range: keyed BLAKE3 over the keyed BLAKE3 of its 16 MiB segments


def filler_map(public):
    """Where the verifier's filler lies at setup, from the layout: per region (kind, idx) the filler key's name, the
    tag and the byte range [lo, hi) of the region. The whole KV pool (every ledger entry zero), the pad, the
    workspace, the digest array; the ledger's pages past its entries."""
    out = []
    for r in public["regions"]:
        if r["kind"] in FILLER:
            key, tag = FILLER[r["kind"]]
            lo, hi = (public["nled"] * 32 if r["kind"] == "led" else 0), r["pages"] * chal.PAGE
            if lo < hi:
                out.append(dict(kind=r["kind"], idx=r["idx"], key=key, tag=tag, lo=lo, hi=hi))
    return out


def filler_segments(lo, hi):
    return [(a, min(a + FILLER_SEG, hi)) for a in range(lo, hi, FILLER_SEG)]


def filler_bytes(key: bytes, tag: int, a: int, b: int) -> bytearray:
    """b3k.fill_ref(key, tag, a, b - a), page by page into one buffer (the CPU's regeneration)."""
    out = bytearray(b - a)
    mv, o = memoryview(out), a
    while o < b:
        page, within = o >> 12, o & 4095
        take = min(4096 - within, b - o)
        mv[o - a:o - a + take] = blake3.blake3(struct.pack("<IIQ", tag, 0, page), key=key).digest(length=take, seek=within)
        o += take
    return out


def filler_segment_digest(job):
    """job (key, tag, a, b): keyed BLAKE3 (FILLER_DIGEST_KEY) of the filler bytes [a, b), regenerated on the CPU."""
    key, tag, a, b = job
    return blake3.blake3(filler_bytes(key, tag, a, b), key=FILLER_DIGEST_KEY).digest()


def filler_digest(segment_digests):
    """A filler range's digest from its segments' digests, in order."""
    return blake3.blake3(b"".join(segment_digests), key=FILLER_DIGEST_KEY).digest()


KINDS_ORDER = ("w", "kv", "led", "hid", "pad", "act")          # SPEC 3: the layout's order of region kinds


def check_layout(public):
    """The opened layout is well formed (SPEC 3): regions in the order of KINDS_ORDER, contiguous from page 0, in whole
    pages adding up to npages, a multiple of G; each weight region the whole pages of its tensor; one KV region of 64
    layers of nslots slots; the ledger and digest-array regions the whole pages of their bytes; a
    workspace region exactly when ws_chain; the engine settings this verifier's replay implements (ENGINE); the filler
    entries those of filler_map, each with a 32-byte digest."""
    regs, first, last = public["regions"], 0, 0
    PAGE = chal.PAGE
    for r in regs:
        if r["kind"] not in KINDS_ORDER or KINDS_ORDER.index(r["kind"]) < last or r["first"] != first or \
                type(r["pages"]) is not int or r["pages"] < 1:
            raise Reject("layout: regions out of order, not contiguous, or of an unknown kind")
        last, first = KINDS_ORDER.index(r["kind"]), first + r["pages"]
        if r["kind"] == "w" and r["pages"] != public["wbytes"][r["idx"]] // PAGE:
            raise Reject("layout: a weight region is not its tensor's whole pages")
    if first != public["npages"] or public["npages"] % public["G"]:
        raise Reject("layout")
    kinds = [r["kind"] for r in regs]
    kv = [r for r in regs if r["kind"] == "kv"]
    if len(kv) != 1 or public["layer_bytes"] != public["nslots"] * SLOT or \
            kv[0]["pages"] * PAGE != chal_kb.layers_of_gate(-1) * public["layer_bytes"]:
        raise Reject("layout: the KV region")
    sizes = dict(led=public["nled"] * 32, hid=public["nslots"] * 32)
    if public["nled"] < public["nslots"] or public["nled"] % 32:
        raise Reject("layout: ledger entries")
    for k, nb in sizes.items():
        if any(r["pages"] != -(-nb // PAGE) for r in regs if r["kind"] == k) or kinds.count(k) > 1:
            raise Reject(f"layout: the {k} region")
    if ("act" in kinds) != bool(public["ws_chain"]) or kinds.count("act") > 1 or kinds.count("pad") != 1:
        raise Reject("layout: the workspace or pad region")
    eng = public["engine"]
    if not isinstance(eng, dict) or {k: v for k, v in eng.items() if k != "max_tokens"} != ENGINE or \
            type(eng.get("max_tokens")) is not int or eng["max_tokens"] < 1:
        raise Reject("layout: engine settings other than those this verifier's replay implements")
    fl = public["filler"]
    if [{k: v for k, v in e.items() if k != "digest"} for e in fl] != filler_map(public) or \
            not all(isinstance(e["digest"], bytes) and len(e["digest"]) == 32 for e in fl):
        raise Reject("layout: the filler map is not where the layout puts the verifier's filler")
WITNESS_FIELDS = {"cid", "nonce", "kind", "m", "mt", "t_issue", "t_prev", "pending", "time_issue", "t", "gate",
                  "response", "nonce2", "time_reply", "response_ms", "inflight", "sched"}


def key_commitment(keys):
    """Published at setup; the keys stay with the prover (inputs of the proof)."""
    return blake3.blake3(b"prover keys" + b"".join(keys[k] for k in KEY_NAMES)).digest()


@_malformed
def check_public(public, wlog):
    """Nothing in the public record or the witness's log beyond the fields above (no slot list, label, record,
    token or key)."""
    if not PUBLIC_FIELDS <= set(public) <= PUBLIC_FIELDS | PUBLIC_OPTIONAL:
        raise Reject(f"public record fields {sorted(set(public) ^ PUBLIC_FIELDS)}")
    check_replay_fields(public)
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
    check_layout(pub)
