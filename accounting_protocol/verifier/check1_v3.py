"""Accounting Protocol v3 — Check 1 (memory-binding & read-position coupling) verifier (SPEC §6.4)."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

from accounting_protocol.core import crypto_v3 as c3
from .layout_v3 import (
    SetupRecord,
    StepPlan,
    ValidatedStepPlan,
    resolve_kv_coordinate,
    validate_reachable_progress,
    validate_step_plan,
)


@dataclass(frozen=True)
class ChunkOpening:
    page: int
    chunk_in_page: int
    data: bytes                                 # 1024 B
    leaf_path: Tuple[bytes, ...]                # W (w), F_pad (pad), F_kv (filler kv), or slot kv_dig (active kv)
    kv_rec_leaf: Optional[bytes] = None         # 32 B ledger leaf (ZERO32 for filler in Λ_T)
    kv_rec_path: Optional[Tuple[bytes, ...]] = None  # Merkle path of kv_rec_leaf in Λ_T or Λ_{T+1}
    kv_dig: Optional[bytes] = None              # 32 B canonical unkeyed kv_dig (active KV only)
    kv_aux_dig: Optional[bytes] = None          # 32 B hid_dig (LOCAL_FWD) or prod_rec_ref (IMPORT)
    kv_hdr: Optional[bytes] = None              # 40 B fixed LE KvHeader (active KV only)


@dataclass(frozen=True)
class DrawTarget:
    """Verifier-selected read occurrence inside (lane, ck_idx) before learning its region/branch."""

    draw_id: int
    r_off: int       # 0 .. C - 1
    pick_ord: int    # 0 .. 7


@dataclass(frozen=True)
class DrawOutput:
    """Uniform blinded commitment C_draw(d) emitted by Check 1 for every designated read position."""

    draw_id: int
    branch_kind: int           # BRANCH_NON_KV_OR_FILLER | BRANCH_LOCAL_FWD | BRANCH_IMPORT
    commitment: bytes          # 32 B C_draw(d)
    blind: bytes               # 32 B blinding factor (private witness to Check 2 when KV)
    slot: int = 0
    layer: int = 0
    chunk_in_layer: int = 0
    ledger_ver: int = 0        # T or T+1 for KV; 0 for NON_KV_OR_FILLER
    rec: bytes = c3.ZERO32
    kv_dig: bytes = c3.ZERO32
    aux_dig: bytes = c3.ZERO32
    hdr: bytes = bytes(40)


@dataclass(frozen=True)
class Check1PublicInputs:
    setup: SetupRecord
    nonce: bytes
    eff_nonce: bytes
    obs_id: int
    T: int
    l: int
    r_done: int
    i_done: int
    lam_T: bytes
    lam_T1: Optional[bytes]
    s_T1: Optional[bytes]
    n_T1: Optional[int]
    response_root: bytes
    lane: int
    ck_idx: int
    draw_targets: Tuple[DrawTarget, ...] = ()


@dataclass(frozen=True)
class Check1Witness:
    k_w: bytes
    k_rec: bytes
    k_resp: bytes
    plan_T1: Optional[StepPlan]
    prev_ck_chunk: Optional[bytes]
    prev_ck_path: Optional[Tuple[bytes, ...]]
    next_ck_chunk: bytes
    next_ck_path: Tuple[bytes, ...]
    rounds_openings: Tuple[Tuple[ChunkOpening, ...], ...]   # C tuples of 8 ChunkOpenings
    draw_outputs: Tuple[DrawOutput, ...] = ()


def _verify_ck_entry(
    lane: int,
    ck_idx: int,
    nlanes: int,
    nck: int,
    ck_chunk: bytes,
    ck_path: Sequence[bytes],
    k_resp: bytes,
    response_root: bytes,
) -> Tuple[bool, Tuple[int, int], str]:
    total_bytes = nlanes * nck * 16
    nchunks = max(1, (total_bytes + c3.CHUNK_BYTES - 1) // c3.CHUNK_BYTES)
    byte_off = (lane * nck + ck_idx) * 16
    chunk_idx = byte_off // c3.CHUNK_BYTES
    off_in_chunk = byte_off % c3.CHUNK_BYTES
    expected_len = min(c3.CHUNK_BYTES, total_bytes - chunk_idx * c3.CHUNK_BYTES)
    if len(ck_chunk) != expected_len:
        return False, (0, 0), f"ck chunk {chunk_idx} len={len(ck_chunk)} != expected {expected_len}"
    leaf_cv = c3.chunk_cv(ck_chunk, chunk_idx, key=k_resp, root=(nchunks == 1))
    if not c3.verify_merkle_path(leaf_cv, chunk_idx, nchunks, ck_path, response_root):
        return False, (0, 0), f"ck chunk {chunk_idx} Merkle path invalid under response_root"
    x0, x1 = struct.unpack_from("<QQ", ck_chunk, off_in_chunk)
    return True, (x0, x1), "ok"


def verify_check1_interval(
    pub: Check1PublicInputs,
    wit: Check1Witness,
    validated_plan: Optional[ValidatedStepPlan] = None,
) -> Tuple[bool, str]:
    """Verify one Check 1 interval (lane, ck_idx) of C sequential aligned rounds + coupled C_draw(d)."""
    setup = pub.setup
    lay = setup.layout

    # 1. Recompute & check effective_nonce and K_commit
    if len(pub.nonce) != 32 or len(pub.eff_nonce) != 32:
        return False, "invalid nonce length"
    if pub.eff_nonce != c3.effective_nonce(pub.nonce, pub.T, pub.l, pub.r_done, pub.i_done):
        return False, "eff_nonce mismatch against (nonce, T, l, r_done, i_done)"
    if len(wit.k_w) != 32 or len(wit.k_rec) != 32 or len(wit.k_resp) != 32:
        return False, "invalid secret key length"
    if c3.key_commitment(wit.k_w, wit.k_rec, wit.k_resp) != setup.k_commit:
        return False, "K_commit mismatch"

    # 2. Check indices & paused-image plan/reachability
    nck = setup.nck
    if not (0 <= pub.lane < setup.nlanes and 0 <= pub.ck_idx < nck):
        return False, f"interval ({pub.lane}, {pub.ck_idx}) out of range"

    vp = validated_plan
    if pub.l == c3.IDLE_LAYER_SENTINEL:
        if pub.r_done != 0 or pub.i_done != 0:
            return False, "idle Check 1 must have r_done=0, i_done=0"
        vp = None
    else:
        if pub.lam_T1 is None or pub.s_T1 is None or pub.n_T1 is None:
            return False, "mid-step Check 1 requires lam_T1, s_T1, n_T1"
        if vp is None:
            if wit.plan_T1 is None:
                return False, "mid-step Check 1 missing plan_T1 witness"
            try:
                vp = validate_step_plan(wit.plan_T1, pub.s_T1, pub.n_T1, lay.n_slots)
            except ValueError as exc:
                return False, f"invalid plan_T1: {exc}"
        ok_p, why_p = validate_reachable_progress(
            pub.l, pub.r_done, pub.i_done, vp.n_reset, vp.n_import, lay.L, setup.phase_order
        )
        if not ok_p:
            return False, why_p

    # 3. Verify starting checkpoint state (x0, x1)
    if pub.ck_idx == 0:
        x0, x1 = c3.lane_x0_v3(pub.eff_nonce, pub.lane)
    else:
        if wit.prev_ck_chunk is None or wit.prev_ck_path is None:
            return False, "ck_idx > 0 requires prev_ck_chunk and prev_ck_path"
        ok_prev, (x0, x1), why_prev = _verify_ck_entry(
            pub.lane, pub.ck_idx - 1, setup.nlanes, nck,
            wit.prev_ck_chunk, wit.prev_ck_path, wit.k_resp, pub.response_root,
        )
        if not ok_prev:
            return False, f"prev_ck: {why_prev}"

    # 4. Prepare draw target lookup & verify 1-to-1 draw outputs
    target_by_pos: Dict[Tuple[int, int], DrawTarget] = {}
    for dt in pub.draw_targets:
        if not (0 <= dt.r_off < setup.C and 0 <= dt.pick_ord < c3.READS_PER_ROUND):
            return False, f"invalid draw target ({dt.r_off}, {dt.pick_ord})"
        key = (dt.r_off, dt.pick_ord)
        if key in target_by_pos:
            return False, f"duplicate draw target at {key}"
        target_by_pos[key] = dt

    output_by_id: Dict[int, DrawOutput] = {}
    for do in wit.draw_outputs:
        if do.draw_id in output_by_id:
            return False, f"duplicate draw_output for draw_id={do.draw_id}"
        output_by_id[do.draw_id] = do
    if set(output_by_id.keys()) != {dt.draw_id for dt in pub.draw_targets}:
        return False, "draw_outputs draw_ids do not match draw_targets"

    # 5. Replay C sequential aligned rounds
    if len(wit.rounds_openings) != setup.C:
        return False, f"expected {setup.C} rounds, got {len(wit.rounds_openings)}"

    fold_keys = c3.fold_keys_v3(pub.eff_nonce)
    g = pub.lane % lay.G

    for r_off in range(setup.C):
        ops = wit.rounds_openings[r_off]
        if len(ops) != c3.READS_PER_ROUND:
            return False, f"round {r_off}: expected {c3.READS_PER_ROUND} openings, got {len(ops)}"
        addrs = c3.round_addrs_v3(x0, x1, g, lay.G, lay.npages)
        round_chunks = []

        for b, (exp_page, exp_ch) in enumerate(addrs):
            op = ops[b]
            if op.page != exp_page or op.chunk_in_page != exp_ch:
                return False, f"round {r_off} pick {b}: addr ({op.page},{op.chunk_in_page}) != ({exp_page},{exp_ch})"
            if len(op.data) != c3.CHUNK_BYTES:
                return False, f"round {r_off} pick {b}: chunk len {len(op.data)} != 1024"

            region, ridx = lay.locate_chunk(exp_page, exp_ch)

            # Authenticate chunk & determine coupled read-position branch
            branch_kind = c3.BRANCH_NON_KV_OR_FILLER
            d_slot = d_layer = d_sub = d_lver = 0
            d_rec = d_kvd = d_aux = c3.ZERO32
            d_hdr = bytes(40)

            if region == "w":
                leaf = c3.chunk_cv(op.data, ridx, key=wit.k_w, root=(lay.w_chunks == 1))
                if not c3.verify_merkle_path(leaf, ridx, lay.w_chunks, op.leaf_path, setup.w_root):
                    return False, f"round {r_off} pick {b}: weight chunk opening failed"
            elif region == "pad":
                leaf = c3.chunk_cv(op.data, ridx, key=None, root=(lay.pad_chunks == 1))
                if not c3.verify_merkle_path(leaf, ridx, lay.pad_chunks, op.leaf_path, setup.f_pad_root):
                    return False, f"round {r_off} pick {b}: pad filler chunk opening failed"
            else:
                # KV region: resolve using shared paused-image rule
                layer, slot, sub = lay.kv_chunk_coords(ridx)
                src, exp_origin, exp_ord = resolve_kv_coordinate(
                    slot, layer, pub.l, pub.r_done, pub.i_done, vp, lay.L
                )
                if src == "F_kv":
                    leaf = c3.chunk_cv(op.data, ridx, key=None, root=(lay.kv_chunks == 1))
                    if not c3.verify_merkle_path(leaf, ridx, lay.kv_chunks, op.leaf_path, setup.f_kv_root):
                        return False, f"round {r_off} pick {b}: reset KV filler opening failed"
                else:
                    if op.kv_rec_leaf is None or op.kv_rec_path is None:
                        return False, f"round {r_off} pick {b}: missing KV ledger opening"
                    led_root = pub.lam_T if src == "lam_T" else pub.lam_T1
                    assert led_root is not None
                    if not c3.verify_merkle_path(op.kv_rec_leaf, slot, lay.n_slots, op.kv_rec_path, led_root):
                        return False, f"round {r_off} pick {b}: ledger opening failed in {src}"

                    if op.kv_rec_leaf == c3.ZERO32:
                        if src != "lam_T":
                            return False, f"round {r_off} pick {b}: ZERO32 ledger leaf illegal in {src}"
                        leaf = c3.chunk_cv(op.data, ridx, key=None, root=(lay.kv_chunks == 1))
                        if not c3.verify_merkle_path(leaf, ridx, lay.kv_chunks, op.leaf_path, setup.f_kv_root):
                            return False, f"round {r_off} pick {b}: inactive KV filler opening failed"
                    else:
                        if op.kv_dig is None or op.kv_aux_dig is None or op.kv_hdr is None or len(op.kv_hdr) != 40:
                            return False, f"round {r_off} pick {b}: incomplete active KV record witness"
                        hdr = c3.KvHeader.unpack(op.kv_hdr)
                        if hdr.slot != slot:
                            return False, f"round {r_off} pick {b}: hdr.slot={hdr.slot} != {slot}"
                        if hdr.origin_kind not in (c3.ORIGIN_LOCAL_FWD, c3.ORIGIN_IMPORT):
                            return False, f"round {r_off} pick {b}: invalid origin_kind={hdr.origin_kind}"
                        if src == "lam_T1":
                            if hdr.origin_kind != exp_origin:
                                return False, f"round {r_off} pick {b}: origin_kind={hdr.origin_kind} != expected {exp_origin}"
                            if hdr.write_step != pub.T + 1:
                                return False, f"round {r_off} pick {b}: lam_T1 write_step={hdr.write_step} != {pub.T + 1}"
                            if hdr.batch_row_ord != exp_ord:
                                return False, f"round {r_off} pick {b}: batch_row_ord={hdr.batch_row_ord} != {exp_ord}"
                        else:
                            if hdr.write_step > pub.T:
                                return False, f"round {r_off} pick {b}: lam_T write_step={hdr.write_step} > T={pub.T}"

                        exp_rec = c3.kv_record(wit.k_rec, op.kv_dig, op.kv_aux_dig, op.kv_hdr)
                        if exp_rec != op.kv_rec_leaf:
                            return False, f"round {r_off} pick {b}: typed 104 B KV record mismatch"

                        slot_ch = lay.kv_slot_chunk_idx(layer, sub)
                        slot_leaf = c3.chunk_cv(op.data, slot_ch, key=None, root=(lay.slot_total_chunks == 1))
                        if not c3.verify_merkle_path(slot_leaf, slot_ch, lay.slot_total_chunks, op.leaf_path, op.kv_dig):
                            return False, f"round {r_off} pick {b}: KV chunk path invalid under canonical kv_dig"

                        branch_kind = (
                            c3.BRANCH_LOCAL_FWD if hdr.origin_kind == c3.ORIGIN_LOCAL_FWD else c3.BRANCH_IMPORT
                        )
                        d_slot, d_layer, d_sub = slot, layer, sub
                        d_lver = pub.T if src == "lam_T" else (pub.T + 1)
                        d_rec, d_kvd, d_aux, d_hdr = op.kv_rec_leaf, op.kv_dig, op.kv_aux_dig, op.kv_hdr

            # Check coupled read-position draw commitment C_draw(d) if designated
            dt = target_by_pos.get((r_off, b))
            if dt is not None:
                do = output_by_id[dt.draw_id]
                if do.branch_kind != branch_kind:
                    return False, f"draw {dt.draw_id}: branch_kind={do.branch_kind} != actual {branch_kind}"
                if (
                    do.slot != d_slot or do.layer != d_layer or do.chunk_in_layer != d_sub
                    or do.ledger_ver != d_lver or do.rec != d_rec or do.kv_dig != d_kvd
                    or do.aux_dig != d_aux or do.hdr != d_hdr
                ):
                    return False, f"draw {dt.draw_id}: DrawOutput payload mismatch against verified read"
                exp_cdraw = c3.draw_commitment(
                    do.blind, pub.obs_id, dt.draw_id, branch_kind,
                    d_slot, d_layer, d_sub, d_lver, d_rec, d_kvd, d_aux, d_hdr,
                )
                if do.commitment != exp_cdraw:
                    return False, f"draw {dt.draw_id}: C_draw commitment mismatch"

            round_chunks.append(op.data)

        x0, x1 = c3.round_fold_v3(x0, x1, round_chunks, fold_keys)

    # 6. Verify ending checkpoint state against response_root
    ok_next, (exp_x0, exp_x1), why_next = _verify_ck_entry(
        pub.lane, pub.ck_idx, setup.nlanes, nck,
        wit.next_ck_chunk, wit.next_ck_path, wit.k_resp, pub.response_root,
    )
    if not ok_next:
        return False, f"next_ck: {why_next}"
    if (x0, x1) != (exp_x0, exp_x1):
        return False, f"ending checkpoint mismatch: computed ({x0:#x},{x1:#x}) != opened ({exp_x0:#x},{exp_x1:#x})"

    return True, "ok"
