"""Accounting Protocol v3 — Prover-side offline witness builders (Check 1, Check 2, GPU-cached ck Merkle)."""
from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.core import lane_v3 as l3
from .check1_v3 import Check1PublicInputs, Check1Witness, ChunkOpening, DrawOutput, DrawTarget
from .check2_v3 import (
    ImportClaim,
    LocalFwdClaim,
    OutputDrawClaim,
    PrevGenFeedbackOpening,
    ProducerObligation,
    ResidencyDrawWitness,
    StepMetaOpening,
)
from .layout_v3 import SetupRecord, StepPlan, ValidatedStepPlan, resolve_kv_coordinate, validate_step_plan


@dataclass(frozen=True)
class SlotWriteRecord:
    """Private prover archive entry for one committed KV write (LOCAL_FWD or IMPORT) at (step, slot)."""

    step: int
    slot: int
    origin_kind: int
    rec: bytes
    kv_dig: bytes
    aux_dig: bytes
    hdr_bytes: bytes
    kv_slot_bytes: bytes                         # [L, slot_bytes] raw bytes
    prefix_tokens: Optional[Tuple[int, ...]] = None  # LOCAL_FWD only
    hidden_row_bytes: Optional[bytes] = None     # LOCAL_FWD only
    # IMPORT provenance
    producer_session_id: Optional[bytes] = None
    producer_step: Optional[int] = None
    producer_slot: Optional[int] = None
    producer_prefix_ref: Optional[bytes] = None
    producer_pos: Optional[int] = None


@dataclass
class StepArchive:
    """Private prover archive for one committed step u."""

    step: int
    plan: StepPlan
    meta: c3.StepCompletionMeta
    ledger_leaves: List[bytes]                   # length n_slots
    ledger_levels: List[List[bytes]]
    slot_writes: Dict[int, SlotWriteRecord]      # slot -> record written at step u
    active_at_end: Dict[int, SlotWriteRecord]    # slot -> active SlotWriteRecord at end of step u
    rows_root: bytes
    imps_root: bytes
    outs_root: bytes
    row_lvls: List[List[bytes]]
    imp_lvls: List[List[bytes]]
    out_lvls: List[List[bytes]]

    def meta_opening(self) -> StepMetaOpening:
        return StepMetaOpening(
            hdr_digest=self.meta.hdr_digest(),
            rows_root=self.rows_root,
            imps_root=self.imps_root,
            outs_root=self.outs_root,
            batch_tag=self.meta.batch_tag,
            n_reset=self.meta.n_reset,
            n_import=self.meta.n_import,
            n_write=self.meta.n_write,
            n_outputs=len(self.meta.outputs),
            s_t=self.meta.s_t,
        )


@dataclass
class SessionProverArchive:
    """Complete private prover material for one session (for offline M2b/M4 audit witness generation)."""

    setup: SetupRecord
    k_w: bytes
    k_rec: bytes
    k_resp: bytes
    w_bytes: bytes
    f_kv_bytes: bytes
    f_pad_bytes: bytes
    w_levels: List[List[bytes]]
    f_kv_levels: List[List[bytes]]
    f_pad_levels: List[List[bytes]]
    lam0_levels: List[List[bytes]]
    steps: Dict[int, StepArchive]
    reply_ck_bytes: Dict[int, bytes]             # cid -> reconstructed raw ck bytes
    _ck_levels_cache: Dict[int, List[List[bytes]]] = None  # type: ignore[assignment]
    _slot_levels_cache: Dict[Tuple[int, int], List[List[bytes]]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self._ck_levels_cache is None:
            self._ck_levels_cache = {}
        if self._slot_levels_cache is None:
            self._slot_levels_cache = {}

    def ck_levels(self, cid: int, use_gpu: bool = True) -> List[List[bytes]]:
        """Cache full Merkle levels of ck ONCE per reply (GPU: ~3-7 ms)."""
        lvls = self._ck_levels_cache.get(cid)
        if lvls is None:
            raw = self.reply_ck_bytes[cid]
            lvls = (
                l3.gpu_merkle_levels_bytes(raw, leaf_key=self.k_resp)
                if use_gpu
                else c3.merkle_levels_bytes(raw, leaf_key=self.k_resp)
            )
            self._ck_levels_cache[cid] = lvls
        return lvls

    def slot_levels(self, rec: SlotWriteRecord) -> List[List[bytes]]:
        key = (rec.step, rec.slot)
        lvls = self._slot_levels_cache.get(key)
        if lvls is None:
            lvls = c3.merkle_levels_bytes(rec.kv_slot_bytes, leaf_key=None)
            self._slot_levels_cache[key] = lvls
        return lvls

    def ledger_levels(self, step: int) -> List[List[bytes]]:
        return self.lam0_levels if step == 0 else self.steps[step].ledger_levels

    def active_slot_at(self, step: int, slot: int) -> Optional[SlotWriteRecord]:
        if step == 0:
            return None
        return self.steps[step].active_at_end.get(slot)

    def build_check1_witness(
        self,
        pub: Check1PublicInputs,
        cid: int,
        use_gpu_ck_tree: bool = True,
    ) -> Check1Witness:
        """Build honest Check 1 witness (including C_draw(d) for all draw_targets)."""
        lay = self.setup.layout
        nck = self.setup.nck
        ck_raw = self.reply_ck_bytes[cid]
        ck_lvls = self.ck_levels(cid, use_gpu=use_gpu_ck_tree)

        def ck_chunk_and_path(lane: int, ck_idx: int) -> Tuple[bytes, Tuple[bytes, ...]]:
            byte_off = (lane * nck + ck_idx) * 16
            ch = byte_off // c3.CHUNK_BYTES
            start = ch * c3.CHUNK_BYTES
            end = min(len(ck_raw), start + c3.CHUNK_BYTES)
            return ck_raw[start:end], tuple(c3.merkle_path(ck_lvls, ch))

        prev_chunk = prev_path = None
        if pub.ck_idx > 0:
            prev_chunk, prev_path = ck_chunk_and_path(pub.lane, pub.ck_idx - 1)
            byte_off = (pub.lane * nck + (pub.ck_idx - 1)) * 16
            import struct
            x0, x1 = struct.unpack_from("<QQ", ck_raw, byte_off)
        else:
            x0, x1 = c3.lane_x0_v3(pub.eff_nonce, pub.lane)

        plan_T1: Optional[StepPlan] = None
        vp: Optional[ValidatedStepPlan] = None
        if pub.l != c3.IDLE_LAYER_SENTINEL:
            st1 = self.steps[pub.T + 1]
            plan_T1 = st1.plan
            assert pub.s_T1 is not None and pub.n_T1 is not None
            vp = validate_step_plan(plan_T1, pub.s_T1, pub.n_T1, lay.n_slots)

        target_by_pos = {(dt.r_off, dt.pick_ord): dt for dt in pub.draw_targets}
        fold_keys = c3.fold_keys_v3(pub.eff_nonce)
        g = pub.lane % lay.G

        rounds_openings: List[Tuple[ChunkOpening, ...]] = []
        draw_outputs: List[DrawOutput] = []

        for r_off in range(self.setup.C):
            addrs = c3.round_addrs_v3(x0, x1, g, lay.G, lay.npages)
            ops: List[ChunkOpening] = []
            chunks: List[bytes] = []

            for b, (page, ch) in enumerate(addrs):
                region, ridx = lay.locate_chunk(page, ch)
                branch_kind = c3.BRANCH_NON_KV_OR_FILLER
                d_slot = d_layer = d_sub = d_lver = 0
                d_rec = d_kvd = d_aux = c3.ZERO32
                d_hdr = bytes(40)

                if region == "w":
                    data = self.w_bytes[ridx * c3.CHUNK_BYTES:(ridx + 1) * c3.CHUNK_BYTES]
                    op = ChunkOpening(page, ch, data, tuple(c3.merkle_path(self.w_levels, ridx)))
                elif region == "pad":
                    data = self.f_pad_bytes[ridx * c3.CHUNK_BYTES:(ridx + 1) * c3.CHUNK_BYTES]
                    op = ChunkOpening(page, ch, data, tuple(c3.merkle_path(self.f_pad_levels, ridx)))
                else:
                    layer, slot, sub = lay.kv_chunk_coords(ridx)
                    src, _, _ = resolve_kv_coordinate(slot, layer, pub.l, pub.r_done, pub.i_done, vp, lay.L)
                    if src == "F_kv":
                        data = self.f_kv_bytes[ridx * c3.CHUNK_BYTES:(ridx + 1) * c3.CHUNK_BYTES]
                        op = ChunkOpening(page, ch, data, tuple(c3.merkle_path(self.f_kv_levels, ridx)))
                    else:
                        lver = pub.T if src == "lam_T" else (pub.T + 1)
                        led_lvls = self.ledger_levels(lver)
                        rec_path = tuple(c3.merkle_path(led_lvls, slot))
                        rec_obj = self.active_slot_at(lver, slot)
                        if rec_obj is None:
                            data = self.f_kv_bytes[ridx * c3.CHUNK_BYTES:(ridx + 1) * c3.CHUNK_BYTES]
                            op = ChunkOpening(
                                page, ch, data, tuple(c3.merkle_path(self.f_kv_levels, ridx)),
                                kv_rec_leaf=c3.ZERO32, kv_rec_path=rec_path,
                            )
                        else:
                            slot_ch = lay.kv_slot_chunk_idx(layer, sub)
                            data = rec_obj.kv_slot_bytes[slot_ch * c3.CHUNK_BYTES:(slot_ch + 1) * c3.CHUNK_BYTES]
                            sl_lvls = self.slot_levels(rec_obj)
                            op = ChunkOpening(
                                page, ch, data, tuple(c3.merkle_path(sl_lvls, slot_ch)),
                                kv_rec_leaf=rec_obj.rec, kv_rec_path=rec_path,
                                kv_dig=rec_obj.kv_dig, kv_aux_dig=rec_obj.aux_dig, kv_hdr=rec_obj.hdr_bytes,
                            )
                            branch_kind = (
                                c3.BRANCH_LOCAL_FWD
                                if rec_obj.origin_kind == c3.ORIGIN_LOCAL_FWD
                                else c3.BRANCH_IMPORT
                            )
                            d_slot, d_layer, d_sub, d_lver = slot, layer, sub, lver
                            d_rec, d_kvd, d_aux, d_hdr = rec_obj.rec, rec_obj.kv_dig, rec_obj.aux_dig, rec_obj.hdr_bytes

                dt = target_by_pos.get((r_off, b))
                if dt is not None:
                    blind = secrets.token_bytes(32)
                    cdraw = c3.draw_commitment(
                        blind, pub.obs_id, dt.draw_id, branch_kind,
                        d_slot, d_layer, d_sub, d_lver, d_rec, d_kvd, d_aux, d_hdr,
                    )
                    draw_outputs.append(
                        DrawOutput(
                            draw_id=dt.draw_id, branch_kind=branch_kind, commitment=cdraw, blind=blind,
                            slot=d_slot, layer=d_layer, chunk_in_layer=d_sub, ledger_ver=d_lver,
                            rec=d_rec, kv_dig=d_kvd, aux_dig=d_aux, hdr=d_hdr,
                        )
                    )
                ops.append(op)
                chunks.append(data)

            x0, x1 = c3.round_fold_v3(x0, x1, chunks, fold_keys)
            rounds_openings.append(tuple(ops))

        next_chunk, next_path = ck_chunk_and_path(pub.lane, pub.ck_idx)
        return Check1Witness(
            k_w=self.k_w, k_rec=self.k_rec, k_resp=self.k_resp,
            plan_T1=plan_T1,
            prev_ck_chunk=prev_chunk, prev_ck_path=prev_path,
            next_ck_chunk=next_chunk, next_ck_path=next_path,
            rounds_openings=tuple(rounds_openings),
            draw_outputs=tuple(draw_outputs),
        )

    def build_local_fwd_claim(
        self,
        write_step: int,
        slot: int,
        all_archives: Dict[bytes, "SessionProverArchive"],
    ) -> LocalFwdClaim:
        st = self.steps[write_step]
        sw = st.slot_writes[slot]
        assert sw.origin_kind == c3.ORIGIN_LOCAL_FWD and sw.prefix_tokens is not None
        hdr = c3.KvHeader.unpack(sw.hdr_bytes)
        lrow = st.meta.local_rows[hdr.batch_row_ord]
        fb: Optional[PrevGenFeedbackOpening] = None
        if lrow.prev_gen_step != c3.NO_PREV_GEN:
            emit_arch = all_archives.get(lrow.prev_gen_session_id)
            if emit_arch is not None and lrow.prev_gen_step in emit_arch.steps:
                est = emit_arch.steps[lrow.prev_gen_step]
                fb = PrevGenFeedbackOpening(
                    meta_open=est.meta_opening(),
                    output_row=est.meta.outputs[lrow.prev_gen_out_ord],
                    output_path=tuple(c3.merkle_path(est.out_lvls, lrow.prev_gen_out_ord)),
                )
        return LocalFwdClaim(
            session_id=self.setup.session_id,
            k_w=self.k_w, k_rec=self.k_rec, k_resp=self.k_resp,
            rec=sw.rec, kv_dig=sw.kv_dig, aux_dig=sw.aux_dig, hdr_bytes=sw.hdr_bytes,
            rec_path_in_lam_u=tuple(c3.merkle_path(st.ledger_levels, slot)),
            meta_open=st.meta_opening(),
            local_row=lrow,
            local_row_path=tuple(c3.merkle_path(st.row_lvls, hdr.batch_row_ord)),
            prefix_tokens=sw.prefix_tokens,
            prev_gen_feedback=fb,
        )

    def build_import_claim(
        self,
        write_step: int,
        slot: int,
        all_archives: Dict[bytes, "SessionProverArchive"],
    ) -> ImportClaim:
        st = self.steps[write_step]
        sw = st.slot_writes[slot]
        assert sw.origin_kind == c3.ORIGIN_IMPORT
        assert sw.producer_session_id is not None and sw.producer_step is not None
        assert sw.producer_slot is not None and sw.producer_prefix_ref is not None and sw.producer_pos is not None
        hdr = c3.KvHeader.unpack(sw.hdr_bytes)
        irow = st.meta.import_rows[hdr.batch_row_ord]
        parch = all_archives.get(sw.producer_session_id)
        kw_p = krec_p = kresp_p = prod_rec = prod_kvd = prod_aux = prod_hdr = None
        prod_path = None
        if parch is not None and sw.producer_step in parch.steps:
            pst = parch.steps[sw.producer_step]
            psw = pst.slot_writes[sw.producer_slot]
            kw_p, krec_p, kresp_p = parch.k_w, parch.k_rec, parch.k_resp
            prod_rec = psw.rec
            prod_path = tuple(c3.merkle_path(pst.ledger_levels, sw.producer_slot))
            prod_kvd, prod_aux, prod_hdr = psw.kv_dig, psw.aux_dig, psw.hdr_bytes
        return ImportClaim(
            consumer_session_id=self.setup.session_id,
            k_w_consumer=self.k_w, k_rec_consumer=self.k_rec, k_resp_consumer=self.k_resp,
            rec=sw.rec, kv_dig=sw.kv_dig, aux_dig=sw.aux_dig, hdr_bytes=sw.hdr_bytes,
            rec_path_in_lam_u=tuple(c3.merkle_path(st.ledger_levels, slot)),
            meta_open=st.meta_opening(),
            import_row=irow,
            import_row_path=tuple(c3.merkle_path(st.imp_lvls, hdr.batch_row_ord)),
            producer_session_id=sw.producer_session_id,
            producer_step=sw.producer_step,
            producer_slot=sw.producer_slot,
            producer_prefix_ref=sw.producer_prefix_ref,
            producer_pos=sw.producer_pos,
            k_w_producer=kw_p, k_rec_producer=krec_p, k_resp_producer=kresp_p,
            prod_rec=prod_rec, prod_rec_path_in_lam_p=prod_path,
            prod_kv_dig=prod_kvd, prod_aux_dig=prod_aux, prod_hdr_bytes=prod_hdr,
        )

    def build_residency_witness(
        self,
        T: int,
        l: int,
        r_done: int,
        i_done: int,
        slot: int,
        layer: int,
        all_archives: Dict[bytes, "SessionProverArchive"],
    ) -> ResidencyDrawWitness:
        lay = self.setup.layout
        vp = None
        if l != c3.IDLE_LAYER_SENTINEL:
            st1 = self.steps[T + 1]
            vp = validate_step_plan(st1.plan, st1.meta.s_t, st1.meta.n_write, lay.n_slots)
        src, _, _ = resolve_kv_coordinate(slot, layer, l, r_done, i_done, vp, lay.L)
        if src == "F_kv":
            return ResidencyDrawWitness(slot=slot, layer=layer, is_filler=True)
        lver = T if src == "lam_T" else (T + 1)
        sw = self.active_slot_at(lver, slot)
        lam_T_lvls = self.ledger_levels(T)
        if sw is None:
            return ResidencyDrawWitness(
                slot=slot, layer=layer, is_filler=True,
                lam_T_leaf=c3.ZERO32, lam_T_path=tuple(c3.merkle_path(lam_T_lvls, slot)),
            )
        lam_T_leaf = sw.rec if src == "lam_T" else None
        lam_T_path = tuple(c3.merkle_path(lam_T_lvls, slot)) if src == "lam_T" else None
        if sw.origin_kind == c3.ORIGIN_LOCAL_FWD:
            return ResidencyDrawWitness(
                slot=slot, layer=layer, is_filler=False,
                lam_T_leaf=lam_T_leaf, lam_T_path=lam_T_path,
                local_claim=self.build_local_fwd_claim(sw.step, sw.slot, all_archives),
            )
        return ResidencyDrawWitness(
            slot=slot, layer=layer, is_filler=False,
            lam_T_leaf=lam_T_leaf, lam_T_path=lam_T_path,
            import_claim=self.build_import_claim(sw.step, sw.slot, all_archives),
        )

    def build_output_claim(self, step: int, out_ord: int) -> OutputDrawClaim:
        st = self.steps[step]
        out = st.meta.outputs[out_ord]
        lrow = st.meta.local_rows[out.producing_row_ord]
        sw = st.slot_writes[lrow.slot]
        assert sw.hidden_row_bytes is not None
        return OutputDrawClaim(
            session_id=self.setup.session_id,
            step=step,
            k_w=self.k_w, k_rec=self.k_rec, k_resp=self.k_resp,
            meta_open=st.meta_opening(),
            output_row=out,
            output_path=tuple(c3.merkle_path(st.out_lvls, out_ord)),
            local_row=lrow,
            local_row_path=tuple(c3.merkle_path(st.row_lvls, out.producing_row_ord)),
            kv_dig=sw.kv_dig,
            hdr_bytes=sw.hdr_bytes,
            rec_path_in_lam_u=tuple(c3.merkle_path(st.ledger_levels, lrow.slot)),
            hidden_row_bytes=sw.hidden_row_bytes,
        )
