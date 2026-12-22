"""Accounting Protocol v3 — Check 2 (LOCAL_FWD, IMPORT, residency, and output) verifier (SPEC §6.5)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence, Tuple

from accounting_protocol.core import crypto_v3 as c3
from .check1_v3 import DrawOutput
from .layout_v3 import SetupRecord, ValidatedStepPlan, resolve_kv_coordinate
from .log_v3 import AnnounceMsg, CommitMsg

# Plaintext stand-in oracle signatures (M5 replaces these bodies with STARK circuits over the exact same I/O).
ForwardOracle = Callable[[bytes, Sequence[int], int, int, int], Tuple[bytes, bytes]]
# (w_root, prefix_tokens, pos, tok, batch_tag) -> (expected_kv_dig, expected_hid_dig)

OutputOracle = Callable[[bytes, bytes, int, int], bool]
# (w_root, hidden_row_bytes, gen_settings_tag, emitted_tok) -> ok


@dataclass(frozen=True)
class AuthenticatedSession:
    """Verified public session state from verify_public_log, registered for cross-session Check 2."""

    setup: SetupRecord
    lam0: bytes
    commits_by_step: Dict[int, CommitMsg]
    announces_by_step: Dict[int, AnnounceMsg] = field(default_factory=dict)

    def ledger_root(self, step: int) -> Optional[bytes]:
        if step == 0:
            return self.lam0
        cm = self.commits_by_step.get(step)
        return cm.lam_t if cm is not None else None

    def expected_s_t(self, step: int) -> bytes:
        ann = self.announces_by_step.get(step)
        return ann.s_t if ann is not None else c3.ZERO32


@dataclass(frozen=True)
class StepMetaOpening:
    """Selective opening components of M_u = H(DOM_STEP_META || hdr_digest || rows_root || imps_root || outs_root)."""

    hdr_digest: bytes
    rows_root: bytes
    imps_root: bytes
    outs_root: bytes
    batch_tag: int
    n_reset: int
    n_import: int
    n_write: int
    n_outputs: int
    s_t: bytes

    def verify_against_commit(
        self,
        setup: SetupRecord,
        commit: CommitMsg,
        expected_s_t: Optional[bytes] = None,
    ) -> Tuple[bool, str]:
        if self.n_write != commit.n_t:
            return False, f"M_u n_write={self.n_write} != commit n_t={commit.n_t}"
        if expected_s_t is not None and self.s_t != expected_s_t:
            return False, f"M_u s_t mismatch against witness-logged announcement for step {commit.t}"
        exp_hdr = c3.blake3.blake3(
            c3.DOM_STEP_HDR
            + setup.session_id
            + c3.struct.pack("<I", commit.t)
            + setup.profile_hash
            + self.s_t
            + c3.struct.pack("<QIIII", self.batch_tag, self.n_reset, self.n_import, self.n_write, self.n_outputs)
        ).digest()
        if exp_hdr != self.hdr_digest:
            return False, "M_u hdr_digest mismatch"
        exp_m = c3.step_completion_root(self.hdr_digest, self.rows_root, self.imps_root, self.outs_root)
        if exp_m != commit.m_t:
            return False, "M_u root mismatch against witness-logged commit.m_t"
        return True, "ok"


@dataclass(frozen=True)
class PrevGenFeedbackOpening:
    """Opening of emitting session's M_{prev_gen_step} at prev_gen_out_ord proving generated-token feedback."""

    meta_open: StepMetaOpening
    output_row: c3.StepOutputRow
    output_path: Tuple[bytes, ...]


@dataclass(frozen=True)
class LocalFwdClaim:
    session_id: bytes
    k_w: bytes
    k_rec: bytes
    k_resp: bytes
    rec: bytes
    kv_dig: bytes
    aux_dig: bytes
    hdr_bytes: bytes
    rec_path_in_lam_u: Tuple[bytes, ...]
    meta_open: StepMetaOpening
    local_row: c3.StepLocalRow
    local_row_path: Tuple[bytes, ...]
    prefix_tokens: Tuple[int, ...]
    prev_gen_feedback: Optional[PrevGenFeedbackOpening] = None


@dataclass(frozen=True)
class ImportClaim:
    consumer_session_id: bytes
    k_w_consumer: bytes
    k_rec_consumer: bytes
    k_resp_consumer: bytes
    rec: bytes
    kv_dig: bytes
    aux_dig: bytes
    hdr_bytes: bytes
    rec_path_in_lam_u: Tuple[bytes, ...]
    meta_open: StepMetaOpening
    import_row: c3.StepImportRow
    import_row_path: Tuple[bytes, ...]
    # Producer linkage
    producer_session_id: bytes
    producer_step: int
    producer_slot: int
    producer_prefix_ref: bytes
    producer_pos: int
    # Producer record opening (may be omitted before closure if producer log is not yet available)
    k_w_producer: Optional[bytes] = None
    k_rec_producer: Optional[bytes] = None
    k_resp_producer: Optional[bytes] = None
    prod_rec: Optional[bytes] = None
    prod_rec_path_in_lam_p: Optional[Tuple[bytes, ...]] = None
    prod_kv_dig: Optional[bytes] = None
    prod_aux_dig: Optional[bytes] = None
    prod_hdr_bytes: Optional[bytes] = None


@dataclass(frozen=True)
class ProducerObligation:
    """Outstanding producer LOCAL_FWD proof required to close an accepted IMPORT transfer."""

    producer_session_id: bytes
    producer_step: int
    producer_slot: int
    prod_rec: bytes
    prod_kv_dig: bytes
    prod_aux_dig: bytes
    prod_hdr_bytes: bytes
    producer_prefix_ref: bytes

    @property
    def key(self) -> Tuple[bytes, int, int, bytes]:
        return (self.producer_session_id, self.producer_step, self.producer_slot, self.prod_rec)


@dataclass(frozen=True)
class ResidencyDrawWitness:
    """Witness for an independent byte-weighted KV residency draw (slot, layer) at paused image (T, l, r_done, i_done)."""

    slot: int
    layer: int
    is_filler: bool
    lam_T_leaf: Optional[bytes] = None
    lam_T_path: Optional[Tuple[bytes, ...]] = None
    local_claim: Optional[LocalFwdClaim] = None
    import_claim: Optional[ImportClaim] = None


@dataclass(frozen=True)
class OutputDrawClaim:
    """Witness for a separate M_u output draw (including final tokens of stopped requests)."""

    session_id: bytes
    step: int
    k_w: bytes
    k_rec: bytes
    k_resp: bytes
    meta_open: StepMetaOpening
    output_row: c3.StepOutputRow
    output_path: Tuple[bytes, ...]
    local_row: c3.StepLocalRow
    local_row_path: Tuple[bytes, ...]
    kv_dig: bytes
    hdr_bytes: bytes
    rec_path_in_lam_u: Tuple[bytes, ...]
    hidden_row_bytes: bytes


def _verify_draw_coupling(
    draw: DrawOutput,
    obs_id: int,
    expected_branch: int,
    rec: bytes,
    kv_dig: bytes,
    aux_dig: bytes,
    hdr_bytes: bytes,
) -> Tuple[bool, str]:
    if draw.branch_kind != expected_branch:
        return False, f"coupled draw {draw.draw_id} branch={draw.branch_kind} != expected {expected_branch}"
    exp_c = c3.draw_commitment(
        draw.blind, obs_id, draw.draw_id, draw.branch_kind,
        draw.slot, draw.layer, draw.chunk_in_layer, draw.ledger_ver,
        draw.rec, draw.kv_dig, draw.aux_dig, draw.hdr,
    )
    if exp_c != draw.commitment:
        return False, f"coupled draw {draw.draw_id} C_draw recomputation mismatch"
    if draw.rec != rec or draw.kv_dig != kv_dig or draw.aux_dig != aux_dig or draw.hdr != hdr_bytes:
        return False, f"coupled draw {draw.draw_id} payload does not match Check 2 claim"
    return True, "ok"


def verify_local_fwd_claim(
    claim: LocalFwdClaim,
    sessions: Dict[bytes, AuthenticatedSession],
    forward_oracle: ForwardOracle,
    coupled_draw: Optional[Tuple[int, DrawOutput]] = None,
) -> Tuple[bool, str]:
    """Verify standalone LOCAL_FWD Check 2 claim (SPEC §6.5)."""
    sess = sessions.get(claim.session_id)
    if sess is None:
        return False, "unknown session_id"
    setup = sess.setup
    lay = setup.layout

    if len(claim.hdr_bytes) != 40:
        return False, "invalid KV header length"
    hdr = c3.KvHeader.unpack(claim.hdr_bytes)
    if hdr.origin_kind != c3.ORIGIN_LOCAL_FWD:
        return False, f"LOCAL_FWD claim has origin_kind={hdr.origin_kind}"

    if c3.key_commitment(claim.k_w, claim.k_rec, claim.k_resp) != setup.k_commit:
        return False, "LOCAL_FWD K_commit mismatch"
    if c3.kv_record(claim.k_rec, claim.kv_dig, claim.aux_dig, claim.hdr_bytes) != claim.rec:
        return False, "LOCAL_FWD typed 104 B KV record mismatch"

    if coupled_draw is not None:
        obs_id, draw = coupled_draw
        ok_c, why_c = _verify_draw_coupling(
            draw, obs_id, c3.BRANCH_LOCAL_FWD, claim.rec, claim.kv_dig, claim.aux_dig, claim.hdr_bytes
        )
        if not ok_c:
            return False, why_c

    cm = sess.commits_by_step.get(hdr.write_step)
    if cm is None:
        return False, f"LOCAL_FWD references missing commit step {hdr.write_step}"

    # Verify rec in Λ_u
    if not c3.verify_merkle_path(claim.rec, hdr.slot, lay.n_slots, claim.rec_path_in_lam_u, cm.lam_t):
        return False, f"LOCAL_FWD rec not in Λ_{hdr.write_step} at slot {hdr.slot}"

    # Verify M_u and StepLocalRow
    ok_m, why_m = claim.meta_open.verify_against_commit(setup, cm, expected_s_t=sess.expected_s_t(cm.t))
    if not ok_m:
        return False, why_m
    if claim.meta_open.n_write <= 0 or not (0 <= hdr.batch_row_ord < claim.meta_open.n_write):
        return False, f"batch_row_ord={hdr.batch_row_ord} out of [0, {claim.meta_open.n_write})"
    row = claim.local_row
    if not c3.verify_merkle_path(
        row.leaf_digest(), hdr.batch_row_ord, claim.meta_open.n_write,
        claim.local_row_path, claim.meta_open.rows_root,
    ):
        return False, "StepLocalRow Merkle path invalid under M_u.rows_root"

    if (
        row.batch_row_ord != hdr.batch_row_ord
        or row.req_id != hdr.req_id
        or row.pos != hdr.pos
        or row.tok != hdr.tok
        or row.slot != hdr.slot
        or row.rec != claim.rec
        or hdr.batch_tag != claim.meta_open.batch_tag
    ):
        return False, "StepLocalRow / KvHeader / batch_tag field mismatch"

    # Verify incremental prefix_ref and token consistency
    if len(claim.prefix_tokens) != row.prefix_len or row.prefix_len != row.pos + 1:
        return False, f"prefix_len={row.prefix_len}, len={len(claim.prefix_tokens)}, pos={row.pos} inconsistent"
    if claim.prefix_tokens[-1] != row.tok:
        return False, "prefix_tokens[-1] != tok"
    if c3.prefix_hash(claim.prefix_tokens) != row.prefix_ref:
        return False, "prefix_hash(prefix_tokens) != row.prefix_ref"

    # Verify generated-token feedback (same session OR producer session!)
    if row.prev_gen_step != c3.NO_PREV_GEN:
        emit_sess = sessions.get(row.prev_gen_session_id)
        if emit_sess is None:
            return False, "pending_producer_session"
        if emit_sess.setup.w_root != setup.w_root:
            return False, "prev_gen_feedback model commitment W mismatch"
        if emit_sess.setup.kv_encoding_tag != setup.kv_encoding_tag:
            return False, "prev_gen_feedback kv_encoding_tag mismatch"
        if claim.prev_gen_feedback is None:
            return False, "missing prev_gen_feedback opening for generated token"
        fb = claim.prev_gen_feedback
        emit_cm = emit_sess.commits_by_step.get(row.prev_gen_step)
        if emit_cm is None:
            return False, f"prev_gen_step={row.prev_gen_step} missing in emitting session"
        ok_em, why_em = fb.meta_open.verify_against_commit(
            emit_sess.setup, emit_cm, expected_s_t=emit_sess.expected_s_t(emit_cm.t)
        )
        if not ok_em:
            return False, f"prev_gen M mismatch: {why_em}"
        if fb.meta_open.n_outputs <= 0 or not (0 <= row.prev_gen_out_ord < fb.meta_open.n_outputs):
            return False, "prev_gen_out_ord out of bounds"
        if not c3.verify_merkle_path(
            fb.output_row.leaf_digest(), row.prev_gen_out_ord, fb.meta_open.n_outputs,
            fb.output_path, fb.meta_open.outs_root,
        ):
            return False, "prev_gen StepOutputRow Merkle path invalid"
        if (
            fb.output_row.out_ord != row.prev_gen_out_ord
            or fb.output_row.req_id != row.req_id
            or fb.output_row.pred_pos != row.pos
            or fb.output_row.emitted_tok != row.tok
        ):
            return False, "prev_gen StepOutputRow mismatch against consuming StepLocalRow"

    # Plaintext forward oracle (M5: STARK forward proof)
    exp_kv_dig, exp_hid_dig = forward_oracle(setup.w_root, claim.prefix_tokens, row.pos, row.tok, hdr.batch_tag)
    if exp_kv_dig != claim.kv_dig:
        return False, "forward oracle kv_dig mismatch"
    if exp_hid_dig != claim.aux_dig:
        return False, "forward oracle hid_dig mismatch against aux_dig"

    return True, "ok"


def verify_import_claim(
    claim: ImportClaim,
    sessions: Dict[bytes, AuthenticatedSession],
    coupled_draw: Optional[Tuple[int, DrawOutput]] = None,
) -> Tuple[bool, str, Optional[ProducerObligation]]:
    """Verify IMPORT transfer binding and return ProducerObligation for producer LOCAL_FWD closure (SPEC §6.5)."""
    csess = sessions.get(claim.consumer_session_id)
    if csess is None:
        return False, "unknown consumer_session_id", None
    csetup = csess.setup
    clay = csetup.layout

    if len(claim.hdr_bytes) != 40:
        return False, "invalid IMPORT header length", None
    hdr = c3.KvHeader.unpack(claim.hdr_bytes)
    if hdr.origin_kind != c3.ORIGIN_IMPORT:
        return False, f"IMPORT claim has origin_kind={hdr.origin_kind}", None

    if c3.key_commitment(claim.k_w_consumer, claim.k_rec_consumer, claim.k_resp_consumer) != csetup.k_commit:
        return False, "consumer K_commit mismatch", None
    if c3.kv_record(claim.k_rec_consumer, claim.kv_dig, claim.aux_dig, claim.hdr_bytes) != claim.rec:
        return False, "consumer typed 104 B IMPORT record mismatch", None

    if coupled_draw is not None:
        obs_id, draw = coupled_draw
        ok_c, why_c = _verify_draw_coupling(
            draw, obs_id, c3.BRANCH_IMPORT, claim.rec, claim.kv_dig, claim.aux_dig, claim.hdr_bytes
        )
        if not ok_c:
            return False, why_c, None

    cm = csess.commits_by_step.get(hdr.write_step)
    if cm is None:
        return False, f"IMPORT references missing consumer commit step {hdr.write_step}", None
    if not c3.verify_merkle_path(claim.rec, hdr.slot, clay.n_slots, claim.rec_path_in_lam_u, cm.lam_t):
        return False, f"IMPORT rec not in consumer Λ_{hdr.write_step} at slot {hdr.slot}", None

    ok_m, why_m = claim.meta_open.verify_against_commit(csetup, cm, expected_s_t=csess.expected_s_t(cm.t))
    if not ok_m:
        return False, why_m, None
    if claim.meta_open.n_import <= 0 or not (0 <= hdr.batch_row_ord < claim.meta_open.n_import):
        return False, f"IMPORT ord={hdr.batch_row_ord} out of [0, {claim.meta_open.n_import})", None
    imp = claim.import_row
    if not c3.verify_merkle_path(
        imp.leaf_digest(), hdr.batch_row_ord, claim.meta_open.n_import,
        claim.import_row_path, claim.meta_open.imps_root,
    ):
        return False, "StepImportRow Merkle path invalid under consumer M_u.imps_root", None
    if (
        imp.import_ord != hdr.batch_row_ord
        or imp.slot != hdr.slot
        or imp.req_id != hdr.req_id
        or imp.prod_ref != claim.aux_dig
        or imp.rec != claim.rec
        or hdr.batch_tag != claim.meta_open.batch_tag
    ):
        return False, "StepImportRow / KvHeader field mismatch", None

    # Verify prod_rec_ref commitment against consumer's model commitment W and encoding
    exp_ref = c3.prod_rec_ref(
        claim.producer_session_id,
        claim.producer_step,
        claim.producer_slot,
        csetup.w_root,
        claim.producer_prefix_ref,
        claim.producer_pos,
        csetup.kv_encoding_tag,
    )
    if exp_ref != claim.aux_dig:
        return False, "aux_dig != prod_rec_ref", None
    if claim.producer_pos != hdr.pos:
        return False, f"producer_pos={claim.producer_pos} != consumer hdr.pos={hdr.pos}", None

    # Enforce cross-unit identity & compatible-worker key policy (Round 08/10)
    if claim.producer_session_id == claim.consumer_session_id:
        return False, "IMPORT cannot reference the same session as producer", None

    # Check producer session in registry (if absent, caller may treat as Pending prior to closure)
    psess = sessions.get(claim.producer_session_id)
    if psess is None:
        return False, "pending_producer_session", None
    psetup = psess.setup
    if psetup.w_root != csetup.w_root:
        return False, "producer and consumer model commitment W mismatch", None
    if psetup.kv_encoding_tag != csetup.kv_encoding_tag:
        return False, "producer and consumer kv_encoding_tag mismatch", None

    pcm = psess.commits_by_step.get(claim.producer_step)
    if pcm is None:
        return False, f"producer step {claim.producer_step} missing from producer session", None

    if (
        claim.k_w_producer is None or claim.k_rec_producer is None or claim.k_resp_producer is None
        or claim.prod_rec is None or claim.prod_rec_path_in_lam_p is None
        or claim.prod_kv_dig is None or claim.prod_aux_dig is None or claim.prod_hdr_bytes is None
    ):
        return False, "incomplete producer record witness for IMPORT", None

    if c3.key_commitment(claim.k_w_producer, claim.k_rec_producer, claim.k_resp_producer) != psetup.k_commit:
        return False, "producer K_commit mismatch", None
    if claim.k_w_producer != claim.k_w_consumer:
        return False, "producer and consumer K_w must match across compatible handoff", None
    if claim.k_rec_producer == claim.k_rec_consumer:
        return False, "producer and consumer K_rec must be distinct", None
    if claim.k_resp_producer == claim.k_resp_consumer:
        return False, "producer and consumer K_resp must be distinct", None
    if not c3.verify_merkle_path(
        claim.prod_rec, claim.producer_slot, psetup.layout.n_slots, claim.prod_rec_path_in_lam_p, pcm.lam_t
    ):
        return False, f"producer rec not in producer Λ_{claim.producer_step} at slot {claim.producer_slot}", None
    if c3.kv_record(claim.k_rec_producer, claim.prod_kv_dig, claim.prod_aux_dig, claim.prod_hdr_bytes) != claim.prod_rec:
        return False, "producer typed 104 B KV record mismatch", None

    phdr = c3.KvHeader.unpack(claim.prod_hdr_bytes)
    if phdr.origin_kind != c3.ORIGIN_LOCAL_FWD:
        return False, f"producer record must be LOCAL_FWD, got origin_kind={phdr.origin_kind}", None
    if phdr.write_step != claim.producer_step or phdr.slot != claim.producer_slot:
        return False, "producer header (write_step, slot) mismatch", None
    if phdr.pos != hdr.pos or phdr.tok != hdr.tok:
        return False, "producer/consumer (pos, tok) mismatch on IMPORT", None
    # Key V3 invariant: canonical unkeyed kv_dig matches identically even with K_rec_P != K_rec_C!
    if claim.prod_kv_dig != claim.kv_dig:
        return False, "canonical kv_dig mismatch between producer and consumer on IMPORT", None

    obl = ProducerObligation(
        producer_session_id=claim.producer_session_id,
        producer_step=claim.producer_step,
        producer_slot=claim.producer_slot,
        prod_rec=claim.prod_rec,
        prod_kv_dig=claim.prod_kv_dig,
        prod_aux_dig=claim.prod_aux_dig,
        prod_hdr_bytes=claim.prod_hdr_bytes,
        producer_prefix_ref=claim.producer_prefix_ref,
    )
    return True, "ok", obl


def verify_residency_draw(
    session_id: bytes,
    T: int,
    l: int,
    r_done: int,
    i_done: int,
    validated_plan: Optional[ValidatedStepPlan],
    wit: ResidencyDrawWitness,
    sessions: Dict[bytes, AuthenticatedSession],
    forward_oracle: ForwardOracle,
) -> Tuple[bool, str, Optional[ProducerObligation]]:
    """Verify one independent byte-weighted KV residency draw (slot, layer) (SPEC §6.3)."""
    sess = sessions.get(session_id)
    if sess is None:
        return False, "unknown session_id", None
    lay = sess.setup.layout
    if not (0 <= wit.slot < lay.n_slots and 0 <= wit.layer < lay.L):
        return False, f"residency draw ({wit.slot}, {wit.layer}) out of bounds", None

    src, exp_origin, exp_ord = resolve_kv_coordinate(wit.slot, wit.layer, l, r_done, i_done, validated_plan, lay.L)
    if src == "F_kv":
        if not wit.is_filler:
            return False, "residency draw in reset slot must be filler", None
        return True, "filler_reset", None

    lam_T = sess.ledger_root(T)
    if lam_T is None:
        return False, f"missing Λ_{T}", None

    if wit.is_filler:
        if src != "lam_T":
            return False, f"residency draw in {src} cannot be filler", None
        if wit.lam_T_leaf != c3.ZERO32 or wit.lam_T_path is None:
            return False, "filler residency draw in lam_T must prove ZERO32 leaf", None
        if not c3.verify_merkle_path(c3.ZERO32, wit.slot, lay.n_slots, wit.lam_T_path, lam_T):
            return False, "filler residency draw ZERO32 Merkle path invalid", None
        return True, "filler_inactive", None

    # Active KV slot: bind exact record to Λ_T or Λ_{T+1}, then dispatch Check 2
    lam_target = lam_T if src == "lam_T" else sess.ledger_root(T + 1)
    if lam_target is None:
        return False, f"missing ledger root for {src}", None

    if wit.local_claim is not None and wit.import_claim is None:
        cl = wit.local_claim
        hdr = c3.KvHeader.unpack(cl.hdr_bytes)
        if hdr.slot != wit.slot:
            return False, "residency local_claim slot mismatch", None
        if src == "lam_T1":
            if exp_origin != c3.ORIGIN_LOCAL_FWD or hdr.write_step != T + 1 or hdr.batch_row_ord != exp_ord:
                return False, "residency lam_T1 local_claim mismatch", None
        else:
            if hdr.write_step > T:
                return False, "residency lam_T local_claim write_step > T", None
            if wit.lam_T_leaf != cl.rec or wit.lam_T_path is None:
                return False, "residency lam_T missing current ledger opening", None
            if not c3.verify_merkle_path(cl.rec, wit.slot, lay.n_slots, wit.lam_T_path, lam_T):
                return False, "residency lam_T local_claim rec not current in Λ_T", None
        ok, why = verify_local_fwd_claim(cl, sessions, forward_oracle)
        return ok, why, None

    if wit.import_claim is not None and wit.local_claim is None:
        cl = wit.import_claim
        hdr = c3.KvHeader.unpack(cl.hdr_bytes)
        if hdr.slot != wit.slot:
            return False, "residency import_claim slot mismatch", None
        if src == "lam_T1":
            if exp_origin != c3.ORIGIN_IMPORT or hdr.write_step != T + 1 or hdr.batch_row_ord != exp_ord:
                return False, "residency lam_T1 import_claim mismatch", None
        else:
            if hdr.write_step > T:
                return False, "residency lam_T import_claim write_step > T", None
            if wit.lam_T_leaf != cl.rec or wit.lam_T_path is None:
                return False, "residency lam_T missing current ledger opening", None
            if not c3.verify_merkle_path(cl.rec, wit.slot, lay.n_slots, wit.lam_T_path, lam_T):
                return False, "residency lam_T import_claim rec not current in Λ_T", None
        return verify_import_claim(cl, sessions)

    return False, "active residency draw must provide exactly one of local_claim or import_claim", None


def verify_output_draw(
    claim: OutputDrawClaim,
    sessions: Dict[bytes, AuthenticatedSession],
    output_oracle: OutputOracle,
) -> Tuple[bool, str]:
    """Verify separate M_u output / final-token draw with real hidden-row bytes (SPEC §6.5)."""
    sess = sessions.get(claim.session_id)
    if sess is None:
        return False, "unknown session_id"
    setup = sess.setup
    lay = setup.layout
    cm = sess.commits_by_step.get(claim.step)
    if cm is None:
        return False, f"output draw references missing commit step {claim.step}"

    ok_m, why_m = claim.meta_open.verify_against_commit(setup, cm, expected_s_t=sess.expected_s_t(cm.t))
    if not ok_m:
        return False, why_m

    out = claim.output_row
    if claim.meta_open.n_outputs <= 0 or not (0 <= out.out_ord < claim.meta_open.n_outputs):
        return False, f"out_ord={out.out_ord} out of [0, {claim.meta_open.n_outputs})"
    if not c3.verify_merkle_path(
        out.leaf_digest(), out.out_ord, claim.meta_open.n_outputs,
        claim.output_path, claim.meta_open.outs_root,
    ):
        return False, "StepOutputRow Merkle path invalid under M_u.outs_root"

    row = claim.local_row
    if claim.meta_open.n_write <= 0 or not (0 <= out.producing_row_ord < claim.meta_open.n_write):
        return False, "producing_row_ord out of bounds"
    if not c3.verify_merkle_path(
        row.leaf_digest(), out.producing_row_ord, claim.meta_open.n_write,
        claim.local_row_path, claim.meta_open.rows_root,
    ):
        return False, "producing StepLocalRow Merkle path invalid under M_u.rows_root"

    if row.batch_row_ord != out.producing_row_ord or row.req_id != out.req_id or out.pred_pos != row.pos + 1:
        return False, "StepOutputRow / producing StepLocalRow linkage mismatch"

    if len(claim.hdr_bytes) != 40:
        return False, "invalid KV header length"
    hdr = c3.KvHeader.unpack(claim.hdr_bytes)
    if (
        hdr.origin_kind != c3.ORIGIN_LOCAL_FWD
        or hdr.write_step != claim.step
        or hdr.slot != row.slot
        or hdr.batch_row_ord != row.batch_row_ord
        or hdr.req_id != row.req_id
        or hdr.pos != row.pos
        or hdr.tok != row.tok
        or hdr.batch_tag != claim.meta_open.batch_tag
    ):
        return False, "output draw producing KV header mismatch"

    if c3.key_commitment(claim.k_w, claim.k_rec, claim.k_resp) != setup.k_commit:
        return False, "output draw K_commit mismatch"
    exp_rec = c3.kv_record(claim.k_rec, claim.kv_dig, out.hid_dig, claim.hdr_bytes)
    if exp_rec != row.rec:
        return False, "output draw hid_dig does not match producing KV record aux_dig"
    if not c3.verify_merkle_path(row.rec, row.slot, lay.n_slots, claim.rec_path_in_lam_u, cm.lam_t):
        return False, f"output draw producing rec not in Λ_{claim.step} at slot {row.slot}"

    # Verify real hidden-row bytes against hid_dig BEFORE running output oracle
    if c3.hidden_row_digest(claim.hidden_row_bytes) != out.hid_dig:
        return False, "hidden_row_bytes digest mismatch against output_row.hid_dig"

    if not output_oracle(setup.w_root, claim.hidden_row_bytes, out.gen_settings_tag, out.emitted_tok):
        return False, "output oracle rejected emitted_tok for verified hidden_row_bytes"

    return True, "ok"
