"""Accounting Protocol v3 — Unified multi-session offline auditor (SPEC §6.6)."""
from __future__ import annotations

import hashlib
import math
import random
import secrets
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import blake3
import torch

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.core import filler_v3 as f3
from .check1_v3 import Check1PublicInputs, DrawOutput, DrawTarget, verify_check1_interval
from .check2_v3 import (
    AuthenticatedSession,
    ForwardOracle,
    OutputOracle,
    ProducerObligation,
    verify_import_claim,
    verify_local_fwd_claim,
    verify_output_draw,
    verify_residency_draw,
)
from .layout_v3 import ValidatedStepPlan, profile_digest, validate_step_plan
from .log_v3 import PublicLogResult, ResolvedChallenge, TimingPolicy, WitnessLog, verify_public_log
from .prover_helpers_v3 import SessionProverArchive

VERDICT_ACCEPT = "Accept"
VERDICT_REJECT = "Reject"
VERDICT_PENDING = "Pending"
VERDICT_INSUFFICIENT = "Insufficient evidence"


@dataclass(frozen=True)
class AuditPolicy:
    timing: TimingPolicy
    m_replies: Optional[int] = None           # None => use reply_fraction
    reply_fraction: float = 1.0
    intervals_per_reply: int = 4
    balanced_slices: bool = True
    coupled_draws_per_reply: int = 8
    kv_overlap_scope_only: bool = False
    residency_draws_per_reply: int = 4
    output_draws_per_session: int = 4
    min_challenges: int = 1
    verify_filler_gpu: bool = True
    strict_single_socket: bool = True         # Default strict single-socket witness framing (Round 10)
    audit_seed: Optional[bytes] = None        # None => OS CSPRNG (secrets.SystemRandom)


@dataclass
class AuditStats:
    sessions_checked: int = 0
    total_challenges: int = 0
    sampled_replies: int = 0
    check1_intervals_verified: int = 0
    coupled_draws_total: int = 0
    coupled_non_kv_or_filler: int = 0
    coupled_local_fwd: int = 0
    coupled_import: int = 0
    residency_draws_total: int = 0
    residency_filler: int = 0
    residency_local_fwd: int = 0
    residency_import: int = 0
    output_draws_verified: int = 0
    producer_obligations_closed: int = 0
    producer_obligations_pending: int = 0


@dataclass
class AuditReport:
    verdict: str
    reasons: List[str] = field(default_factory=list)
    stats: AuditStats = field(default_factory=AuditStats)
    pending_obligations: List[ProducerObligation] = field(default_factory=list)
    public_results: Dict[bytes, PublicLogResult] = field(default_factory=dict)


def recompute_filler_roots(setup, use_gpu: bool = True) -> Tuple[bytes, bytes]:
    """Recompute public F_kv and F_pad from witness-supplied filler_seed (SPEC §3.3 & §6.1)."""
    lay = setup.layout
    if use_gpu and torch.cuda.is_available():
        kv_buf = torch.empty(lay.kv_pages * c3.PAGE_BYTES, dtype=torch.uint8, device="cuda")
        f3.fill_kv_gpu(kv_buf, setup.filler_seed, slot_bytes=lay.slot_bytes, L=lay.L)
        f_kv = f3.public_filler_root_gpu(kv_buf)
        del kv_buf
        if lay.pad_pages > 0:
            pad_buf = torch.empty(lay.pad_pages * c3.PAGE_BYTES, dtype=torch.uint8, device="cuda")
            f3.fill_pad_gpu(pad_buf, setup.filler_seed)
            f_pad = f3.public_filler_root_gpu(pad_buf)
            del pad_buf
        else:
            f_pad = c3.merkle_root_bytes(b"", leaf_key=None)
        return f_kv, f_pad

    # CPU fallback (only practical for tiny unit-test geometries)
    kv_chunks = [
        f3.filler_chunk_cpu(setup.filler_seed, "kv", i, slot_bytes=lay.slot_bytes, L=lay.L, nslots=lay.n_slots)
        for i in range(lay.kv_chunks)
    ]
    f_kv = c3.merkle_root_bytes(b"".join(kv_chunks), leaf_key=None)
    if lay.pad_pages > 0:
        pad_chunks = [f3.filler_chunk_cpu(setup.filler_seed, "pad", i) for i in range(lay.pad_chunks)]
        f_pad = c3.merkle_root_bytes(b"".join(pad_chunks), leaf_key=None)
    else:
        f_pad = c3.merkle_root_bytes(b"", leaf_key=None)
    return f_kv, f_pad


def _rng_from_receipts(audit_seed: Optional[bytes], logs: Sequence[WitnessLog]) -> random.Random:
    if audit_seed is None:
        return secrets.SystemRandom()
    h = blake3.blake3(audit_seed)
    for lg in sorted(logs, key=lambda x: x.setup.session_id):
        h.update(lg.setup.session_id)
        h.update(lg.receipt)
    return random.Random(int.from_bytes(h.digest(), "little"))


def _sample_intervals(
    rng: random.Random,
    nlanes: int,
    nck: int,
    G: int,
    count: int,
    balanced: bool,
) -> List[Tuple[int, int]]:
    total = nlanes * nck
    k = min(count, total)
    if k <= 0:
        return []
    if not balanced or k < G:
        chosen = rng.sample(range(total), k)
        return [(idx // nck, idx % nck) for idx in chosen]
    # Balanced across slices g = 0..G-1
    out: List[Tuple[int, int]] = []
    base = k // G
    rem = k % G
    slices = list(range(G))
    rng.shuffle(slices)
    for rank, g in enumerate(slices):
        want = base + (1 if rank < rem else 0)
        lanes_in_g = list(range(g, nlanes, G))
        pool = [(ln, ck) for ln in lanes_in_g for ck in range(nck)]
        out.extend(rng.sample(pool, min(want, len(pool))))
    return out


def audit_sessions(
    logs: Sequence[WitnessLog],
    archives: Dict[bytes, SessionProverArchive],
    policy: AuditPolicy,
    forward_oracle: ForwardOracle,
    output_oracle: OutputOracle,
    expected_receipts: Dict[bytes, bytes],
    profiles: Dict[bytes, dict],
    allow_pending: bool = False,
) -> AuditReport:
    """Unified multi-session V3 audit (SPEC §5). Zero tolerance for any failed check."""
    report = AuditReport(verdict=VERDICT_ACCEPT)
    stats = report.stats
    rng = _rng_from_receipts(policy.audit_seed, logs)

    def reject(reason: str) -> AuditReport:
        report.verdict = VERDICT_REJECT
        report.reasons.append(reason)
        return report

    # 1. Public log checks, required trusted receipts, authenticated canonical profiles, & recomputed filler
    sessions: Dict[bytes, AuthenticatedSession] = {}
    auth_profiles: Dict[bytes, dict] = {}
    for lg in logs:
        sid = lg.setup.session_id
        stats.sessions_checked += 1
        exp_rec = expected_receipts.get(sid)
        if exp_rec is None:
            report.reasons.append(f"session {sid.hex()[:8]} missing trusted expected_receipt")
            report.verdict = VERDICT_REJECT
            continue
        prof = profiles.get(sid)
        if prof is None:
            report.reasons.append(f"session {sid.hex()[:8]} missing canonical profile")
            report.verdict = VERDICT_REJECT
            continue
        if profile_digest(prof) != lg.setup.profile_hash:
            report.reasons.append(f"session {sid.hex()[:8]} profile digest mismatch against setup.profile_hash")
            report.verdict = VERDICT_REJECT
            continue
        auth_profiles[sid] = prof

        f_kv, f_pad = recompute_filler_roots(lg.setup, use_gpu=policy.verify_filler_gpu)
        arch = archives.get(sid)
        step_plans = {u: st.plan for u, st in arch.steps.items()} if arch is not None else None
        pub_res = verify_public_log(
            lg, policy.timing,
            expected_f_kv=f_kv,
            expected_f_pad=f_pad,
            step_plans=step_plans,
            expected_receipt=exp_rec,
            strict_single_socket=policy.strict_single_socket,
        )
        report.public_results[sid] = pub_res
        if not pub_res.ok:
            for e in pub_res.errors:
                report.reasons.append(f"session {sid.hex()[:8]} public log: {e}")
            report.verdict = VERDICT_REJECT
        else:
            sessions[sid] = AuthenticatedSession(
                setup=lg.setup,
                lam0=pub_res.lam0,
                commits_by_step=pub_res.commits_by_step,
                announces_by_step=pub_res.announces_by_step,
            )
            stats.total_challenges += len(pub_res.challenges)

    if report.verdict == VERDICT_REJECT:
        return report

    # Collect pending producer obligations across all sessions & cache verified linked-worker pairs
    obligations: Dict[Tuple[bytes, int, int, bytes], ProducerObligation] = {}
    verified_worker_pairs: set[Tuple[bytes, bytes]] = set()

    def record_obligation(obl: ProducerObligation) -> Optional[str]:
        """Coalesce identical producer obligations to share one replay; reject any conflict immediately."""
        existing = obligations.get(obl.key)
        if existing is not None:
            if existing != obl:
                return (
                    f"conflicting IMPORT obligations for producer "
                    f"{obl.producer_session_id.hex()[:8]} step={obl.producer_step} "
                    f"slot={obl.producer_slot}"
                )
            return None
        obligations[obl.key] = obl
        return None

    def check_worker_compatibility(prod_sid: bytes, cons_sid: bytes) -> Tuple[bool, str]:
        """Enforce shared (W, kv_encoding_tag, weight_tails_digest, K_w) and distinct (K_rec, K_resp)."""
        if prod_sid == cons_sid:
            return False, "cross-worker handoff link references same session"
        pair = (prod_sid, cons_sid)
        if pair in verified_worker_pairs:
            return True, "ok"
        psess = sessions.get(prod_sid)
        parch = archives.get(prod_sid)
        pprof = auth_profiles.get(prod_sid)
        if psess is None or parch is None or pprof is None:
            return False, "pending_producer_session"
        csess = sessions[cons_sid]
        carch = archives[cons_sid]
        cprof = auth_profiles[cons_sid]
        if psess.setup.w_root != csess.setup.w_root:
            return False, "linked workers model commitment W mismatch"
        if psess.setup.kv_encoding_tag != csess.setup.kv_encoding_tag:
            return False, "linked workers kv_encoding_tag mismatch"
        ptail = pprof.get("weight_tails_digest")
        ctail = cprof.get("weight_tails_digest")
        if not ptail or not ctail or ptail != ctail:
            return False, "linked workers authenticated weight_tails_digest missing or mismatched"
        if c3.key_commitment(parch.k_w, parch.k_rec, parch.k_resp) != psess.setup.k_commit:
            return False, "linked producer archive K_commit mismatch"
        if c3.key_commitment(carch.k_w, carch.k_rec, carch.k_resp) != csess.setup.k_commit:
            return False, "linked consumer archive K_commit mismatch"
        if parch.k_w != carch.k_w:
            return False, "linked workers K_w must match"
        if parch.k_rec == carch.k_rec:
            return False, "linked workers K_rec must be distinct"
        if parch.k_resp == carch.k_resp:
            return False, "linked workers K_resp must be distinct"
        verified_worker_pairs.add(pair)
        return True, "ok"

    # 2. Per-session offline sampling & verification
    for lg in logs:
        sid = lg.setup.session_id
        setup = lg.setup
        lay = setup.layout
        pub_res = report.public_results[sid]
        arch = archives.get(sid)
        if arch is None:
            return reject(f"session {sid.hex()[:8]} missing prover archive")

        # Validate each paused step's S_{T+1} once
        validated_plans: Dict[int, ValidatedStepPlan] = {}
        for ch in pub_res.challenges:
            if ch.l != c3.IDLE_LAYER_SENTINEL and (ch.T + 1) not in validated_plans:
                if (ch.T + 1) not in arch.steps or ch.s_T1 is None or ch.n_T1 is None:
                    return reject(f"session {sid.hex()[:8]} missing StepPlan for paused step {ch.T + 1}")
                try:
                    validated_plans[ch.T + 1] = validate_step_plan(
                        arch.steps[ch.T + 1].plan, ch.s_T1, ch.n_T1, lay.n_slots
                    )
                except ValueError as exc:
                    return reject(f"session {sid.hex()[:8]} step {ch.T + 1} plan invalid: {exc}")

        # 2a. Sample Check 1 replies
        N = len(pub_res.challenges)
        if N > 0:
            if policy.m_replies is not None:
                m = min(policy.m_replies, N)
            else:
                m = min(N, max(1, math.ceil(policy.reply_fraction * N)))
            sampled_ch: List[ResolvedChallenge] = rng.sample(pub_res.challenges, m)
        else:
            sampled_ch = []

        draw_id_counter = 0
        for ch in sampled_ch:
            stats.sampled_replies += 1
            if ch.cid not in arch.reply_ck_bytes:
                return reject(f"session {sid.hex()[:8]} missing reconstructed ck for cid={ch.cid}")
            vp = validated_plans.get(ch.T + 1) if ch.l != c3.IDLE_LAYER_SENTINEL else None

            intervals = _sample_intervals(
                rng, setup.nlanes, setup.nck, lay.G,
                policy.intervals_per_reply, policy.balanced_slices,
            )

            # Build read-position candidate pool BEFORE inspecting any bytes (SPEC §6.3)
            candidates: List[Tuple[int, int, int, int]] = []  # (iv_idx, lane, r_off, pick_ord)
            for iv_idx, (lane, _ck_idx) in enumerate(intervals):
                if policy.kv_overlap_scope_only and not lay.slice_has_kv(lane % lay.G):
                    continue
                for r_off in range(setup.C):
                    for pick_ord in range(c3.READS_PER_ROUND):
                        candidates.append((iv_idx, lane, r_off, pick_ord))

            D = min(policy.coupled_draws_per_reply, len(candidates))
            picked_pos = rng.sample(candidates, D) if D > 0 else []
            targets_by_iv: Dict[int, List[DrawTarget]] = {}
            for iv_idx, _lane, r_off, pick_ord in picked_pos:
                draw_id_counter += 1
                targets_by_iv.setdefault(iv_idx, []).append(
                    DrawTarget(draw_id=draw_id_counter, r_off=r_off, pick_ord=pick_ord)
                )

            # Execute Check 1 for each selected interval and collect authenticated DrawOutputs
            coupled_outputs: List[DrawOutput] = []
            for iv_idx, (lane, ck_idx) in enumerate(intervals):
                dts = tuple(targets_by_iv.get(iv_idx, ()))
                pub_in = Check1PublicInputs(
                    setup=setup, nonce=ch.nonce, eff_nonce=ch.eff_nonce,
                    obs_id=ch.cid, T=ch.T, l=ch.l, r_done=ch.r_done, i_done=ch.i_done,
                    lam_T=ch.lam_T, lam_T1=ch.lam_T1, s_T1=ch.s_T1, n_T1=ch.n_T1,
                    response_root=ch.response_root, lane=lane, ck_idx=ck_idx,
                    draw_targets=dts,
                )
                wit = arch.build_check1_witness(pub_in, ch.cid, use_gpu_ck_tree=policy.verify_filler_gpu)
                ok1, why1 = verify_check1_interval(pub_in, wit, validated_plan=vp)
                if not ok1:
                    return reject(f"session {sid.hex()[:8]} cid={ch.cid} ({lane},{ck_idx}) Check 1 failed: {why1}")
                stats.check1_intervals_verified += 1
                coupled_outputs.extend(wit.draw_outputs)

            # 2b. Coupled Check 2 draws (branch-dispatched by authenticated C_draw(d))
            for do in coupled_outputs:
                stats.coupled_draws_total += 1
                if do.branch_kind == c3.BRANCH_NON_KV_OR_FILLER:
                    stats.coupled_non_kv_or_filler += 1
                elif do.branch_kind == c3.BRANCH_LOCAL_FWD:
                    stats.coupled_local_fwd += 1
                    hdr = c3.KvHeader.unpack(do.hdr)
                    cl = arch.build_local_fwd_claim(hdr.write_step, hdr.slot, archives)
                    ok2, why2 = verify_local_fwd_claim(cl, sessions, forward_oracle, coupled_draw=(ch.cid, do))
                    if ok2 and cl.local_row.prev_gen_step != c3.NO_PREV_GEN and cl.local_row.prev_gen_session_id != sid:
                        ok2, why2 = check_worker_compatibility(cl.local_row.prev_gen_session_id, sid)
                    if not ok2:
                        if why2 == "pending_producer_session" and allow_pending:
                            stats.producer_obligations_pending += 1
                            report.reasons.append("pending producer session on LOCAL_FWD feedback")
                        else:
                            return reject(f"session {sid.hex()[:8]} coupled LOCAL_FWD draw {do.draw_id} failed: {why2}")
                elif do.branch_kind == c3.BRANCH_IMPORT:
                    stats.coupled_import += 1
                    hdr = c3.KvHeader.unpack(do.hdr)
                    cl = arch.build_import_claim(hdr.write_step, hdr.slot, archives)
                    ok2, why2, obl = verify_import_claim(cl, sessions, coupled_draw=(ch.cid, do))
                    if ok2:
                        ok2, why2 = check_worker_compatibility(cl.producer_session_id, sid)
                    if not ok2:
                        if why2 == "pending_producer_session" and allow_pending:
                            stats.producer_obligations_pending += 1
                            report.reasons.append(f"pending producer session {cl.producer_session_id.hex()[:8]}")
                        else:
                            return reject(f"session {sid.hex()[:8]} coupled IMPORT draw {do.draw_id} failed: {why2}")
                    elif obl is not None:
                        conflict = record_obligation(obl)
                        if conflict is not None:
                            return reject(conflict)
                else:
                    return reject(f"unknown draw branch_kind={do.branch_kind}")

            # 2c. Independent byte-weighted KV residency draws
            for _ in range(policy.residency_draws_per_reply):
                slot = rng.randrange(lay.n_slots)
                layer = rng.randrange(lay.L)
                rw = arch.build_residency_witness(ch.T, ch.l, ch.r_done, ch.i_done, slot, layer, archives)
                okr, whyr, obl = verify_residency_draw(
                    sid, ch.T, ch.l, ch.r_done, ch.i_done, vp, rw, sessions, forward_oracle
                )
                if okr and not rw.is_filler:
                    if rw.local_claim is not None:
                        lr = rw.local_claim.local_row
                        if lr.prev_gen_step != c3.NO_PREV_GEN and lr.prev_gen_session_id != sid:
                            okr, whyr = check_worker_compatibility(lr.prev_gen_session_id, sid)
                    elif rw.import_claim is not None:
                        okr, whyr = check_worker_compatibility(rw.import_claim.producer_session_id, sid)
                stats.residency_draws_total += 1
                if not okr:
                    if whyr == "pending_producer_session" and allow_pending:
                        stats.producer_obligations_pending += 1
                        report.reasons.append("pending producer session on residency draw")
                    else:
                        return reject(f"session {sid.hex()[:8]} residency ({slot},{layer}) failed: {whyr}")
                elif rw.is_filler:
                    stats.residency_filler += 1
                elif rw.local_claim is not None:
                    stats.residency_local_fwd += 1
                else:
                    stats.residency_import += 1
                    if obl is not None:
                        conflict = record_obligation(obl)
                        if conflict is not None:
                            return reject(conflict)

        # 2d. Separate M_u output / final-token draws
        # Authenticate every committed step's StepMetaOpening (including n_outputs & s_t) against
        # witness-logged CommitMsg.m_t BEFORE constructing the output draw population (Round 08).
        sess = sessions[sid]
        all_outputs: List[Tuple[int, int]] = []
        for u in sorted(pub_res.commits_by_step.keys()):
            if u not in arch.steps:
                return reject(f"session {sid.hex()[:8]} missing StepArchive for committed step {u}")
            st = arch.steps[u]
            meta_open = st.meta_opening()
            ok_m, why_m = meta_open.verify_against_commit(
                setup, pub_res.commits_by_step[u], expected_s_t=sess.expected_s_t(u)
            )
            if not ok_m:
                return reject(f"session {sid.hex()[:8]} step {u} M_u authentication failed: {why_m}")
            if len(st.meta.outputs) != meta_open.n_outputs:
                return reject(f"session {sid.hex()[:8]} step {u} archive output count mismatch")
            for oi in range(meta_open.n_outputs):
                all_outputs.append((u, oi))
        if all_outputs and policy.output_draws_per_session > 0:
            picked_outs = rng.sample(all_outputs, min(policy.output_draws_per_session, len(all_outputs)))
            for u, oi in picked_outs:
                oc = arch.build_output_claim(u, oi, archives)
                oko, whyo = verify_output_draw(oc, sessions, forward_oracle, output_oracle, selected=(sid, u, oi))
                row = oc.producing.local_row
                if oko and row.prev_gen_step != c3.NO_PREV_GEN and row.prev_gen_session_id != sid:
                    oko, whyo = check_worker_compatibility(row.prev_gen_session_id, sid)
                if not oko:
                    if whyo == "pending_producer_session" and allow_pending:
                        stats.producer_obligations_pending += 1
                        report.reasons.append("pending producer session on output feedback")
                        continue
                    return reject(f"session {sid.hex()[:8]} output ({u},{oi}) failed: {whyo}")
                stats.output_draws_verified += 1

    # 3. Resolve all delegated producer LOCAL_FWD obligations (IMPORT closure)
    for obl in obligations.values():
        parch = archives.get(obl.producer_session_id)
        if parch is None or obl.producer_step not in parch.steps:
            if allow_pending:
                report.pending_obligations.append(obl)
                stats.producer_obligations_pending += 1
                continue
            return reject(
                f"unclosed producer obligation session={obl.producer_session_id.hex()[:8]} "
                f"step={obl.producer_step} slot={obl.producer_slot}"
            )
        pcl = parch.build_local_fwd_claim(obl.producer_step, obl.producer_slot, archives)
        if (
            pcl.rec != obl.prod_rec
            or pcl.kv_dig != obl.prod_kv_dig
            or pcl.local_row.prefix_ref != obl.producer_prefix_ref
        ):
            return reject("producer LOCAL_FWD claim does not match IMPORT obligation (rec/kv_dig/prefix_ref)")
        okp, whyp = verify_local_fwd_claim(pcl, sessions, forward_oracle)
        if okp and pcl.local_row.prev_gen_step != c3.NO_PREV_GEN and pcl.local_row.prev_gen_session_id != obl.producer_session_id:
            okp, whyp = check_worker_compatibility(pcl.local_row.prev_gen_session_id, obl.producer_session_id)
        if not okp:
            if whyp == "pending_producer_session" and allow_pending:
                report.pending_obligations.append(obl)
                stats.producer_obligations_pending += 1
                continue
            return reject(f"producer LOCAL_FWD closure failed: {whyp}")
        stats.producer_obligations_closed += 1

    # 4. Final 4-way closure verdict (SPEC §6.6)
    if stats.producer_obligations_pending > 0:
        report.verdict = VERDICT_PENDING
        return report

    for lg in logs:
        sid = lg.setup.session_id
        n_ch = len(report.public_results[sid].challenges)
        if n_ch < policy.min_challenges:
            report.verdict = VERDICT_INSUFFICIENT
            report.reasons.append(
                f"session {sid.hex()[:8]} challenges={n_ch} < min_challenges={policy.min_challenges}"
            )
            return report

    report.verdict = VERDICT_ACCEPT
    return report
