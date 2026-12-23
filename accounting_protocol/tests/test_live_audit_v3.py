"""Accounting Protocol v3 — Live Qwen3-32B FP8 Paused-Image & Selective-Replay Audit Test Suite.

Exercises `accounting_protocol.verifier.live_audit_v3` end-to-end on real persisted Qwen3-32B FP8 runs:
  1. Real two-worker handoffs (strict mode, `allow_unverified_bank_imports=False`, external pinned receipts):
     - `handoff-decode-c1` (`C=1`) in **zero-cache `--recompute-imports` + `--producer`** mode (0 `.kv` files read),
       covering partial-import `cid=1` (`10,720 / 14,336` with both sides of `i_done` checked), mid-step `cid=2`,
       and post-`commit_gate` `cid=6`.
     - `handoff-decode-c1` standalone Check 2 in authenticated cached mode (`cids=[1]`, Check 1 touches only req 0,
       standalone Check 2 verifies req 1 without Check 1 replay).
     - `handoff-decode-c150` (`C=150`, full 150-round lane Check 1 = 1,200 chunk openings/lane).
     - `handoff-prefill` closing ALL real `ProducerObligation`s opened across `c1` and `c150`.
  2. Prepared-bank full-bank controls (`allow_unverified_bank_imports=True`, separate `ControlPass` verdict):
     - `decode-r1-live` including partial-import `cid=94` (`5,600 / 16,384`: slot `37,743` from `Λ_914` vs
       slot `37,744` retaining `Λ_913` step 22 req 21), explicitly counting skipped bank imports.
     - `prefill-r1-live` explicitly counting skipped bank imports.
  3. Policy enforcement (`Insufficient evidence` when `min_challenges` not met, `Pending` with `allow_pending=True`,
     required external receipt default) and 8 stage-asserted live negative tests.
  4. Hard legacy import isolation assertion.

Uses one spawned process per coverage schedule (`decode` then `prefill`) so each schedule opens
one fresh Qwen3-32B FP8 `VerifierEngine` and releases 100% of GPU VRAM on exit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
import shutil
import struct
import sys
import tempfile
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import List, Tuple

import blake3
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.live.image_v3 import read_setup_json, save_setup_json
from accounting_protocol.live.serve_v3 import device_info, source_sha256
from accounting_protocol.verifier import log_v3 as log3
from accounting_protocol.verifier.live_audit_v3 import (
    VERDICT_ACCEPT,
    VERDICT_CONTROL_PASS,
    VERDICT_INSUFFICIENT,
    VERDICT_PENDING,
    LiveAuditReject,
    LoadedLiveRun,
    VerifierEngine,
    audit_single_worker,
    make_audit_policy,
)
from accounting_protocol.witness import witness_v3 as w3


def _check_no_v2() -> None:
    bad = [m for m in sys.modules if m in ("b3k", "chal", "verify", "seedfill", "vllm_obs") or "coverage_lab" in m]
    if bad:
        raise RuntimeError(f"Legacy module leakage detected in live audit: {bad}")


def _pin_receipt(run_dir: Path) -> bytes:
    """Read the saved witness receipt so the harness supplies it as an external pinned receipt."""
    r = (run_dir / "witness.receipt").read_bytes()
    assert len(r) == 32
    return r


def _reseal_witness_log(
    run_dir: Path,
    new_setup,
    *,
    recompute_commit_roots: bool = False,
) -> bytes:
    """Rewrite witness_v3.log header, GenesisMsg.setup_hash, optional CommitMsg (lam_t, m_t) from steps/,
    CommitMsg R_t chain, and witness.receipt so deep negative tests genuinely reach their target check."""
    old_setup = read_setup_json(run_dir / "setup.json")
    wlog = w3.read_witness_log(run_dir / "witness_v3.log", old_setup)
    new_sh = new_setup.setup_hash()

    step_m_roots: dict[int, bytes] = {}
    step_lam_roots: dict[int, bytes] = {}
    if recompute_commit_roots:
        tmp_lr = LoadedLiveRun(run_dir, allow_local_receipt=True)
        for u, st in tmp_lr.steps.items():
            step_m_roots[u] = st.m_root
        # Incrementally compute updated Λ_t roots across all committed steps
        cur_tree = None
        from accounting_protocol.verifier.live_audit_v3 import IncrementalLedgerTree
        cur_tree = IncrementalLedgerTree(new_setup.layout.n_slots)
        for u in sorted(tmp_lr.steps.keys()):
            st = tmp_lr.steps[u]
            if len(st.rs):
                rs_l = [int(x) for x in st.rs.tolist()]
                cur_tree.update(rs_l, [c3.ZERO32] * len(rs_l))
            if len(st.rows):
                cur_tree.update(
                    [int(x) for x in st.rows[:, 3].tolist()],
                    [st.records[i].tobytes() for i in range(len(st.rows))],
                )
            step_lam_roots[u] = cur_tree.root()

    new_entries: List[log3.LogMessage] = []
    ann_by_t: dict[int, bytes] = {}
    r_prev = c3.ZERO32
    for msg in wlog.entries:
        if isinstance(msg, log3.GenesisMsg):
            r_prev = c3.chain_init(new_sh, msg.lam0)
            new_entries.append(log3.GenesisMsg(msg.ts_ns, msg.lam0, new_sh))
        elif isinstance(msg, log3.AnnounceMsg):
            ann_by_t[msg.t] = msg.s_t
            new_entries.append(msg)
        elif isinstance(msg, log3.CommitMsg):
            s_t = ann_by_t.get(msg.t, c3.ZERO32)
            lam_t = step_lam_roots.get(msg.t, msg.lam_t)
            m_t = step_m_roots.get(msg.t, msg.m_t)
            r_prev = c3.chain_step(r_prev, msg.t, msg.n_t, lam_t, m_t, s_t)
            new_entries.append(log3.CommitMsg(msg.ts_ns, msg.t, lam_t, msg.n_t, m_t, r_prev))
        else:
            new_entries.append(msg)

    new_receipt = log3.seal_log(new_sh, new_entries, wlog.start_ns, wlog.end_ns)
    buf = bytearray()
    buf += w3.HDR_LOG.pack(w3.LOG_MAGIC, new_sh, wlog.start_ns)
    for msg in new_entries:
        kind, payload = log3._pack_message(msg)
        buf += w3.REC_HDR.pack(kind, len(payload))
        buf += payload
    buf += w3.TRAILER_FMT.pack(w3.TRAILER_KIND, wlog.end_ns, len(new_entries), new_receipt)
    (run_dir / "witness_v3.log").write_bytes(bytes(buf))
    (run_dir / "witness.receipt").write_bytes(new_receipt)
    return new_receipt


def _expect_reject(label: str, fn, expected_substr: str, records: List[dict]) -> None:
    try:
        fn()
    except LiveAuditReject as exc:
        msg = str(exc)
        if expected_substr not in msg:
            raise AssertionError(
                f"Negative test ({label}) rejected at WRONG stage!\n"
                f"  expected substring: {expected_substr!r}\n"
                f"  actual rejection:   {msg!r}"
            ) from exc
        print(f"[PASS] negative test rejected at expected stage ({label}): {msg}", flush=True)
        records.append(dict(label=label, expected_stage=expected_substr, actual_error=msg, passed=True))
        return
    raise AssertionError(f"Negative test NOT rejected: {label}")


def _find_first_challenged_kv_coord(setup, eff_nonce: bytes) -> Tuple[int, int, int]:
    """Deterministically find ONE exact (layer, slot, byte_idx) read on round 0 of eff_nonce."""
    lay = setup.layout
    for lane in range(setup.nlanes):
        x0, x1 = c3.lane_x0_v3(eff_nonce, lane)
        addrs = c3.round_addrs_v3(x0, x1, lane % lay.G, lay.G, lay.npages)
        for page, ch_in_p in addrs:
            region, ridx = lay.locate_chunk(page, ch_in_p)
            if region == "kv":
                layer, slot, sub = lay.kv_chunk_coords(ridx)
                return layer, slot, sub * c3.CHUNK_BYTES
    raise RuntimeError("no KV chunk found in round 0")


def _find_first_local_fwd_for_q(run: LoadedLiveRun, target_q: int) -> Tuple[int, int]:
    """Return (step_u, slot) of the first LOCAL_FWD row for `target_q`."""
    for u in sorted(run.steps.keys()):
        st = run.steps[u]
        fw = st.rows[st.ni:]
        hits = np.flatnonzero(fw[:, 0] == target_q)
        if len(hits):
            return u, int(fw[hits[0], 3])
    raise RuntimeError(f"no LOCAL_FWD row found for local_q={target_q}")


def _run_policy_and_negative_suite(
    prefill_dir: Path,
    decode_c1_dir: Path,
    eng: VerifierEngine,
) -> Tuple[dict, List[dict]]:
    """Verify SPEC §5.4 policy verdicts + 8 stage-asserted live negative tests."""
    p_rcpt = _pin_receipt(prefill_dir)
    c_rcpt = _pin_receipt(decode_c1_dir)
    lr_c1 = LoadedLiveRun(decode_c1_dir, expected_receipt=c_rcpt, producer_dir=prefill_dir)
    policy_checks: dict = {}
    neg_records: List[dict] = []

    # --- Policy Check A: min_challenges > total_challenges -> Insufficient evidence (not Accept!) ---
    rep_insuf, _ = audit_single_worker(
        decode_c1_dir,
        producer_dir=prefill_dir,
        expected_receipt=c_rcpt,
        producer_receipt=p_rcpt,
        cids=[2],
        policy=make_audit_policy(m_replies=1, intervals_per_reply=2, coupled_draws_per_reply=2, residency_draws_per_reply=2, output_draws_per_session=1, min_challenges=100, audit_seed=b"pol-insuf"),
        engine=eng,
    )
    assert rep_insuf["verdict"] == VERDICT_INSUFFICIENT, f"expected Insufficient evidence, got {rep_insuf['verdict']}"
    policy_checks["insufficient_evidence_when_below_min_challenges"] = dict(
        total_challenges=rep_insuf["total_challenges"],
        min_challenges=100,
        verdict=rep_insuf["verdict"],
        passed=True,
    )
    print(f"[PASS] policy check: min_challenges=100 on {rep_insuf['total_challenges']} challenges -> {rep_insuf['verdict']!r}", flush=True)

    # --- Policy Check B: missing producer with allow_pending=True -> Pending (not Accept!) ---
    rep_pend, _ = audit_single_worker(
        decode_c1_dir,
        bank_dir=prefill_dir,
        expected_receipt=c_rcpt,
        allow_unverified_bank_imports=False,
        allow_pending=True,
        cids=[1],
        check_partial_import_boundaries=True,
        policy=make_audit_policy(m_replies=1, intervals_per_reply=2, coupled_draws_per_reply=2, residency_draws_per_reply=2, output_draws_per_session=0, min_challenges=1, audit_seed=b"pol-pend"),
        engine=eng,
    )
    assert rep_pend["verdict"] == VERDICT_PENDING, f"expected Pending, got {rep_pend['verdict']}"
    policy_checks["pending_when_producer_absent_and_allow_pending"] = dict(
        verdict=rep_pend["verdict"],
        obligations_pending=rep_pend["check2"]["obligations_pending"],
        passed=True,
    )
    print(f"[PASS] policy check: absent producer + allow_pending=True -> {rep_pend['verdict']!r}", flush=True)

    # --- Policy Check C: missing external receipt without allow_local_receipt=True -> Reject ---
    _expect_reject(
        "missing external witness receipt (allow_local_receipt=False)",
        lambda: audit_single_worker(decode_c1_dir, producer_dir=prefill_dir, cids=[2], engine=eng),
        "external witness receipt required",
        neg_records,
    )

    # --- Negative Test 1: True SINGLE-BYTE flip at one exact challenged KV coordinate -> Check 1 response_root ---
    flipped_coord: dict = {}

    def flip_single_challenged_kv_byte(phase: str, image=None, ch=None):
        if phase == "after_paused_rebuild":
            layer, slot, byte_idx = _find_first_challenged_kv_coord(lr_c1.setup, ch.eff_nonce)
            flipped_coord.update(layer=layer, slot=slot, byte_idx=byte_idx)
            image.kv[layer, slot, byte_idx] ^= 0x01

    _expect_reject(
        "true 1-byte flip at challenged KV coordinate -> Check 1 response_root mismatch",
        lambda: audit_single_worker(
            decode_c1_dir,
            producer_dir=prefill_dir,
            expected_receipt=c_rcpt,
            producer_receipt=p_rcpt,
            cids=[2],
            policy=make_audit_policy(m_replies=1, intervals_per_reply=2, coupled_draws_per_reply=2, residency_draws_per_reply=2, output_draws_per_session=1, audit_seed=b"tamper-1"),
            tamper_hook=flip_single_challenged_kv_byte,
            engine=eng,
        ),
        "reconstructed paused-image GPU response_root mismatch",
        neg_records,
    )
    neg_records[-1]["flipped_coord"] = flipped_coord

    with tempfile.TemporaryDirectory(prefix="v3-live-tamper-") as td_str:
        td = Path(td_str)

        # --- Negative Test 2: Forged forward hid_dig (aux) WITH consistently re-committed Λ_1/M_1/witness log -> GPU replay ---
        d2 = td / "bad_hid"
        shutil.copytree(decode_c1_dir, d2)
        s1 = dict(np.load(d2 / "steps/1.npz"))
        ni = int(s1["inject"][:, 2].sum())
        aux = s1["aux"].view(np.uint8).copy().reshape(-1, 32)
        aux[ni, 0] ^= 0xFF
        s1["aux"] = aux.view(np.dtype("V32")).reshape(-1)
        # Recompute typed KV record for forged aux so Λ_1 & M_1 are self-consistent (forces GPU replay to catch it!)
        k_rec2 = (d2 / "keys.bin").read_bytes()[32:64]
        kvd2 = s1["kv_dig"].view(np.uint8).reshape(-1, 32)[ni].tobytes()
        r0 = s1["rows"][ni]
        hdr2 = c3.pack_kv_header(
            c3.ORIGIN_LOCAL_FWD, 1, int(r0[3]), 0,
            int(s1["req_ids"][ni]), int(r0[1]), int(r0[2]), int(s1["batch_tag"][0]),
        )
        recs2 = s1["records"].view(np.uint8).copy().reshape(-1, 32)
        recs2[ni] = np.frombuffer(c3.kv_record(k_rec2, kvd2, aux[ni].tobytes(), hdr2), dtype=np.uint8)
        s1["records"] = recs2.view(np.dtype("V32")).reshape(-1)
        np.savez(d2 / "steps/1.npz", **s1)
        rcpt2 = _reseal_witness_log(d2, read_setup_json(d2 / "setup.json"), recompute_commit_roots=True)
        _expect_reject(
            "forged forward hid_dig (consistently committed in M_1/Λ_1) -> Qwen3-32B FP8 replay mismatch",
            lambda: audit_single_worker(
                d2,
                producer_dir=prefill_dir,
                expected_receipt=rcpt2,
                producer_receipt=p_rcpt,
                cids=[2],
                policy=make_audit_policy(m_replies=1, intervals_per_reply=2, coupled_draws_per_reply=2, residency_draws_per_reply=2, output_draws_per_session=1, audit_seed=b"tamper-2"),
                engine=eng,
            ),
            "recomputed hid_dig mismatch",
            neg_records,
        )

        # --- Negative Test 3: Forged emitted token WITH consistently re-committed M_1/witness log -> lm_head argmax ---
        d3 = td / "bad_emit"
        shutil.copytree(decode_c1_dir, d3)
        s1 = dict(np.load(d3 / "steps/1.npz"))
        em = s1["emitted"].copy()
        em[0, 1] = (int(em[0, 1]) + 1) % 151936
        s1["emitted"] = em
        np.savez(d3 / "steps/1.npz", **s1)
        rcpt3 = _reseal_witness_log(d3, read_setup_json(d3 / "setup.json"), recompute_commit_roots=True)
        _expect_reject(
            "forged emitted token (consistently committed in M_1) -> lm_head greedy argmax mismatch",
            lambda: audit_single_worker(
                d3,
                producer_dir=prefill_dir,
                expected_receipt=rcpt3,
                producer_receipt=p_rcpt,
                cids=[2],
                policy=make_audit_policy(m_replies=1, intervals_per_reply=2, coupled_draws_per_reply=2, residency_draws_per_reply=2, output_draws_per_session=1, audit_seed=b"tamper-3"),
                engine=eng,
            ),
            "lm_head greedy token mismatch",
            neg_records,
        )

        # --- Negative Test 4: Reused producer K_rec (with re-sealed witness log!) -> compatible-worker K_rec check ---
        d4 = td / "reused_krec"
        shutil.copytree(decode_c1_dir, d4)
        pkeys = (prefill_dir / "keys.bin").read_bytes()
        ckeys = bytearray((d4 / "keys.bin").read_bytes())
        ckeys[32:64] = pkeys[32:64]
        (d4 / "keys.bin").write_bytes(bytes(ckeys))
        setup4 = replace(
            read_setup_json(d4 / "setup.json"),
            k_commit=c3.key_commitment(bytes(ckeys[:32]), bytes(ckeys[32:64]), bytes(ckeys[64:96])),
        )
        rcpt4 = _reseal_witness_log(d4, setup4)
        save_setup_json(d4 / "setup.json", setup4)
        _expect_reject(
            "reused producer K_rec (re-sealed witness log) -> compatible-worker key isolation",
            lambda: audit_single_worker(
                d4,
                producer_dir=prefill_dir,
                expected_receipt=rcpt4,
                producer_receipt=p_rcpt,
                cids=[2],
                engine=eng,
            ),
            "linked workers K_rec must be distinct",
            neg_records,
        )

        # --- Negative Test 5: Tampered physical weight_tails_digest (updated profile_hash + re-sealed log!) -> GPU tail check ---
        d5 = td / "bad_tails"
        shutil.copytree(decode_c1_dir, d5)
        prof5 = json.loads((d5 / "profile.json").read_text())
        orig_t = prof5["weight_tails_digest"]
        prof5["weight_tails_digest"] = ("0" if orig_t[0] != "0" else "1") + orig_t[1:]
        prof5_bytes = json.dumps(prof5, sort_keys=True, separators=(",", ":")).encode()
        (d5 / "profile.json").write_bytes(prof5_bytes)
        setup5 = replace(read_setup_json(d5 / "setup.json"), profile_hash=blake3.blake3(prof5_bytes).digest())
        rcpt5 = _reseal_witness_log(d5, setup5)
        save_setup_json(d5 / "setup.json", setup5)
        _expect_reject(
            "tampered physical weight_tails_digest (re-sealed log) -> independent GPU tail digest check",
            lambda: audit_single_worker(
                d5,
                expected_receipt=rcpt5,
                cids=[2],
                engine=eng,
            ),
            "independent verifier physical weight_tails_digest mismatch",
            neg_records,
        )

        # --- Negative Test 6: Strict mode missing producer on IMPORT draw -> Reject (no silent skip!) ---
        _expect_reject(
            "strict mode missing producer on IMPORT draw -> no silent skip",
            lambda: audit_single_worker(
                decode_c1_dir,
                bank_dir=prefill_dir,
                expected_receipt=c_rcpt,
                allow_unverified_bank_imports=False,
                allow_pending=False,
                cids=[1],
                check_partial_import_boundaries=True,
                policy=make_audit_policy(m_replies=1, intervals_per_reply=2, coupled_draws_per_reply=2, residency_draws_per_reply=2, output_draws_per_session=0, audit_seed=b"tamper-6"),
                engine=eng,
            ),
            "missing authenticated producer session",
            neg_records,
        )

        # --- Negative Test 7: Omitted output row in unsampled step 35 -> all-step M_35 auth rejects BEFORE sampling ---
        d7 = td / "omit_out_step35"
        shutil.copytree(decode_c1_dir, d7)
        s35 = dict(np.load(d7 / "steps/35.npz"))
        assert len(s35["emitted"]) > 0
        s35["emitted"] = s35["emitted"][:0]
        np.savez(d7 / "steps/35.npz", **s35)
        _expect_reject(
            "omitted output in unsampled step 35 -> all-step M_35 authentication",
            lambda: audit_single_worker(
                d7,
                producer_dir=prefill_dir,
                expected_receipt=c_rcpt,
                producer_receipt=p_rcpt,
                cids=[1],  # Check 1 only touches step 1; step 35 is never touched by Check 1!
                policy=make_audit_policy(m_replies=1, intervals_per_reply=1, coupled_draws_per_reply=1, residency_draws_per_reply=1, output_draws_per_session=0, audit_seed=b"tamper-7"),
                engine=eng,
            ),
            "all-step M_35 authentication failed",
            neg_records,
        )

        # --- Negative Test 8: Corrupted 1 byte in cached .kv during standalone Check 2 (zero Check 1!) ---
        d8_prod = td / "bad_cached_kv"
        shutil.copytree(prefill_dir, d8_prod)
        req1_step, req1_slot = _find_first_local_fwd_for_q(lr_c1, 1)
        src1 = lr_c1.requests[1]["source"]
        kv1_path = d8_prod / f"{src1}.kv"
        with kv1_path.open("r+b") as f:
            b0 = f.read(1)
            f.seek(0)
            f.write(bytes([b0[0] ^ 0x01]))
        _expect_reject(
            "corrupted 1 byte in cached .kv during standalone Check 2 (0 Check 1) -> GPU kv_dig check",
            lambda: audit_single_worker(
                decode_c1_dir,
                producer_dir=d8_prod,
                expected_receipt=c_rcpt,
                producer_receipt=p_rcpt,
                recompute_imports=False,
                cids=[],  # Zero Check 1! Pure standalone Check 2 on request 1!
                standalone_check2_probes=[(req1_step, req1_slot)],
                policy=make_audit_policy(m_replies=0, intervals_per_reply=0, coupled_draws_per_reply=0, residency_draws_per_reply=0, output_draws_per_session=0, audit_seed=b"tamper-8"),
                engine=eng,
            ),
            "cached import slot kv_dig mismatch",
            neg_records,
        )

    return policy_checks, neg_records


def _decode_stage(q, bench_dir: Path, bank_dir: Path | None, skip_fullbank: bool, skip_tampers: bool) -> None:
    try:
        prefill_h = bench_dir / "handoff-prefill"
        decode_c1 = bench_dir / "handoff-decode-c1"
        decode_c150 = bench_dir / "handoff-decode-c150"
        p_rcpt = _pin_receipt(prefill_h)
        c1_rcpt = _pin_receipt(decode_c1)
        c150_rcpt = _pin_receipt(decode_c150)

        lr_c1 = LoadedLiveRun(decode_c1, expected_receipt=c1_rcpt, producer_dir=prefill_h)
        plan_cfg = lr_c1.plan_cfg
        req1_step, req1_slot = _find_first_local_fwd_for_q(lr_c1, 1)

        strict_pol_c1 = make_audit_policy(
            m_replies=3, intervals_per_reply=16, coupled_draws_per_reply=16,
            residency_draws_per_reply=8, output_draws_per_session=4, min_challenges=1,
        )
        strict_pol_c150 = make_audit_policy(
            m_replies=2, intervals_per_reply=1, coupled_draws_per_reply=16,
            residency_draws_per_reply=8, output_draws_per_session=4, min_challenges=1,
        )
        ctrl_pol_de = make_audit_policy(
            m_replies=3, intervals_per_reply=16, coupled_draws_per_reply=16,
            residency_draws_per_reply=8, output_draws_per_session=4, min_challenges=1,
        )

        handoff_results: dict = {}
        control_results: dict = {}
        all_obls: List = []

        with VerifierEngine(plan_cfg, engine_profile=lr_c1.profile.get("engine")) as eng:
            # 1a. Real two-worker handoff C=1: zero-cache --recompute-imports + --producer + partial-import cid=1!
            print("=== [Live Audit 1a] handoff-decode-c1 (C=1, --recompute-imports + --producer, cids=[1,2,6]) ===", flush=True)
            rep_c1, obls_c1 = audit_single_worker(
                decode_c1,
                producer_dir=prefill_h,
                expected_receipt=c1_rcpt,
                producer_receipt=p_rcpt,
                recompute_imports=True,
                cids=[1, 2, 6],
                policy=strict_pol_c1,
                check_partial_import_boundaries=True,
                extra_active_residency_probes=True,
                extra_final_output_probe=True,
                engine=eng,
            )
            assert rep_c1["verdict"] == VERDICT_ACCEPT
            assert rep_c1["kv_cache_files_read"] == 0 and rep_c1["check2"]["recomputed_import_slots"] > 0
            assert rep_c1["check2"]["coupled_import_skipped_bank"] == 0 and rep_c1["check2"]["residency_import_skipped_bank"] == 0
            pi_c1 = rep_c1["deliberate_checks"]["partial_import_boundaries"][0]
            assert pi_c1["completed_slot"] == 6255 and pi_c1["uncompleted_slot"] == 6224 and pi_c1["gpu_paused_bytes_verified"]
            assert len(obls_c1) > 0, "expected real producer obligations from handoff-decode-c1"
            handoff_results["handoff_decode_c1_recompute"] = rep_c1
            all_obls.extend(obls_c1)
            print(json.dumps(rep_c1, indent=2), flush=True)

            # 1b. Standalone Check 2 independence test (cached authenticated mode): Check 1 only touches req 0 (cid=1),
            #     while standalone Check 2 replays req 1 (NOT in Check 1 keep set!)
            print("=== [Live Audit 1b] handoff-decode-c1 standalone Check 2 (req 1 untouched by Check 1 cid=1) ===", flush=True)
            rep_c1_ind, obls_c1_ind = audit_single_worker(
                decode_c1,
                producer_dir=prefill_h,
                expected_receipt=c1_rcpt,
                producer_receipt=p_rcpt,
                recompute_imports=False,
                cids=[1],
                policy=make_audit_policy(m_replies=1, intervals_per_reply=4, coupled_draws_per_reply=4, residency_draws_per_reply=4, output_draws_per_session=0, min_challenges=1),
                standalone_check2_probes=[(req1_step, req1_slot)],
                engine=eng,
            )
            assert rep_c1_ind["verdict"] == VERDICT_ACCEPT
            sc2 = rep_c1_ind["deliberate_checks"]["standalone_check2"][0]
            assert sc2["local_q"] == 1 and sc2["replayed_in_check1"] is False and sc2["verified"] is True
            assert rep_c1_ind["check2"]["cached_import_slots_authenticated"] > 0
            handoff_results["handoff_decode_c1_standalone_check2"] = rep_c1_ind
            all_obls.extend(obls_c1_ind)
            print(json.dumps(rep_c1_ind, indent=2), flush=True)

            # 2. Real two-worker handoff C=150 (full 150-round lane Check 1 = 1,200 chunk openings!)
            print("=== [Live Audit 2] handoff-decode-c150 (C=150, full 150-round lane, strict mode) ===", flush=True)
            rep_c150, obls_c150 = audit_single_worker(
                decode_c150,
                producer_dir=prefill_h,
                expected_receipt=c150_rcpt,
                producer_receipt=p_rcpt,
                recompute_imports=False,
                cids=[1, 2],
                policy=strict_pol_c150,
                extra_active_residency_probes=True,
                extra_final_output_probe=True,
                engine=eng,
            )
            assert rep_c150["verdict"] == VERDICT_ACCEPT
            assert rep_c150["check2"]["coupled_import_skipped_bank"] == 0 and rep_c150["check2"]["residency_import_skipped_bank"] == 0
            assert len(obls_c150) > 0, "expected real producer obligations from handoff-decode-c150"
            handoff_results["handoff_decode_c150"] = rep_c150
            all_obls.extend(obls_c150)
            print(json.dumps(rep_c150, indent=2), flush=True)

            # 3. Prepared-bank full-bank control: decode-r1-live (including partial-import cid=94!)
            if not skip_fullbank and bank_dir is not None:
                de_r1 = bench_dir / "decode-r1-live"
                if de_r1.is_dir():
                    print("=== [Live Audit 3] Full-bank control decode-r1-live (cids=[1,49,94], ControlPass) ===", flush=True)
                    rep_de, _ = audit_single_worker(
                        de_r1,
                        bank_dir=bank_dir,
                        expected_receipt=_pin_receipt(de_r1),
                        allow_unverified_bank_imports=True,
                        cids=[1, 49, 94],
                        policy=ctrl_pol_de,
                        check_partial_import_boundaries=True,
                        extra_active_residency_probes=True,
                        extra_final_output_probe=True,
                        engine=eng,
                    )
                    assert rep_de["verdict"] == VERDICT_CONTROL_PASS
                    pi_94 = rep_de["deliberate_checks"]["partial_import_boundaries"][0]
                    assert pi_94["cid"] == 94 and pi_94["completed_slot"] == 37743 and pi_94["uncompleted_slot"] == 37744
                    assert pi_94["uncompleted_expected"] == "retained_lam_T" and pi_94["uncompleted_retained_step"] == 22
                    assert pi_94["uncompleted_retained_local_q"] == 21 and pi_94["gpu_paused_bytes_verified"]
                    control_results["decode_r1_live"] = rep_de
                    print(json.dumps(rep_de, indent=2), flush=True)

            policy_checks: dict = {}
            neg_records: List[dict] = []
            if not skip_tampers:
                print("=== [Live Audit 4] Policy verdict checks + 8 stage-asserted negative tests ===", flush=True)
                policy_checks, neg_records = _run_policy_and_negative_suite(prefill_h, decode_c1, eng)

        _check_no_v2()
        q.put(("ok", (handoff_results, control_results, policy_checks, neg_records, all_obls, device_info())))
    except BaseException:
        import traceback
        q.put(("err", traceback.format_exc()))


def _prefill_stage(q, bench_dir: Path, bank_dir: Path | None, skip_fullbank: bool, producer_obligations: List) -> None:
    try:
        prefill_h = bench_dir / "handoff-prefill"
        p_rcpt = _pin_receipt(prefill_h)
        lr_ph = LoadedLiveRun(prefill_h, expected_receipt=p_rcpt)
        plan_cfg = lr_ph.plan_cfg
        handoff_results: dict = {}
        control_results: dict = {}

        dedup = {}
        for obl in producer_obligations:
            dedup[(obl.producer_session_id, obl.producer_step, obl.producer_slot)] = obl
        obls = list(dedup.values())

        strict_pol_ph = make_audit_policy(
            m_replies=2, intervals_per_reply=16, coupled_draws_per_reply=16,
            residency_draws_per_reply=8, output_draws_per_session=4, min_challenges=1,
        )
        ctrl_pol_pf = make_audit_policy(
            m_replies=2, intervals_per_reply=16, coupled_draws_per_reply=16,
            residency_draws_per_reply=8, output_draws_per_session=4, min_challenges=1,
        )

        with VerifierEngine(plan_cfg, engine_profile=lr_ph.profile.get("engine")) as eng:
            print(
                f"=== [Live Audit 5a] Producer handoff-prefill + closing {len(obls)} real IMPORT obligations ===",
                flush=True,
            )
            rep_ph, _ = audit_single_worker(
                prefill_h,
                expected_receipt=p_rcpt,
                cids=[1, 5],
                policy=strict_pol_ph,
                extra_active_residency_probes=True,
                extra_final_output_probe=True,
                producer_obligations_to_close=obls,
                engine=eng,
            )
            assert rep_ph["verdict"] == VERDICT_ACCEPT
            assert rep_ph["check2"]["obligations_closed"] == len(obls) and len(obls) > 0
            handoff_results["handoff_prefill"] = rep_ph
            handoff_results["producer_obligations_opened"] = len(obls)
            handoff_results["producer_obligations_closed"] = rep_ph["check2"]["obligations_closed"]
            print(json.dumps(rep_ph, indent=2), flush=True)

            if not skip_fullbank and bank_dir is not None:
                pf_r1 = bench_dir / "prefill-r1-live"
                if pf_r1.is_dir():
                    print("=== [Live Audit 5b] Full-bank control prefill-r1-live (ControlPass) ===", flush=True)
                    rep_pf, _ = audit_single_worker(
                        pf_r1,
                        bank_dir=bank_dir,
                        expected_receipt=_pin_receipt(pf_r1),
                        allow_unverified_bank_imports=True,
                        cids=[1, 33],
                        policy=ctrl_pol_pf,
                        extra_active_residency_probes=True,
                        extra_final_output_probe=True,
                        engine=eng,
                    )
                    assert rep_pf["verdict"] == VERDICT_CONTROL_PASS
                    control_results["prefill_r1_live"] = rep_pf
                    print(json.dumps(rep_pf, indent=2), flush=True)

        _check_no_v2()
        q.put(("ok", (handoff_results, control_results)))
    except BaseException:
        import traceback
        q.put(("err", traceback.format_exc()))


def _audit_provenance(args: argparse.Namespace) -> dict:
    """Capture the audit job itself and keep machine-specific paths out of the command."""
    import torch

    cmd = 'python -m accounting_protocol.tests.test_live_audit_v3 "$OUT"'
    if args.bank is not None:
        cmd += ' --bank "$BANK"'
    if args.skip_fullbank:
        cmd += " --skip-fullbank"
    if args.skip_tampers:
        cmd += " --skip-tampers"
    if args.out is not None:
        cmd += ' --out "$AUDIT_JSON"'
    return dict(
        job_id=os.environ.get("SLURM_JOB_ID") or os.environ.get("POE_JOB_ID") or f"local-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{os.getpid()}",
        command=cmd, vllm=version("vllm"), torch=str(torch.__version__),
        cuda=torch.version.cuda, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_sha256=source_sha256(),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bench_dir", type=Path, help="Directory holding handoff-{prefill,decode-c1,decode-c150} (and optional r1-live runs)")
    p.add_argument("--bank", type=Path, default=None, help="Prepared KV bank directory for full-bank prefill-r1-live / decode-r1-live control audit")
    p.add_argument("--skip-fullbank", action="store_true", help="Only audit split handoffs + policy/negative suite")
    p.add_argument("--skip-tampers", action="store_true", help="Skip policy/negative test suite")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON summary output path")
    a = p.parse_args()
    provenance = _audit_provenance(a)

    ctx = mp.get_context("spawn")
    q1 = ctx.Queue()
    p1 = ctx.Process(target=_decode_stage, args=(q1, a.bench_dir, a.bank, a.skip_fullbank, a.skip_tampers))
    p1.start()
    st1, pay1 = q1.get()
    p1.join()
    if st1 != "ok":
        raise RuntimeError(f"Decode live audit stage failed:\n{pay1}")
    de_handoffs, de_controls, policy_checks, neg_records, all_obls, device = pay1
    provenance["device"] = device

    q2 = ctx.Queue()
    p2 = ctx.Process(target=_prefill_stage, args=(q2, a.bench_dir, a.bank, a.skip_fullbank, all_obls))
    p2.start()
    st2, pay2 = q2.get()
    p2.join()
    if st2 != "ok":
        raise RuntimeError(f"Prefill live audit stage failed:\n{pay2}")
    pf_handoffs, pf_controls = pay2

    if (
        source_sha256() != provenance["source_sha256"]
        or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != provenance["script_sha256"]
    ):
        raise RuntimeError("Audit source changed during this run")
    summary = dict(
        provenance=provenance,
        suite_passed=True,
        real_handoffs=dict(
            verdict=VERDICT_ACCEPT,
            policy_note="Strict SPEC §5.4 mode with external pinned receipts, timing max_slightly_late=0, min_challenges=1 (short functional handoffs; production min_challenges thresholds are set by deployment policy).",
            **de_handoffs,
            **pf_handoffs,
        ),
        bank_controls=dict(
            verdict=VERDICT_CONTROL_PASS,
            policy_note="Prepared-bank controls use synthetic offline KV bank provenance (not a V3 producer session); IMPORT skips are reported explicitly and kept separate from SPEC Accept.",
            **de_controls,
            **pf_controls,
        ),
        policy_checks=policy_checks,
        negative_tests=neg_records,
    )
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(summary, indent=2) + "\n")

    _check_no_v2()
    print(
        f"=== ALL LIVE AUDIT TESTS PASSED (real_handoffs={VERDICT_ACCEPT}, "
        f"closed {pf_handoffs['producer_obligations_closed']}/{pf_handoffs['producer_obligations_opened']} real obligations, "
        f"bank_controls={VERDICT_CONTROL_PASS}, {len(neg_records)} stage-asserted negative tests, 0 legacy imports) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
