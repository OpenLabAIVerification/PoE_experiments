"""Accounting Protocol v3 — Live Qwen3-32B FP8 Paused-Image & Selective-Replay Audit Test Suite.

Exercises `accounting_protocol.verifier.live_audit_v3` end-to-end on real persisted Qwen3-32B FP8 runs:
  1. Two-worker real handoff (`handoff-prefill` -> `handoff-decode-c1` and `handoff-decode-c150`):
     - Full GPU setup/weight/tail/filler verification, strict witness log + receipt, compatible-worker keys,
     - Live Check 1 paused-image reconstruction + 4,224-lane GPU `response_root` + canonical `verify_check1_interval`,
     - Live Check 2 selective single-request Qwen3-32B FP8 replay + real producer IMPORT closure + greedy `lm_head`.
  2. Full-bank live prefill & decode runs (`prefill-r1-live`, `decode-r1-live`, if present under `bench_dir`):
     - Picks mid-step (`0 <= l < 64`), post-`commit_gate` (`l = 64`), and/or idle (`l = -1`) challenges,
     - Verifies full 87.97 GiB paused-image `response_root`, `verify_check1_interval`, selective Check 2, & `lm_head`.
  3. Live adversarial tamper rejections (5 distinct cheat classes rejected on real Qwen3-32B artifacts).
  4. Hard V2 import isolation assertion.

Uses one spawned process per coverage schedule (`decode` then `prefill`) so each schedule opens
one fresh Qwen3-32B FP8 `VerifierEngine` and releases 100% of GPU VRAM on exit.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.live.image_v3 import read_setup_json, save_setup_json
from accounting_protocol.verifier.live_audit_v3 import (
    LiveAuditReject,
    LoadedLiveRun,
    VerifierEngine,
    audit_single_worker,
)


def _check_no_v2() -> None:
    bad = [m for m in sys.modules if m in ("b3k", "chal", "verify", "seedfill", "vllm_obs") or "coverage_lab" in m]
    if bad:
        raise RuntimeError(f"Legacy module leakage detected in live audit: {bad}")


def _pick_diverse_cids(run_dir: Path, max_cids: int = 2) -> list[int]:
    """Select diverse challenges (preferring mid-step 0<l<L + post-commit_gate l=L or idle l=-1)."""
    lr = LoadedLiveRun(run_dir)
    pub = lr.verify_public(lr.setup.f_kv_root, lr.setup.f_pad_root)
    L = lr.setup.layout.L
    picked: list[int] = []
    mid = sorted([c for c in pub.challenges if 0 < c.l < L], key=lambda c: c.T)
    if mid:
        picked.append(mid[0].cid)
    post_or_idle = sorted([c for c in pub.challenges if c.l == L or c.l == -1], key=lambda c: (0 if c.l == L else 1, c.T))
    for c in post_or_idle:
        if c.cid not in picked and len(picked) < max_cids:
            picked.append(c.cid)
            break
    for c in pub.challenges:
        if c.cid not in picked and len(picked) < max_cids:
            picked.append(c.cid)
    return picked


def _expect_reject(label: str, fn) -> None:
    try:
        fn()
    except (LiveAuditReject, ValueError) as exc:
        print(f"[PASS] live tamper rejected ({label}): {exc}", flush=True)
        return
    raise AssertionError(f"live tamper NOT rejected: {label}")


def _run_tamper_suite(prefill_dir: Path, decode_c1_dir: Path, eng: VerifierEngine) -> None:
    """Verify 5 adversarial tamper classes are rejected on real Qwen3-32B handoff artifacts."""
    cid1 = _pick_diverse_cids(decode_c1_dir, 1)

    # 1. Corrupt 1 bit/slot in reconstructed paused GPU KV image -> Check 1 response_root MUST reject!
    def flip_paused_kv(phase: str, image=None, ch=None):
        if phase == "after_paused_rebuild":
            image.kv[0, :, 0] ^= 0x01

    _expect_reject(
        "corrupted 1-byte paused KV image -> Check 1 response_root mismatch",
        lambda: audit_single_worker(
            decode_c1_dir, producer_dir=prefill_dir,
            cids=cid1,
            intervals_per_reply=4, coupled_draws_per_reply=4, residency_draws_per_reply=2, output_draws=1,
            audit_seed=b"tamper-1", tamper_hook=flip_paused_kv, engine=eng,
        ),
    )

    with tempfile.TemporaryDirectory(prefix="v3-live-tamper-") as td_str:
        td = Path(td_str)

        # 2. Tamper committed aux (hid_dig) in step 1 -> Qwen3-32B FP8 replay mismatch!
        d2 = td / "bad_hid"
        shutil.copytree(decode_c1_dir, d2)
        s1 = dict(np.load(d2 / "steps/1.npz"))
        ni = int(s1["inject"][:, 2].sum())
        aux = s1["aux"].view(np.uint8).copy().reshape(-1, 32)
        aux[ni, 0] ^= 0xFF
        s1["aux"] = aux.view(np.dtype("V32")).reshape(-1)
        np.savez(d2 / "steps/1.npz", **s1)
        _expect_reject(
            "tampered forward hid_dig (aux) -> Qwen3-32B FP8 replay mismatch",
            lambda: audit_single_worker(
                d2, producer_dir=prefill_dir,
                cids=cid1,
                intervals_per_reply=4, coupled_draws_per_reply=4, residency_draws_per_reply=2, output_draws=1,
                audit_seed=b"tamper-2", engine=eng,
            ),
        )

        # 3. Tamper emitted token in step 1 -> lm_head greedy argmax mismatch!
        d3 = td / "bad_emit"
        shutil.copytree(decode_c1_dir, d3)
        s1 = dict(np.load(d3 / "steps/1.npz"))
        em = s1["emitted"].copy()
        em[0, 1] = (int(em[0, 1]) + 1) % 151936
        s1["emitted"] = em
        np.savez(d3 / "steps/1.npz", **s1)
        _expect_reject(
            "tampered emitted token -> lm_head greedy argmax mismatch",
            lambda: audit_single_worker(
                d3, producer_dir=prefill_dir,
                cids=cid1,
                intervals_per_reply=4, coupled_draws_per_reply=4, residency_draws_per_reply=2, output_draws=1,
                audit_seed=b"tamper-3", engine=eng,
            ),
        )

        # 4. Reuse producer's K_rec on consumer (even updating K_commit) -> compatible-worker policy rejects!
        d4 = td / "reused_krec"
        shutil.copytree(decode_c1_dir, d4)
        pkeys = (prefill_dir / "keys.bin").read_bytes()
        ckeys = bytearray((d4 / "keys.bin").read_bytes())
        ckeys[32:64] = pkeys[32:64]
        (d4 / "keys.bin").write_bytes(bytes(ckeys))
        setup4 = read_setup_json(d4 / "setup.json")
        setup4 = replace(setup4, k_commit=c3.key_commitment(bytes(ckeys[:32]), bytes(ckeys[32:64]), bytes(ckeys[64:96])))
        save_setup_json(d4 / "setup.json", setup4)
        _expect_reject(
            "reused producer K_rec on consumer -> compatible-worker key isolation",
            lambda: audit_single_worker(d4, producer_dir=prefill_dir, cids=cid1, audit_seed=b"tamper-4", engine=eng),
        )

        # 5. Tampered weight_tails_digest in profile.json -> setup profile_hash / tail digest mismatch!
        d5 = td / "bad_tails"
        shutil.copytree(decode_c1_dir, d5)
        prof5 = json.loads((d5 / "profile.json").read_text())
        orig_t = prof5["weight_tails_digest"]
        prof5["weight_tails_digest"] = ("0" if orig_t[0] != "0" else "1") + orig_t[1:]
        (d5 / "profile.json").write_text(json.dumps(prof5, sort_keys=True, separators=(",", ":")))
        _expect_reject(
            "tampered physical weight_tails_digest -> profile authentication",
            lambda: audit_single_worker(d5, producer_dir=prefill_dir, cids=cid1, audit_seed=b"tamper-5", engine=eng),
        )


def _decode_stage(q, bench_dir: Path, bank_dir: Path | None, skip_fullbank: bool, skip_tampers: bool) -> None:
    try:
        prefill_h = bench_dir / "handoff-prefill"
        decode_c1 = bench_dir / "handoff-decode-c1"
        decode_c150 = bench_dir / "handoff-decode-c150"
        plan_cfg = LoadedLiveRun(decode_c1).plan_cfg
        results: dict = {}
        all_obls: List = []

        with VerifierEngine(plan_cfg) as eng:
            print("=== [Live Audit 1/5] Consumer handoff-decode-c1 (C=1, linked to handoff-prefill) ===", flush=True)
            rep_c1, obls_c1 = audit_single_worker(
                decode_c1,
                producer_dir=prefill_h,
                cids=_pick_diverse_cids(decode_c1, 2),
                intervals_per_reply=16,
                coupled_draws_per_reply=16,
                residency_draws_per_reply=8,
                output_draws=4,
                engine=eng,
            )
            assert len(obls_c1) > 0, "expected producer obligations from handoff-decode-c1"
            results["handoff_decode_c1"] = rep_c1
            all_obls.extend(obls_c1)
            print(json.dumps(rep_c1, indent=2), flush=True)

            print("=== [Live Audit 2/5] Consumer handoff-decode-c150 (C=150, full 150-round lane Check 1) ===", flush=True)
            rep_c150, obls_c150 = audit_single_worker(
                decode_c150,
                producer_dir=prefill_h,
                cids=_pick_diverse_cids(decode_c150, 2),
                intervals_per_reply=1,  # C=150 -> 150 rounds/interval (full lane = 1,200 chunk openings!)
                coupled_draws_per_reply=16,
                residency_draws_per_reply=8,
                output_draws=4,
                engine=eng,
            )
            assert len(obls_c150) > 0, "expected producer obligations from handoff-decode-c150"
            results["handoff_decode_c150"] = rep_c150
            all_obls.extend(obls_c150)
            print(json.dumps(rep_c150, indent=2), flush=True)

            if not skip_fullbank and bank_dir is not None:
                de_r1 = bench_dir / "decode-r1-live"
                if de_r1.is_dir():
                    print("=== [Live Audit 3/5] Full-bank live decode (decode-r1-live) ===", flush=True)
                    rep_de, _ = audit_single_worker(
                        de_r1,
                        bank_dir=bank_dir,
                        cids=_pick_diverse_cids(de_r1, 2),
                        intervals_per_reply=16,
                        coupled_draws_per_reply=16,
                        residency_draws_per_reply=8,
                        output_draws=4,
                        engine=eng,
                    )
                    results["decode_r1_live"] = rep_de
                    print(json.dumps(rep_de, indent=2), flush=True)

            if not skip_tampers:
                print("=== [Live Audit 4/5] Live Qwen3-32B FP8 adversarial tamper suite (5 classes) ===", flush=True)
                _run_tamper_suite(prefill_h, decode_c1, eng)

        _check_no_v2()
        q.put(("ok", (results, all_obls)))
    except BaseException:
        import traceback
        q.put(("err", traceback.format_exc()))


def _prefill_stage(q, bench_dir: Path, bank_dir: Path | None, skip_fullbank: bool, producer_obligations: List) -> None:
    try:
        prefill_h = bench_dir / "handoff-prefill"
        plan_cfg = LoadedLiveRun(prefill_h).plan_cfg
        results: dict = {}

        # Deduplicate producer obligations across C=1 and C=150 consumers
        dedup = {}
        for obl in producer_obligations:
            dedup[(obl.producer_session_id, obl.producer_step, obl.producer_slot)] = obl
        obls = list(dedup.values())

        with VerifierEngine(plan_cfg) as eng:
            print(
                f"=== [Live Audit 5a/5] Producer handoff-prefill + closing {len(obls)} real IMPORT obligations ===",
                flush=True,
            )
            rep_ph, _ = audit_single_worker(
                prefill_h,
                cids=_pick_diverse_cids(prefill_h, 2),
                intervals_per_reply=16,
                coupled_draws_per_reply=16,
                residency_draws_per_reply=8,
                output_draws=4,
                producer_obligations_to_close=obls,
                engine=eng,
            )
            assert rep_ph["check2"]["obligations_closed"] == len(obls) and len(obls) > 0
            results["handoff_prefill"] = rep_ph
            results["producer_obligations_closed"] = len(obls)
            print(json.dumps(rep_ph, indent=2), flush=True)

            if not skip_fullbank and bank_dir is not None:
                pf_r1 = bench_dir / "prefill-r1-live"
                if pf_r1.is_dir():
                    print("=== [Live Audit 5b/5] Full-bank live prefill (prefill-r1-live) ===", flush=True)
                    rep_pf, _ = audit_single_worker(
                        pf_r1,
                        bank_dir=bank_dir,
                        cids=_pick_diverse_cids(pf_r1, 2),
                        intervals_per_reply=16,
                        coupled_draws_per_reply=16,
                        residency_draws_per_reply=8,
                        output_draws=4,
                        engine=eng,
                    )
                    results["prefill_r1_live"] = rep_pf
                    print(json.dumps(rep_pf, indent=2), flush=True)

        _check_no_v2()
        q.put(("ok", results))
    except BaseException:
        import traceback
        q.put(("err", traceback.format_exc()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bench_dir", type=Path, help="Directory holding handoff-{prefill,decode-c1,decode-c150} (and optional r1-live runs)")
    p.add_argument("--bank", type=Path, default=None, help="Prepared KV bank directory for full-bank prefill-r1-live / decode-r1-live audit")
    p.add_argument("--skip-fullbank", action="store_true", help="Only audit split handoffs + tamper suite")
    p.add_argument("--skip-tampers", action="store_true", help="Skip adversarial tamper tests")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON summary output path")
    a = p.parse_args()

    ctx = mp.get_context("spawn")
    q1 = ctx.Queue()
    p1 = ctx.Process(target=_decode_stage, args=(q1, a.bench_dir, a.bank, a.skip_fullbank, a.skip_tampers))
    p1.start()
    st1, pay1 = q1.get()
    p1.join()
    if st1 != "ok":
        raise RuntimeError(f"Decode live audit stage failed:\n{pay1}")
    decode_res, all_obls = pay1

    q2 = ctx.Queue()
    p2 = ctx.Process(target=_prefill_stage, args=(q2, a.bench_dir, a.bank, a.skip_fullbank, all_obls))
    p2.start()
    st2, pay2 = q2.get()
    p2.join()
    if st2 != "ok":
        raise RuntimeError(f"Prefill live audit stage failed:\n{pay2}")
    prefill_res = pay2

    summary = dict(verdict="Accept", **decode_res, **prefill_res)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(summary, indent=2) + "\n")

    _check_no_v2()
    print(
        f"=== ALL LIVE PAUSED-IMAGE & SELECTIVE-REPLAY AUDIT TESTS PASSED "
        f"(closed {prefill_res['producer_obligations_closed']} real producer obligations, 0 V2 imports) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
