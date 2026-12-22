"""Live GPU test of ResponderV3 + WitnessLinkV3 (readiness, ordered drain, BOTH sides of commit_gate, C=1 and C=S)."""
from __future__ import annotations

import secrets
import sys
import tempfile
import time
from pathlib import Path

import blake3
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from accounting_v3.core import crypto_v3 as c3
from accounting_v3.core import filler_v3 as f3
from accounting_v3.core import lane_v3 as l3
from accounting_v3.kernels import gate_v3
from accounting_v3.kernels import schedule_v3 as s3
from accounting_v3.live.responder_v3 import ResponderV3, host_eff_nonce
from accounting_v3.verifier import check1_v3 as ck1
from accounting_v3.verifier import layout_v3 as lay3
from accounting_v3.verifier import log_v3 as log3
from accounting_v3.verifier import prover_helpers_v3 as ph3
from accounting_v3.witness.witness_v3 import WitnessLinkV3, read_witness_log


def _run_responder_scenario(C: int) -> None:
    L, n_slots, slot_bytes, G = 64, 128, 2048, 4
    lay = lay3.ChallengedLayout(w_pages=1, kv_pages=8, pad_pages=3, L=L, n_slots=n_slots, slot_bytes=slot_bytes, G=G)
    nlanes, S = 64, 10
    k_w, k_rec, k_resp = secrets.token_bytes(32), secrets.token_bytes(32), secrets.token_bytes(32)
    filler_seed = secrets.token_bytes(32)
    sid = blake3.blake3(f"live-responder-test-C{C}".encode()).digest()
    prof_h = blake3.blake3(b"live-responder-profile").digest()

    w_gpu = torch.randint(0, 256, (lay.w_pages * c3.PAGE_BYTES,), dtype=torch.uint8, device="cuda")
    kv_gpu = torch.empty((L, n_slots, slot_bytes), dtype=torch.uint8, device="cuda")
    pad_gpu = torch.empty(lay.pad_pages * c3.PAGE_BYTES, dtype=torch.uint8, device="cuda")
    f3.fill_kv_gpu(kv_gpu, filler_seed, slot_bytes=slot_bytes, L=L)
    f3.fill_pad_gpu(pad_gpu, filler_seed)
    torch.cuda.synchronize()

    w_bytes = w_gpu.cpu().numpy().tobytes()
    f_kv_bytes = kv_gpu.cpu().numpy().tobytes()
    f_pad_bytes = pad_gpu.cpu().numpy().tobytes()
    w_lvls = l3.gpu_merkle_levels_bytes(w_bytes, leaf_key=k_w)
    f_kv_lvls = l3.gpu_merkle_levels_bytes(f_kv_bytes, leaf_key=None)
    f_pad_lvls = l3.gpu_merkle_levels_bytes(f_pad_bytes, leaf_key=None)

    setup = lay3.SetupRecord(
        session_id=sid, role="unified", profile_hash=prof_h, layout=lay,
        gpu_total_bytes=lay.challenged_bytes + (4 << 20),
        profile_expected_remainder=4 << 20, remainder_tolerance=1 << 20,
        nlanes=nlanes, S=S, C=C,
        k_commit=c3.key_commitment(k_w, k_rec, k_resp),
        filler_seed=filler_seed,
        w_root=w_lvls[-1][0], f_kv_root=f_kv_lvls[-1][0], f_pad_root=f_pad_lvls[-1][0],
    )
    pt = torch.tensor(
        [w_gpu.data_ptr() + p * c3.PAGE_BYTES for p in range(lay.w_pages)]
        + [kv_gpu.data_ptr() + p * c3.PAGE_BYTES for p in range(lay.kv_pages)]
        + [pad_gpu.data_ptr() + p * c3.PAGE_BYTES for p in range(lay.pad_pages)],
        dtype=torch.int64, device="cuda",
    )

    ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
    chal = l3.LaneChallengeV3(pt, G=G, nlanes=nlanes, S=S, C=C, k_resp=k_resp)
    rsp = ResponderV3(ctl.data_ptr(), chal, L=L)
    rsp.self_test()

    reset_slots = tuple(range(0, 64))
    import_slots = tuple(range(64, 112))  # 48 imports -> pull gates 1 (32 done), 2 (48 done)
    write_slots = (112, 113, 114, 115)
    plan1 = lay3.StepPlan(reset_slots=reset_slots, incoming_slots=import_slots, written_slots=write_slots)
    s1 = plan1.commitment()

    lam0_lvls = c3.merkle_levels_from_leaves([c3.ZERO32] * n_slots)
    lam0 = lam0_lvls[-1][0]
    led1 = [c3.ZERO32] * n_slots
    slot_writes1 = {}
    imp_rows, loc_rows = [], []
    slot_tensors = {}
    uid_imp = (1 << 63) | 100
    uid_loc = (1 << 63) | 900
    for idx, s in enumerate(import_slots):
        raw = secrets.token_bytes(L * slot_bytes)
        slot_tensors[s] = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy().reshape(L, slot_bytes)).to("cuda")
        kvd = c3.kv_slot_digest(raw)
        pref = secrets.token_bytes(32)
        hdr = c3.pack_kv_header(c3.ORIGIN_IMPORT, 1, s, idx, uid_imp, idx, 500 + idx, 1)
        rec = c3.kv_record(k_rec, kvd, pref, hdr)
        led1[s] = rec
        slot_writes1[s] = ph3.SlotWriteRecord(1, s, c3.ORIGIN_IMPORT, rec, kvd, pref, hdr, raw)
        imp_rows.append(c3.StepImportRow(idx, s, uid_imp, pref, rec))
    for idx, s in enumerate(write_slots):
        raw = secrets.token_bytes(L * slot_bytes)
        slot_tensors[s] = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy().reshape(L, slot_bytes)).to("cuda")
        kvd = c3.kv_slot_digest(raw)
        hd = secrets.token_bytes(32)
        hdr = c3.pack_kv_header(c3.ORIGIN_LOCAL_FWD, 1, s, idx, uid_loc, idx, 700 + idx, 1)
        rec = c3.kv_record(k_rec, kvd, hd, hdr)
        led1[s] = rec
        slot_writes1[s] = ph3.SlotWriteRecord(1, s, c3.ORIGIN_LOCAL_FWD, rec, kvd, hd, hdr, raw)
        loc_rows.append(c3.StepLocalRow(idx, uid_loc, idx, 700 + idx, c3.prefix_hash([700 + idx]), 1, s, rec))

    meta1 = c3.StepCompletionMeta(sid, 1, prof_h, s1, 1, len(reset_slots), len(import_slots), len(write_slots),
                                  tuple(loc_rows), tuple(imp_rows), ())
    m1, rr1, ir1, or1, rlv1, ilv1, olv1 = meta1.build_trees()
    led_lvls1 = c3.merkle_levels_from_leaves(led1)
    lam1 = led_lvls1[-1][0]
    r0 = c3.chain_init(setup.setup_hash(), lam0)
    r1 = c3.chain_step(r0, 1, len(write_slots), lam1, m1, s_t=s1)
    step_arch1 = ph3.StepArchive(1, plan1, meta1, led1, led_lvls1, slot_writes1, dict(slot_writes1),
                                 rr1, ir1, or1, rlv1, ilv1, olv1)

    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "witness_v3.log"
        # Exercise idle, reset, import, mid-forward, POST-commit_gate l=L (non-blocking!), post-commit idle, and ordered b'E' drain!
        link = WitnessLinkV3(log_path, lam0, setup.setup_hash(), rate_hz=45.0, start_delay_ns=5_000_000)
        link.start(rsp)
        try:
            # 1. Idle window (T=0, l=-1)
            time.sleep(0.05)

            # 2. Announce step 1 & execute gated resets -> gated imports -> gated 64-layer forward
            rsp.announce(1, s1, n_reset=len(reset_slots), n_import=len(import_slots), ingress_chunk=s3.PULL_ROWS)

            f3.reset_kv_slots_gpu(kv_gpu, torch.tensor(reset_slots, dtype=torch.int32, device="cuda"),
                                  filler_seed, nslots=n_slots, slot_bytes=slot_bytes, L=L)
            gate_v3.gate(ctl.data_ptr(), s3.RESET_BASE + 1)
            torch.cuda.synchronize()
            time.sleep(0.03)

            for s in import_slots[:32]:
                kv_gpu[:, s, :] = slot_tensors[s]
            gate_v3.gate(ctl.data_ptr(), 1)
            torch.cuda.synchronize()
            time.sleep(0.03)

            for s in import_slots[32:]:
                kv_gpu[:, s, :] = slot_tensors[s]
            gate_v3.gate(ctl.data_ptr(), 2)
            torch.cuda.synchronize()
            time.sleep(0.03)

            for layer_i in range(L):
                for s in write_slots:
                    kv_gpu[layer_i, s, :] = slot_tensors[s][layer_i]
                gate_v3.gate(ctl.data_ptr(), 1000 * (layer_i + 1) + 800)
                if layer_i in (15, 31, 47):
                    torch.cuda.synchronize()
                    time.sleep(0.03)

            # 3. Enqueue commit_gate BEFORE simulated sampling/CPU M_t window (Round 08):
            #    Hold commit until >=1 challenge lands in the post-commit_gate l=L window (bounded so no flake under memcheck).
            rsp.commit_gate(1)
            torch.cuda.synchronize()
            t_wait = time.monotonic()
            while rsp.stats()["replies_after_commit"] < 1 and (time.monotonic() - t_wait) < 1.5:
                time.sleep(0.01)

            rsp.commit(1, lam1, len(write_slots), m1, r1)

            # 4. Post-commit idle window (T=1, l=-1)
            time.sleep(0.05)

            # 5. Ordered b'E' via responder mutex + drain + external receipt
            receipt = link.finish(rsp)
        finally:
            rsp.stop()
            link.close()

        rsp.check()
        stats = rsp.stats()
        rsp.reset()

        assert stats["replies_after_commit"] >= 1, f"expected >=1 post-commit_gate l=L reply, got {stats}"
        assert (Path(td) / "witness.receipt").read_bytes() == receipt

        wlog = read_witness_log(log_path, setup)
        timing = log3.TimingPolicy(d1_ns=25_000_000, d2_ns=50_000_000, hard_close_ns=200_000_000, max_slightly_late=10, max_very_late=5)
        pub_res = log3.verify_public_log(
            wlog, timing,
            expected_f_kv=setup.f_kv_root, expected_f_pad=setup.f_pad_root,
            step_plans={1: plan1}, expected_receipt=receipt, strict_single_socket=True,
        )
        assert pub_res.ok, f"live witness log failed public verification: {pub_res.errors}"
        assert any(ch.T == 0 and ch.l == L for ch in pub_res.challenges), "expected post-commit_gate (T=0, l=L) reply!"

        # Reconstruct EVERY live reply's paused image offline and verify Check 1!
        f_kv_arr = np.frombuffer(f_kv_bytes, dtype=np.uint8).reshape(L, n_slots, slot_bytes)
        kv_step1_arr = f_kv_arr.copy()
        for s, sw in slot_writes1.items():
            kv_step1_arr[:, s, :] = np.frombuffer(sw.kv_slot_bytes, dtype=np.uint8).reshape(L, slot_bytes)

        reply_ck = {}
        for ch in pub_res.challenges:
            if ch.T == 1:
                img = kv_step1_arr
            elif ch.l == -1:
                img = f_kv_arr
            else:
                img = f_kv_arr.copy()
                for s in plan1.incoming_slots[:ch.i_done]:
                    img[:, s, :] = np.frombuffer(slot_writes1[s].kv_slot_bytes, dtype=np.uint8).reshape(L, slot_bytes)
                if ch.l > 0:
                    for s in plan1.written_slots:
                        img[:ch.l, s, :] = np.frombuffer(slot_writes1[s].kv_slot_bytes, dtype=np.uint8).reshape(L, slot_bytes)[:ch.l, :]
            kv_gpu.copy_(torch.from_numpy(img.copy()).to("cuda"))
            rebuilt_root = chal.answer(ch.eff_nonce)
            torch.cuda.synchronize()
            assert rebuilt_root == ch.response_root, (
                f"LIVE reply C={C} cid={ch.cid} (T={ch.T}, l={ch.l}, r={ch.r_done}, i={ch.i_done}) root mismatch!"
            )
            reply_ck[ch.cid] = chal.ck.cpu().numpy().view(np.uint8).tobytes()

        arch = ph3.SessionProverArchive(
            setup=setup, k_w=k_w, k_rec=k_rec, k_resp=k_resp,
            w_bytes=w_bytes, f_kv_bytes=f_kv_bytes, f_pad_bytes=f_pad_bytes,
            w_levels=w_lvls, f_kv_levels=f_kv_lvls, f_pad_levels=f_pad_lvls,
            lam0_levels=lam0_lvls, steps={1: step_arch1}, reply_ck_bytes=reply_ck,
        )
        vp1 = lay3.validate_step_plan(plan1, s1, len(write_slots), n_slots)
        nck = S // C
        for ch in pub_res.challenges:
            for lane in (0, 1, 2, 3):
                pub_c1 = ck1.Check1PublicInputs(
                    setup=setup, nonce=ch.nonce, eff_nonce=ch.eff_nonce,
                    obs_id=ch.cid, T=ch.T, l=ch.l, r_done=ch.r_done, i_done=ch.i_done,
                    lam_T=ch.lam_T, lam_T1=ch.lam_T1, s_T1=ch.s_T1, n_T1=ch.n_T1,
                    response_root=ch.response_root, lane=lane, ck_idx=lane % nck,
                    draw_targets=(ck1.DrawTarget(1, 0, 0), ck1.DrawTarget(2, C - 1, 7)),
                )
                wit_c1 = arch.build_check1_witness(pub_c1, ch.cid)
                ok1, why1 = ck1.verify_check1_interval(pub_c1, wit_c1, validated_plan=vp1 if ch.l >= 0 else None)
                assert ok1, f"Check 1 failed on C={C} live reply cid={ch.cid} lane={lane}: {why1}"

        lats_ms = [ch.latency_ns / 1e6 for ch in pub_res.challenges]
        progs = [(ch.T, ch.l, ch.r_done, ch.i_done) for ch in pub_res.challenges]
        print(
            f"[PASS] Live ResponderV3 (C={C}): {len(pub_res.challenges)} live replies verified "
            f"(median {np.median(lats_ms):.2f} ms, max {max(lats_ms):.2f} ms, post_commit_l=L={stats['replies_after_commit']}), "
            f"progresses={sorted(set(progs))}"
        )


def test_responder_live_with_pauses() -> None:
    _run_responder_scenario(C=1)   # Reference interval-test default
    _run_responder_scenario(C=10)  # Named whole-lane profile (C = S)


if __name__ == "__main__":
    test_responder_live_with_pauses()
