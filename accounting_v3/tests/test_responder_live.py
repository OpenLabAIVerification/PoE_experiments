"""Live GPU test of ResponderV3 + WitnessLinkV3 + UVA pause gates verified directly by V3 verifier."""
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


def test_responder_live_with_pauses() -> None:
    L, n_slots, slot_bytes, G = 64, 128, 2048, 4
    # 1 page w (2 MiB), 8 pages kv (16 MiB: 64*128*2048), 3 pages pad (6 MiB) -> 12 pages divisible by G=4
    lay = lay3.ChallengedLayout(w_pages=1, kv_pages=8, pad_pages=3, L=L, n_slots=n_slots, slot_bytes=slot_bytes, G=G)
    nlanes, S, C = 64, 10, 1
    k_w, k_rec, k_resp = secrets.token_bytes(32), secrets.token_bytes(32), secrets.token_bytes(32)
    filler_seed = secrets.token_bytes(32)
    sid = blake3.blake3(b"live-responder-test").digest()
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
    print("[PASS] ResponderV3 host BLAKE3 + CUDA-graph self_test bit-exact with LaneChallengeV3")

    # Build real step 1: 96 resets (2 reset chunks of 64), 48 imports (2 pull chunks of 32), 4 local writes
    reset_slots = tuple(range(0, 96))
    import_slots = tuple(range(96, 128))[:32]  # 32 imports = 1 pull chunk? Let's use 64 resets, 48 imports, 4 writes!
    reset_slots = tuple(range(0, 64))
    import_slots = tuple(range(64, 112))  # 48 imports -> pull gates 1 (32 done), 2 (48 done)
    write_slots = (112, 113, 114, 115)
    plan1 = lay3.StepPlan(reset_slots=reset_slots, incoming_slots=import_slots, written_slots=write_slots)
    s1 = plan1.commitment()

    # Precompute target KV slot payloads for imports & writes
    lam0_lvls = c3.merkle_levels_from_leaves([c3.ZERO32] * n_slots)
    lam0 = lam0_lvls[-1][0]
    led1 = [c3.ZERO32] * n_slots
    slot_writes1 = {}
    imp_rows, loc_rows = [], []
    slot_tensors = {}
    for idx, s in enumerate(import_slots):
        raw = secrets.token_bytes(L * slot_bytes)
        slot_tensors[s] = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy().reshape(L, slot_bytes)).to("cuda")
        kvd = c3.kv_slot_digest(raw)
        pref = secrets.token_bytes(32)
        hdr = c3.pack_kv_header(c3.ORIGIN_IMPORT, 1, s, idx, 100 + idx, idx, 500 + idx, 1)
        rec = c3.kv_record(k_rec, kvd, pref, hdr)
        led1[s] = rec
        slot_writes1[s] = ph3.SlotWriteRecord(1, s, c3.ORIGIN_IMPORT, rec, kvd, pref, hdr, raw)
        imp_rows.append(c3.StepImportRow(idx, s, 100 + idx, pref, rec))
    for idx, s in enumerate(write_slots):
        raw = secrets.token_bytes(L * slot_bytes)
        slot_tensors[s] = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy().reshape(L, slot_bytes)).to("cuda")
        kvd = c3.kv_slot_digest(raw)
        hd = secrets.token_bytes(32)
        hdr = c3.pack_kv_header(c3.ORIGIN_LOCAL_FWD, 1, s, idx, 900, idx, 700 + idx, 1)
        rec = c3.kv_record(k_rec, kvd, hd, hdr)
        led1[s] = rec
        slot_writes1[s] = ph3.SlotWriteRecord(1, s, c3.ORIGIN_LOCAL_FWD, rec, kvd, hd, hdr, raw)
        loc_rows.append(c3.StepLocalRow(idx, 900, idx, 700 + idx, c3.prefix_hash([700 + idx]), 1, s, rec))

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
        # High challenge rate (40 Hz) so we hit idle, reset, import, mid-forward, commit, and post-commit!
        link = WitnessLinkV3(log_path, lam0, setup.setup_hash(), rate_hz=40.0, start_delay_ns=5_000_000)
        rsp.start(link.socket.fileno())
        try:
            # 1. Idle window (T=0, l=-1)
            time.sleep(0.06)

            # 2. Announce step 1 & execute gated resets -> gated imports -> gated 64-layer forward -> commit gate -> commit
            rsp.announce(1, s1, n_reset=len(reset_slots), n_import=len(import_slots), ingress_chunk=s3.PULL_ROWS)

            # Reset chunk (64 slots) + pause gate
            f3.reset_kv_slots_gpu(kv_gpu, torch.tensor(reset_slots, dtype=torch.int32, device="cuda"),
                                  filler_seed, nslots=n_slots, slot_bytes=slot_bytes, L=L)
            gate_v3.gate(ctl.data_ptr(), s3.RESET_BASE + 1)
            torch.cuda.synchronize()
            time.sleep(0.04)

            # Import chunk 1 (32 slots) + pause gate 1
            for s in import_slots[:32]:
                kv_gpu[:, s, :] = slot_tensors[s]
            gate_v3.gate(ctl.data_ptr(), 1)
            torch.cuda.synchronize()
            time.sleep(0.04)

            # Import chunk 2 (remaining 16 slots) + pause gate 2
            for s in import_slots[32:]:
                kv_gpu[:, s, :] = slot_tensors[s]
            gate_v3.gate(ctl.data_ptr(), 2)
            torch.cuda.synchronize()
            time.sleep(0.04)

            # Forward layers 0..63 with a pause gate after every layer's KV write
            for layer_i in range(L):
                for s in write_slots:
                    kv_gpu[layer_i, s, :] = slot_tensors[s][layer_i]
                gate_v3.gate(ctl.data_ptr(), 1000 * (layer_i + 1) + 800)
                if layer_i in (15, 31, 47):
                    torch.cuda.synchronize()
                    time.sleep(0.03)

            # Commit gate + commit
            rsp.commit_gate(1)
            torch.cuda.synchronize()
            rsp.commit(1, lam1, len(write_slots), m1, r1)

            # 3. Post-commit idle window (T=1, l=-1)
            time.sleep(0.06)
        finally:
            rsp.stop()
            link.close()

        rsp.check()
        stages = rsp.stages()
        stats = rsp.stats()
        rsp.reset()

        # Parse sealed witness log & verify ALL public log checks!
        wlog = read_witness_log(log_path, setup)
        timing = log3.TimingPolicy(d1_ns=25_000_000, d2_ns=50_000_000, hard_close_ns=200_000_000, max_slightly_late=10, max_very_late=5)
        pub_res = log3.verify_public_log(wlog, timing, expected_f_kv=setup.f_kv_root, expected_f_pad=setup.f_pad_root, step_plans={1: plan1})
        assert pub_res.ok, f"live witness log failed public verification: {pub_res.errors}"
        assert len(pub_res.challenges) >= 4, f"too few live challenges: {len(pub_res.challenges)}"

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
            kv_gpu.copy_(torch.from_numpy(img).to("cuda"))
            rebuilt_root = chal.answer(ch.eff_nonce)
            torch.cuda.synchronize()
            assert rebuilt_root == ch.response_root, (
                f"LIVE reply cid={ch.cid} (T={ch.T}, l={ch.l}, r={ch.r_done}, i={ch.i_done}) root mismatch!"
            )
            reply_ck[ch.cid] = chal.ck.cpu().numpy().view(np.uint8).tobytes()

        arch = ph3.SessionProverArchive(
            setup=setup, k_w=k_w, k_rec=k_rec, k_resp=k_resp,
            w_bytes=w_bytes, f_kv_bytes=f_kv_bytes, f_pad_bytes=f_pad_bytes,
            w_levels=w_lvls, f_kv_levels=f_kv_lvls, f_pad_levels=f_pad_lvls,
            lam0_levels=lam0_lvls, steps={1: step_arch1}, reply_ck_bytes=reply_ck,
        )
        vp1 = lay3.validate_step_plan(plan1, s1, len(write_slots), n_slots)
        for ch in pub_res.challenges:
            for lane in (0, 1, 2, 3):
                pub_c1 = ck1.Check1PublicInputs(
                    setup=setup, nonce=ch.nonce, eff_nonce=ch.eff_nonce,
                    obs_id=ch.cid, T=ch.T, l=ch.l, r_done=ch.r_done, i_done=ch.i_done,
                    lam_T=ch.lam_T, lam_T1=ch.lam_T1, s_T1=ch.s_T1, n_T1=ch.n_T1,
                    response_root=ch.response_root, lane=lane, ck_idx=lane % S,
                    draw_targets=(ck1.DrawTarget(1, 0, 0), ck1.DrawTarget(2, 0, 7)),
                )
                wit_c1 = arch.build_check1_witness(pub_c1, ch.cid)
                ok1, why1 = ck1.verify_check1_interval(pub_c1, wit_c1, validated_plan=vp1 if ch.l >= 0 else None)
                assert ok1, f"Check 1 failed on live reply cid={ch.cid} lane={lane}: {why1}"

        lats_ms = [ch.latency_ns / 1e6 for ch in pub_res.challenges]
        progs = [(ch.T, ch.l, ch.r_done, ch.i_done) for ch in pub_res.challenges]
        print(
            f"[PASS] Live ResponderV3 + WitnessLinkV3: {len(pub_res.challenges)} live replies verified "
            f"(median {np.median(lats_ms):.2f} ms, max {max(lats_ms):.2f} ms), "
            f"progresses={sorted(set(progs))}, stats={stats}"
        )


if __name__ == "__main__":
    test_responder_live_with_pauses()
