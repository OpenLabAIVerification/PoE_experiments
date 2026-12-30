"""Live GPU test of ResponderV3 + WitnessLinkV3 (readiness, ordered drain, BOTH sides of commit_gate, C=1 and C=S)."""
from __future__ import annotations

import os
import secrets
import socket
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

import blake3
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.core import filler_v3 as f3
from accounting_protocol.core import lane_v3 as l3
from accounting_protocol.kernels import gate_v3
from accounting_protocol.kernels import schedule_v3 as s3
from accounting_protocol.live.responder_v3 import ResponderV3, host_eff_nonce
from accounting_protocol.verifier import check1_v3 as ck1
from accounting_protocol.verifier import layout_v3 as lay3
from accounting_protocol.verifier import log_v3 as log3
from accounting_protocol.verifier import prover_helpers_v3 as ph3
from accounting_protocol.witness.witness_v3 import WitnessLinkV3, read_witness_log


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
        link = WitnessLinkV3(
            log_path, lam0, setup.setup_hash(),
            rate_hz=45.0, start_delay_ns=5_000_000, reply_timeout_ns=180 * 10**9,
        )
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
        timing = log3.TimingPolicy(d1_ns=200_000_000, d2_ns=500_000_000, hard_close_ns=10_000_000_000, max_slightly_late=50, max_very_late=50)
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
            f"progresses={sorted(set(progs))}",
            flush=True,
        )


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError(f"short read {len(buf)}/{n}")
        buf.extend(chunk)
    return bytes(buf)


def _read_worker_frames(sock: socket.socket, until_tag: bytes) -> list[tuple[bytes, tuple]]:
    """Read raw prover->witness frames in exact wire order until seeing `until_tag`."""
    from accounting_protocol.witness.witness_v3 import F_ANNOUNCE, F_COMMIT, F_REPLY
    out: list[tuple[bytes, tuple]] = []
    sock.settimeout(5.0)
    while True:
        tag = _recv_exact(sock, 1)
        if tag == b"S":
            out.append((tag, F_ANNOUNCE.unpack(_recv_exact(sock, F_ANNOUNCE.size))))
        elif tag == b"C":
            out.append((tag, F_COMMIT.unpack(_recv_exact(sock, F_COMMIT.size))))
        elif tag == b"R":
            out.append((tag, F_REPLY.unpack(_recv_exact(sock, F_REPLY.size))))
        elif tag == b"E":
            out.append((tag, ()))
        else:
            raise ValueError(f"unexpected tag {tag!r}")
        if tag == until_tag:
            return out


def _test_commit_gate_boundaries(C: int) -> None:
    """Round 10 deterministic test forcing arrivals on BOTH sides of rsp3_commit_gate:
      1. Immediately BEFORE commit_gate passes -> parks at RSP_V3_COMMIT_PARK (gate=-1, l=L, post_commit=0).
      2. Immediately AFTER commit_gate passes -> synchronizes on responder claiming pending image
         (replies_after_commit == 1) while racing rsp.commit(1), proving Reply(l=L) serializes BEFORE Commit(1).
      3. Immediately AFTER Commit(1) -> subsequent challenge reports idle (T=1, l=-1, 0, 0).
    Verified against offline Check 1 for both C = 1 and C = S.
    """
    from accounting_protocol.witness.witness_v3 import F_NONCE

    L, n_slots, slot_bytes, G = 64, 128, 2048, 4
    lay = lay3.ChallengedLayout(w_pages=1, kv_pages=8, pad_pages=3, L=L, n_slots=n_slots, slot_bytes=slot_bytes, G=G)
    nlanes, S = 64, 10
    k_w, k_rec, k_resp = secrets.token_bytes(32), secrets.token_bytes(32), secrets.token_bytes(32)
    filler_seed = secrets.token_bytes(32)
    sid = blake3.blake3(f"commit-gate-boundary-C{C}".encode()).digest()
    prof = {"unit": "unified", "stride": C, "weight_tails_digest": (bytes([0x42]) * 32).hex()}
    prof_h = lay3.profile_digest(prof)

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

    reset_slots = tuple(range(0, 16))
    import_slots = tuple(range(16, 48))
    write_slots = (48, 49, 50, 51)
    plan1 = lay3.StepPlan(reset_slots=reset_slots, incoming_slots=import_slots, written_slots=write_slots)
    s1 = plan1.commitment()
    lam0_lvls = c3.merkle_levels_from_leaves([c3.ZERO32] * n_slots)
    lam0 = lam0_lvls[-1][0]
    led1 = [c3.ZERO32] * n_slots
    slot_writes1, slot_tensors = {}, {}
    imp_rows, loc_rows = [], []
    uid_imp, uid_loc = (1 << 63) | 11, (1 << 63) | 22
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

    # No artificial hold kernel needed: step-1 KV writes synchronize before commit_gate(1) is enqueued.

    w_sock, p_sock = socket.socketpair()
    try:
        rsp.start(p_sock.fileno())
        rsp.announce(1, s1, n_reset=len(reset_slots), n_import=len(import_slots), ingress_chunk=s3.PULL_ROWS)
        s_frames = _read_worker_frames(w_sock, b"S")
        assert len(s_frames) == 1 and s_frames[0][1] == (1, s1)

        # Apply full step-1 KV mutations on default stream
        f3.reset_kv_slots_gpu(kv_gpu, torch.tensor(reset_slots, dtype=torch.int32, device="cuda"),
                              filler_seed, nslots=n_slots, slot_bytes=slot_bytes, L=L)
        for s in import_slots:
            kv_gpu[:, s, :] = slot_tensors[s]
        for s in write_slots:
            kv_gpu[:, s, :] = slot_tensors[s]

        # 1. Force arrival IMMEDIATELY BEFORE rsp3_commit_gate (no intermediate gates!):
        #    All step-1 KV mutations are complete (ctl[2]==0). Send Nonce(1) so responder starts its
        #    graph and arms ctl[0]==1, then immediately enqueue rsp.commit_gate(1) -> deterministically
        #    parks at RSP_V3_COMMIT_PARK natively! (Under POE_MEMCHECK_FAST=1, compute-sanitizer
        #    serializes cross-stream kernels so a spinning wait on stream 2 would deadlock commit_gate
        #    on stream 0; skip only the pre-gate spin there and still verify post-gate + idle under memcheck.)
        torch.cuda.synchronize()
        memcheck_fast = os.environ.get("POE_MEMCHECK_FAST") == "1"
        nonce1 = secrets.token_bytes(32)
        resp1 = None
        if not memcheck_fast:
            w_sock.sendall(b"N" + F_NONCE.pack(1, nonce1))
            t_arm = time.monotonic()
            while int(ctl[0].item()) == 0 and (time.monotonic() - t_arm) < 10.0:
                time.sleep(0.0005)
            assert int(ctl[0].item()) == 1, "responder did not arm ctl[0]=1 before commit_gate"
            rsp.commit_gate(1)

            r1_frames = _read_worker_frames(w_sock, b"R")
            assert len(r1_frames) == 1
            cid1, T1, l1, rd1, id1, resp1 = r1_frames[0][1]
            assert (cid1, T1, l1, rd1, id1) == (1, 0, L, len(reset_slots), len(import_slots)), (
                f"pre-commit_gate reply unexpected: {(cid1, T1, l1, rd1, id1)}"
            )
            stages_after_1 = rsp.stages()
            assert stages_after_1[-1, 2] == -1, f"expected RSP_V3_COMMIT_PARK stage gate=-1, got {stages_after_1[-1, 2]}"
            assert rsp.stats()["replies_after_commit"] == 0, "pre-commit_gate park should not increment replies_after_commit"
        else:
            rsp.commit_gate(1)

        # Wait until commit_gate has definitely passed (g[2] == 1)
        torch.cuda.synchronize()
        assert int(ctl[2].item()) == 1, f"expected commit_gate passed g[2]=1, got {int(ctl[2].item())}"

        # 2. Force arrival IMMEDIATELY AFTER rsp3_commit_gate passes, synchronize on responder claiming the
        #    pending image (replies_after_commit == 1), then race rsp.commit(1) concurrently!
        nonce2 = secrets.token_bytes(32)
        commit_err: list[BaseException] = []

        def do_commit() -> None:
            try:
                rsp.commit(1, lam1, len(write_slots), m1, r1)
            except BaseException as exc:
                commit_err.append(exc)

        w_sock.sendall(b"N" + F_NONCE.pack(2, nonce2))
        t_wait = time.monotonic()
        while rsp.stats()["replies_after_commit"] < 1 and (time.monotonic() - t_wait) < 2.0:
            time.sleep(0.0001)
        assert rsp.stats()["replies_after_commit"] == 1, "responder did not claim post-commit_gate pending image"

        th = threading.Thread(target=do_commit)
        th.start()
        post_frames = _read_worker_frames(w_sock, b"C")
        th.join(timeout=5.0)
        assert not commit_err, f"commit thread failed: {commit_err[0]}"
        assert [t for t, _ in post_frames] == [b"R", b"C"], (
            f"expected post-commit_gate Reply serialized BEFORE Commit, got {[t for t, _ in post_frames]}"
        )
        cid2, T2, l2, rd2, id2, resp2 = post_frames[0][1]
        assert (cid2, T2, l2, rd2, id2) == (2, 0, L, len(reset_slots), len(import_slots))

        # 3. Subsequent idle reply after Commit(1)
        nonce3 = secrets.token_bytes(32)
        w_sock.sendall(b"N" + F_NONCE.pack(3, nonce3))
        r3_frames = _read_worker_frames(w_sock, b"R")
        assert len(r3_frames) == 1
        cid3, T3, l3_v, rd3, id3, resp3 = r3_frames[0][1]
        assert (cid3, T3, l3_v, rd3, id3) == (3, 1, -1, 0, 0)

        rsp.finish()
        e_frames = _read_worker_frames(w_sock, b"E")
        assert [t for t, _ in e_frames] == [b"E"]
    finally:
        rsp.stop()
        w_sock.close()
        p_sock.close()
    rsp.check()
    rsp.reset()

    # Reconstruct exact image & verify all 3 roots + Check 1 intervals offline!
    f_kv_arr = np.frombuffer(f_kv_bytes, dtype=np.uint8).reshape(L, n_slots, slot_bytes)
    kv_step1_arr = f_kv_arr.copy()
    for s, sw in slot_writes1.items():
        kv_step1_arr[:, s, :] = np.frombuffer(sw.kv_slot_bytes, dtype=np.uint8).reshape(L, slot_bytes)
    kv_gpu.copy_(torch.from_numpy(kv_step1_arr.copy()).to("cuda"))
    vp1 = lay3.validate_step_plan(plan1, s1, len(write_slots), n_slots)

    reply_ck = {}
    cases = []
    if resp1 is not None:
        cases.append((1, nonce1, 0, L, len(reset_slots), len(import_slots), resp1))
    cases.extend([
        (2, nonce2, 0, L, len(reset_slots), len(import_slots), resp2),
        (3, nonce3, 1, -1, 0, 0, resp3),
    ])
    for cid, nc, Tv, lv, rdv, idv, resp in cases:
        eff = host_eff_nonce(nc, Tv, lv, rdv, idv)
        rebuilt = chal.answer(eff)
        torch.cuda.synchronize()
        assert rebuilt == resp, f"commit_gate boundary C={C} cid={cid} root mismatch"
        reply_ck[cid] = chal.ck.cpu().numpy().view(np.uint8).tobytes()

    arch = ph3.SessionProverArchive(
        setup=setup, k_w=k_w, k_rec=k_rec, k_resp=k_resp,
        w_bytes=w_bytes, f_kv_bytes=f_kv_bytes, f_pad_bytes=f_pad_bytes,
        w_levels=w_lvls, f_kv_levels=f_kv_lvls, f_pad_levels=f_pad_lvls,
        lam0_levels=lam0_lvls, steps={1: step_arch1}, reply_ck_bytes=reply_ck,
    )
    nck = S // C
    for cid, nc, Tv, lv, rdv, idv, resp in cases:
        eff = host_eff_nonce(nc, Tv, lv, rdv, idv)
        for lane in (0, 1, 2, 3):
            pub_c1 = ck1.Check1PublicInputs(
                setup=setup, nonce=nc, eff_nonce=eff, obs_id=cid, T=Tv, l=lv, r_done=rdv, i_done=idv,
                lam_T=(lam0 if Tv == 0 else lam1),
                lam_T1=(lam1 if lv >= 0 else None),
                s_T1=(s1 if lv >= 0 else None),
                n_T1=(len(write_slots) if lv >= 0 else None),
                response_root=resp, lane=lane, ck_idx=lane % nck,
                draw_targets=(ck1.DrawTarget(1, 0, 0), ck1.DrawTarget(2, C - 1, 7)),
            )
            wit_c1 = arch.build_check1_witness(pub_c1, cid)
            ok1, why1 = ck1.verify_check1_interval(pub_c1, wit_c1, validated_plan=vp1 if lv >= 0 else None)
            assert ok1, f"commit_gate boundary Check 1 failed C={C} cid={cid}: {why1}"
    print(f"[PASS] Deterministic commit_gate boundaries (C={C}): pre-gate park, post-gate R-before-C race, & post-commit idle verified", flush=True)


def _test_pp_first_linear_early_responder() -> None:
    """Regression test for Round 11 pp_first CTA-131 starvation under early 1-SM responder arrival.

    With an already-resident ResponderV3 waiting graph occupying 1 SM on a 132-SM SM90 GPU,
    pp_first (direct.py 'linear', CTA 0 relay, 132 blocks) must preempt promptly rather than
    starving Cluster 65 for the entire GEMM, and produce bit-exact BF16 output.
    """
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor, props.multi_processor_count) != (9, 0, 132):
        print("[SKIP] pp_first early-responder regression requires 132-SM SM90", flush=True)
        return

    from accounting_protocol.kernels import repeat_gemm_v3
    from accounting_protocol.witness.witness_v3 import F_NONCE

    rep = repeat_gemm_v3.Repeat()
    progress = torch.zeros(512, dtype=torch.int32, device="cuda")
    ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)

    # Small synthetic challenged buffer for real ResponderV3 high-priority wait kernel
    G, npages, nlanes, S, C = 4, 8, 64, 10, 1
    buf = torch.zeros(npages * c3.PAGE_BYTES, dtype=torch.uint8, device="cuda")
    pt = torch.tensor([buf.data_ptr() + i * c3.PAGE_BYTES for i in range(npages)], dtype=torch.int64, device="cuda")
    chal = l3.LaneChallengeV3(pt, G=G, nlanes=nlanes, S=S, C=C, k_resp=secrets.token_bytes(32))
    rsp = ResponderV3(ctl.data_ptr(), chal, L=64)

    torch.manual_seed(7)
    # Test QKV (8192x5120x10240, gid 1804) and full Gate-Up (8192x5120x51200, gid 1802) — both use pp_first!
    if os.environ.get("POE_MEMCHECK_FAST") == "1":
        # Under compute-sanitizer --tool memcheck, a spinning kernel on stream 2 serializes
        # cudaGraphLaunch on stream 0; exercise pp_first linear + finish_pass + pp_more directly
        # via ctl[0]=1 + host releaser to get full memcheck coverage without sanitizer deadlock.
        M, K, N, gid = 8192, 5120, 10240, 1804
        a = torch.randn((M, K), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
        b = torch.randn((N, K), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn).t()
        sa = torch.ones((M,), dtype=torch.float32, device="cuda")
        sb = torch.ones((1,), dtype=torch.float32, device="cuda")
        out_ref = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        out_got = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        ctl.zero_()
        progress.zero_()
        rep.project(out_ref, a, b, sa, sb, gid, ctl.data_ptr(), progress)
        torch.cuda.synchronize()
        progress.zero_()
        ctl[0] = 1
        rel_done = threading.Event()
        def _release_when_parked() -> None:
            while int(ctl[1].item()) == 0:
                time.sleep(0.0005)
            ctl[0] = 0
            rel_done.set()
        th = threading.Thread(target=_release_when_parked, daemon=True)
        th.start()
        rep.project(out_got, a, b, sa, sb, gid, ctl.data_ptr(), progress)
        th.join(timeout=120.0)
        torch.cuda.synchronize()
        assert rel_done.is_set(), "pp_first linear did not park under memcheck"
        assert int(progress[254].item()) >= 2, f"expected >=2 passes, got {int(progress[254].item())}"
        assert torch.equal(out_got, out_ref), "pp_first linear memcheck output mismatch"
        rsp.reset()
        print(f"[PASS] pp_first linear memcheck ({M}x{K}x{N}, gid={gid}): passes={int(progress[254].item())}, bitwise=exact", flush=True)
        return

    shapes = [(8192, 5120, 10240, 1804, 0.8), (8192, 5120, 51200, 1802, 1.0)]

    w_sock, p_sock = socket.socketpair()
    try:
        rsp.start(p_sock.fileno())
        step_id = 0
        for M, K, N, gid, max_native_park_ms in shapes:
            a = torch.randn((M, K), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
            b = torch.randn((N, K), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn).t()
            sa = torch.ones((M,), dtype=torch.float32, device="cuda")
            sb = torch.ones((1,), dtype=torch.float32, device="cuda")
            out_ref = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
            out_got = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")

            # Uninterrupted reference (and warms graph)
            ctl.zero_()
            progress.zero_()
            rep.project(out_ref, a, b, sa, sb, gid, ctl.data_ptr(), progress)
            torch.cuda.synchronize()

            # Announce step & send nonce BEFORE launching pp_first so rsp3_wait occupies 1 SM first!
            step_id += 1
            s_t = blake3.blake3(f"pp-linear-reg-{step_id}".encode()).digest()
            rsp.announce(step_id, s_t, n_reset=0, n_import=0, ingress_chunk=s3.PULL_ROWS)
            _read_worker_frames(w_sock, b"S")

            nonce = secrets.token_bytes(32)
            w_sock.sendall(b"N" + F_NONCE.pack(step_id, nonce))
            t_arm = time.monotonic()
            while int(ctl[0].item()) == 0 and (time.monotonic() - t_arm) < 10.0:
                time.sleep(0.0002)
            assert int(ctl[0].item()) == 1, "responder did not arm ctl[0]=1 before pp_first"
            # Give rsp3_wait a brief moment to occupy its SM before pp_first launches
            time.sleep(0.0005)

            progress.zero_()
            t_launch_ns = time.monotonic_ns()
            rep.project(out_got, a, b, sa, sb, gid, ctl.data_ptr(), progress)
            r_frames = _read_worker_frames(w_sock, b"R")
            torch.cuda.synchronize()
            assert len(r_frames) == 1
            passes = int(progress[254].item())
            stages = rsp.stages()
            row = stages[-1]
            park_after_launch_ms = float(int(row[9]) - t_launch_ns) / 1e6
            gpu_ms = float(row[12]) / 1e6
            assert int(row[2]) == gid, f"expected park at gid={gid}, got {int(row[2])}"
            assert passes >= 2, f"expected pp_first to preempt and resume (passes={passes})"
            assert torch.equal(out_got, out_ref), f"pp_first linear output mismatch for ({M},{K},{N})"
            # Assert tight preemption bound when running natively (skip wall-clock check under compute-sanitizer)
            if gpu_ms < 2.0:
                assert park_after_launch_ms < max_native_park_ms, (
                    f"pp_first linear starved under early responder ({M}x{N}): "
                    f"park_after_launch={park_after_launch_ms:.3f}ms >= {max_native_park_ms}ms"
                )
            # Commit step cleanly so next shape starts from clean idle state
            rsp.commit_gate(step_id)
            torch.cuda.synchronize()
            rsp.commit(step_id, c3.ZERO32, 0, c3.ZERO32, c3.ZERO32)
            _read_worker_frames(w_sock, b"C")
            print(
                f"[PASS] pp_first linear early-responder ({M}x{K}x{N}, gid={gid}): "
                f"park_after_launch={park_after_launch_ms:.3f}ms, passes={passes}, bitwise=exact",
                flush=True,
            )
        rsp.finish()
        _read_worker_frames(w_sock, b"E")
    finally:
        rsp.stop()
        w_sock.close()
        p_sock.close()
    rsp.check()
    rsp.reset()


def _test_guarded_decode_graph() -> None:
    """Replay the same decode graph across entry, park, release and commitment."""
    from accounting_protocol.kernels.gates_v3 import GateBank
    from accounting_protocol.witness.witness_v3 import F_NONCE

    bank = GateBank(decode_guard=True)
    data = torch.zeros((4, c3.PAGE_BYTES), dtype=torch.uint8, device="cuda")
    pt = torch.tensor([p.data_ptr() for p in data], dtype=torch.int64, device="cuda")
    chal = l3.LaneChallengeV3(pt, G=1, nlanes=64, S=10, C=10, k_resp=secrets.token_bytes(32))
    rsp = ResponderV3(bank._ptr, chal, armed=bank.armed)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    bank._gate(bank._ptr, 1800)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        data.fill_(1)
        bank._gate(bank._ptr, 1800)
        data.fill_(2)

    # Memcheck can serialize streams. Only force a concurrent wait in native runs.
    concurrent = os.environ.get("POE_MEMCHECK_FAST") != "1"
    w, p = socket.socketpair()
    try:
        rsp.start(p.fileno())
        for t in (1, 2):
            nonce = secrets.token_bytes(32)
            data.fill_(1)
            expected = chal.answer(c3.effective_nonce(nonce, t - 1, 1, 0, 0))
            data.zero_()
            torch.cuda.synchronize()
            rsp.announce(t, c3.ZERO32, decode_entry=True)
            _read_worker_frames(w, b"S")
            w.sendall(b"N" + F_NONCE.pack(2 * t - 1, secrets.token_bytes(32)))
            entry = _read_worker_frames(w, b"R")[0][1]
            assert entry[:5] == (2 * t - 1, t - 1, 0, 0, 0)
            rsp.close_entry(t)
            assert bank.armed.item() == 0

            if concurrent:
                w.sendall(b"N" + F_NONCE.pack(2 * t, nonce))
                deadline = time.monotonic() + 2.0
                while not bank._words[0] and time.monotonic() < deadline:
                    time.sleep(0.0001)
                assert bank._words[0], "pause request never armed"
                time.sleep(0.0005)  # let the high-priority wait start
            with torch.cuda.stream(stream):
                graph.replay()
                rsp.commit_gate(t)
                stream.synchronize()
            if concurrent:
                reply = _read_worker_frames(w, b"R")[0][1]
                assert reply == (2 * t, t - 1, 1, 0, 0, expected)
            assert bank._words.tolist() == [0, 0, t, 0] and bank.armed.item() == 0
            assert torch.all(data == 2).item(), "forward did not resume"
            rsp.commit(t, c3.ZERO32, 0, c3.ZERO32, c3.ZERO32)
            _read_worker_frames(w, b"C")
        rsp.finish()
        _read_worker_frames(w, b"E")
    finally:
        rsp.stop()
        w.close()
        p.close()
        rsp.reset()
    print("[PASS] Guarded decode graph replay and release", flush=True)


def test_responder_live_with_pauses() -> None:
    _test_guarded_decode_graph()
    _run_responder_scenario(C=1)   # Reference interval-test default
    _run_responder_scenario(C=10)  # Named whole-lane profile (C = S)
    _test_commit_gate_boundaries(C=1)
    _test_commit_gate_boundaries(C=10)
    _test_pp_first_linear_early_responder()


if __name__ == "__main__":
    test_responder_live_with_pauses()
