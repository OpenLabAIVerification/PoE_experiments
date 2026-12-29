"""Unit test verifying PublicationV3 GPU staging, earlier commit_gate, high-bit u64 req_id, Λ_t, M_t, R_t, and weight tails."""
from __future__ import annotations

import secrets
import sys
from pathlib import Path
from types import SimpleNamespace

import blake3
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.core import filler_v3 as f3
from accounting_protocol.kernels import schedule_v3 as s3
from accounting_protocol.live.image_v3 import _storage_flat_u8
from accounting_protocol.live.placement_v3 import ScheduleV3, StepV3
from accounting_protocol.live.publication_v3 import PublicationV3
from accounting_protocol.verifier import check2_v3 as ck2
from accounting_protocol.verifier import layout_v3 as lay3
from accounting_protocol.verifier import log_v3 as log3


def test_single_token_placement() -> None:
    """A generated handoff and a split prompt share a batch, then change row order."""
    sid, producer = bytes(range(32)), bytes(reversed(range(32)))
    uid = (1 << 64) - 1
    sessions = [
        SimpleNamespace(req_id=uid, prompt=np.array([5, 6, 7]), prior=2, source_is_generated=True, output=2),
        SimpleNamespace(req_id=1, prompt=np.arange(s3.BS + 1), prior=0, source_is_generated=False, output=1),
    ]
    source = dict(prod_sid=producer, prod_steps=[1, 2], prod_slots=[31, 32], kv_digs=bytes(64),
                  first_step=2, first_out_ord=3, first_tok=7)
    sched = ScheduleV3(sid, "decode", bytes(32), blocks=4, producer_sources={0: source})
    first = sched.make(dict(
        step=1, release=[], bind=[[0, 0, 1], [1, 0, 2]], write=[[0, 2, 1], [1, 0, s3.BS]],
        obs=dict(fill=[[0, 0, 2]], hit=[], preempted=[]),
    ), sessions, np.r_[7, np.arange(s3.BS)])
    assert first.write_prefix_refs[0].tobytes() == c3.prefix_hash([5, 6, 7])
    assert first.write_prev_gen_sids[0].tobytes() == producer
    assert first.write_prev_gen_steps[0] == 2 and first.write_prev_gen_ords[0] == 3
    assert first.row_req_ids.tolist() == [uid] * 3 + [1] * s3.BS
    sched.record_emissions(1, [c3.StepOutputRow(0, 0, uid, 3, 8, 0, 0, bytes(32))], {uid: 0})

    second = sched.make(dict(
        step=2, release=[], bind=[[1, 1, 3]], write=[[1, s3.BS, 1], [0, 3, 1]],
        obs=dict(fill=[], hit=[], preempted=[]),
    ), sessions, np.array([s3.BS, 8]))
    assert second.write_prefix_refs.tobytes() == c3.prefix_hash(range(s3.BS + 1)) + c3.prefix_hash([5, 6, 7, 8])
    assert second.write_prefix_lens.tolist() == [s3.BS + 1, 4]
    assert second.write_prev_gen_sids.tobytes() == bytes(32) + sid
    assert second.write_prev_gen_steps.tolist() == [c3.NO_PREV_GEN, 1]
    assert second.write_prev_gen_ords.tolist() == [c3.NO_PREV_GEN, 0]
    assert second.expected_due_local_qs == {0, 1}


def test_transposed_weight_tail_storage_order() -> None:
    """Regression test for Round 08 transposed-tensor weight-tail bug (e.g. down_proj (25600, 5120) stride (1, 25600))."""
    # Smaller transposed tensor (5120, 600) uint8 = 3,072,000 B (1 full 2-MiB page + 974,848 B physical tail)
    raw = torch.randint(0, 256, (600, 5120), dtype=torch.uint8, device="cuda")
    transposed = raw.T  # shape (5120, 600), stride (1, 5120) — column-major like FP8 down_proj!
    assert not transposed.is_contiguous() and transposed.T.is_contiguous()
    flat = _storage_flat_u8(transposed)
    challenged = (transposed.nbytes // c3.PAGE_BYTES) * c3.PAGE_BYTES
    phys_page = flat[:challenged].cpu().numpy().tobytes()
    phys_tail = flat[challenged:].cpu().numpy().tobytes()
    expected_raw = raw.cpu().numpy().tobytes()
    assert phys_page + phys_tail == expected_raw, "storage-order page + tail did not partition raw storage exactly once!"
    # Confirm old reshape(-1) bug would have disagreed
    wrong_tail = transposed.reshape(-1)[challenged:].cpu().numpy().tobytes()
    assert wrong_tail != phys_tail, "test matrix failed to distinguish logical vs physical order"
    print("[PASS] Transposed weight-tail physical storage-order partition verified")


def test_publication_v3_bit_exact() -> None:
    L, n_slots, slot_bytes, G = s3.LAYERS, 64, s3.SLOT, 4  # 64 slots * 64 layers * 2048 B = 8 MiB = 4 pages
    k_w, k_rec, k_resp = secrets.token_bytes(32), secrets.token_bytes(32), secrets.token_bytes(32)
    filler_seed = secrets.token_bytes(32)
    sid = blake3.blake3(b"pub-v3-test").digest()
    prof_h = blake3.blake3(b"pub-v3-profile").digest()

    kv_gpu = torch.empty((L, n_slots, slot_bytes), dtype=torch.uint8, device="cuda")
    f3.fill_kv_gpu(kv_gpu, filler_seed, slot_bytes=slot_bytes, L=L)
    led = torch.zeros((n_slots, 8), dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()

    fake_img = SimpleNamespace(
        kv=kv_gpu, led=led, n_slots=n_slots, layer_bytes=n_slots * slot_bytes,
        k_rec=k_rec, session_id=sid, profile_hash=prof_h,
    )
    pub = PublicationV3(fake_img, max_step_rows=64)
    ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
    pub.warm(ctl.data_ptr())

    # Include high-bit-set 64-bit private req_ids (>= 1 << 63) across import, local write, and output paths!
    uid_a = (1 << 63) | 0x0123456789ABCDEF
    uid_b = (1 << 63) | 0x7EDCBA9876543210

    rs = np.array([1, 2], dtype=np.int32)
    rows = np.array([
        [0, 0, 11, 5],   # import 0 (local_q=0 -> uid_a)
        [0, 1, 12, 6],   # import 1 (local_q=0 -> uid_a)
        [0, 2, 13, 10],  # local write 0 (local_q=0 -> uid_a)
        [1, 0, 21, 11],  # local write 1 (local_q=1 -> uid_b)
        [1, 1, 22, 12],  # local write 2 (local_q=1 -> uid_b)
    ], dtype=np.int32)
    row_req_ids = np.array([uid_a, uid_a, uid_a, uid_b, uid_b], dtype=np.uint64)

    # Test real multi-step split-prompt import_prod_refs_fast with non-identity prod_steps & prod_slots!
    prod_sid = blake3.blake3(b"real-producer-sid").digest()
    prod_steps = np.array([2, 3], dtype=np.uint32)
    prod_slots = np.array([4097, 8199], dtype=np.uint32)
    w_root = blake3.blake3(b"shared-w-root").digest()
    imp_refs, imp_final_pref = c3.import_prod_refs_fast(
        np.array([11, 12], dtype=np.int32), prod_sid, prod_steps, prod_slots, w_root, 0
    )
    assert imp_final_pref == c3.prefix_hash([11, 12])
    assert imp_refs[0].tobytes() == c3.prod_rec_ref(prod_sid, 2, 4097, w_root, c3.prefix_hash([11]), 0, 0)
    assert imp_refs[1].tobytes() == c3.prod_rec_ref(prod_sid, 3, 8199, w_root, c3.prefix_hash([11, 12]), 1, 0)

    w_prefs = [c3.prefix_hash([11, 12, 13]), c3.prefix_hash([21]), c3.prefix_hash([21, 22])]
    w_lens = [3, 1, 2]
    s_t = c3.announce_commitment(rs, rows[:2, 3], rows[2:, 3])
    btag = 0x10003
    step = StepV3(
        t=1, release=np.empty(0, np.int32), bind=np.empty((0, 3), np.int32),
        inject=np.array([[0, 0, 2]], np.int32),
        rs=rs, rows=rows, row_req_ids=row_req_ids, ni=2, nw=3, s_t=s_t, batch_tag=btag,
        import_prod_refs=imp_refs,
        write_prefix_refs=np.frombuffer(b"".join(w_prefs), dtype=np.uint8).reshape(3, 32).copy(),
        write_prefix_lens=np.asarray(w_lens, dtype=np.uint32),
        write_prev_gen_sids=np.zeros((3, 32), dtype=np.uint8),
        write_prev_gen_steps=np.full(3, c3.NO_PREV_GEN, dtype=np.uint32),
        write_prev_gen_ords=np.full(3, c3.NO_PREV_GEN, dtype=np.uint32),
        last_row_ord_by_req={0: 0, 1: 2}, last_pos_by_req={0: 2, 1: 1},
        req_finished_on_emit={0: False, 1: True},
        expected_due_local_qs={0, 1},
    )

    for s in rows[:, 3]:
        kv_gpu[:, int(s), :] = torch.randint(0, 256, (L, slot_bytes), dtype=torch.uint8, device="cuda")
    hidden = torch.randn((3, s3.HIDDEN), dtype=torch.bfloat16, device="cuda")
    torch.cuda.synchronize()

    commit_gate_calls = []

    class DummyResponder:
        def commit_gate(self, t):
            commit_gate_calls.append(t)

    lam0 = log3.empty_ledger_root(n_slots)
    lay = lay3.ChallengedLayout(w_pages=1, kv_pages=4, pad_pages=3, L=L, n_slots=n_slots, slot_bytes=slot_bytes, G=G)
    setup = lay3.SetupRecord(
        session_id=sid, role="unified", profile_hash=prof_h, layout=lay,
        gpu_total_bytes=lay.challenged_bytes + (2 << 20),
        profile_expected_remainder=2 << 20, remainder_tolerance=1 << 20,
        nlanes=16, S=4, C=1, k_commit=c3.key_commitment(k_w, k_rec, k_resp),
        filler_seed=filler_seed, w_root=w_root, f_kv_root=bytes(32), f_pad_root=bytes(32),
    )
    prev_r = c3.chain_init(setup.setup_hash(), lam0)

    rsp = DummyResponder()
    pub.prepare(step)
    pub.stage_gpu(step, hidden, ctl.data_ptr(), responder=rsp)
    assert commit_gate_calls == [1], "commit_gate must be enqueued at end of stage_gpu!"
    lam_t, m_t, r_t, out_rows, recs_u8, kvds_u8, aux_u8 = pub.finalize_commit(
        step, prev_r, rsp, [(0, 901), (1, 902)], gen_settings_tag=77,
        expected_due_local_qs={0, 1},
    )

    # Cross-check Λ_t, M_t, R_t, out_rows, and kv_digs against pure-CPU crypto_v3 with full 64-bit high-bit req_ids!
    kv_np = kv_gpu.cpu().numpy()
    hid_raw = hidden.cpu().view(torch.uint8).numpy()
    cpu_led = [c3.ZERO32] * n_slots
    cpu_imp_rows, cpu_loc_rows = [], []
    cpu_hids = [c3.hidden_row_digest(hid_raw[j].tobytes()) for j in range(3)]

    for j in range(2):
        s = int(rows[j, 3])
        kvd = c3.kv_slot_digest(kv_np[:, s, :].tobytes())
        assert kvds_u8[j].tobytes() == kvd
        hdr = c3.pack_kv_header(c3.ORIGIN_IMPORT, 1, s, j, int(row_req_ids[j]), int(rows[j, 1]), int(rows[j, 2]), btag)
        rec = c3.kv_record(k_rec, kvd, imp_refs[j].tobytes(), hdr)
        assert recs_u8[j].tobytes() == rec and aux_u8[j].tobytes() == imp_refs[j].tobytes()
        cpu_led[s] = rec
        cpu_imp_rows.append(c3.StepImportRow(j, s, int(row_req_ids[j]), imp_refs[j].tobytes(), rec))
    for j in range(3):
        s = int(rows[2 + j, 3])
        kvd = c3.kv_slot_digest(kv_np[:, s, :].tobytes())
        assert kvds_u8[2 + j].tobytes() == kvd
        hdr = c3.pack_kv_header(c3.ORIGIN_LOCAL_FWD, 1, s, j, int(row_req_ids[2 + j]), int(rows[2 + j, 1]), int(rows[2 + j, 2]), btag)
        rec = c3.kv_record(k_rec, kvd, cpu_hids[j], hdr)
        assert recs_u8[2 + j].tobytes() == rec and aux_u8[2 + j].tobytes() == cpu_hids[j]
        cpu_led[s] = rec
        cpu_loc_rows.append(c3.StepLocalRow(j, int(row_req_ids[2 + j]), int(rows[2 + j, 1]), int(rows[2 + j, 2]), w_prefs[j], w_lens[j], s, rec))

    cpu_lam = c3.merkle_root_from_leaves(cpu_led)
    assert lam_t == cpu_lam, "PublicationV3 GPU Λ_t != CPU Λ_t!"

    cpu_outs = (
        c3.StepOutputRow(0, 0, uid_a, 3, 901, 77, 0, cpu_hids[0]),
        c3.StepOutputRow(1, 2, uid_b, 2, 902, 77, 1, cpu_hids[2]),
    )
    assert tuple(out_rows) == cpu_outs, f"out_rows mismatch: {out_rows} != {cpu_outs}"
    cpu_meta = c3.StepCompletionMeta(sid, 1, prof_h, s_t, btag, 2, 2, 3, tuple(cpu_loc_rows), tuple(cpu_imp_rows), cpu_outs)
    cpu_m = cpu_meta.commitment()
    assert m_t == cpu_m, "PublicationV3 M_t != CPU StepCompletionMeta.commitment()!"
    assert r_t == c3.chain_step(prev_r, 1, 3, cpu_lam, cpu_m, s_t=s_t)

    cm = log3.CommitMsg(1000, 1, lam_t, 3, m_t, r_t)
    _, rr, ir, or_, _, _, _ = cpu_meta.build_trees()
    mo = ck2.StepMetaOpening(cpu_meta.hdr_digest(), rr, ir, or_, btag, 2, 2, 3, 2, s_t)
    ok, why = mo.verify_against_commit(setup, cm, expected_s_t=s_t)
    assert ok, f"StepMetaOpening verify_against_commit failed: {why}"
    # Verify mismatched s_t vs AnnounceMsg is rejected!
    ok_bad, _ = mo.verify_against_commit(setup, cm, expected_s_t=bytes([s_t[0] ^ 1]) + s_t[1:])
    assert not ok_bad

    # Verify 4-warp/1-warp adaptive crossover (64 & 65 rows), RECORD_CHUNK=528 boundary (529 rows),
    # direct raw-byte kv_slot_digest / hidden_row_digest / kv_record parity, and incremental CPU ledger reset+overwrite!
    n_slots_big = 544
    kv_big = torch.randint(0, 256, (L, n_slots_big, slot_bytes), dtype=torch.uint8, device="cuda")
    kv_big_np = kv_big.cpu().numpy()
    img_big = SimpleNamespace(
        kv=kv_big, led=torch.empty((0, 8), dtype=torch.int32, device="cuda"),
        n_slots=n_slots_big, layer_bytes=n_slots_big * slot_bytes,
        k_rec=k_rec, session_id=sid, profile_hash=prof_h,
    )
    pub_big = PublicationV3(img_big, max_step_rows=n_slots_big)
    assert pub_big.init_ledger_root() == log3.empty_ledger_root(n_slots_big)
    hid_pool = torch.randn((n_slots_big, s3.HIDDEN), dtype=torch.bfloat16, device="cuda")
    hid_pool_np = hid_pool.cpu().view(torch.uint8).numpy()

    cpu_led_big = [c3.ZERO32] * n_slots_big
    cur_r = prev_r
    boundary_cases = [
        (1, 64, np.empty(0, np.int32), [0, 1, 31, 32, 62, 63]),                 # max 4-warp coalesced path
        (2, 65, np.arange(0, 32, dtype=np.int32), [0, 1, 31, 32, 63, 64]),      # first 1-warp coalesced path + reset
        (3, 529, np.arange(0, 65, dtype=np.int32), [0, 1, 63, 64, 527, 528]),   # crosses RECORD_CHUNK=528 PARK boundary
    ]
    for step_t, nw_case, rs_case, check_idxs in boundary_cases:
        rows_c = np.zeros((nw_case, 4), dtype=np.int32)
        rows_c[:, 1] = np.arange(nw_case, dtype=np.int32)
        rows_c[:, 2] = np.arange(100, 100 + nw_case, dtype=np.int32)
        rows_c[:, 3] = np.arange(nw_case, dtype=np.int32)
        btag_c = 0x10000 * step_t + nw_case
        uid_c = uid_a if (step_t & 1) else uid_b
        step_c = StepV3(
            t=step_t, release=np.empty(0, np.int32), bind=np.empty((0, 3), np.int32), inject=np.empty((0, 3), np.int32),
            rs=rs_case, rows=rows_c, row_req_ids=np.full(nw_case, uid_c, dtype=np.uint64),
            ni=0, nw=nw_case, s_t=c3.announce_commitment(rs_case, np.empty(0, np.int32), rows_c[:, 3]),
            batch_tag=btag_c, import_prod_refs=np.empty((0, 32), dtype=np.uint8),
            write_prefix_refs=np.zeros((nw_case, 32), dtype=np.uint8),
            write_prefix_lens=np.arange(1, nw_case + 1, dtype=np.uint32),
            write_prev_gen_sids=np.zeros((nw_case, 32), dtype=np.uint8),
            write_prev_gen_steps=np.full(nw_case, c3.NO_PREV_GEN, dtype=np.uint32),
            write_prev_gen_ords=np.full(nw_case, c3.NO_PREV_GEN, dtype=np.uint32),
            last_row_ord_by_req={0: nw_case - 1}, last_pos_by_req={0: nw_case - 1},
            req_finished_on_emit={0: step_t == 3}, expected_due_local_qs={0},
        )
        pub_big.stage_gpu(step_c, hid_pool[:nw_case], ctl.data_ptr())
        lam_c, _, cur_r, _, recs_c, kvds_c, aux_c = pub_big.finalize_commit(step_c, cur_r, None, [(0, 550 + step_t)])

        # Direct raw-byte CPU oracle checks on boundary rows (kv_slot_digest + hidden_row_digest + kv_record)
        for j in check_idxs:
            slot = int(rows_c[j, 3])
            exp_kvd = c3.kv_slot_digest(kv_big_np[:, slot, :].tobytes())
            exp_hid = c3.hidden_row_digest(hid_pool_np[j].tobytes())
            assert kvds_c[j].tobytes() == exp_kvd, f"raw kv_slot_digest mismatch at nw={nw_case} j={j}"
            assert aux_c[j].tobytes() == exp_hid, f"raw hidden_row_digest mismatch at nw={nw_case} j={j}"

        # Independently check every returned record against c3.kv_record and full CPU Merkle ledger rebuild
        for s in rs_case:
            cpu_led_big[int(s)] = c3.ZERO32
        for j in range(nw_case):
            slot = int(rows_c[j, 3])
            hdr = c3.pack_kv_header(c3.ORIGIN_LOCAL_FWD, step_t, slot, j, int(uid_c), int(rows_c[j, 1]), int(rows_c[j, 2]), btag_c)
            exp_rec = c3.kv_record(k_rec, kvds_c[j].tobytes(), aux_c[j].tobytes(), hdr)
            assert recs_c[j].tobytes() == exp_rec, f"kv_record mismatch at nw={nw_case} j={j}"
            cpu_led_big[slot] = exp_rec
        assert lam_c == c3.merkle_root_from_leaves(cpu_led_big), f"incremental CPU Λ_{step_t} mismatch (nw={nw_case})"

    print("[PASS] PublicationV3 (high-bit u64 req_id, 64/65 & 528/529 raw-byte kv/hid/rec parity, Λ_t, M_t, R_t) 100% BIT-EXACT!")


if __name__ == "__main__":
    test_single_token_placement()
    test_transposed_weight_tail_storage_order()
    test_publication_v3_bit_exact()
