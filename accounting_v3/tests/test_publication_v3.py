"""Unit test verifying PublicationV3 GPU staging, commit_gate, Λ_t, M_t, and R_t bit-exactness against V3 verifier."""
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

from accounting_v3.core import crypto_v3 as c3
from accounting_v3.core import filler_v3 as f3
from accounting_v3.core import lane_v3 as l3
from accounting_v3.kernels import schedule_v3 as s3
from accounting_v3.live.placement_v3 import StepV3
from accounting_v3.live.publication_v3 import PublicationV3
from accounting_v3.verifier import check2_v3 as ck2
from accounting_v3.verifier import layout_v3 as lay3
from accounting_v3.verifier import log_v3 as log3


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

    # Simulate step 1: 2 resets (slots 1, 2), 2 imports (slots 5, 6), 3 local writes (slots 10, 11, 12), 2 emitted tokens
    rs = np.array([1, 2], dtype=np.int32)
    rows = np.array([
        [100, 0, 11, 5],   # import 0
        [100, 1, 12, 6],   # import 1
        [100, 2, 13, 10],  # local write 0
        [200, 0, 21, 11],  # local write 1
        [200, 1, 22, 12],  # local write 2
    ], dtype=np.int32)
    imp_refs = np.frombuffer(secrets.token_bytes(2 * 32), dtype=np.uint8).reshape(2, 32).copy()
    w_prefs = [c3.prefix_hash([11, 12, 13]), c3.prefix_hash([21]), c3.prefix_hash([21, 22])]
    w_lens = [3, 1, 2]
    s_t = c3.announce_commitment(rs, rows[:2, 3], rows[2:, 3])
    btag = 0x10003
    step = StepV3(
        t=1, release=np.empty(0, np.int32), inject=np.array([[100, 0, 2]], np.int32),
        rs=rs, rows=rows, ni=2, nw=3, s_t=s_t, batch_tag=btag,
        import_prod_refs=imp_refs,
        write_prefix_refs=np.frombuffer(b"".join(w_prefs), dtype=np.uint8).reshape(3, 32).copy(),
        write_prefix_lens=np.asarray(w_lens, dtype=np.uint32),
        write_prev_gen_sids=np.zeros((3, 32), dtype=np.uint8),
        write_prev_gen_steps=np.full(3, c3.NO_PREV_GEN, dtype=np.uint32),
        write_prev_gen_ords=np.full(3, c3.NO_PREV_GEN, dtype=np.uint32),
        last_row_ord_by_req={100: 0, 200: 2}, last_pos_by_req={100: 2, 200: 1},
        req_finished_on_emit={100: False, 200: True},
    )

    # Randomize KV bytes for the 5 written/imported slots + random BF16 hidden rows [3, 5120]
    for s in rows[:, 3]:
        kv_gpu[:, int(s), :] = torch.randint(0, 256, (L, slot_bytes), dtype=torch.uint8, device="cuda")
    hidden = torch.randn((3, s3.HIDDEN), dtype=torch.bfloat16, device="cuda")
    torch.cuda.synchronize()

    class DummyResponder:
        def commit_gate(self, t):
            pass

    lam0 = log3.empty_ledger_root(n_slots)
    lay = lay3.ChallengedLayout(w_pages=1, kv_pages=4, pad_pages=3, L=L, n_slots=n_slots, slot_bytes=slot_bytes, G=G)
    setup = lay3.SetupRecord(
        session_id=sid, role="unified", profile_hash=prof_h, layout=lay,
        gpu_total_bytes=lay.challenged_bytes + (2 << 20),
        profile_expected_remainder=2 << 20, remainder_tolerance=1 << 20,
        nlanes=16, S=4, C=1, k_commit=c3.key_commitment(k_w, k_rec, k_resp),
        filler_seed=filler_seed, w_root=bytes(32), f_kv_root=bytes(32), f_pad_root=bytes(32),
    )
    prev_r = c3.chain_init(setup.setup_hash(), lam0)

    pub.prepare(step)
    pub.stage_gpu(step, hidden, ctl.data_ptr())
    lam_t, m_t, r_t, out_rows = pub.finalize_commit(step, prev_r, DummyResponder(), [(100, 901), (200, 902)], gen_settings_tag=77)

    # Cross-check Λ_t, M_t, R_t, and out_rows against pure-CPU crypto_v3!
    kv_np = kv_gpu.cpu().numpy()
    hid_raw = hidden.cpu().view(torch.uint8).numpy()
    cpu_led = [c3.ZERO32] * n_slots
    cpu_imp_rows, cpu_loc_rows = [], []
    cpu_hids = [c3.hidden_row_digest(hid_raw[j].tobytes()) for j in range(3)]

    for j in range(2):
        s = int(rows[j, 3])
        kvd = c3.kv_slot_digest(kv_np[:, s, :].tobytes())
        hdr = c3.pack_kv_header(c3.ORIGIN_IMPORT, 1, s, j, int(rows[j, 0]), int(rows[j, 1]), int(rows[j, 2]), btag)
        rec = c3.kv_record(k_rec, kvd, imp_refs[j].tobytes(), hdr)
        cpu_led[s] = rec
        cpu_imp_rows.append(c3.StepImportRow(j, s, int(rows[j, 0]), imp_refs[j].tobytes(), rec))
    for j in range(3):
        s = int(rows[2 + j, 3])
        kvd = c3.kv_slot_digest(kv_np[:, s, :].tobytes())
        hdr = c3.pack_kv_header(c3.ORIGIN_LOCAL_FWD, 1, s, j, int(rows[2 + j, 0]), int(rows[2 + j, 1]), int(rows[2 + j, 2]), btag)
        rec = c3.kv_record(k_rec, kvd, cpu_hids[j], hdr)
        cpu_led[s] = rec
        cpu_loc_rows.append(c3.StepLocalRow(j, int(rows[2 + j, 0]), int(rows[2 + j, 1]), int(rows[2 + j, 2]), w_prefs[j], w_lens[j], s, rec))

    cpu_lam = c3.merkle_root_from_leaves(cpu_led)
    assert lam_t == cpu_lam, "PublicationV3 GPU Λ_t != CPU Λ_t!"

    cpu_outs = (
        c3.StepOutputRow(0, 0, 100, 3, 901, 77, 0, cpu_hids[0]),
        c3.StepOutputRow(1, 2, 200, 2, 902, 77, 1, cpu_hids[2]),
    )
    assert tuple(out_rows) == cpu_outs, f"out_rows mismatch: {out_rows} != {cpu_outs}"
    cpu_meta = c3.StepCompletionMeta(sid, 1, prof_h, s_t, btag, 2, 2, 3, tuple(cpu_loc_rows), tuple(cpu_imp_rows), cpu_outs)
    cpu_m = cpu_meta.commitment()
    assert m_t == cpu_m, "PublicationV3 M_t != CPU StepCompletionMeta.commitment()!"
    assert r_t == c3.chain_step(prev_r, 1, 3, cpu_lam, cpu_m, s_t=s_t)

    # Also verify StepMetaOpening against CommitMsg in check2_v3!
    cm = log3.CommitMsg(1000, 1, lam_t, 3, m_t, r_t)
    _, rr, ir, or_, _, _, _ = cpu_meta.build_trees()
    mo = ck2.StepMetaOpening(cpu_meta.hdr_digest(), rr, ir, or_, btag, 2, 2, 3, 2, s_t)
    ok, why = mo.verify_against_commit(setup, cm)
    assert ok, f"StepMetaOpening verify_against_commit failed: {why}"
    print("[PASS] PublicationV3 GPU Λ_t, M_t (rows+imports+final outputs), and R_t 100% BIT-EXACT with V3 verifier!")


if __name__ == "__main__":
    test_publication_v3_bit_exact()
