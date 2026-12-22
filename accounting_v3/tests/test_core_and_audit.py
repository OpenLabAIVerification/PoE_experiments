"""Comprehensive M1/M2b test suite for runtime-isolated Accounting Protocol v3."""
from __future__ import annotations

import os
import secrets
import struct
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import blake3
import numpy as np
import torch

# Ensure repo root is on sys.path (and NEVER accounting_protocol!)
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from accounting_v3.core import crypto_v3 as c3
from accounting_v3.core import filler_v3 as f3
from accounting_v3.core import lane_v3 as l3
from accounting_v3.verifier import audit_v3 as a3
from accounting_v3.verifier import check1_v3 as ck1
from accounting_v3.verifier import check2_v3 as ck2
from accounting_v3.verifier import layout_v3 as lay3
from accounting_v3.verifier import log_v3 as log3
from accounting_v3.verifier import prover_helpers_v3 as ph3


# ---------------------------------------------------------------------------
# Deterministic Toy Model Oracle (M2b plaintext stand-in; M4 swaps in Qwen3-32B)
# ---------------------------------------------------------------------------

def toy_forward_tensors(
    w_root: bytes,
    prefix_tokens: Sequence[int],
    pos: int,
    tok: int,
    batch_tag: int,
    L: int,
    slot_bytes: int,
    hidden_bytes: int = 256,
) -> Tuple[bytes, bytes]:
    """Deterministic KV slot [L, slot_bytes] and pre-lm_head hidden row bytes for (W, prefix, pos, tok, batch_tag)."""
    seed = blake3.blake3(
        b"PoE/v3/toy-fwd\0"
        + w_root
        + c3.prefix_hash(prefix_tokens)
        + struct.pack("<IIQ", pos, tok, batch_tag)
    ).digest()
    kv_slot = blake3.blake3(b"kv", key=seed).digest(length=L * slot_bytes)
    hid_row = blake3.blake3(b"hid", key=seed).digest(length=hidden_bytes)
    return kv_slot, hid_row


def toy_output_token(w_root: bytes, hidden_row_bytes: bytes, gen_settings_tag: int) -> int:
    d = blake3.blake3(b"PoE/v3/toy-out\0" + w_root + hidden_row_bytes + struct.pack("<Q", gen_settings_tag)).digest()
    return 1000 + (struct.unpack_from("<I", d, 0)[0] % 50000)


def make_oracles(L: int, slot_bytes: int, hidden_bytes: int = 256):
    def forward_oracle(w_root: bytes, prefix_tokens: Sequence[int], pos: int, tok: int, batch_tag: int) -> Tuple[bytes, bytes]:
        kv_slot, hid_row = toy_forward_tensors(w_root, prefix_tokens, pos, tok, batch_tag, L, slot_bytes, hidden_bytes)
        return c3.kv_slot_digest(kv_slot), c3.hidden_row_digest(hid_row)

    def output_oracle(w_root: bytes, hidden_row_bytes: bytes, gen_settings_tag: int, emitted_tok: int) -> bool:
        return toy_output_token(w_root, hidden_row_bytes, gen_settings_tag) == emitted_tok

    return forward_oracle, output_oracle


# ---------------------------------------------------------------------------
# 1. Core GPU == CPU Bit-Exact Tests (bf512_v3, merkle_v3, lane128_v3)
# ---------------------------------------------------------------------------

def test_isolation() -> None:
    bad = [m for m in sys.modules if "accounting_protocol" in m or m in ("b3k", "chal", "verify", "seedfill")]
    assert not bad, f"V2 leakage detected in sys.modules: {bad}"
    print("[PASS] Hard V2 import isolation (0 V2 modules loaded)")


def test_bf512_and_merkle_kernels() -> None:
    seed = secrets.token_bytes(32)
    L, n_slots, slot_bytes = 64, 16, 2048  # 1 exact 2-MiB page = 64 layers * 16 slots * 2048 B

    # 1a. Linear pad bf512 GPU == CPU oracle
    pad_gpu = torch.empty(c3.PAGE_BYTES, dtype=torch.uint8, device="cuda")
    f3.fill_pad_gpu(pad_gpu, seed)
    torch.cuda.synchronize()
    pad_cpu = pad_gpu.cpu().numpy().tobytes()
    for ch in (0, 1, 31, 32, 1023, 2047):
        exp = f3.filler_chunk_cpu(seed, "pad", ch)
        got = pad_cpu[ch * 1024:(ch + 1) * 1024]
        assert got == exp, f"pad bf512 mismatch at chunk {ch}"

    # 1b. Streaming GPU Merkle root == CPU root
    r_pad_gpu = f3.public_filler_root_gpu(pad_gpu, slice_chunks=512)
    r_pad_cpu = c3.merkle_root_bytes(pad_cpu, leaf_key=None)
    assert r_pad_gpu == r_pad_cpu, "streaming public_filler_root_gpu(pad) != CPU"

    # 1c. Layer-major KV bf512 GPU == CPU oracle + partial reset
    kv_gpu = torch.empty((L, n_slots, slot_bytes), dtype=torch.uint8, device="cuda")
    f3.fill_kv_gpu(kv_gpu, seed, slot_bytes=slot_bytes, L=L)
    torch.cuda.synchronize()
    kv_cpu = kv_gpu.cpu().numpy().tobytes()
    for ch in (0, 1, 31, 32, 513, 2047):
        exp = f3.filler_chunk_cpu(seed, "kv", ch, slot_bytes=slot_bytes, L=L, nslots=n_slots)
        got = kv_cpu[ch * 1024:(ch + 1) * 1024]
        assert got == exp, f"kv bf512 mismatch at chunk {ch}"

    r_kv_gpu = f3.public_filler_root_gpu(kv_gpu, slice_chunks=1024)
    r_kv_cpu = c3.merkle_root_bytes(kv_cpu, leaf_key=None)
    assert r_kv_gpu == r_kv_cpu, "streaming public_filler_root_gpu(kv) != CPU"

    # Corrupt slots 3 and 11, reset ONLY those two, verify exact restoration
    kv_gpu[:, 3, :] = 0xAA
    kv_gpu[:, 11, :] = 0x55
    kv_gpu[:, 5, :] = 0x77  # untouched
    f3.reset_kv_slots_gpu(kv_gpu, torch.tensor([3, 11], dtype=torch.int32, device="cuda"), seed, nslots=n_slots, slot_bytes=slot_bytes, L=L)
    torch.cuda.synchronize()
    kv_after = kv_gpu.cpu().numpy()
    kv_orig = np.frombuffer(kv_cpu, dtype=np.uint8).reshape(L, n_slots, slot_bytes)
    assert np.array_equal(kv_after[:, 3, :], kv_orig[:, 3, :]), "reset slot 3 mismatch"
    assert np.array_equal(kv_after[:, 11, :], kv_orig[:, 11, :]), "reset slot 11 mismatch"
    assert np.all(kv_after[:, 5, :] == 0x77), "untouched slot 5 was overwritten"

    # 1d. hid_digests_v3_kernel GPU == CPU
    hid_t = torch.randn((7, 5120), dtype=torch.bfloat16, device="cuda")
    hd_gpu = l3.gpu_hid_digests(hid_t).cpu().numpy().view(np.uint8).reshape(7, 32)
    hid_raw = hid_t.cpu().view(torch.uint8).numpy()
    for i in range(7):
        assert hd_gpu[i].tobytes() == c3.hidden_row_digest(hid_raw[i].tobytes()), f"hid_digest mismatch row {i}"

    # 1e. kv_records_v3_kernel (canonical unkeyed kv_dig + keyed 104 B rec) + zero_ledger_slots
    k_rec = secrets.token_bytes(32)
    ledger = torch.zeros((n_slots, 8), dtype=torch.int32, device="cuda")
    slots_arr = np.array([2, 7, 13], dtype=np.uint32)
    origins = np.array([c3.ORIGIN_LOCAL_FWD, c3.ORIGIN_IMPORT, c3.ORIGIN_LOCAL_FWD], dtype=np.uint32)
    ords = np.array([0, 0, 1], dtype=np.uint32)
    reqs = np.array([1001, 2002, 1001], dtype=np.uint64)
    poss = np.array([0, 5, 1], dtype=np.uint32)
    toks = np.array([42, 99, 77], dtype=np.uint32)
    btags = np.array([0xABCD, 0xABCD, 0xABCD], dtype=np.uint64)
    aux = np.frombuffer(secrets.token_bytes(3 * 32), dtype=np.uint8).reshape(3, 32)

    out_kvd = torch.empty((3, 8), dtype=torch.int32, device="cuda")
    out_rec = l3.gpu_kv_records(
        kv_gpu, n_slots * slot_bytes, L, slot_bytes,
        origins, 9, slots_arr, ords, reqs, poss, toks, btags, aux, k_rec,
        ledger=ledger, out_kv_digs=out_kvd,
    )
    torch.cuda.synchronize()
    rec_np = out_rec.cpu().numpy().view(np.uint8).reshape(3, 32)
    kvd_np = out_kvd.cpu().numpy().view(np.uint8).reshape(3, 32)
    led_np = ledger.cpu().numpy().view(np.uint8).reshape(n_slots, 32)

    for i, s in enumerate(slots_arr):
        slot_bytes_all = kv_after[:, int(s), :].tobytes()
        exp_kvd = c3.kv_slot_digest(slot_bytes_all)
        assert kvd_np[i].tobytes() == exp_kvd, f"canonical kv_dig mismatch at row {i}"
        hdr = c3.pack_kv_header(int(origins[i]), 9, int(s), int(ords[i]), int(reqs[i]), int(poss[i]), int(toks[i]), int(btags[i]))
        exp_rec = c3.kv_record(k_rec, exp_kvd, aux[i].tobytes(), hdr)
        assert rec_np[i].tobytes() == exp_rec, f"104B kv_record mismatch at row {i}"
        assert led_np[int(s)].tobytes() == exp_rec, f"ledger scatter mismatch at slot {s}"

    l3.gpu_zero_ledger_slots(ledger, torch.tensor([7], dtype=torch.int32, device="cuda"))
    torch.cuda.synchronize()
    led_after = ledger.cpu().numpy().view(np.uint8).reshape(n_slots, 32)
    assert led_after[7].tobytes() == c3.ZERO32 and led_after[2].tobytes() == rec_np[0].tobytes()

    # 1f. gpu_merkle_levels_bytes == CPU merkle_levels_bytes (odd chunk count + keyed)
    sample_buf = secrets.token_bytes(13 * 1024 + 37)
    k_resp = secrets.token_bytes(32)
    lv_gpu = l3.gpu_merkle_levels_bytes(sample_buf, leaf_key=k_resp)
    lv_cpu = c3.merkle_levels_bytes(sample_buf, leaf_key=k_resp)
    assert lv_gpu == lv_cpu, "gpu_merkle_levels_bytes != CPU merkle_levels_bytes"

    # 1g. empty_ledger_root O(log n) matches exact Merkle root for odd & even n_slots
    for ns in (1, 2, 3, 7, 16, 17, 33, 64, 100):
        assert log3.empty_ledger_root(ns) == c3.merkle_root_from_leaves([c3.ZERO32] * ns), f"empty_ledger_root({ns})"

    print("[PASS] Standalone bf512_v3, hid_digests_v3, canonical-kv_dig kv_records_v3, merkle_levels_v3 GPU == CPU")


# ---------------------------------------------------------------------------
# 2. Helper: Build a Live-Simulated GPU Session (Real lane128_v3 + Merkle Roots)
# ---------------------------------------------------------------------------

def _make_pt(w_gpu: torch.Tensor, kv_gpu: torch.Tensor, pad_gpu: torch.Tensor, lay: lay3.ChallengedLayout) -> torch.Tensor:
    ptrs: List[int] = []
    for p in range(lay.w_pages):
        ptrs.append(w_gpu.data_ptr() + p * c3.PAGE_BYTES)
    for p in range(lay.kv_pages):
        ptrs.append(kv_gpu.data_ptr() + p * c3.PAGE_BYTES)
    for p in range(lay.pad_pages):
        ptrs.append(pad_gpu.data_ptr() + p * c3.PAGE_BYTES)
    return torch.tensor(ptrs, dtype=torch.int64, device="cuda")


def _apply_paused_image_gpu(
    kv_base: np.ndarray,
    f_kv_arr: np.ndarray,
    step_arch: ph3.StepArchive | None,
    l: int,
    r_done: int,
    i_done: int,
) -> np.ndarray:
    """Materialize the exact paused KV image [L, n_slots, slot_bytes] at (l, r_done, i_done)."""
    img = kv_base.copy()
    if l == c3.IDLE_LAYER_SENTINEL:
        return img
    assert step_arch is not None
    plan = step_arch.plan
    for s in plan.reset_slots[:r_done]:
        img[:, s, :] = f_kv_arr[:, s, :]
    for s in plan.incoming_slots[:i_done]:
        sw = step_arch.slot_writes[s]
        img[:, s, :] = np.frombuffer(sw.kv_slot_bytes, dtype=np.uint8).reshape(img.shape[0], img.shape[2])
    if l > 0:
        for s in plan.written_slots:
            sw = step_arch.slot_writes[s]
            slot_arr = np.frombuffer(sw.kv_slot_bytes, dtype=np.uint8).reshape(img.shape[0], img.shape[2])
            img[:l, s, :] = slot_arr[:l, :]
    return img


def build_two_session_scenario():
    """Build compatible Prefill (P) + Decode (D) V3 sessions sharing W, independent K_rec_P != K_rec_D."""
    # Geometry: G=4, npages=4 -> w=1 page (2 MiB), kv=2 pages (4 MiB: L=64, n_slots=32, slot_bytes=2048), pad=1 page (2 MiB)
    L, n_slots, slot_bytes, G = 64, 32, 2048, 4
    lay = lay3.ChallengedLayout(w_pages=1, kv_pages=2, pad_pages=1, L=L, n_slots=n_slots, slot_bytes=slot_bytes, G=G)
    nlanes, S, C = 32, 8, 2  # small fast geometry covering all 4 slices and multi-round C=2
    hidden_bytes = 256
    forward_oracle, output_oracle = make_oracles(L, slot_bytes, hidden_bytes)

    # Shared model weights & K_w across compatible prefill and decode workers!
    k_w = secrets.token_bytes(32)
    w_bytes = secrets.token_bytes(lay.w_pages * c3.PAGE_BYTES)
    w_gpu = torch.from_numpy(np.frombuffer(w_bytes, dtype=np.uint8).copy()).to("cuda")
    w_levels = l3.gpu_merkle_levels_bytes(w_bytes, leaf_key=k_w)
    w_root = w_levels[-1][0]
    profile_hash = blake3.blake3(b"PoE/v3/test-profile-qwen3-toy").digest()

    def init_unit(role: str, session_id: bytes):
        k_rec = secrets.token_bytes(32)
        k_resp = secrets.token_bytes(32)
        filler_seed = secrets.token_bytes(32)
        kv_gpu = torch.empty((L, n_slots, slot_bytes), dtype=torch.uint8, device="cuda")
        pad_gpu = torch.empty(lay.pad_pages * c3.PAGE_BYTES, dtype=torch.uint8, device="cuda")
        f3.fill_kv_gpu(kv_gpu, filler_seed, slot_bytes=slot_bytes, L=L)
        f3.fill_pad_gpu(pad_gpu, filler_seed)
        torch.cuda.synchronize()
        f_kv_bytes = kv_gpu.cpu().numpy().tobytes()
        f_pad_bytes = pad_gpu.cpu().numpy().tobytes()
        f_kv_lvls = l3.gpu_merkle_levels_bytes(f_kv_bytes, leaf_key=None)
        f_pad_lvls = l3.gpu_merkle_levels_bytes(f_pad_bytes, leaf_key=None)
        f_kv_root = f_kv_lvls[-1][0]
        f_pad_root = f_pad_lvls[-1][0]
        setup = lay3.SetupRecord(
            session_id=session_id, role=role, profile_hash=profile_hash, layout=lay,
            gpu_total_bytes=lay.challenged_bytes + (2 << 20),
            profile_expected_remainder=2 << 20, remainder_tolerance=1 << 20,
            nlanes=nlanes, S=S, C=C,
            k_commit=c3.key_commitment(k_w, k_rec, k_resp),
            filler_seed=filler_seed, w_root=w_root, f_kv_root=f_kv_root, f_pad_root=f_pad_root,
            kv_encoding_tag=7,
        )
        lam0_lvls = c3.merkle_levels_from_leaves([c3.ZERO32] * n_slots)
        return dict(
            setup=setup, k_rec=k_rec, k_resp=k_resp,
            kv_gpu=kv_gpu, pad_gpu=pad_gpu,
            f_kv_bytes=f_kv_bytes, f_pad_bytes=f_pad_bytes,
            f_kv_arr=np.frombuffer(f_kv_bytes, dtype=np.uint8).reshape(L, n_slots, slot_bytes),
            f_kv_lvls=f_kv_lvls, f_pad_lvls=f_pad_lvls,
            lam0_lvls=lam0_lvls, lam0=lam0_lvls[-1][0],
        )

    # ---------------- Session P (Prefill worker) ----------------
    sid_P = blake3.blake3(b"session-prefill-P").digest()
    uP = init_unit("prefill", sid_P)
    assert uP["setup"].role == "prefill"

    prompt_toks = [101, 202, 303]
    req_id = (1 << 63) | 4242  # Round 08: test high-bit-set 64-bit private req_id across producer->consumer!
    batch_tag_P = 0x1111
    gen_tag = 0x9001

    plan_P1 = lay3.StepPlan(reset_slots=(), incoming_slots=(), written_slots=(0, 1, 2))
    s_P1 = plan_P1.commitment()
    slot_writes_P1: Dict[int, ph3.SlotWriteRecord] = {}
    local_rows_P1: List[c3.StepLocalRow] = []
    led_P1 = [c3.ZERO32] * n_slots
    kv_P1_arr = uP["f_kv_arr"].copy()

    for idx, (s, tok) in enumerate(zip(plan_P1.written_slots, prompt_toks)):
        pref = tuple(prompt_toks[:idx + 1])
        kv_slot, hid_row = toy_forward_tensors(w_root, pref, idx, tok, batch_tag_P, L, slot_bytes, hidden_bytes)
        kvd = c3.kv_slot_digest(kv_slot)
        hd = c3.hidden_row_digest(hid_row)
        hdr = c3.pack_kv_header(c3.ORIGIN_LOCAL_FWD, 1, s, idx, req_id, idx, tok, batch_tag_P)
        rec = c3.kv_record(uP["k_rec"], kvd, hd, hdr)
        led_P1[s] = rec
        kv_P1_arr[:, s, :] = np.frombuffer(kv_slot, dtype=np.uint8).reshape(L, slot_bytes)
        slot_writes_P1[s] = ph3.SlotWriteRecord(
            step=1, slot=s, origin_kind=c3.ORIGIN_LOCAL_FWD,
            rec=rec, kv_dig=kvd, aux_dig=hd, hdr_bytes=hdr,
            kv_slot_bytes=kv_slot, prefix_tokens=pref, hidden_row_bytes=hid_row,
        )
        local_rows_P1.append(
            c3.StepLocalRow(
                batch_row_ord=idx, req_id=req_id, pos=idx, tok=tok,
                prefix_ref=c3.prefix_hash(pref), prefix_len=len(pref), slot=s, rec=rec,
            )
        )

    # First generated token emitted at end of prefill (from last prompt row idx=2 -> pred_pos=3)
    first_gen_tok = toy_output_token(w_root, slot_writes_P1[2].hidden_row_bytes, gen_tag)  # type: ignore[arg-type]
    out_P1 = (
        c3.StepOutputRow(
            out_ord=0, producing_row_ord=2, req_id=req_id, pred_pos=3,
            emitted_tok=first_gen_tok, gen_settings_tag=gen_tag, is_final=0,
            hid_dig=slot_writes_P1[2].aux_dig,
        ),
    )
    meta_P1 = c3.StepCompletionMeta(
        session_id=sid_P, step=1, profile_hash=profile_hash, s_t=s_P1,
        batch_tag=batch_tag_P, n_reset=0, n_import=0, n_write=3,
        local_rows=tuple(local_rows_P1), import_rows=(), outputs=out_P1,
    )
    m_P1, rr_P1, ir_P1, or_P1, rlv_P1, ilv_P1, olv_P1 = meta_P1.build_trees()
    led_lvls_P1 = c3.merkle_levels_from_leaves(led_P1)
    lam_P1 = led_lvls_P1[-1][0]
    arch_step_P1 = ph3.StepArchive(
        step=1, plan=plan_P1, meta=meta_P1, ledger_leaves=led_P1, ledger_levels=led_lvls_P1,
        slot_writes=slot_writes_P1, active_at_end=dict(slot_writes_P1),
        rows_root=rr_P1, imps_root=ir_P1, outs_root=or_P1,
        row_lvls=rlv_P1, imp_lvls=ilv_P1, out_lvls=olv_P1,
    )

    # Run real GPU lane128_v3 challenges on Session P (idle T=0, mid-step l=32, idle T=1)
    chal_P = l3.LaneChallengeV3(_make_pt(w_gpu, uP["kv_gpu"], uP["pad_gpu"], lay), G=G, nlanes=nlanes, S=S, C=C, k_resp=uP["k_resp"])
    reply_ck_P: Dict[int, bytes] = {}
    entries_P: List[log3.LogMessage] = []
    ts = 1_000_000_000
    entries_P.append(log3.GenesisMsg(ts, uP["lam0"], uP["setup"].setup_hash()))
    r0_P = c3.chain_init(uP["setup"].setup_hash(), uP["lam0"])

    def answer_gpu(chal_obj: l3.LaneChallengeV3, kv_gpu_t: torch.Tensor, img_arr: np.ndarray,
                   cid: int, T: int, l: int, r_done: int, i_done: int, ck_store: Dict[int, bytes],
                   entries: List[log3.LogMessage], cur_ts: int, lat_ns: int = 2_000_000) -> int:
        kv_gpu_t.copy_(torch.from_numpy(np.array(img_arr, copy=True)).to("cuda"))
        nonce = secrets.token_bytes(32)
        entries.append(log3.NonceMsg(cur_ts, cid, nonce))
        eff = c3.effective_nonce(nonce, T, l, r_done, i_done)
        root = chal_obj.answer(eff)
        torch.cuda.synchronize()
        ck_store[cid] = chal_obj.ck.cpu().numpy().view(np.uint8).tobytes()
        entries.append(log3.ReplyMsg(cur_ts + lat_ns, cid, T, l, r_done, i_done, root))
        return cur_ts + lat_ns + 500_000

    ts = answer_gpu(chal_P, uP["kv_gpu"], uP["f_kv_arr"], 1, 0, -1, 0, 0, reply_ck_P, entries_P, ts + 1_000_000)
    entries_P.append(log3.AnnounceMsg(ts, 1, s_P1))
    ts += 500_000
    mid_P = _apply_paused_image_gpu(uP["f_kv_arr"], uP["f_kv_arr"], arch_step_P1, 32, 0, 0)
    ts = answer_gpu(chal_P, uP["kv_gpu"], mid_P, 2, 0, 32, 0, 0, reply_ck_P, entries_P, ts)
    r1_P = c3.chain_step(r0_P, 1, 3, lam_P1, m_P1, s_t=s_P1)
    entries_P.append(log3.CommitMsg(ts, 1, lam_P1, 3, m_P1, r1_P))
    ts += 500_000
    ts = answer_gpu(chal_P, uP["kv_gpu"], kv_P1_arr, 3, 1, -1, 0, 0, reply_ck_P, entries_P, ts)

    log_P = log3.WitnessLog(
        setup=uP["setup"], entries=tuple(entries_P),
        start_ns=1_000_000_000, end_ns=ts + 1_000_000,
        receipt=log3.seal_log(uP["setup"].setup_hash(), entries_P, 1_000_000_000, ts + 1_000_000),
    )
    arch_P = ph3.SessionProverArchive(
        setup=uP["setup"], k_w=k_w, k_rec=uP["k_rec"], k_resp=uP["k_resp"],
        w_bytes=w_bytes, f_kv_bytes=uP["f_kv_bytes"], f_pad_bytes=uP["f_pad_bytes"],
        w_levels=w_levels, f_kv_levels=uP["f_kv_lvls"], f_pad_levels=uP["f_pad_lvls"],
        lam0_levels=uP["lam0_lvls"], steps={1: arch_step_P1}, reply_ck_bytes=reply_ck_P,
    )

    # ---------------- Session D (Decode worker, INDEPENDENT K_rec_D != K_rec_P!) ----------------
    sid_D = blake3.blake3(b"session-decode-D").digest()
    uD = init_unit("decode", sid_D)
    assert uD["k_rec"] != uP["k_rec"] and uD["k_resp"] != uP["k_resp"]

    # Step D1: write two dummy old slots (10, 11) so step D2 can reset them, plus realistic multi-step evolution!
    batch_tag_D1 = 0x2221
    plan_D1 = lay3.StepPlan(reset_slots=(), incoming_slots=(), written_slots=(10, 11))
    s_D1 = plan_D1.commitment()
    slot_writes_D1: Dict[int, ph3.SlotWriteRecord] = {}
    local_rows_D1: List[c3.StepLocalRow] = []
    led_D1 = [c3.ZERO32] * n_slots
    kv_D1_arr = uD["f_kv_arr"].copy()
    for idx, (s, tok) in enumerate(((10, 701), (11, 702))):
        pref = (701,) if idx == 0 else (701, 702)
        kv_slot, hid_row = toy_forward_tensors(w_root, pref, idx, tok, batch_tag_D1, L, slot_bytes, hidden_bytes)
        kvd, hd = c3.kv_slot_digest(kv_slot), c3.hidden_row_digest(hid_row)
        hdr = c3.pack_kv_header(c3.ORIGIN_LOCAL_FWD, 1, s, idx, 9999, idx, tok, batch_tag_D1)
        rec = c3.kv_record(uD["k_rec"], kvd, hd, hdr)
        led_D1[s] = rec
        kv_D1_arr[:, s, :] = np.frombuffer(kv_slot, dtype=np.uint8).reshape(L, slot_bytes)
        slot_writes_D1[s] = ph3.SlotWriteRecord(
            step=1, slot=s, origin_kind=c3.ORIGIN_LOCAL_FWD,
            rec=rec, kv_dig=kvd, aux_dig=hd, hdr_bytes=hdr,
            kv_slot_bytes=kv_slot, prefix_tokens=pref, hidden_row_bytes=hid_row,
        )
        local_rows_D1.append(
            c3.StepLocalRow(idx, 9999, idx, tok, c3.prefix_hash(pref), len(pref), s, rec)
        )
    meta_D1 = c3.StepCompletionMeta(
        session_id=sid_D, step=1, profile_hash=profile_hash, s_t=s_D1,
        batch_tag=batch_tag_D1, n_reset=0, n_import=0, n_write=2,
        local_rows=tuple(local_rows_D1), import_rows=(), outputs=(),
    )
    m_D1, rr_D1, ir_D1, or_D1, rlv_D1, ilv_D1, olv_D1 = meta_D1.build_trees()
    led_lvls_D1 = c3.merkle_levels_from_leaves(led_D1)
    lam_D1 = led_lvls_D1[-1][0]
    arch_step_D1 = ph3.StepArchive(
        step=1, plan=plan_D1, meta=meta_D1, ledger_leaves=led_D1, ledger_levels=led_lvls_D1,
        slot_writes=slot_writes_D1, active_at_end=dict(slot_writes_D1),
        rows_root=rr_D1, imps_root=ir_D1, outs_root=or_D1,
        row_lvls=rlv_D1, imp_lvls=ilv_D1, out_lvls=olv_D1,
    )

    # Step D2: reset (10, 11), IMPORT 3 KV slots from P (0,1,2 -> 4,5,6), LOCAL_FWD decode token first_gen_tok -> slot 7, emit final token!
    batch_tag_D2 = 0x2222
    plan_D2 = lay3.StepPlan(reset_slots=(10, 11), incoming_slots=(4, 5, 6), written_slots=(7,))
    s_D2 = plan_D2.commitment()
    led_D2 = list(led_D1)
    kv_D2_arr = kv_D1_arr.copy()
    active_D2 = dict(slot_writes_D1)
    for rs in plan_D2.reset_slots:
        led_D2[rs] = c3.ZERO32
        kv_D2_arr[:, rs, :] = uD["f_kv_arr"][:, rs, :]
        active_D2.pop(rs, None)

    slot_writes_D2: Dict[int, ph3.SlotWriteRecord] = {}
    import_rows_D2: List[c3.StepImportRow] = []
    for imp_ord, (prod_s, cons_s) in enumerate(zip((0, 1, 2), plan_D2.incoming_slots)):
        psw = slot_writes_P1[prod_s]
        plrow = local_rows_P1[imp_ord]
        pref_ref = plrow.prefix_ref
        pref_binding = c3.prod_rec_ref(
            sid_P, 1, prod_s, w_root, pref_ref, plrow.pos, uD["setup"].kv_encoding_tag
        )
        hdr = c3.pack_kv_header(c3.ORIGIN_IMPORT, 2, cons_s, imp_ord, req_id, plrow.pos, plrow.tok, batch_tag_D2)
        # Canonical unkeyed kv_dig reused verbatim under consumer's independent K_rec_D!
        rec_c = c3.kv_record(uD["k_rec"], psw.kv_dig, pref_binding, hdr)
        led_D2[cons_s] = rec_c
        kv_D2_arr[:, cons_s, :] = np.frombuffer(psw.kv_slot_bytes, dtype=np.uint8).reshape(L, slot_bytes)
        sw_c = ph3.SlotWriteRecord(
            step=2, slot=cons_s, origin_kind=c3.ORIGIN_IMPORT,
            rec=rec_c, kv_dig=psw.kv_dig, aux_dig=pref_binding, hdr_bytes=hdr,
            kv_slot_bytes=psw.kv_slot_bytes,
            producer_session_id=sid_P, producer_step=1, producer_slot=prod_s,
            producer_prefix_ref=pref_ref, producer_pos=plrow.pos,
        )
        slot_writes_D2[cons_s] = sw_c
        active_D2[cons_s] = sw_c
        import_rows_D2.append(c3.StepImportRow(imp_ord, cons_s, req_id, pref_binding, rec_c))

    # Local decode forward on first_gen_tok (pos=3, with cross-session prev_gen_session_id = sid_P!)
    dec_pref = tuple(prompt_toks + [first_gen_tok])
    kv_slot_d, hid_row_d = toy_forward_tensors(w_root, dec_pref, 3, first_gen_tok, batch_tag_D2, L, slot_bytes, hidden_bytes)
    kvd_d, hd_d = c3.kv_slot_digest(kv_slot_d), c3.hidden_row_digest(hid_row_d)
    hdr_d = c3.pack_kv_header(c3.ORIGIN_LOCAL_FWD, 2, 7, 0, req_id, 3, first_gen_tok, batch_tag_D2)
    rec_d = c3.kv_record(uD["k_rec"], kvd_d, hd_d, hdr_d)
    led_D2[7] = rec_d
    kv_D2_arr[:, 7, :] = np.frombuffer(kv_slot_d, dtype=np.uint8).reshape(L, slot_bytes)
    sw_d = ph3.SlotWriteRecord(
        step=2, slot=7, origin_kind=c3.ORIGIN_LOCAL_FWD,
        rec=rec_d, kv_dig=kvd_d, aux_dig=hd_d, hdr_bytes=hdr_d,
        kv_slot_bytes=kv_slot_d, prefix_tokens=dec_pref, hidden_row_bytes=hid_row_d,
    )
    slot_writes_D2[7] = sw_d
    active_D2[7] = sw_d
    local_rows_D2 = (
        c3.StepLocalRow(
            batch_row_ord=0, req_id=req_id, pos=3, tok=first_gen_tok,
            prefix_ref=c3.prefix_hash(dec_pref), prefix_len=len(dec_pref), slot=7, rec=rec_d,
            prev_gen_session_id=sid_P, prev_gen_step=1, prev_gen_out_ord=0,
        ),
    )
    final_tok = toy_output_token(w_root, hid_row_d, gen_tag)
    out_D2 = (
        c3.StepOutputRow(
            out_ord=0, producing_row_ord=0, req_id=req_id, pred_pos=4,
            emitted_tok=final_tok, gen_settings_tag=gen_tag, is_final=1,
            hid_dig=hd_d,
        ),
    )
    meta_D2 = c3.StepCompletionMeta(
        session_id=sid_D, step=2, profile_hash=profile_hash, s_t=s_D2,
        batch_tag=batch_tag_D2, n_reset=2, n_import=3, n_write=1,
        local_rows=local_rows_D2, import_rows=tuple(import_rows_D2), outputs=out_D2,
    )
    m_D2, rr_D2, ir_D2, or_D2, rlv_D2, ilv_D2, olv_D2 = meta_D2.build_trees()
    led_lvls_D2 = c3.merkle_levels_from_leaves(led_D2)
    lam_D2 = led_lvls_D2[-1][0]
    arch_step_D2 = ph3.StepArchive(
        step=2, plan=plan_D2, meta=meta_D2, ledger_leaves=led_D2, ledger_levels=led_lvls_D2,
        slot_writes=slot_writes_D2, active_at_end=active_D2,
        rows_root=rr_D2, imps_root=ir_D2, outs_root=or_D2,
        row_lvls=rlv_D2, imp_lvls=ilv_D2, out_lvls=olv_D2,
    )

    chal_D = l3.LaneChallengeV3(_make_pt(w_gpu, uD["kv_gpu"], uD["pad_gpu"], lay), G=G, nlanes=nlanes, S=S, C=C, k_resp=uD["k_resp"])
    reply_ck_D: Dict[int, bytes] = {}
    entries_D: List[log3.LogMessage] = []
    ts_D = 2_000_000_000
    entries_D.append(log3.GenesisMsg(ts_D, uD["lam0"], uD["setup"].setup_hash()))
    r0_D = c3.chain_init(uD["setup"].setup_hash(), uD["lam0"])
    entries_D.append(log3.AnnounceMsg(ts_D + 100_000, 1, s_D1))
    r1_D = c3.chain_step(r0_D, 1, 2, lam_D1, m_D1, s_t=s_D1)
    entries_D.append(log3.CommitMsg(ts_D + 500_000, 1, lam_D1, 2, m_D1, r1_D))
    ts_D += 1_000_000

    # Announce step D2 and answer 4 reachable live pauses: partial reset -> partial import -> mid-forward -> post-commit idle
    entries_D.append(log3.AnnounceMsg(ts_D, 2, s_D2))
    ts_D += 500_000
    for cid, (l_v, rd_v, id_v) in enumerate(((0, 1, 0), (0, 2, 2), (32, 2, 3)), start=1):
        img = _apply_paused_image_gpu(kv_D1_arr, uD["f_kv_arr"], arch_step_D2, l_v, rd_v, id_v)
        ts_D = answer_gpu(chal_D, uD["kv_gpu"], img, cid, 1, l_v, rd_v, id_v, reply_ck_D, entries_D, ts_D)

    r2_D = c3.chain_step(r1_D, 2, 1, lam_D2, m_D2, s_t=s_D2)
    entries_D.append(log3.CommitMsg(ts_D, 2, lam_D2, 1, m_D2, r2_D))
    ts_D += 500_000
    ts_D = answer_gpu(chal_D, uD["kv_gpu"], kv_D2_arr, 4, 2, -1, 0, 0, reply_ck_D, entries_D, ts_D)

    log_D = log3.WitnessLog(
        setup=uD["setup"], entries=tuple(entries_D),
        start_ns=2_000_000_000, end_ns=ts_D + 1_000_000,
        receipt=log3.seal_log(uD["setup"].setup_hash(), entries_D, 2_000_000_000, ts_D + 1_000_000),
    )
    arch_D = ph3.SessionProverArchive(
        setup=uD["setup"], k_w=k_w, k_rec=uD["k_rec"], k_resp=uD["k_resp"],
        w_bytes=w_bytes, f_kv_bytes=uD["f_kv_bytes"], f_pad_bytes=uD["f_pad_bytes"],
        w_levels=w_levels, f_kv_levels=uD["f_kv_lvls"], f_pad_levels=uD["f_pad_lvls"],
        lam0_levels=uD["lam0_lvls"], steps={1: arch_step_D1, 2: arch_step_D2}, reply_ck_bytes=reply_ck_D,
    )

    return log_P, arch_P, log_D, arch_D, forward_oracle, output_oracle


def test_two_session_e2e_and_tampers() -> None:
    log_P, arch_P, log_D, arch_D, fwd_oracle, out_oracle = build_two_session_scenario()
    timing = log3.TimingPolicy(
        d1_ns=5_000_000, d2_ns=10_000_000, hard_close_ns=20_000_000,
        max_slightly_late=1, max_very_late=0, max_span_ns=50_000_000, span_k=0,
    )
    policy = a3.AuditPolicy(
        timing=timing, reply_fraction=1.0, intervals_per_reply=16, balanced_slices=True,
        coupled_draws_per_reply=32, kv_overlap_scope_only=True,
        residency_draws_per_reply=48, output_draws_per_session=4, min_challenges=1,
    )
    archives = {arch_P.setup.session_id: arch_P, arch_D.setup.session_id: arch_D}

    # Honest 2-session audit MUST Accept and exercise all 3 branches + producer closure + outputs!
    rep = a3.audit_sessions([log_P, log_D], archives, policy, fwd_oracle, out_oracle)
    assert rep.verdict == a3.VERDICT_ACCEPT, f"honest 2-session audit failed: {rep.verdict} {rep.reasons}"
    st = rep.stats
    assert st.check1_intervals_verified == 7 * 16
    assert st.coupled_non_kv_or_filler > 0 and st.coupled_local_fwd > 0 and st.coupled_import > 0
    assert st.residency_filler > 0 and st.residency_local_fwd > 0 and st.residency_import > 0
    assert st.output_draws_verified == 2
    assert st.producer_obligations_closed >= 1
    print(
        f"[PASS] Honest 2-session Prefill->IMPORT->Decode E2E Accept "
        f"(C1={st.check1_intervals_verified}, coupled=[non_kv={st.coupled_non_kv_or_filler}, "
        f"fwd={st.coupled_local_fwd}, imp={st.coupled_import}], "
        f"res=[fill={st.residency_filler}, fwd={st.residency_local_fwd}, imp={st.residency_import}], "
        f"out={st.output_draws_verified}, prod_closed={st.producer_obligations_closed})"
    )

    # ---------------- Tamper & 4-Way Verdict Suite ----------------
    # T1: Tampered receipt
    bad_rec_log = log3.WitnessLog(log_D.setup, log_D.entries, log_D.start_ns, log_D.end_ns, bytes([log_D.receipt[0] ^ 1]) + log_D.receipt[1:])
    assert a3.audit_sessions([log_P, bad_rec_log], archives, policy, fwd_oracle, out_oracle).verdict == a3.VERDICT_REJECT

    # T2: Missing successor commit(T+1) for mid-step reply
    no_succ_entries = [m for m in log_D.entries if not (isinstance(m, log3.CommitMsg) and m.t == 2) and not (isinstance(m, (log3.NonceMsg, log3.ReplyMsg)) and m.cid == 4)]
    no_succ_log = log3.WitnessLog(log_D.setup, tuple(no_succ_entries), log_D.start_ns, log_D.end_ns, log3.seal_log(log_D.setup.setup_hash(), no_succ_entries, log_D.start_ns, log_D.end_ns))
    r2 = a3.audit_sessions([log_P, no_succ_log], archives, policy, fwd_oracle, out_oracle)
    assert r2.verdict == a3.VERDICT_REJECT and any("successor closure" in s for s in r2.reasons)

    # T3: Unreachable sequential phase (i_done=1 while r_done=1 < n_reset=2)
    unreach_entries = list(log_D.entries)
    for idx, m in enumerate(unreach_entries):
        if isinstance(m, log3.ReplyMsg) and m.cid == 1:
            unreach_entries[idx] = log3.ReplyMsg(m.ts_ns, m.cid, m.T, 0, 1, 1, m.response_root)
    unreach_log = log3.WitnessLog(log_D.setup, tuple(unreach_entries), log_D.start_ns, log_D.end_ns, log3.seal_log(log_D.setup.setup_hash(), unreach_entries, log_D.start_ns, log_D.end_ns))
    r3 = a3.audit_sessions([log_P, unreach_log], archives, policy, fwd_oracle, out_oracle)
    assert r3.verdict == a3.VERDICT_REJECT and any("sequential phase violation" in s for s in r3.reasons)

    # T4: Non-monotonic progress across replies in same step
    nonmono_entries = list(log_D.entries)
    for idx, m in enumerate(nonmono_entries):
        if isinstance(m, log3.ReplyMsg) and m.cid == 2:
            nonmono_entries[idx] = log3.ReplyMsg(m.ts_ns, m.cid, m.T, 0, 0, 0, m.response_root)
    nonmono_log = log3.WitnessLog(log_D.setup, tuple(nonmono_entries), log_D.start_ns, log_D.end_ns, log3.seal_log(log_D.setup.setup_hash(), nonmono_entries, log_D.start_ns, log_D.end_ns))
    r4 = a3.audit_sessions([log_P, nonmono_log], archives, policy, fwd_oracle, out_oracle)
    assert r4.verdict == a3.VERDICT_REJECT and any("non-monotonic" in s for s in r4.reasons)

    # T5: Two-band latency cap violation & B_k span violation
    strict_timing = log3.TimingPolicy(d1_ns=1_000_000, d2_ns=3_000_000, hard_close_ns=5_000_000, max_slightly_late=0, max_very_late=0)
    r5 = log3.verify_public_log(log_D, strict_timing)
    assert not r5.ok and any("slightly_late" in s for s in r5.errors)
    span_timing = log3.TimingPolicy(d1_ns=5_000_000, d2_ns=10_000_000, hard_close_ns=20_000_000, max_span_ns=1_000_000, span_k=0)
    r5b = log3.verify_public_log(log_D, span_timing)
    assert not r5b.ok and any("continuous span" in s for s in r5b.errors)

    # T6: Setup account check violation
    bad_setup = lay3.SetupRecord(**{**log_D.setup.__dict__, "gpu_total_bytes": log_D.setup.layout.challenged_bytes + (10 << 20)})
    r6 = log3.verify_public_log(log3.WitnessLog(bad_setup, log_D.entries, log_D.start_ns, log_D.end_ns, log3.seal_log(bad_setup.setup_hash(), log_D.entries, log_D.start_ns, log_D.end_ns)), timing)
    assert not r6.ok and any("account check" in s for s in r6.errors)

    # T7: Check 1 tampered eff_nonce & tampered chunk byte & tampered C_draw branch
    ch_d3 = rep.public_results[arch_D.setup.session_id].challenges[2]  # mid-step l=32
    pub_c1 = ck1.Check1PublicInputs(
        setup=arch_D.setup, nonce=ch_d3.nonce, eff_nonce=ch_d3.eff_nonce,
        obs_id=ch_d3.cid, T=ch_d3.T, l=ch_d3.l, r_done=ch_d3.r_done, i_done=ch_d3.i_done,
        lam_T=ch_d3.lam_T, lam_T1=ch_d3.lam_T1, s_T1=ch_d3.s_T1, n_T1=ch_d3.n_T1,
        response_root=ch_d3.response_root, lane=1, ck_idx=1,
        draw_targets=(ck1.DrawTarget(1, 0, 0),),
    )
    wit_c1 = arch_D.build_check1_witness(pub_c1, ch_d3.cid)
    assert ck1.verify_check1_interval(pub_c1, wit_c1)[0]

    bad_eff_pub = ck1.Check1PublicInputs(**{**pub_c1.__dict__, "eff_nonce": bytes([pub_c1.eff_nonce[0] ^ 1]) + pub_c1.eff_nonce[1:]})
    assert not ck1.verify_check1_interval(bad_eff_pub, wit_c1)[0]

    op0 = wit_c1.rounds_openings[0][0]
    bad_op0 = ck1.ChunkOpening(**{**op0.__dict__, "data": bytes([op0.data[0] ^ 1]) + op0.data[1:]})
    bad_rounds = ((bad_op0,) + wit_c1.rounds_openings[0][1:],) + wit_c1.rounds_openings[1:]
    assert not ck1.verify_check1_interval(pub_c1, ck1.Check1Witness(**{**wit_c1.__dict__, "rounds_openings": bad_rounds}))[0]

    do0 = wit_c1.draw_outputs[0]
    bad_do0 = ck1.DrawOutput(**{**do0.__dict__, "branch_kind": (do0.branch_kind + 1) % 3})
    assert not ck1.verify_check1_interval(pub_c1, ck1.Check1Witness(**{**wit_c1.__dict__, "draw_outputs": (bad_do0,)}))[0]

    # T8: Check 2 tampered prefix_tokens / tampered prev_gen_feedback / tampered hidden_row_bytes / tampered emitted_tok
    auth_map = {
        sid: ck2.AuthenticatedSession(
            setup=archives[sid].setup, lam0=rep.public_results[sid].lam0,
            commits_by_step=rep.public_results[sid].commits_by_step,
            announces_by_step=rep.public_results[sid].announces_by_step,
        )
        for sid in archives
    }
    lcl = arch_D.build_local_fwd_claim(2, 7, archives)
    assert ck2.verify_local_fwd_claim(lcl, auth_map, fwd_oracle)[0]
    assert not ck2.verify_local_fwd_claim(ck2.LocalFwdClaim(**{**lcl.__dict__, "prefix_tokens": lcl.prefix_tokens[:-1] + (lcl.prefix_tokens[-1] ^ 1,)}), auth_map, fwd_oracle)[0]
    assert not ck2.verify_local_fwd_claim(ck2.LocalFwdClaim(**{**lcl.__dict__, "prev_gen_feedback": None}), auth_map, fwd_oracle)[0]

    # T8b (Round 08): Cross-session prev_gen_feedback rejects mismatched producer w_root!
    bad_w_setup = lay3.SetupRecord(**{**arch_P.setup.__dict__, "w_root": bytes([arch_P.setup.w_root[0] ^ 1]) + arch_P.setup.w_root[1:]})
    bad_w_auth = dict(auth_map)
    bad_w_auth[arch_P.setup.session_id] = ck2.AuthenticatedSession(
        setup=bad_w_setup, lam0=auth_map[arch_P.setup.session_id].lam0,
        commits_by_step=auth_map[arch_P.setup.session_id].commits_by_step,
        announces_by_step=auth_map[arch_P.setup.session_id].announces_by_step,
    )
    ok_bw, why_bw = ck2.verify_local_fwd_claim(lcl, bad_w_auth, fwd_oracle)
    assert not ok_bw and "W mismatch" in why_bw, f"expected cross-session W mismatch rejection, got {(ok_bw, why_bw)}"

    # T8c (Round 08): StepMetaOpening rejects mismatched s_t vs witness-logged AnnounceMsg!
    bad_ann_auth = dict(auth_map)
    bad_anns = dict(auth_map[arch_D.setup.session_id].announces_by_step)
    a2 = bad_anns[2]
    bad_anns[2] = log3.AnnounceMsg(a2.ts_ns, a2.t, bytes([a2.s_t[0] ^ 1]) + a2.s_t[1:])
    bad_ann_auth[arch_D.setup.session_id] = ck2.AuthenticatedSession(
        setup=arch_D.setup, lam0=auth_map[arch_D.setup.session_id].lam0,
        commits_by_step=auth_map[arch_D.setup.session_id].commits_by_step,
        announces_by_step=bad_anns,
    )
    ok_ba, why_ba = ck2.verify_local_fwd_claim(lcl, bad_ann_auth, fwd_oracle)
    assert not ok_ba and "s_t mismatch" in why_ba, f"expected s_t vs AnnounceMsg rejection, got {(ok_ba, why_ba)}"

    ocl = arch_D.build_output_claim(2, 0)
    assert ck2.verify_output_draw(ocl, auth_map, out_oracle)[0]
    assert not ck2.verify_output_draw(ck2.OutputDrawClaim(**{**ocl.__dict__, "hidden_row_bytes": bytes([ocl.hidden_row_bytes[0] ^ 1]) + ocl.hidden_row_bytes[1:]}), auth_map, out_oracle)[0]
    bad_out_row = c3.StepOutputRow(**{**ocl.output_row.__dict__, "emitted_tok": ocl.output_row.emitted_tok + 1})
    assert not ck2.verify_output_draw(ck2.OutputDrawClaim(**{**ocl.__dict__, "output_row": bad_out_row}), auth_map, out_oracle)[0]

    # T9: Producer session absent => Pending (if allow_pending=True) vs Reject (if allow_pending=False)
    rep_pend = a3.audit_sessions([log_D], {arch_D.setup.session_id: arch_D}, policy, fwd_oracle, out_oracle, allow_pending=True)
    assert rep_pend.verdict == a3.VERDICT_PENDING, f"expected Pending, got {rep_pend.verdict} {rep_pend.reasons}"
    rep_close_fail = a3.audit_sessions([log_D], {arch_D.setup.session_id: arch_D}, policy, fwd_oracle, out_oracle, allow_pending=False)
    assert rep_close_fail.verdict == a3.VERDICT_REJECT, f"expected Reject at closure, got {rep_close_fail.verdict}"

    # T10: Insufficient evidence enforced PER SESSION (even when another session has >= min_challenges!)
    empty_entries = [m for m in log_P.entries if not isinstance(m, (log3.NonceMsg, log3.ReplyMsg))]
    empty_log = log3.WitnessLog(log_P.setup, tuple(empty_entries), log_P.start_ns, log_P.end_ns, log3.seal_log(log_P.setup.setup_hash(), empty_entries, log_P.start_ns, log_P.end_ns))
    rep_insuf = a3.audit_sessions([empty_log, log_D], archives, policy, fwd_oracle, out_oracle)
    assert rep_insuf.verdict == a3.VERDICT_INSUFFICIENT, f"expected per-session Insufficient evidence, got {rep_insuf.verdict} {rep_insuf.reasons}"

    # T11 (Round 08): strict_single_socket rejects forged idle reply while an announce is pending
    bad_idle_entries = list(log_D.entries)
    for idx, m in enumerate(bad_idle_entries):
        if isinstance(m, log3.ReplyMsg) and m.cid == 1:
            bad_idle_entries[idx] = log3.ReplyMsg(m.ts_ns, m.cid, m.T, -1, 0, 0, m.response_root)
    bad_idle_log = log3.WitnessLog(log_D.setup, tuple(bad_idle_entries), log_D.start_ns, log_D.end_ns, log3.seal_log(log_D.setup.setup_hash(), bad_idle_entries, log_D.start_ns, log_D.end_ns))
    r11 = log3.verify_public_log(bad_idle_log, timing, strict_single_socket=True)
    assert not r11.ok and any("idle/pending mismatch" in s for s in r11.errors)

    # T12 (Round 08): WitnessLinkV3 readiness barrier, ordered b'E' drain, & non-starvable absolute pending timeout
    import tempfile, time as _time
    from accounting_v3.witness.witness_v3 import WitnessLinkV3, read_witness_log
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "w_drain.log"
        link = WitnessLinkV3(lp, log_P.setup.f_kv_root, log_P.setup.setup_hash(), rate_hz=80.0, start_delay_ns=2_000_000, reader=True)
        cid1, _ = link.nonces.get(timeout=5.0)
        # Send b'E' WHILE cid1 is still open, then reply to cid1 -> witness must drain cid1 and seal cleanly!
        link.socket.sendall(b"E")
        link.reply(cid1, 0, -1, 0, 0, bytes(32))
        rec_bytes = link.ctl.recv(32)
        link._finished = True
        link.close()
        assert len(rec_bytes) == 32 and (Path(td) / "witness.receipt").read_bytes() == rec_bytes

        # Non-starvable timeout: keep sending S frames while ignoring open nonce -> witness MUST time out (status 3)!
        lp2 = Path(td) / "w_timeout.log"
        link2 = WitnessLinkV3(lp2, log_P.setup.f_kv_root, log_P.setup.setup_hash(), rate_hz=100.0, reply_timeout_ns=80_000_000, start_delay_ns=2_000_000, reader=True)
        cid_t, _ = link2.nonces.get(timeout=5.0)
        for step_i in range(1, 8):
            try:
                link2.announce(step_i, bytes(32))
            except OSError:
                break
            _time.sleep(0.025)
        code = link2.child.wait(timeout=5.0)
        link2.socket.close()
        link2.ctl.close()
        assert code == 3, f"expected witness timeout exit code 3 despite S traffic, got {code}"

    print("[PASS] All 20 adversarial tamper, Round 08 hardening, witness drain/timeout & 4-way closure checks passed")


if __name__ == "__main__":
    test_isolation()
    test_bf512_and_merkle_kernels()
    test_two_session_e2e_and_tampers()
    print("=== ALL V3 CORE + M2B UNIFIED AUDIT TESTS PASSED ===")
