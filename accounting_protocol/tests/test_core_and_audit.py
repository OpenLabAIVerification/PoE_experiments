"""Comprehensive M1/M2b test suite for runtime-isolated Accounting Protocol v3."""
from __future__ import annotations

import os
import secrets
import struct
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import blake3
import numpy as np
import torch

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.core import filler_v3 as f3
from accounting_protocol.core import lane_v3 as l3
from accounting_protocol.verifier import audit_v3 as a3
from accounting_protocol.verifier import check1_v3 as ck1
from accounting_protocol.verifier import check2_v3 as ck2
from accounting_protocol.verifier import layout_v3 as lay3
from accounting_protocol.verifier import log_v3 as log3
from accounting_protocol.verifier import prover_helpers_v3 as ph3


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

def test_reference_vectors_v3() -> None:
    """Pin versioned v3.0 CRYPTO_AND_WIRE.md reference vectors (prefix, import, setup, seal) + C parity."""
    p0 = c3.prefix_root_empty()
    p1 = c3.prefix_extend(p0, 7)
    p2 = c3.prefix_extend(p1, 42)
    assert p0.hex() == "e9583bedba239eb94e65ebadb02de02de6db0cb4a3927999ac11962511119ae2"
    assert p1.hex() == "0934a79423fde189649396f613fceb19e78d4aad380a4bb7fce76a6354692743"
    assert p2.hex() == "9bc9b63c75038291ae71eda141c9e8e614fe6393ecdc2c642ebae429ef41d202"
    assert c3.prefix_hash([7, 42]) == p2

    prod_sid = bytes([0x11]) * 32
    w_root = bytes([0x22]) * 32
    imp_ref = c3.prod_rec_ref(prod_sid, 3, 19, w_root, p2, 1, 0)
    assert imp_ref.hex() == "355c113b359cad87cbd8bd97ed546843d507cb9a4d7ef9bcebfd3f4d2cbd3f92"

    # Cross-check C merkle_cpu.c import_prod_refs_fast matches Python prefix0/prefix_ext & prod_rec_ref!
    c_refs, c_final = c3.import_prod_refs_fast(
        np.asarray([7, 42], dtype=np.int32),
        prod_sid,
        np.asarray([1, 3], dtype=np.uint32),
        np.asarray([5, 19], dtype=np.uint32),
        w_root,
        0,
    )
    assert c_final == p2, "C import_prod_refs_fast final prefix_ref mismatch"
    assert c_refs[1].tobytes() == imp_ref, "C import_prod_refs_fast prod_rec_ref mismatch"

    lay = lay3.ChallengedLayout(w_pages=2, kv_pages=2, pad_pages=0, L=2, n_slots=1024, slot_bytes=2048, G=4)
    prof = {"unit": "decode", "weight_tails_digest": (bytes([0x99]) * 32).hex()}
    ph = lay3.profile_digest(prof)
    assert ph.hex() == "f5e95dcd9652edd1324119d3e12f135d335e43f9b76c9395ae330614e2a853e4"
    setup = lay3.SetupRecord(
        session_id=bytes([0x01]) * 32,
        role="decode",
        profile_hash=ph,
        layout=lay,
        gpu_total_bytes=lay.challenged_bytes + (4 << 20),
        profile_expected_remainder=4 << 20,
        remainder_tolerance=1 << 20,
        nlanes=16, S=10, C=1,
        k_commit=bytes([0x33]) * 32,
        filler_seed=bytes([0x44]) * 32,
        w_root=w_root,
        f_kv_root=bytes([0x55]) * 32,
        f_pad_root=bytes([0x66]) * 32,
        kv_encoding_tag=0,
        phase_order="sequential",
    )
    sh = setup.setup_hash()
    assert sh.hex() == "caab42aac119aafd3d89713a8e4858c60146c97485e1d984d52e63ef4c08134a"
    lam0 = bytes([0x77]) * 32
    entries = [
        log3.GenesisMsg(1000, lam0, sh),
        log3.NonceMsg(2000, 1, bytes([0x88]) * 32),
        log3.ReplyMsg(3000, 1, 0, -1, 0, 0, bytes([0xaa]) * 32),
    ]
    seal = log3.seal_log(sh, entries, 1000, 4000)
    assert seal.hex() == "53fc2e76f023ab735b8f3f0e24474812d665c491e05609e3f78905f2743078f1"
    print("[PASS] Versioned v3.0 CRYPTO_AND_WIRE reference vectors (prefix, import, setup, seal) + C parity")


def test_isolation() -> None:
    bad = [m for m in sys.modules if m in ("b3k", "chal", "verify", "seedfill", "vllm_obs") or "coverage_lab" in m]
    assert not bad, f"Legacy module leakage detected in sys.modules: {bad}"
    print("[PASS] Hard legacy import isolation (0 retired modules loaded)")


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

    # Shared model weights, K_w, & physical weight-tail digest across compatible prefill and decode workers!
    k_w = secrets.token_bytes(32)
    w_bytes = secrets.token_bytes(lay.w_pages * c3.PAGE_BYTES)
    w_gpu = torch.from_numpy(np.frombuffer(w_bytes, dtype=np.uint8).copy()).to("cuda")
    w_levels = l3.gpu_merkle_levels_bytes(w_bytes, leaf_key=k_w)
    w_root = w_levels[-1][0]
    shared_tail_hex = blake3.blake3(b"PoE/v3/test-weight-tails-physical").hexdigest()

    def init_unit(
        role: str,
        session_id: bytes,
        *,
        tail_hex: str = shared_tail_hex,
        k_rec: bytes | None = None,
        k_resp: bytes | None = None,
        k_w_override: bytes | None = None,
    ):
        k_w_u = k_w if k_w_override is None else k_w_override
        k_rec = secrets.token_bytes(32) if k_rec is None else k_rec
        k_resp = secrets.token_bytes(32) if k_resp is None else k_resp
        prof = {"unit": role, "toy": True, "weight_tails_digest": tail_hex}
        profile_hash = lay3.profile_digest(prof)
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
            k_commit=c3.key_commitment(k_w_u, k_rec, k_resp),
            filler_seed=filler_seed, w_root=w_root, f_kv_root=f_kv_root, f_pad_root=f_pad_root,
            kv_encoding_tag=7,
        )
        lam0_lvls = c3.merkle_levels_from_leaves([c3.ZERO32] * n_slots)
        return dict(
            setup=setup, profile=prof, profile_hash=profile_hash,
            k_w=k_w_u, k_rec=k_rec, k_resp=k_resp,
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
        session_id=sid_P, step=1, profile_hash=uP["profile_hash"], s_t=s_P1,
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

    # ---------------- Consumer Builder (shared by D, D2, D_bad, D_fb) ----------------
    def build_consumer(
        label: str,
        *,
        forged_import_prefix: bool = False,
        include_imports: bool = True,
        tail_hex: str = shared_tail_hex,
        k_rec: bytes | None = None,
        k_resp: bytes | None = None,
    ):
        sid_C = blake3.blake3(f"session-decode-{label}".encode()).digest()
        uC = init_unit("decode", sid_C, tail_hex=tail_hex, k_rec=k_rec, k_resp=k_resp)
        prof_h_C = uC["profile_hash"]

        # Step 1: write two dummy old slots (10, 11) so step 2 can reset them
        batch_tag_1 = 0x2221
        plan_1 = lay3.StepPlan(reset_slots=(), incoming_slots=(), written_slots=(10, 11))
        s_1 = plan_1.commitment()
        slot_writes_1: Dict[int, ph3.SlotWriteRecord] = {}
        local_rows_1: List[c3.StepLocalRow] = []
        led_1 = [c3.ZERO32] * n_slots
        kv_1_arr = uC["f_kv_arr"].copy()
        for idx, (s, tok) in enumerate(((10, 701), (11, 702))):
            pref = (701,) if idx == 0 else (701, 702)
            kv_slot, hid_row = toy_forward_tensors(w_root, pref, idx, tok, batch_tag_1, L, slot_bytes, hidden_bytes)
            kvd, hd = c3.kv_slot_digest(kv_slot), c3.hidden_row_digest(hid_row)
            hdr = c3.pack_kv_header(c3.ORIGIN_LOCAL_FWD, 1, s, idx, 9999, idx, tok, batch_tag_1)
            rec = c3.kv_record(uC["k_rec"], kvd, hd, hdr)
            led_1[s] = rec
            kv_1_arr[:, s, :] = np.frombuffer(kv_slot, dtype=np.uint8).reshape(L, slot_bytes)
            slot_writes_1[s] = ph3.SlotWriteRecord(
                step=1, slot=s, origin_kind=c3.ORIGIN_LOCAL_FWD,
                rec=rec, kv_dig=kvd, aux_dig=hd, hdr_bytes=hdr,
                kv_slot_bytes=kv_slot, prefix_tokens=pref, hidden_row_bytes=hid_row,
            )
            local_rows_1.append(
                c3.StepLocalRow(idx, 9999, idx, tok, c3.prefix_hash(pref), len(pref), s, rec)
            )
        meta_1 = c3.StepCompletionMeta(
            session_id=sid_C, step=1, profile_hash=prof_h_C, s_t=s_1,
            batch_tag=batch_tag_1, n_reset=0, n_import=0, n_write=2,
            local_rows=tuple(local_rows_1), import_rows=(), outputs=(),
        )
        m_1, rr_1, ir_1, or_1, rlv_1, ilv_1, olv_1 = meta_1.build_trees()
        led_lvls_1 = c3.merkle_levels_from_leaves(led_1)
        lam_1 = led_lvls_1[-1][0]
        arch_step_1 = ph3.StepArchive(
            step=1, plan=plan_1, meta=meta_1, ledger_leaves=led_1, ledger_levels=led_lvls_1,
            slot_writes=slot_writes_1, active_at_end=dict(slot_writes_1),
            rows_root=rr_1, imps_root=ir_1, outs_root=or_1,
            row_lvls=rlv_1, imp_lvls=ilv_1, out_lvls=olv_1,
        )

        # Step 2: reset (10, 11), optional IMPORT 3 KV slots from P (0,1,2 -> 4,5,6), LOCAL_FWD decode token -> slot 7
        batch_tag_2 = 0x2222
        inc_slots = (4, 5, 6) if include_imports else ()
        plan_2 = lay3.StepPlan(reset_slots=(10, 11), incoming_slots=inc_slots, written_slots=(7,))
        s_2 = plan_2.commitment()
        led_2 = list(led_1)
        kv_2_arr = kv_1_arr.copy()
        active_2 = dict(slot_writes_1)
        for rs in plan_2.reset_slots:
            led_2[rs] = c3.ZERO32
            kv_2_arr[:, rs, :] = uC["f_kv_arr"][:, rs, :]
            active_2.pop(rs, None)

        slot_writes_2: Dict[int, ph3.SlotWriteRecord] = {}
        import_rows_2: List[c3.StepImportRow] = []
        if include_imports:
            for imp_ord, (prod_s, cons_s) in enumerate(zip((0, 1, 2), plan_2.incoming_slots)):
                psw = slot_writes_P1[prod_s]
                plrow = local_rows_P1[imp_ord]
                pref_ref = plrow.prefix_ref
                if forged_import_prefix and imp_ord == 0:
                    pref_ref = bytes([pref_ref[0] ^ 0xFF]) + pref_ref[1:]
                pref_binding = c3.prod_rec_ref(
                    sid_P, 1, prod_s, w_root, pref_ref, plrow.pos, uC["setup"].kv_encoding_tag
                )
                hdr = c3.pack_kv_header(c3.ORIGIN_IMPORT, 2, cons_s, imp_ord, req_id, plrow.pos, plrow.tok, batch_tag_2)
                rec_c = c3.kv_record(uC["k_rec"], psw.kv_dig, pref_binding, hdr)
                led_2[cons_s] = rec_c
                kv_2_arr[:, cons_s, :] = np.frombuffer(psw.kv_slot_bytes, dtype=np.uint8).reshape(L, slot_bytes)
                sw_c = ph3.SlotWriteRecord(
                    step=2, slot=cons_s, origin_kind=c3.ORIGIN_IMPORT,
                    rec=rec_c, kv_dig=psw.kv_dig, aux_dig=pref_binding, hdr_bytes=hdr,
                    kv_slot_bytes=psw.kv_slot_bytes,
                    producer_session_id=sid_P, producer_step=1, producer_slot=prod_s,
                    producer_prefix_ref=pref_ref, producer_pos=plrow.pos,
                )
                slot_writes_2[cons_s] = sw_c
                active_2[cons_s] = sw_c
                import_rows_2.append(c3.StepImportRow(imp_ord, cons_s, req_id, pref_binding, rec_c))

        dec_pref = tuple(prompt_toks + [first_gen_tok])
        kv_slot_d, hid_row_d = toy_forward_tensors(w_root, dec_pref, 3, first_gen_tok, batch_tag_2, L, slot_bytes, hidden_bytes)
        kvd_d, hd_d = c3.kv_slot_digest(kv_slot_d), c3.hidden_row_digest(hid_row_d)
        hdr_d = c3.pack_kv_header(c3.ORIGIN_LOCAL_FWD, 2, 7, 0, req_id, 3, first_gen_tok, batch_tag_2)
        rec_d = c3.kv_record(uC["k_rec"], kvd_d, hd_d, hdr_d)
        led_2[7] = rec_d
        kv_2_arr[:, 7, :] = np.frombuffer(kv_slot_d, dtype=np.uint8).reshape(L, slot_bytes)
        sw_d = ph3.SlotWriteRecord(
            step=2, slot=7, origin_kind=c3.ORIGIN_LOCAL_FWD,
            rec=rec_d, kv_dig=kvd_d, aux_dig=hd_d, hdr_bytes=hdr_d,
            kv_slot_bytes=kv_slot_d, prefix_tokens=dec_pref, hidden_row_bytes=hid_row_d,
        )
        slot_writes_2[7] = sw_d
        active_2[7] = sw_d
        local_rows_2 = (
            c3.StepLocalRow(
                batch_row_ord=0, req_id=req_id, pos=3, tok=first_gen_tok,
                prefix_ref=c3.prefix_hash(dec_pref), prefix_len=len(dec_pref), slot=7, rec=rec_d,
                prev_gen_session_id=sid_P, prev_gen_step=1, prev_gen_out_ord=0,
            ),
        )
        final_tok = toy_output_token(w_root, hid_row_d, gen_tag)
        out_2 = (
            c3.StepOutputRow(
                out_ord=0, producing_row_ord=0, req_id=req_id, pred_pos=4,
                emitted_tok=final_tok, gen_settings_tag=gen_tag, is_final=1,
                hid_dig=hd_d,
            ),
        )
        meta_2 = c3.StepCompletionMeta(
            session_id=sid_C, step=2, profile_hash=prof_h_C, s_t=s_2,
            batch_tag=batch_tag_2, n_reset=2, n_import=len(inc_slots), n_write=1,
            local_rows=local_rows_2, import_rows=tuple(import_rows_2), outputs=out_2,
        )
        m_2, rr_2, ir_2, or_2, rlv_2, ilv_2, olv_2 = meta_2.build_trees()
        led_lvls_2 = c3.merkle_levels_from_leaves(led_2)
        lam_2 = led_lvls_2[-1][0]
        arch_step_2 = ph3.StepArchive(
            step=2, plan=plan_2, meta=meta_2, ledger_leaves=led_2, ledger_levels=led_lvls_2,
            slot_writes=slot_writes_2, active_at_end=active_2,
            rows_root=rr_2, imps_root=ir_2, outs_root=or_2,
            row_lvls=rlv_2, imp_lvls=ilv_2, out_lvls=olv_2,
        )

        chal_C = l3.LaneChallengeV3(_make_pt(w_gpu, uC["kv_gpu"], uC["pad_gpu"], lay), G=G, nlanes=nlanes, S=S, C=C, k_resp=uC["k_resp"])
        reply_ck_C: Dict[int, bytes] = {}
        entries_C: List[log3.LogMessage] = []
        ts_C = 2_000_000_000
        entries_C.append(log3.GenesisMsg(ts_C, uC["lam0"], uC["setup"].setup_hash()))
        r0_C = c3.chain_init(uC["setup"].setup_hash(), uC["lam0"])
        entries_C.append(log3.AnnounceMsg(ts_C + 100_000, 1, s_1))
        r1_C = c3.chain_step(r0_C, 1, 2, lam_1, m_1, s_t=s_1)
        entries_C.append(log3.CommitMsg(ts_C + 500_000, 1, lam_1, 2, m_1, r1_C))
        ts_C += 1_000_000

        entries_C.append(log3.AnnounceMsg(ts_C, 2, s_2))
        ts_C += 500_000
        pauses = ((0, 1, 0), (0, 2, 2), (32, 2, 3)) if include_imports else ((0, 1, 0), (32, 2, 0))
        for cid, (l_v, rd_v, id_v) in enumerate(pauses, start=1):
            img = _apply_paused_image_gpu(kv_1_arr, uC["f_kv_arr"], arch_step_2, l_v, rd_v, id_v)
            ts_C = answer_gpu(chal_C, uC["kv_gpu"], img, cid, 1, l_v, rd_v, id_v, reply_ck_C, entries_C, ts_C)

        r2_C = c3.chain_step(r1_C, 2, 1, lam_2, m_2, s_t=s_2)
        entries_C.append(log3.CommitMsg(ts_C, 2, lam_2, 1, m_2, r2_C))
        ts_C += 500_000
        ts_C = answer_gpu(chal_C, uC["kv_gpu"], kv_2_arr, len(pauses) + 1, 2, -1, 0, 0, reply_ck_C, entries_C, ts_C)

        log_C = log3.WitnessLog(
            setup=uC["setup"], entries=tuple(entries_C),
            start_ns=2_000_000_000, end_ns=ts_C + 1_000_000,
            receipt=log3.seal_log(uC["setup"].setup_hash(), entries_C, 2_000_000_000, ts_C + 1_000_000),
        )
        arch_C = ph3.SessionProverArchive(
            setup=uC["setup"], k_w=uC["k_w"], k_rec=uC["k_rec"], k_resp=uC["k_resp"],
            w_bytes=w_bytes, f_kv_bytes=uC["f_kv_bytes"], f_pad_bytes=uC["f_pad_bytes"],
            w_levels=w_levels, f_kv_levels=uC["f_kv_lvls"], f_pad_levels=uC["f_pad_lvls"],
            lam0_levels=uC["lam0_lvls"], steps={1: arch_step_1, 2: arch_step_2}, reply_ck_bytes=reply_ck_C,
        )
        return log_C, arch_C, uC["profile"]

    log_D, arch_D, prof_D = build_consumer("D")
    assert arch_D.k_rec != arch_P.k_rec and arch_D.k_resp != arch_P.k_resp
    return log_P, arch_P, uP["profile"], log_D, arch_D, prof_D, forward_oracle, output_oracle, build_consumer


def test_two_session_e2e_and_tampers() -> None:
    log_P, arch_P, prof_P, log_D, arch_D, prof_D, fwd_oracle, out_oracle, build_consumer = build_two_session_scenario()
    timing = log3.TimingPolicy(
        d1_ns=5_000_000, d2_ns=10_000_000, hard_close_ns=20_000_000,
        max_slightly_late=1, max_very_late=0, max_span_ns=50_000_000, span_k=0,
    )
    policy = a3.AuditPolicy(
        timing=timing, reply_fraction=1.0, intervals_per_reply=16, balanced_slices=True,
        coupled_draws_per_reply=32, kv_overlap_scope_only=True,
        residency_draws_per_reply=48, output_draws_per_session=4, min_challenges=1,
    )
    sid_P, sid_D = arch_P.setup.session_id, arch_D.setup.session_id
    archives = {sid_P: arch_P, sid_D: arch_D}
    receipts = {sid_P: log_P.receipt, sid_D: log_D.receipt}
    profiles = {sid_P: prof_P, sid_D: prof_D}

    # Verify default unseeded RNG uses OS CSPRNG (secrets.SystemRandom), seeded uses deterministic Random
    assert isinstance(a3._rng_from_receipts(None, [log_P, log_D]), secrets.SystemRandom)
    assert not isinstance(a3._rng_from_receipts(b"fixed-seed", [log_P, log_D]), secrets.SystemRandom)

    # Honest 2-session audit MUST Accept and exercise all 3 branches + producer closure + outputs!
    rep = a3.audit_sessions([log_P, log_D], archives, policy, fwd_oracle, out_oracle, receipts, profiles)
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
    # T1: Tampered receipt & missing/mismatched external expected_receipt
    bad_rec_log = log3.WitnessLog(log_D.setup, log_D.entries, log_D.start_ns, log_D.end_ns, bytes([log_D.receipt[0] ^ 1]) + log_D.receipt[1:])
    assert a3.audit_sessions([log_P, bad_rec_log], archives, policy, fwd_oracle, out_oracle, receipts, profiles).verdict == a3.VERDICT_REJECT
    assert a3.audit_sessions([log_P, log_D], archives, policy, fwd_oracle, out_oracle, {sid_P: log_P.receipt}, profiles).verdict == a3.VERDICT_REJECT
    bad_ext = {sid_P: log_P.receipt, sid_D: bytes([log_D.receipt[0] ^ 1]) + log_D.receipt[1:]}
    assert a3.audit_sessions([log_P, log_D], archives, policy, fwd_oracle, out_oracle, bad_ext, profiles).verdict == a3.VERDICT_REJECT

    # T1b (Round 10): Missing or tampered canonical profile rejected at session admission
    assert a3.audit_sessions([log_P, log_D], archives, policy, fwd_oracle, out_oracle, receipts, {sid_P: prof_P}).verdict == a3.VERDICT_REJECT
    bad_prof_D = dict(prof_D, weight_tails_digest="00" * 32)
    assert a3.audit_sessions([log_P, log_D], archives, policy, fwd_oracle, out_oracle, receipts, {sid_P: prof_P, sid_D: bad_prof_D}).verdict == a3.VERDICT_REJECT

    # T2: Missing successor commit(T+1) for mid-step reply
    no_succ_entries = [m for m in log_D.entries if not (isinstance(m, log3.CommitMsg) and m.t == 2) and not (isinstance(m, (log3.NonceMsg, log3.ReplyMsg)) and m.cid == 4)]
    no_succ_log = log3.WitnessLog(log_D.setup, tuple(no_succ_entries), log_D.start_ns, log_D.end_ns, log3.seal_log(log_D.setup.setup_hash(), no_succ_entries, log_D.start_ns, log_D.end_ns))
    r2 = a3.audit_sessions([log_P, no_succ_log], archives, policy, fwd_oracle, out_oracle, {sid_P: log_P.receipt, sid_D: no_succ_log.receipt}, profiles)
    assert r2.verdict == a3.VERDICT_REJECT and any("successor closure" in s for s in r2.reasons)

    # T3: Unreachable sequential phase (i_done=1 while r_done=1 < n_reset=2)
    unreach_entries = list(log_D.entries)
    for idx, m in enumerate(unreach_entries):
        if isinstance(m, log3.ReplyMsg) and m.cid == 1:
            unreach_entries[idx] = log3.ReplyMsg(m.ts_ns, m.cid, m.T, 0, 1, 1, m.response_root)
    unreach_log = log3.WitnessLog(log_D.setup, tuple(unreach_entries), log_D.start_ns, log_D.end_ns, log3.seal_log(log_D.setup.setup_hash(), unreach_entries, log_D.start_ns, log_D.end_ns))
    r3 = a3.audit_sessions([log_P, unreach_log], archives, policy, fwd_oracle, out_oracle, {sid_P: log_P.receipt, sid_D: unreach_log.receipt}, profiles)
    assert r3.verdict == a3.VERDICT_REJECT and any("sequential phase violation" in s for s in r3.reasons)

    # T4: Non-monotonic progress across replies in same step
    nonmono_entries = list(log_D.entries)
    for idx, m in enumerate(nonmono_entries):
        if isinstance(m, log3.ReplyMsg) and m.cid == 2:
            nonmono_entries[idx] = log3.ReplyMsg(m.ts_ns, m.cid, m.T, 0, 0, 0, m.response_root)
    nonmono_log = log3.WitnessLog(log_D.setup, tuple(nonmono_entries), log_D.start_ns, log_D.end_ns, log3.seal_log(log_D.setup.setup_hash(), nonmono_entries, log_D.start_ns, log_D.end_ns))
    r4 = a3.audit_sessions([log_P, nonmono_log], archives, policy, fwd_oracle, out_oracle, {sid_P: log_P.receipt, sid_D: nonmono_log.receipt}, profiles)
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
    ch_d3 = rep.public_results[sid_D].challenges[2]  # mid-step l=32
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
    bad_w_auth[sid_P] = ck2.AuthenticatedSession(
        setup=bad_w_setup, lam0=auth_map[sid_P].lam0,
        commits_by_step=auth_map[sid_P].commits_by_step,
        announces_by_step=auth_map[sid_P].announces_by_step,
    )
    ok_bw, why_bw = ck2.verify_local_fwd_claim(lcl, bad_w_auth, fwd_oracle)
    assert not ok_bw and "W mismatch" in why_bw, f"expected cross-session W mismatch rejection, got {(ok_bw, why_bw)}"

    # T8c (Round 08): StepMetaOpening rejects mismatched s_t vs witness-logged AnnounceMsg!
    bad_ann_auth = dict(auth_map)
    bad_anns = dict(auth_map[sid_D].announces_by_step)
    a2 = bad_anns[2]
    bad_anns[2] = log3.AnnounceMsg(a2.ts_ns, a2.t, bytes([a2.s_t[0] ^ 1]) + a2.s_t[1:])
    bad_ann_auth[sid_D] = ck2.AuthenticatedSession(
        setup=arch_D.setup, lam0=auth_map[sid_D].lam0,
        commits_by_step=auth_map[sid_D].commits_by_step,
        announces_by_step=bad_anns,
    )
    ok_ba, why_ba = ck2.verify_local_fwd_claim(lcl, bad_ann_auth, fwd_oracle)
    assert not ok_ba and "s_t mismatch" in why_ba, f"expected s_t vs AnnounceMsg rejection, got {(ok_ba, why_ba)}"

    # T8d (Round 10): Direct verify_import_claim rejects same-session import & reused K_rec / K_resp
    icl = arch_D.build_import_claim(2, 4, archives)
    assert ck2.verify_import_claim(icl, auth_map)[0]
    ok_si, _why, _ = ck2.verify_import_claim(ck2.ImportClaim(**{**icl.__dict__, "producer_session_id": sid_D}), auth_map)
    assert not ok_si
    # Reused K_rec / K_resp with valid K_commit on consumer setup must still reject!
    log_Dk, arch_Dk, prof_Dk = build_consumer("D-same-krec", k_rec=arch_P.k_rec)
    sid_Dk = arch_Dk.setup.session_id
    r_krec = a3.audit_sessions(
        [log_P, log_Dk],
        {sid_P: arch_P, sid_Dk: arch_Dk},
        policy, fwd_oracle, out_oracle,
        {sid_P: log_P.receipt, sid_Dk: log_Dk.receipt},
        {sid_P: prof_P, sid_Dk: prof_Dk},
    )
    assert r_krec.verdict == a3.VERDICT_REJECT and any("K_rec" in s for s in r_krec.reasons), f"expected K_rec rejection, got {r_krec.reasons}"

    ocl = arch_D.build_output_claim(2, 0, archives)

    def verify_output(claim, forward=fwd_oracle, selected=(sid_D, 2, 0)):
        return ck2.verify_output_draw(claim, auth_map, forward, out_oracle, selected=selected)

    assert verify_output(ocl)[0]
    assert not verify_output(ocl, selected=(sid_D, 1, 0))[0]
    assert not verify_output(ocl, selected=(sid_D, 2, 1))[0]
    bad_hidden = bytes([ocl.hidden_row_bytes[0] ^ 1]) + ocl.hidden_row_bytes[1:]
    assert not verify_output(replace(ocl, hidden_row_bytes=bad_hidden))[0]
    assert not verify_output(replace(ocl, output_row=replace(ocl.output_row, emitted_tok=ocl.output_row.emitted_tok + 1)))[0]
    # The output head still agrees with the committed hidden row. The producing forward must agree too.
    ok, why = verify_output(ocl, lambda *_: (ocl.producing.kv_dig, c3.ZERO32))
    assert not ok and "forward oracle hid_dig" in why, why
    assert not verify_output(replace(ocl, producing=replace(ocl.producing, prefix_tokens=())))[0]

    # T9: Producer session absent => Pending (if allow_pending=True) vs Reject (if allow_pending=False)
    rep_pend = a3.audit_sessions([log_D], {sid_D: arch_D}, policy, fwd_oracle, out_oracle, {sid_D: log_D.receipt}, {sid_D: prof_D}, allow_pending=True)
    assert rep_pend.verdict == a3.VERDICT_PENDING, f"expected Pending, got {rep_pend.verdict} {rep_pend.reasons}"
    rep_close_fail = a3.audit_sessions([log_D], {sid_D: arch_D}, policy, fwd_oracle, out_oracle, {sid_D: log_D.receipt}, {sid_D: prof_D}, allow_pending=False)
    assert rep_close_fail.verdict == a3.VERDICT_REJECT, f"expected Reject at closure, got {rep_close_fail.verdict}"

    # T10: Insufficient evidence enforced PER SESSION (even when another session has >= min_challenges!)
    empty_entries = [m for m in log_P.entries if not isinstance(m, (log3.NonceMsg, log3.ReplyMsg))]
    empty_log = log3.WitnessLog(log_P.setup, tuple(empty_entries), log_P.start_ns, log_P.end_ns, log3.seal_log(log_P.setup.setup_hash(), empty_entries, log_P.start_ns, log_P.end_ns))
    rep_insuf = a3.audit_sessions([empty_log, log_D], archives, policy, fwd_oracle, out_oracle, {sid_P: empty_log.receipt, sid_D: log_D.receipt}, profiles)
    assert rep_insuf.verdict == a3.VERDICT_INSUFFICIENT, f"expected per-session Insufficient evidence, got {rep_insuf.verdict} {rep_insuf.reasons}"

    # T11 (Round 08/10): strict_single_socket=True (now default in audit_sessions!) rejects forged idle reply during pending announce
    bad_idle_entries = list(log_D.entries)
    for idx, m in enumerate(bad_idle_entries):
        if isinstance(m, log3.ReplyMsg) and m.cid == 1:
            bad_idle_entries[idx] = log3.ReplyMsg(m.ts_ns, m.cid, m.T, -1, 0, 0, m.response_root)
    bad_idle_log = log3.WitnessLog(log_D.setup, tuple(bad_idle_entries), log_D.start_ns, log_D.end_ns, log3.seal_log(log_D.setup.setup_hash(), bad_idle_entries, log_D.start_ns, log_D.end_ns))
    r11 = a3.audit_sessions([log_P, bad_idle_log], archives, policy, fwd_oracle, out_oracle, {sid_P: log_P.receipt, sid_D: bad_idle_log.receipt}, profiles)
    assert r11.verdict == a3.VERDICT_REJECT and any("idle/pending mismatch" in s for s in r11.reasons)

    # T11b (Round 10): Obligation coalescing soundness — both forged-first & honest-first MUST reject; identical consumers share ONE replay!
    log_D2, arch_D2, prof_D2 = build_consumer("D2-honest")
    log_Dbad, arch_Dbad, prof_Dbad = build_consumer("D-bad-prefix", forged_import_prefix=True)
    sid_D2, sid_Dbad = arch_D2.setup.session_id, arch_Dbad.setup.session_id
    dense_policy = a3.AuditPolicy(
        timing=timing, reply_fraction=1.0, intervals_per_reply=16, balanced_slices=True,
        coupled_draws_per_reply=32, kv_overlap_scope_only=True,
        residency_draws_per_reply=128, output_draws_per_session=2, min_challenges=1,
        audit_seed=b"round10-obligation-test",
    )
    # (a) Identical honest consumers share ONE producer replay per imported slot
    replay_calls: Dict[Tuple[int, int], int] = {}

    def counting_fwd_oracle(w_r: bytes, pref_toks: Tuple[int, ...], pos: int, tok: int, btag: int):
        replay_calls[(btag, pos)] = replay_calls.get((btag, pos), 0) + 1
        return fwd_oracle(w_r, pref_toks, pos, tok, btag)

    rep_shared = a3.audit_sessions(
        [log_P, log_D, log_D2],
        {sid_P: arch_P, sid_D: arch_D, sid_D2: arch_D2},
        a3.AuditPolicy(
            timing=timing, reply_fraction=1.0, intervals_per_reply=4, balanced_slices=True,
            coupled_draws_per_reply=0, residency_draws_per_reply=128,
            output_draws_per_session=0, min_challenges=1, audit_seed=b"round10-shared",
        ),
        counting_fwd_oracle, out_oracle,
        {sid_P: log_P.receipt, sid_D: log_D.receipt, sid_D2: log_D2.receipt},
        {sid_P: prof_P, sid_D: prof_D, sid_D2: prof_D2},
    )
    assert rep_shared.verdict == a3.VERDICT_ACCEPT, f"shared honest consumers failed: {rep_shared.reasons}"
    assert rep_shared.stats.producer_obligations_closed == 3, (
        f"expected 3 coalesced producer obligations across D and D2, got {rep_shared.stats.producer_obligations_closed}"
    )

    # (b) Forged-first ordering [P, D_bad, D] MUST Reject (honest D must NOT overwrite D_bad!)
    rep_fb = a3.audit_sessions(
        [log_P, log_Dbad, log_D],
        {sid_P: arch_P, sid_Dbad: arch_Dbad, sid_D: arch_D},
        dense_policy, fwd_oracle, out_oracle,
        {sid_P: log_P.receipt, sid_Dbad: log_Dbad.receipt, sid_D: log_D.receipt},
        {sid_P: prof_P, sid_Dbad: prof_Dbad, sid_D: prof_D},
    )
    assert rep_fb.verdict == a3.VERDICT_REJECT, f"forged-first obligation order MUST reject, got {rep_fb.verdict}"

    # (c) Honest-first ordering [P, D, D_bad] MUST Reject
    rep_hf = a3.audit_sessions(
        [log_P, log_D, log_Dbad],
        {sid_P: arch_P, sid_D: arch_D, sid_Dbad: arch_Dbad},
        dense_policy, fwd_oracle, out_oracle,
        {sid_P: log_P.receipt, sid_D: log_D.receipt, sid_Dbad: log_Dbad.receipt},
        {sid_P: prof_P, sid_D: prof_D, sid_Dbad: prof_Dbad},
    )
    assert rep_hf.verdict == a3.VERDICT_REJECT, f"honest-first obligation order MUST reject, got {rep_hf.verdict}"

    # T11c (Round 10): Feedback-only cross-worker compatibility (zero IMPORT rows!)
    log_Dfb, arch_Dfb, prof_Dfb = build_consumer("D-fb-only", include_imports=False)
    sid_Dfb = arch_Dfb.setup.session_id
    rep_fb_ok = a3.audit_sessions(
        [log_P, log_Dfb],
        {sid_P: arch_P, sid_Dfb: arch_Dfb},
        dense_policy, fwd_oracle, out_oracle,
        {sid_P: log_P.receipt, sid_Dfb: log_Dfb.receipt},
        {sid_P: prof_P, sid_Dfb: prof_Dfb},
    )
    assert rep_fb_ok.verdict == a3.VERDICT_ACCEPT and rep_fb_ok.stats.coupled_import == 0 and rep_fb_ok.stats.residency_import == 0
    # Feedback-only with producer absent -> Pending when allow_pending=True, Reject at closure
    rep_fb_pend = a3.audit_sessions(
        [log_Dfb], {sid_Dfb: arch_Dfb}, dense_policy, fwd_oracle, out_oracle,
        {sid_Dfb: log_Dfb.receipt}, {sid_Dfb: prof_Dfb}, allow_pending=True,
    )
    assert rep_fb_pend.verdict == a3.VERDICT_PENDING
    rep_fb_close = a3.audit_sessions(
        [log_Dfb], {sid_Dfb: arch_Dfb}, dense_policy, fwd_oracle, out_oracle,
        {sid_Dfb: log_Dfb.receipt}, {sid_Dfb: prof_Dfb}, allow_pending=False,
    )
    assert rep_fb_close.verdict == a3.VERDICT_REJECT
    # Feedback-only with mismatched authenticated weight_tails_digest -> Reject!
    log_Dfbt, arch_Dfbt, prof_Dfbt = build_consumer("D-fb-badtail", include_imports=False, tail_hex="aa" * 32)
    sid_Dfbt = arch_Dfbt.setup.session_id
    rep_fbt = a3.audit_sessions(
        [log_P, log_Dfbt],
        {sid_P: arch_P, sid_Dfbt: arch_Dfbt},
        dense_policy, fwd_oracle, out_oracle,
        {sid_P: log_P.receipt, sid_Dfbt: log_Dfbt.receipt},
        {sid_P: prof_P, sid_Dfbt: prof_Dfbt},
    )
    assert rep_fbt.verdict == a3.VERDICT_REJECT and any("weight_tails_digest" in s for s in rep_fbt.reasons)
    # Feedback-only with reused K_resp -> Reject!
    log_Dfbk, arch_Dfbk, prof_Dfbk = build_consumer("D-fb-samekresp", include_imports=False, k_resp=arch_P.k_resp)
    sid_Dfbk = arch_Dfbk.setup.session_id
    rep_fbk = a3.audit_sessions(
        [log_P, log_Dfbk],
        {sid_P: arch_P, sid_Dfbk: arch_Dfbk},
        dense_policy, fwd_oracle, out_oracle,
        {sid_P: log_P.receipt, sid_Dfbk: log_Dfbk.receipt},
        {sid_P: prof_P, sid_Dfbk: prof_Dfbk},
    )
    assert rep_fbk.verdict == a3.VERDICT_REJECT and any("K_resp" in s for s in rep_fbk.reasons)

    # T12 (Round 08/10): WitnessLinkV3 readiness barrier, ordered b'E' drain, non-starvable timeout,
    #                    deterministic receive-time expiry (>= open_deadline) & NO witness.receipt on failure!
    import select as _select, socket as _socket, tempfile, time as _time
    import accounting_protocol.witness.witness_v3 as w3mod
    from accounting_protocol.witness.witness_v3 import WitnessLinkV3, F_REPLY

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

        # Non-starvable timeout: keep sending S frames while ignoring open nonce -> status 3 AND no witness.receipt!
        tdir2 = Path(td) / "timeout_sub"
        tdir2.mkdir()
        lp2 = tdir2 / "w_timeout.log"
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
        assert not (tdir2 / "witness.receipt").exists(), "timed-out witness must NOT write witness.receipt"

        # Deterministic simulated-clock receive-time expiry: reply stamped at 1,000,001 ns on 1 ms timeout MUST return 3!
        for drain_order in ("none", "E_before_R", "R_before_E"):
            cdir = Path(td) / f"clock_{drain_order}"
            cdir.mkdir()
            ws, ps = _socket.socketpair()
            wc, pc = _socket.socketpair()
            # Pre-stage genesis + go on ctl so _witness_main proceeds synchronously
            pc.sendall(log_P.setup.f_kv_root + log_P.setup.setup_hash())
            # Simulated monotonic_ns sequence:
            #   start_ns=1000, while-check=1000, issue_ts=1000 (open_deadline=1_001_000),
            #   next loop now=1_000_500 (< deadline -> select), recv_ts=1_001_001 (>= deadline -> MUST status 3!), end_ns=1_001_002
            ticks = iter([1000, 1000, 1000, 1_000_500, 1_001_001, 1_001_002, 1_001_003])
            orig_mono = w3mod.time.monotonic_ns
            orig_sel = w3mod.select.select

            def fake_mono():
                return next(ticks, 1_001_005)

            def fake_sel(rlist, wlist, xlist, timeout=None):
                # Once nonce is issued, push the late reply frame into ps right before returning sock ready!
                if ws in rlist:
                    nonce_raw = ps.recv(37)
                    assert len(nonce_raw) == 37 and nonce_raw[0:1] == b"N"
                    cid_r = struct.unpack("<I", nonce_raw[1:5])[0]
                    r_frame = b"R" + F_REPLY.pack(cid_r, 0, -1, 0, 0, bytes(32))
                    if drain_order == "E_before_R":
                        ps.sendall(b"E" + r_frame)
                    elif drain_order == "R_before_E":
                        ps.sendall(r_frame + b"E")
                    else:
                        ps.sendall(r_frame)
                    return ([ws], [], [])
                return orig_sel(rlist, wlist, xlist, timeout)

            w3mod.time.monotonic_ns = fake_mono
            w3mod.select.select = fake_sel
            try:
                # Start witness handshake in main thread after sending go byte once Y arrives
                import threading as _th

                def handshake_go():
                    y = pc.recv(1)
                    assert y == b"Y"
                    pc.sendall(b"G")

                ht = _th.Thread(target=handshake_go)
                ht.start()
                st_code = w3mod.worker(
                    ws, wc, str(cdir / "clock.log"),
                    rate_hz=10.0, reply_timeout_ns=1_000_000, gaps_ns=[0], start_delay_ns=0,
                )
                ht.join(timeout=5.0)
            finally:
                w3mod.time.monotonic_ns = orig_mono
                w3mod.select.select = orig_sel
                for s_obj in (ws, ps, wc, pc):
                    s_obj.close()
            assert st_code == 3, f"clock test ({drain_order}): expected status 3 on recv_ts > deadline, got {st_code}"
            assert not (cdir / "witness.receipt").exists(), f"clock test ({drain_order}): must NOT write witness.receipt on status 3"

    # Nonce-crossing announce/commit band check (SPEC §5.1):
    # Case 1: announce(1) logged BETWEEN nonce(1) and mid-step reply(1)
    sh_p = log_P.setup.setup_hash()
    ann1 = next(m for m in log_P.entries if isinstance(m, log3.AnnounceMsg) and m.t == 1)
    com1 = next(m for m in log_P.entries if isinstance(m, log3.CommitMsg) and m.t == 1)
    gen0 = log_P.entries[0]
    n_cross_a = log3.NonceMsg(ts_ns=gen0.ts_ns + 100, cid=1, nonce=bytes([0x51]) * 32)
    ann1_c = log3.AnnounceMsg(ts_ns=gen0.ts_ns + 200, t=1, s_t=ann1.s_t)
    rep_a = log3.ReplyMsg(ts_ns=gen0.ts_ns + 300, cid=1, T=0, l=0, r_done=0, i_done=0, response_root=bytes(32))
    com1_c = log3.CommitMsg(ts_ns=gen0.ts_ns + 400, t=1, lam_t=com1.lam_t, n_t=com1.n_t, m_t=com1.m_t, r_t=com1.r_t)
    ents_a = [gen0, n_cross_a, ann1_c, rep_a, com1_c]
    wlog_a = log3.WitnessLog(
        setup=log_P.setup, start_ns=gen0.ts_ns, end_ns=gen0.ts_ns + 500,
        entries=tuple(ents_a), receipt=log3.seal_log(sh_p, ents_a, gen0.ts_ns, gen0.ts_ns + 500),
    )
    res_a_ok = log3.verify_public_log(
        wlog_a, log3.TimingPolicy(15_000_000, 50_000_000, 500_000_000, max_crossing_replies=1), strict_single_socket=True
    )
    assert res_a_ok.ok and res_a_ok.crossing_announce_count == 1 and res_a_ok.crossing_commit_count == 0 and res_a_ok.crossing_reply_count == 1
    assert res_a_ok.challenges[0].crossed_announce and not res_a_ok.challenges[0].crossed_commit
    res_a_bad = log3.verify_public_log(
        wlog_a, log3.TimingPolicy(15_000_000, 50_000_000, 500_000_000, max_crossing_replies=0), strict_single_socket=True
    )
    assert not res_a_bad.ok and any("crossing_reply_count=1 > max_crossing_replies=0" in e for e in res_a_bad.errors)

    # Case 2: commit(1) logged BETWEEN nonce(1) and idle reply(1) referencing T=1
    ann1_b = log3.AnnounceMsg(ts_ns=gen0.ts_ns + 100, t=1, s_t=ann1.s_t)
    n_cross_c = log3.NonceMsg(ts_ns=gen0.ts_ns + 200, cid=1, nonce=bytes([0x52]) * 32)
    com1_b = log3.CommitMsg(ts_ns=gen0.ts_ns + 300, t=1, lam_t=com1.lam_t, n_t=com1.n_t, m_t=com1.m_t, r_t=com1.r_t)
    rep_c = log3.ReplyMsg(ts_ns=gen0.ts_ns + 400, cid=1, T=1, l=-1, r_done=0, i_done=0, response_root=bytes(32))
    ents_c = [gen0, ann1_b, n_cross_c, com1_b, rep_c]
    wlog_c = log3.WitnessLog(
        setup=log_P.setup, start_ns=gen0.ts_ns, end_ns=gen0.ts_ns + 500,
        entries=tuple(ents_c), receipt=log3.seal_log(sh_p, ents_c, gen0.ts_ns, gen0.ts_ns + 500),
    )
    res_c_ok = log3.verify_public_log(
        wlog_c, log3.TimingPolicy(15_000_000, 50_000_000, 500_000_000, max_crossing_replies=1), strict_single_socket=True
    )
    assert res_c_ok.ok and res_c_ok.crossing_commit_count == 1 and res_c_ok.crossing_announce_count == 0 and res_c_ok.crossing_reply_count == 1
    assert res_c_ok.challenges[0].crossed_commit and not res_c_ok.challenges[0].crossed_announce
    res_c_bad = log3.verify_public_log(
        wlog_c, log3.TimingPolicy(15_000_000, 50_000_000, 500_000_000, max_crossing_replies=0), strict_single_socket=True
    )
    assert not res_c_bad.ok and any("crossing_reply_count=1 > max_crossing_replies=0" in e for e in res_c_bad.errors)

    print("[PASS] All 30+ adversarial tamper, Round 08/10 soundness, live-contract, witness clock/timeout, nonce-crossing & 4-way closure checks passed")


if __name__ == "__main__":
    test_isolation()
    test_reference_vectors_v3()
    test_bf512_and_merkle_kernels()
    test_two_session_e2e_and_tampers()
    print("=== ALL V3 CORE + M2B UNIFIED AUDIT TESTS PASSED ===")
