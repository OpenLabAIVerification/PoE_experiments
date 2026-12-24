"""Accounting Protocol v3 — Live Qwen3-32B FP8 Paused-Image Reconstruction & Selective Replay Auditor.

End-to-end plaintext verifier (ZKP stand-in per SPEC §§6.1–6.5) over real persisted live V3 runs:
  1. Setup & public log verification on a fresh verifier GPU:
     - Recomputes independent model weights root W and physical-order weight_tails_digest,
     - Recomputes public bf512 filler roots F_kv and F_pad on GPU from setup.filler_seed,
     - Verifies sealed witness_v3.log against external witness.receipt (strict_single_socket=True),
     - Enforces compatible-worker key scope across producer & consumer (shared W/K_w/tails/encoding,
       strictly distinct K_rec and K_resp).
  2. Live Check 1 (paused-image memory binding) on sampled or selected challenges:
     - Reconstructs the exact 87.97 GiB paused GPU image at (T, l, r_done, i_done) via RecomputeV3
       (replaying only resident requests, applying exact partial resets r_done, partial imports i_done,
       and partial layer writes l), verifying every replayed step's hid_dig, kv_dig, rec, Λ_t, and M_t,
     - Runs the full 4,224-lane GPU challenge on the reconstructed paused image and asserts exact
       rebuilt_root == ch.response_root,
     - Runs canonical check1_v3.verify_check1_interval() on sampled (lane, ck_idx) intervals using
       2-level PagedRegionMerkle proofs against W, F_kv, F_pad, Λ_T, Λ_{T+1}, and response_root,
       emitting authenticated blinded DrawOutputs C_draw(d).
  3. Live Check 2 (true history-free selective inference replay & real IMPORT producer closure):
     - Clears KV completely between Check 1 and Check 2 to prove independence,
     - Dispatches coupled DrawOutputs, independent byte-weighted KV residency draws, and M_u output draws
       through canonical check2_v3 verifiers backed by real Qwen3-32B FP8 selective subset replay
       (keep = {single sampled request} only; all other concurrent requests inert shape-only) and
       real lm_head greedy token verification,
     - Closes every IMPORT ProducerObligation on the real producer Qwen3-32B FP8 worker trace.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import multiprocessing as mp
import os
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
import random
import secrets
import struct
import sys
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import blake3
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.core import filler_v3 as f3
from accounting_protocol.core import lane_v3 as l3
from accounting_protocol.kernels import cut_v3 as cut
from accounting_protocol.kernels import gates_v3
from accounting_protocol.kernels import schedule_v3 as s3
from accounting_protocol.live import engine_v3 as e
from accounting_protocol.live import remainder_v3 as rem
from accounting_protocol.live import transfer_v3 as transfer
from accounting_protocol.live.image_v3 import ImageV3, read_setup_json
from accounting_protocol.live.recompute_v3 import RecomputeV3
from accounting_protocol.verifier import audit_v3 as aud3
from accounting_protocol.verifier import check1_v3 as ck1
from accounting_protocol.verifier import check2_v3 as ck2
from accounting_protocol.verifier import layout_v3 as lay3
from accounting_protocol.verifier import log_v3 as log3
from accounting_protocol.witness.witness_v3 import read_witness_log

VERDICT_ACCEPT = aud3.VERDICT_ACCEPT
VERDICT_REJECT = aud3.VERDICT_REJECT
VERDICT_PENDING = aud3.VERDICT_PENDING
VERDICT_INSUFFICIENT = aud3.VERDICT_INSUFFICIENT
VERDICT_CONTROL_PASS = "ControlPass"

DEFAULT_TIMING_POLICY = log3.TimingPolicy(
    d1_ns=15_000_000,
    d2_ns=50_000_000,
    hard_close_ns=500_000_000,
    max_slightly_late=0,
    max_very_late=0,
)


def make_audit_policy(
    *,
    timing: Optional[log3.TimingPolicy] = None,
    m_replies: int = 2,
    intervals_per_reply: int = 16,
    coupled_draws_per_reply: int = 16,
    residency_draws_per_reply: int = 8,
    output_draws_per_session: int = 4,
    min_challenges: int = 1,
    strict_single_socket: bool = True,
    audit_seed: Optional[bytes] = None,
) -> aud3.AuditPolicy:
    return aud3.AuditPolicy(
        timing=timing or DEFAULT_TIMING_POLICY,
        m_replies=m_replies,
        intervals_per_reply=intervals_per_reply,
        coupled_draws_per_reply=coupled_draws_per_reply,
        residency_draws_per_reply=residency_draws_per_reply,
        output_draws_per_session=output_draws_per_session,
        min_challenges=min_challenges,
        strict_single_socket=strict_single_socket,
        audit_seed=audit_seed,
    )


def _policy_summary(
    policy: aud3.AuditPolicy,
    *,
    allow_local_receipt: bool,
    allow_unverified_bank_imports: bool,
    allow_pending: bool,
) -> dict:
    return dict(
        timing=dict(
            d1_ms=policy.timing.d1_ns / 1e6,
            d2_ms=policy.timing.d2_ns / 1e6,
            hard_close_ms=policy.timing.hard_close_ns / 1e6,
            max_slightly_late=policy.timing.max_slightly_late,
            max_very_late=policy.timing.max_very_late,
            max_crossing_replies=policy.timing.max_crossing_replies,
        ),
        min_challenges=policy.min_challenges,
        m_replies=policy.m_replies,
        intervals_per_reply=policy.intervals_per_reply,
        coupled_draws_per_reply=policy.coupled_draws_per_reply,
        residency_draws_per_reply=policy.residency_draws_per_reply,
        output_draws_per_session=policy.output_draws_per_session,
        strict_single_socket=policy.strict_single_socket,
        allow_local_receipt=allow_local_receipt,
        allow_unverified_bank_imports=allow_unverified_bank_imports,
        allow_pending=allow_pending,
    )


class LiveAuditReject(ValueError):
    """Raised when any Check 1, Check 2, public log, setup, or neural replay check fails."""


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise LiveAuditReject(msg)


# ---------------------------------------------------------------------------
# Incremental CPU Ledger Tree (exact odd-carry K5 Merkle over n_slots = 393,216)
# ---------------------------------------------------------------------------

class IncrementalLedgerTree:
    """Fast incremental odd-carry unkeyed BLAKE3 Merkle tree supporting O(log N) openings."""

    def __init__(self, n: int):
        self.n = n
        self.levels: List[List[bytes]] = [[c3.ZERO32] * n]
        parent = lru_cache(128)(c3.parent_cv_unkeyed)
        cur_n = n
        while cur_n > 1:
            src = self.levels[-1]
            dst = [parent(src[i], src[i + 1], cur_n == 2) for i in range(0, cur_n - 1, 2)]
            if cur_n % 2:
                dst.append(src[-1])
            self.levels.append(dst)
            cur_n = len(dst)

    def root(self) -> bytes:
        return self.levels[-1][0]

    def update(self, slots: Sequence[int], values: Sequence[bytes]) -> bytes:
        if not slots:
            return self.levels[-1][0]
        for s, v in zip(slots, values, strict=True):
            self.levels[0][s] = v
        changed = set(slots)
        for src, dst in zip(self.levels, self.levels[1:]):
            changed = {i // 2 for i in changed}
            is_root = len(src) == 2
            for i in changed:
                a = i * 2
                dst[i] = src[a] if a + 1 == len(src) else c3.parent_cv_unkeyed(src[a], src[a + 1], root=is_root)
        return self.levels[-1][0]

    def path(self, slot: int) -> Tuple[bytes, ...]:
        return tuple(c3.merkle_path(self.levels, slot))


# ---------------------------------------------------------------------------
# Fast 2-Level Paged Region Merkle (W, F_kv, F_pad over 87.97 GiB in <4 MB RAM)
# ---------------------------------------------------------------------------

_cuda_memcpy = None


def _read_gpu_page(ptr: int, nbytes: int = c3.PAGE_BYTES) -> bytes:
    """Copy a single 2-MiB page from a raw GPU pointer to CPU bytes."""
    global _cuda_memcpy
    if _cuda_memcpy is None:
        lib = ctypes.CDLL("libcudart.so." + torch.version.cuda.split(".")[0])
        _cuda_memcpy = lib.cudaMemcpy
        _cuda_memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _cuda_memcpy.restype = ctypes.c_int
    buf = np.empty(nbytes, dtype=np.uint8)
    rc = _cuda_memcpy(buf.ctypes.data, int(ptr), int(nbytes), 2)  # cudaMemcpyDeviceToHost = 2
    if rc:
        raise RuntimeError(f"cudaMemcpy(D2H, {nbytes}) failed ({rc})")
    return buf.tobytes()


class PagedRegionMerkle:
    """Exact 2-level Merkle opener over P >= 2 contiguous 2-MiB pages (2048 chunks/page = 2^11)."""

    def __init__(
        self,
        page_ptrs: Sequence[int],
        leaf_key: Optional[bytes],
        device: torch.device,
        max_cache_pages: int = 32,
    ):
        P = len(page_ptrs)
        _req(P >= 2, "PagedRegionMerkle requires P >= 2 pages")
        self.page_ptrs = [int(p) for p in page_ptrs]
        self.leaf_key = leaf_key
        self.P = P
        self.total_chunks = P * c3.PAGE_CHUNKS
        self.max_cache_pages = max_cache_pages
        self._page_cache: OrderedDict[int, List[List[bytes]]] = OrderedDict()
        self._device = device
        self._k_dev = (
            torch.from_numpy(np.frombuffer(leaf_key, dtype=np.int32).copy()).to(device)
            if leaf_key is not None
            else None
        )
        self._k_ptr = self._k_dev.data_ptr() if self._k_dev is not None else 0
        # Scratch for fast GPU 11-level subtree extraction of a single 2-MiB page (2048*2-1 = 4095 nodes = 131 KiB)
        self._lvl_sizes = []
        n_l = c3.PAGE_CHUNKS
        while True:
            self._lvl_sizes.append(n_l)
            if n_l == 1:
                break
            n_l = (n_l + 1) // 2
        self._lvl_buf = torch.empty(sum(self._lvl_sizes) * 8, dtype=torch.int32, device=device)

        # Compute exact per-page subtree CVs on GPU in ~0.4-2.0 s (<1 MB RAM)
        mlib = l3.merkle_lib()
        st = l3._stream()
        sa = torch.empty(c3.PAGE_CHUNKS * 8, dtype=torch.int32, device=device)
        sb = torch.empty((c3.PAGE_CHUNKS // 2) * 8, dtype=torch.int32, device=device)
        page_cvs = torch.empty((P, 8), dtype=torch.int32, device=device)
        for p, ptr in enumerate(self.page_ptrs):
            rc = mlib.launch_subtree_cv_v3(
                ptr, c3.PAGE_BYTES, p * c3.PAGE_CHUNKS, self._k_ptr,
                sa.data_ptr(), sb.data_ptr(), page_cvs[p].data_ptr(), st,
            )
            if rc:
                raise RuntimeError(f"launch_subtree_cv_v3(page {p}) failed ({rc})")
        torch.cuda.current_stream().synchronize()
        cvs_raw = page_cvs.cpu().numpy().view(np.uint8).tobytes()
        self.page_cvs = [cvs_raw[i * 32:(i + 1) * 32] for i in range(P)]
        self.top_levels = c3.merkle_levels_from_leaves(self.page_cvs)
        self.root = self.top_levels[-1][0]

    def _get_page_tree(self, p: int) -> List[List[bytes]]:
        cached = self._page_cache.get(p)
        if cached is not None:
            self._page_cache.move_to_end(p)
            return cached
        mlib = l3.merkle_lib()
        rc = mlib.launch_subtree_levels_v3(
            self.page_ptrs[p], c3.PAGE_BYTES, p * c3.PAGE_CHUNKS, self._k_ptr,
            self._lvl_buf.data_ptr(), l3._stream(),
        )
        if rc:
            raise RuntimeError(f"launch_subtree_levels_v3(page {p}) failed ({rc})")
        torch.cuda.current_stream().synchronize()
        raw = self._lvl_buf.cpu().numpy().view(np.uint8).tobytes()
        levels: List[List[bytes]] = []
        off = 0
        for sz in self._lvl_sizes:
            levels.append([raw[off + i * 32:off + (i + 1) * 32] for i in range(sz)])
            off += sz * 32
        _req(levels[-1][0] == self.page_cvs[p], f"PagedRegionMerkle page {p} subtree CV mismatch")
        self._page_cache[p] = levels
        while len(self._page_cache) > self.max_cache_pages:
            self._page_cache.popitem(last=False)
        return levels

    def read_chunk_only(self, ridx: int) -> bytes:
        p = ridx // c3.PAGE_CHUNKS
        in_p = ridx % c3.PAGE_CHUNKS
        return _read_gpu_page(self.page_ptrs[p] + in_p * c3.CHUNK_BYTES, c3.CHUNK_BYTES)

    def open_chunk(self, ridx: int) -> Tuple[bytes, Tuple[bytes, ...]]:
        p = ridx // c3.PAGE_CHUNKS
        in_p = ridx % c3.PAGE_CHUNKS
        inner_levels = self._get_page_tree(p)
        data = _read_gpu_page(self.page_ptrs[p] + in_p * c3.CHUNK_BYTES, c3.CHUNK_BYTES)
        # Exact concatenation: 11 balanced inner levels (root=False) + odd-carry top levels over P pages
        inner_path = c3.merkle_path(inner_levels, in_p)
        top_path = c3.merkle_path(self.top_levels, p)
        return data, tuple(inner_path) + tuple(top_path)


# ---------------------------------------------------------------------------
# Persisted Live Run Loader (reconstructs step metadata, plans, & slot index)
# ---------------------------------------------------------------------------

@dataclass
class LiveStepData:
    t: int
    rows: np.ndarray               # [ni+nw, 4] int32: (local_q, pos, tok, slot)
    req_ids: np.ndarray            # [ni+nw] uint64
    release: np.ndarray
    bind: np.ndarray               # [m, 4]: (q, logical_blk, phys_blk, ...)
    inject: np.ndarray             # [k, 3]: (q, src_idx, n_tok)
    rs: np.ndarray                 # [n_reset] int32
    records: np.ndarray            # [ni+nw, 32] uint8
    kv_dig: np.ndarray             # [ni+nw, 32] uint8
    aux: np.ndarray                # [ni+nw, 32] uint8
    emitted: np.ndarray            # [n_out, 5] int32: (q, tok, out_ord, producing_row_ord, is_final)
    prev_gen_sids: np.ndarray      # [nw, 32] uint8
    prev_gen_steps: np.ndarray     # [nw] uint32
    prev_gen_ords: np.ndarray      # [nw] uint32
    batch_tag: int
    ni: int
    nw: int
    plan: lay3.StepPlan
    meta: c3.StepCompletionMeta
    m_root: bytes
    rows_root: bytes
    imps_root: bytes
    outs_root: bytes
    row_lvls: List[List[bytes]]
    imp_lvls: List[List[bytes]]
    out_lvls: List[List[bytes]]

    def meta_opening(self) -> ck2.StepMetaOpening:
        return ck2.StepMetaOpening(
            hdr_digest=self.meta.hdr_digest(),
            rows_root=self.rows_root,
            imps_root=self.imps_root,
            outs_root=self.outs_root,
            batch_tag=self.meta.batch_tag,
            n_reset=self.meta.n_reset,
            n_import=self.meta.n_import,
            n_write=self.meta.n_write,
            n_outputs=len(self.meta.outputs),
            s_t=self.meta.s_t,
        )


@dataclass
class ActiveSlotEntry:
    step: int
    slot: int
    local_q: int
    req_id: int
    pos: int
    tok: int
    origin_kind: int
    batch_row_ord: int
    batch_tag: int
    rec: bytes
    kv_dig: bytes
    aux_dig: bytes
    hdr_bytes: bytes
    # Producer info for IMPORT slots (populated when producer_run is known)
    producer_session_id: Optional[bytes] = None
    producer_step: Optional[int] = None
    producer_slot: Optional[int] = None
    producer_prefix_ref: Optional[bytes] = None
    producer_pos: Optional[int] = None


class LoadedLiveRun:
    """Persisted live V3 run loaded from disk with authenticated witness log and step metadata."""

    def __init__(
        self,
        run_dir: Path,
        *,
        expected_receipt: Optional[bytes] = None,
        allow_local_receipt: bool = False,
        producer_dir: Optional[Path] = None,
    ):
        self.run_dir = Path(run_dir)
        self.producer_dir = Path(producer_dir) if producer_dir is not None else None
        self.summary = json.loads((self.run_dir / "summary_v3.json").read_text())
        self.setup = read_setup_json(self.run_dir / "setup.json")
        self.profile_bytes = (self.run_dir / "profile.json").read_bytes()
        _req(blake3.blake3(self.profile_bytes).digest() == self.setup.profile_hash, "profile_hash mismatch")
        self.profile = json.loads(self.profile_bytes)
        self.unit = str(self.profile["unit"])
        self.plan_cfg = dict(self.profile["schedule"])
        _req(
            self.profile["engine"] in (e.PROFILE, e.unit_profile(self.unit)) and self.profile["version"] == e.VLLM,
            "engine profile mismatch",
        )

        keys = (self.run_dir / "keys.bin").read_bytes()
        _req(len(keys) == 96, "keys.bin must be 96 bytes")
        self.k_w, self.k_rec, self.k_resp = keys[:32], keys[32:64], keys[64:96]
        _req(c3.key_commitment(self.k_w, self.k_rec, self.k_resp) == self.setup.k_commit, "K_commit mismatch")

        if expected_receipt is None:
            _req(
                allow_local_receipt,
                "external witness receipt required (pass expected_receipt or opt-in allow_local_receipt=True for local demos)",
            )
            self.receipt = (self.run_dir / "witness.receipt").read_bytes()
            _req(len(self.receipt) == 32, "witness.receipt must be 32 bytes")
            self.receipt_source = "local_file"
        else:
            _req(len(expected_receipt) == 32, "expected_receipt must be 32 bytes")
            self.receipt = expected_receipt
            self.receipt_source = "external_pinned"

        self.wlog = read_witness_log(self.run_dir / "witness_v3.log", self.setup)
        self.requests = json.loads((self.run_dir / "requests.json").read_text())
        self.steps_dir = self.run_dir / "steps"
        _req(self.steps_dir.is_dir(), f"missing persisted steps/ directory in {self.run_dir}")

        # Load producer export metadata if available (maps local_q -> producer arrays)
        self.prod_meta_by_q: Dict[int, dict] = {}
        if self.producer_dir is not None:
            psetup = read_setup_json(self.producer_dir / "setup.json")
            pman = json.loads((self.producer_dir / "manifest.json").read_text())["entries"]
            for req in self.requests:
                q = int(req["local_q"])
                src = req.get("source")
                prior = int(req.get("prior", 0))
                if src is not None and prior > 0:
                    with np.load(self.producer_dir / f"{src}.npz", allow_pickle=False) as pm:
                        psteps = np.ascontiguousarray(pm["t"], dtype=np.uint32)
                        pslots = np.ascontiguousarray(pm["slot"], dtype=np.uint32)
                    self.prod_meta_by_q[q] = dict(
                        prod_sid=psetup.session_id,
                        prod_steps=psteps,
                        prod_slots=pslots,
                        prod_local_q=int(pman[src]["q"]),
                        src_idx=int(src),
                    )

        # Load and authenticate every committed step archive from steps/{t}.npz
        self.steps: Dict[int, LiveStepData] = {}
        self.tokens_by_q: Dict[int, List[int]] = {int(r["local_q"]): [] for r in self.requests}
        self.step_slots_by_q: Dict[int, List[int]] = defaultdict(list)  # local_q -> steps touching q
        self.pub_result: Optional[log3.PublicLogResult] = None
        self.auth_session: Optional[ck2.AuthenticatedSession] = None

        # Pre-parse step files to build StepPlans and StepCompletionMeta
        self._load_steps()

    def _load_steps(self) -> None:
        # Determine total committed steps from witness log
        step_files = sorted(self.steps_dir.glob("*.npz"), key=lambda p: int(p.stem))
        _req(len(step_files) > 0, f"no step files in {self.steps_dir}")
        prefix_by_q: Dict[int, bytes] = {int(r["local_q"]): c3.prefix_root_empty() for r in self.requests}
        sid = self.setup.session_id
        prof_h = self.setup.profile_hash

        for sf in step_files:
            t = int(sf.stem)
            with np.load(sf, allow_pickle=False) as z:
                rows = np.ascontiguousarray(z["rows"], dtype=np.int32)
                req_ids = np.ascontiguousarray(z["req_ids"], dtype=np.uint64)
                release = np.ascontiguousarray(z["release"])
                bind = np.ascontiguousarray(z["bind"])
                inject = np.ascontiguousarray(z["inject"], dtype=np.int32)
                rs = np.ascontiguousarray(z["rs"], dtype=np.int32)
                records = np.ascontiguousarray(z["records"]).view(np.uint8).reshape(-1, 32)
                kv_dig = np.ascontiguousarray(z["kv_dig"]).view(np.uint8).reshape(-1, 32)
                aux = np.ascontiguousarray(z["aux"]).view(np.uint8).reshape(-1, 32)
                emitted = np.ascontiguousarray(z["emitted"], dtype=np.int32).reshape(-1, 5)
                prev_gen_sids = np.ascontiguousarray(z["prev_gen_sids"], dtype=np.uint8).reshape(-1, 32)
                prev_gen_steps = np.ascontiguousarray(z["prev_gen_steps"], dtype=np.uint32).reshape(-1)
                prev_gen_ords = np.ascontiguousarray(z["prev_gen_ords"], dtype=np.uint32).reshape(-1)
                batch_tag = int(z["batch_tag"].reshape(-1)[0])

            ni = int(inject[:, 2].sum()) if len(inject) else 0
            nw = len(rows) - ni
            plan = lay3.StepPlan(
                reset_slots=tuple(int(x) for x in rs.tolist()),
                incoming_slots=tuple(int(x) for x in rows[:ni, 3].tolist()),
                written_slots=tuple(int(x) for x in rows[ni:, 3].tolist()),
            )
            s_t = plan.commitment()

            # Build StepImportRows & StepLocalRows & StepOutputRows
            imp_rows: List[c3.StepImportRow] = []
            touched_qs: Set[int] = set()
            for idx in range(ni):
                q, pos, tok, slot = (int(rows[idx, 0]), int(rows[idx, 1]), int(rows[idx, 2]), int(rows[idx, 3]))
                uid = int(req_ids[idx])
                prefix_by_q[q] = c3.prefix_extend(prefix_by_q[q], tok)
                self.tokens_by_q[q].append(tok)
                touched_qs.add(q)
                imp_rows.append(
                    c3.StepImportRow(
                        import_ord=idx,
                        slot=slot,
                        req_id=uid,
                        prod_ref=aux[idx].tobytes(),
                        rec=records[idx].tobytes(),
                    )
                )

            loc_rows: List[c3.StepLocalRow] = []
            for j in range(nw):
                idx = ni + j
                q, pos, tok, slot = (int(rows[idx, 0]), int(rows[idx, 1]), int(rows[idx, 2]), int(rows[idx, 3]))
                uid = int(req_ids[idx])
                prefix_by_q[q] = c3.prefix_extend(prefix_by_q[q], tok)
                self.tokens_by_q[q].append(tok)
                touched_qs.add(q)
                loc_rows.append(
                    c3.StepLocalRow(
                        batch_row_ord=j,
                        req_id=uid,
                        pos=pos,
                        tok=tok,
                        prefix_ref=prefix_by_q[q],
                        prefix_len=pos + 1,
                        slot=slot,
                        rec=records[idx].tobytes(),
                        prev_gen_session_id=prev_gen_sids[j].tobytes(),
                        prev_gen_step=int(prev_gen_steps[j]),
                        prev_gen_out_ord=int(prev_gen_ords[j]),
                    )
                )

            out_rows: List[c3.StepOutputRow] = []
            for r_out in emitted.tolist():
                q_out, tok_out, out_ord, prod_row_ord, is_final = r_out
                prod_idx = ni + prod_row_ord
                uid_out = int(req_ids[prod_idx])
                pred_pos = int(rows[prod_idx, 1]) + 1
                out_rows.append(
                    c3.StepOutputRow(
                        out_ord=int(out_ord),
                        producing_row_ord=int(prod_row_ord),
                        req_id=uid_out,
                        pred_pos=pred_pos,
                        emitted_tok=int(tok_out),
                        gen_settings_tag=0,
                        is_final=int(is_final),
                        hid_dig=aux[prod_idx].tobytes(),
                    )
                )

            meta = c3.StepCompletionMeta(
                session_id=sid,
                step=t,
                profile_hash=prof_h,
                s_t=s_t,
                batch_tag=batch_tag,
                n_reset=len(rs),
                n_import=ni,
                n_write=nw,
                local_rows=tuple(loc_rows),
                import_rows=tuple(imp_rows),
                outputs=tuple(out_rows),
            )
            m_root, rr, ir, or_, rlv, ilv, olv = meta.build_trees()
            for q in touched_qs:
                self.step_slots_by_q[q].append(t)

            self.steps[t] = LiveStepData(
                t=t, rows=rows, req_ids=req_ids, release=release, bind=bind, inject=inject, rs=rs,
                records=records, kv_dig=kv_dig, aux=aux, emitted=emitted,
                prev_gen_sids=prev_gen_sids, prev_gen_steps=prev_gen_steps, prev_gen_ords=prev_gen_ords,
                batch_tag=batch_tag, ni=ni, nw=nw, plan=plan, meta=meta, m_root=m_root,
                rows_root=rr, imps_root=ir, outs_root=or_, row_lvls=rlv, imp_lvls=ilv, out_lvls=olv,
            )

    def verify_public(
        self,
        exp_f_kv: bytes,
        exp_f_pad: bytes,
        *,
        timing: Optional[log3.TimingPolicy] = None,
        strict_single_socket: bool = True,
    ) -> log3.PublicLogResult:
        tpol = timing or DEFAULT_TIMING_POLICY
        step_plans = {t: st.plan for t, st in self.steps.items()}
        pub = log3.verify_public_log(
            self.wlog, tpol,
            expected_f_kv=exp_f_kv, expected_f_pad=exp_f_pad,
            step_plans=step_plans, expected_receipt=self.receipt,
            strict_single_socket=strict_single_socket,
        )
        _req(pub.ok, f"public log verification failed: {pub.errors}")
        _req(len(pub.commits_by_step) == len(self.steps), "step archive count != committed steps")
        self.pub_result = pub
        self.auth_session = ck2.AuthenticatedSession(
            setup=self.setup,
            lam0=pub.lam0,
            commits_by_step=pub.commits_by_step,
            announces_by_step=pub.announces_by_step,
        )
        return pub

    def authenticate_all_steps(self) -> List[Tuple[int, int]]:
        """Authenticate every committed step's StepMetaOpening (M_u & S_u) against CommitMsg.m_t
        before building the output sampling population (SPEC §5.3, matching audit_v3.py:429-443)."""
        _req(self.pub_result is not None and self.auth_session is not None, "verify_public must run first")
        pub = self.pub_result
        sess = self.auth_session
        all_outs: List[Tuple[int, int]] = []
        for u in sorted(pub.commits_by_step.keys()):
            _req(u in self.steps, f"missing StepArchive for committed step {u}")
            st = self.steps[u]
            meta_open = st.meta_opening()
            ok_m, why_m = meta_open.verify_against_commit(
                self.setup, pub.commits_by_step[u], expected_s_t=sess.expected_s_t(u)
            )
            _req(ok_m, f"all-step M_{u} authentication failed: {why_m}")
            _req(st.m_root == pub.commits_by_step[u].m_t, f"all-step M_{u} root mismatch")
            _req(len(st.meta.outputs) == meta_open.n_outputs, f"step {u} archive output count mismatch")
            for oi in range(meta_open.n_outputs):
                all_outs.append((u, oi))
        return all_outs

    def build_ledger_state(self, up_to_step: int) -> Tuple[IncrementalLedgerTree, Dict[int, ActiveSlotEntry]]:
        """Build exact IncrementalLedgerTree and active-slot map at end of step `up_to_step`."""
        active: Dict[int, ActiveSlotEntry] = {}
        # Precompute running prefix_ref per request for IMPORT producer_prefix_ref
        prefix_by_q: Dict[int, bytes] = {int(r["local_q"]): c3.prefix_root_empty() for r in self.requests}

        for u in range(1, up_to_step + 1):
            st = self.steps[u]
            if len(st.rs):
                for s in st.rs.tolist():
                    active.pop(int(s), None)

            for idx in range(len(st.rows)):
                q, pos, tok, slot = (int(st.rows[idx, 0]), int(st.rows[idx, 1]), int(st.rows[idx, 2]), int(st.rows[idx, 3]))
                uid = int(st.req_ids[idx])
                prefix_by_q[q] = c3.prefix_extend(prefix_by_q[q], tok)
                is_imp = idx < st.ni
                origin = c3.ORIGIN_IMPORT if is_imp else c3.ORIGIN_LOCAL_FWD
                ord_v = idx if is_imp else (idx - st.ni)
                hdr = c3.pack_kv_header(origin, u, slot, ord_v, uid, pos, tok, st.batch_tag)
                rec = st.records[idx].tobytes()
                kvd = st.kv_dig[idx].tobytes()
                aux_b = st.aux[idx].tobytes()
                ent = ActiveSlotEntry(
                    step=u, slot=slot, local_q=q, req_id=uid, pos=pos, tok=tok,
                    origin_kind=origin, batch_row_ord=ord_v, batch_tag=st.batch_tag,
                    rec=rec, kv_dig=kvd, aux_dig=aux_b, hdr_bytes=hdr,
                )
                if is_imp and q in self.prod_meta_by_q:
                    pm = self.prod_meta_by_q[q]
                    ent.producer_session_id = pm["prod_sid"]
                    ent.producer_step = int(pm["prod_steps"][pos])
                    ent.producer_slot = int(pm["prod_slots"][pos])
                    ent.producer_prefix_ref = prefix_by_q[q]
                    ent.producer_pos = pos
                active[slot] = ent

        tree = IncrementalLedgerTree(self.setup.layout.n_slots)
        if active:
            slots_sorted = sorted(active.keys())
            tree.update(slots_sorted, [active[s].rec for s in slots_sorted])
        return tree, active


# ---------------------------------------------------------------------------
# GPU Tail Save/Restore & Prefix Injection Helpers
# ---------------------------------------------------------------------------

def _save_tail(kv: torch.Tensor, rows: np.ndarray, layers: int) -> Optional[torch.Tensor]:
    if layers >= e.LAYERS or len(rows) == 0:
        return None
    tail = kv[layers:]
    old = torch.empty((len(tail), len(rows), e.SLOT), dtype=torch.uint8, pin_memory=True)
    for i, sl, n in e.runs(rows[:, 3]):
        e.copy_slots(old, i, tail, sl, n, len(tail))
    torch.cuda.current_stream().synchronize()
    return old


def _restore_tail(kv: torch.Tensor, rows: np.ndarray, old: Optional[torch.Tensor], layers: int) -> None:
    if old is None or len(rows) == 0:
        return
    for i, sl, n in e.runs(rows[:, 3]):
        e.copy_slots(kv[layers:], sl, old, i, n, len(old))
    torch.cuda.current_stream().synchronize()


def _copy_slot_to_cpu(kv: torch.Tensor, slot: int) -> bytes:
    """Copy a single [L=64, 2048] KV slot (128 KiB) from GPU to contiguous CPU bytes."""
    return kv[:, slot, :].contiguous().cpu().numpy().tobytes()


class PrefixProviderV3:
    """Provides incoming KV bytes either from an untrusted cache (producer/bank dir) or fresh prefill replay."""

    def __init__(self, llm, kv_source_dir: Optional[Path], recompute_imports: bool = False):
        self.kv_source_dir = Path(kv_source_dir) if kv_source_dir is not None else None
        self.recompute_imports = recompute_imports
        self._cache: Dict[int, torch.Tensor] = {}
        self.kv_files_read = 0
        self.kv_bytes_read = 0

    def load_kv_tensor(self, src_idx: int, expected_len: int) -> torch.Tensor:
        if src_idx in self._cache:
            return self._cache[src_idx]
        _req(self.kv_source_dir is not None, "incoming KV requires --producer, --bank, or --recompute-imports")
        kv_file = self.kv_source_dir / f"{src_idx}.kv"
        _req(kv_file.exists(), f"missing KV file {kv_file}")
        t = torch.empty((e.LAYERS, expected_len, e.SLOT), dtype=torch.uint8, pin_memory=True)
        with kv_file.open("rb") as f:
            nread = f.readinto(t.numpy())
            _req(nread == t.numel() and not f.read(1), f"invalid KV stream length in {kv_file}")
        self.kv_files_read += 1
        self.kv_bytes_read += int(nread)
        self._cache[src_idx] = t
        return t

    def inject_into_gpu(
        self,
        kv_gpu: torch.Tensor,
        model: RecomputeV3,
        batch_rows: np.ndarray,
        local_q: int,
        src_idx: Optional[int],
        blocks: Sequence[int],
    ) -> bool:
        """Inject incoming prefix into GPU KV pool. Returns True if loaded from cache, False if recomputed."""
        n = len(batch_rows)
        if self.recompute_imports or self.kv_source_dir is None:
            # Regenerate incoming prefix directly on Qwen3-32B FP8 from committed tokens (zero .kv files read).
            # Cap chunk at 1024 (> s3.BATCH=256 so the same GEMM/FA3 path executes) to keep Check 1 peak
            # activations well inside tight decode remainder budgets while image.pad is resident.
            chunk = min(int(model.limits["max_tokens"]), 1024)
            torch.cuda.empty_cache()
            for off in range(0, n, chunk):
                model.forward(batch_rows[off:off + chunk], {local_q: blocks}, keep={local_q})
            return False
        _req(src_idx is not None, f"missing source index for imported request {local_q}")
        host_kv = self.load_kv_tensor(src_idx, n)
        for start, phys, cnt in e.runs(np.asarray(blocks[:n // e.BS])):
            e.copy_slots(kv_gpu, phys * e.BS, host_kv, start * e.BS, cnt * e.BS)
        return True


# ---------------------------------------------------------------------------
# Single-Worker Verification Engine Context (Check 1 + Selective Check 2)
# ---------------------------------------------------------------------------

def _verify_gpu_records_for_step(
    image: ImageV3,
    st: LiveStepData,
    keep_mask: np.ndarray,
    fw_hidden: Optional[torch.Tensor],
    fw_keep_mask: np.ndarray,
    model: RecomputeV3,
    check_outputs: bool = True,
) -> None:
    """Verify GPU-recomputed hid_dig, kv_dig, typed 104-B rec, and greedy lm_head outputs for selected rows."""
    sel_idx = np.flatnonzero(keep_mask)
    if len(sel_idx) == 0:
        return
    dev = image.kv.device
    n_sel = len(sel_idx)

    # Compute GPU hid_dig for selected forward rows
    aux_bytes = np.zeros((n_sel, 32), dtype=np.uint8)
    fw_sel_local = np.flatnonzero(fw_keep_mask)
    if len(fw_sel_local) > 0:
        _req(fw_hidden is not None, "missing forward hidden states")
        if len(fw_sel_local) == len(fw_hidden) and fw_hidden.is_contiguous():
            sel_h = fw_hidden
        else:
            sel_h = fw_hidden[torch.from_numpy(fw_sel_local).to(dev)].contiguous()
        hid_d = torch.empty((len(fw_sel_local), 8), dtype=torch.int32, device=dev)
        l3.gpu_hid_digests(sel_h, out=hid_d)
        torch.cuda.current_stream().synchronize()
        recomp_hid = hid_d.cpu().numpy().view(np.uint8).reshape(len(fw_sel_local), 32)
        del sel_h, hid_d
        exp_hid = st.aux[st.ni + fw_sel_local]
        bad_h = np.flatnonzero((recomp_hid != exp_hid).any(axis=1))
        if len(bad_h):
            raise LiveAuditReject(f"step {st.t}: recomputed hid_dig mismatch at forward row {fw_sel_local[bad_h[0]]}")

    # Assemble per-selected-row inputs for gpu_kv_records
    origins = np.where(sel_idx < st.ni, c3.ORIGIN_IMPORT, c3.ORIGIN_LOCAL_FWD).astype(np.int32)
    ords = np.where(sel_idx < st.ni, sel_idx, sel_idx - st.ni).astype(np.int32)
    slots_u32 = st.rows[sel_idx, 3].astype(np.int32)
    req_i64 = st.req_ids[sel_idx].view(np.int64)
    pos_i32 = st.rows[sel_idx, 1].astype(np.int32)
    tok_i32 = st.rows[sel_idx, 2].astype(np.int32)
    btag_i64 = np.full(n_sel, st.batch_tag, dtype=np.int64)
    aux_bytes[:] = st.aux[sel_idx]  # verified equal to recomputed hid_dig for all forward rows above

    rec_d = torch.empty((n_sel, 8), dtype=torch.int32, device=dev)
    kvd_d = torch.empty((n_sel, 8), dtype=torch.int32, device=dev)
    k_rec_d = image.publication.k_rec_d
    l3.gpu_kv_records(
        image.kv, image.layer_bytes, s3.LAYERS, s3.SLOT,
        torch.from_numpy(origins).to(dev),
        st.t,
        torch.from_numpy(slots_u32).to(dev),
        torch.from_numpy(ords).to(dev),
        torch.from_numpy(req_i64).to(dev),
        torch.from_numpy(pos_i32).to(dev),
        torch.from_numpy(tok_i32).to(dev),
        torch.from_numpy(btag_i64).to(dev),
        torch.from_numpy(aux_bytes.view(np.int32).reshape(n_sel, 8)).to(dev),
        k_rec_d,
        ledger=None,
        out_recs=rec_d,
        out_kv_digs=kvd_d,
    )
    torch.cuda.current_stream().synchronize()
    recomp_kvd = kvd_d.cpu().numpy().view(np.uint8).reshape(n_sel, 32)
    recomp_rec = rec_d.cpu().numpy().view(np.uint8).reshape(n_sel, 32)

    bad_k = np.flatnonzero((recomp_kvd != st.kv_dig[sel_idx]).any(axis=1))
    if len(bad_k):
        raise LiveAuditReject(f"step {st.t}: recomputed kv_dig mismatch at row {sel_idx[bad_k[0]]}")
    bad_r = np.flatnonzero((recomp_rec != st.records[sel_idx]).any(axis=1))
    if len(bad_r):
        raise LiveAuditReject(f"step {st.t}: recomputed typed 104 B KV record mismatch at row {sel_idx[bad_r[0]]}")

    # Verify greedy lm_head emitted tokens for selected requests
    if check_outputs and len(st.emitted) > 0 and fw_hidden is not None:
        emit_rows = []
        emit_expected = []
        for q_out, tok_out, _out_ord, prod_row_ord, _is_final in st.emitted.tolist():
            if fw_keep_mask[prod_row_ord]:
                emit_rows.append(prod_row_ord)
                emit_expected.append(tok_out)
        if emit_rows:
            h_emit = fw_hidden[torch.tensor(emit_rows, dtype=torch.long, device=dev)].contiguous()
            got_toks = model.greedy_tokens(h_emit).tolist()
            for row_ord, exp_tok, got_tok in zip(emit_rows, emit_expected, got_toks, strict=True):
                _req(
                    got_tok == exp_tok,
                    f"step {st.t}: lm_head greedy token mismatch at row {row_ord} (got {got_tok} != committed {exp_tok})",
                )


def _sample_intervals(rng: random.Random, nlanes: int, nck: int, G: int, count: int) -> List[Tuple[int, int]]:
    total = nlanes * nck
    k = min(count, total)
    if k <= 0:
        return []
    if k < G:
        return [(idx // nck, idx % nck) for idx in rng.sample(range(total), k)]
    out: List[Tuple[int, int]] = []
    base, rem = k // G, k % G
    slices = list(range(G))
    rng.shuffle(slices)
    for rank, g in enumerate(slices):
        want = base + (1 if rank < rem else 0)
        pool = [(ln, ck) for ln in range(g, nlanes, G) for ck in range(nck)]
        out.extend(rng.sample(pool, min(want, len(pool))))
    return out


def _canonical_plan_key(plan_cfg: dict) -> str:
    return json.dumps(plan_cfg, sort_keys=True, separators=(",", ":"))


class VerifierEngine:
    """Reusable single-schedule verifier Qwen3-32B FP8 GPU engine.

    Opening a vLLM V1 engine takes ~35-50s and vLLM's compiled CUDA graph pool cannot be
    reclaimed in-process. Keeping one VerifierEngine per coverage schedule lets the verifier
    audit multiple compatible worker sessions sequentially while freeing all per-session
    ImageV3 buffers (pad, led, ck, filler Merkle trees) between passes.
    """

    def __init__(self, plan_cfg: dict, engine_profile: Optional[dict] = None, *, live_connector: bool = False):
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        self.plan_cfg = dict(plan_cfg)
        self.engine_profile = dict(engine_profile) if engine_profile is not None else None
        self.plan_key = _canonical_plan_key(self.plan_cfg)
        self.engine_key = _canonical_plan_key(self.engine_profile or e.PROFILE)
        # vLLM can compile numerically different graphs with and without a KV
        # connector. Choose the graph before replay. PrefixProviderV3 still
        # handles all imports and all comparisons remain byte-exact.
        self.live_connector = live_connector
        self.gates = gates_v3.GateBank(s3.LAYERS, 1, cut.Cut(self.plan_cfg)).install()
        try:
            self.llm = e.open_engine(baseline=False, connector=live_connector, engine_profile=self.engine_profile)
            cc = (self.engine_profile or {}).get("compilation_config") or {}
            self.gates.validate(require_cut=(cc.get("cudagraph_mode") != "NONE"))
            self.model = RecomputeV3(e.runner_of(self.llm))
        except BaseException:
            if hasattr(self, "llm"):
                e.close_llm(self.llm)
            self.gates.uninstall()
            raise
        self._w_pm_cache: Dict[bytes, PagedRegionMerkle] = {}
        self._closed = False

    def mount_image(self, run: LoadedLiveRun) -> ImageV3:
        _req(not self._closed, "VerifierEngine is closed")
        _req(
            _canonical_plan_key(run.plan_cfg) == self.plan_key,
            "run profile schedule does not match VerifierEngine coverage schedule",
        )
        run_engine = run.profile.get("engine")
        _req(
            _canonical_plan_key(run_engine or e.PROFILE) == self.engine_key,
            "run profile engine config does not match VerifierEngine engine config",
        )
        gc.collect()
        torch.cuda.empty_cache()
        prof_name = run.profile.get("profile_name")
        image = ImageV3(
            self.llm,
            run.unit,
            run.setup.filler_seed,
            k_w=run.k_w,
            k_rec=run.k_rec,
            k_resp=run.k_resp,
            age=int(run.profile["age"]),
            plan=run.plan_cfg,
            account="fixed" if prof_name in rem.ALL_FIXED_PROFILES else "profile",
            ingress_chunk=s3.PULL_ROWS,
            G=run.setup.layout.G,
            nlanes=run.setup.nlanes,
            S=run.setup.S,
            C=run.setup.C,
            kv_encoding_tag=run.setup.kv_encoding_tag,
            profile_name=prof_name,
            engine_profile=run_engine,
        )
        # Authenticate fresh verifier GPU weights, tails, layout, and public filler against setup.json!
        _req(image.w_root == run.setup.w_root, "independent verifier GPU W root mismatch against setup.w_root")
        _req(
            image.tails_digest.hex() == run.profile["weight_tails_digest"],
            "independent verifier physical weight_tails_digest mismatch against profile.json",
        )
        _req(image.f_kv_root == run.setup.f_kv_root, "recomputed GPU F_kv root mismatch against setup.f_kv_root")
        _req(image.f_pad_root == run.setup.f_pad_root, "recomputed GPU F_pad root mismatch against setup.f_pad_root")
        _req(image.layout == run.setup.layout, "verifier GPU ChallengedLayout mismatch against setup.layout")
        return image

    def get_weights_paged_merkle(self, image: ImageV3, setup: lay3.SetupRecord) -> PagedRegionMerkle:
        w_pm = self._w_pm_cache.get(image.k_w)
        if w_pm is None:
            pt_cpu = image.chal.pt.cpu().tolist()
            w_pm = PagedRegionMerkle(pt_cpu[:setup.layout.w_pages], image.k_w, image.kv.device)
            self._w_pm_cache[image.k_w] = w_pm
        _req(w_pm.root == setup.w_root, "PagedRegionMerkle(W) root != setup.w_root")
        return w_pm

    @staticmethod
    def release_image(image: Optional[ImageV3]) -> None:
        if image is not None:
            for attr in ("pad", "led", "chal", "publication", "_reset_ids_h", "_reset_ids_d", "kv"):
                if hasattr(image, attr):
                    delattr(image, attr)
        gc.collect()
        torch.cuda.empty_cache()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._w_pm_cache.clear()
            e.close_llm(self.llm)
            self.gates.uninstall()
            gc.collect()
            torch.cuda.empty_cache()

    def __enter__(self) -> "VerifierEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _build_paged_merkle_regions(
    image: ImageV3,
    setup: lay3.SetupRecord,
    engine: Optional[VerifierEngine] = None,
) -> Tuple[PagedRegionMerkle, PagedRegionMerkle, PagedRegionMerkle]:
    lay = setup.layout
    pt_cpu = image.chal.pt.cpu().tolist()
    dev = image.kv.device
    w_ptrs = pt_cpu[:lay.w_pages]
    kv_ptrs = pt_cpu[lay.w_pages:lay.w_pages + lay.kv_pages]
    pad_ptrs = pt_cpu[lay.w_pages + lay.kv_pages:]
    w_pm = engine.get_weights_paged_merkle(image, setup) if engine is not None else PagedRegionMerkle(w_ptrs, image.k_w, dev)
    kv_pm = PagedRegionMerkle(kv_ptrs, None, dev)
    pad_pm = PagedRegionMerkle(pad_ptrs, None, dev)
    _req(w_pm.root == setup.w_root, "PagedRegionMerkle(W) root != setup.w_root")
    _req(kv_pm.root == setup.f_kv_root, "PagedRegionMerkle(F_kv) root != setup.f_kv_root")
    _req(pad_pm.root == setup.f_pad_root, "PagedRegionMerkle(F_pad) root != setup.f_pad_root")
    return w_pm, kv_pm, pad_pm


class SelectiveReplayOracleV3:
    """Real Qwen3-32B FP8 selective-replay Check 2 oracle (keep = {single request} only!)."""

    def __init__(
        self,
        run: LoadedLiveRun,
        image: ImageV3,
        model: RecomputeV3,
        prefixes: PrefixProviderV3,
        *,
        sessions: Dict[bytes, ck2.AuthenticatedSession],
        get_led,
        producer_run: Optional[LoadedLiveRun] = None,
        get_prod_led=None,
    ):
        self.run = run
        self.image = image
        self.model = model
        self.prefixes = prefixes
        self.sessions = sessions
        self.get_led = get_led
        self.producer_run = producer_run
        self.get_prod_led = get_prod_led
        self.single_req_replays = 0
        self.single_req_steps_replayed = 0
        self.single_req_inert_rows = 0
        self.single_req_live_rows = 0
        self.cached_import_slots_authenticated = 0
        self.recomputed_import_slots = 0
        self.output_checks = 0
        # Cache (local_q, step_t, slot) -> (kv_dig, hid_dig, hidden_row_bytes, executed_prefix_tokens, row_pos, row_tok, row_batch_tag)
        self._cache: Dict[Tuple[int, int, int], Tuple[bytes, bytes, bytes, Tuple[int, ...], int, int, int]] = {}
        # Active target lookup set before invoking canonical check2_v3.verify_local_fwd_claim
        self._active_target: Optional[Tuple[int, int, int]] = None  # (step_u, local_q, slot)

    def _authenticate_cached_imports(
        self,
        step_u: int,
        st: LiveStepData,
        imp_start: int,
        imp_rows: np.ndarray,
        prior_prefix_ref: bytes,
    ) -> bytes:
        """GPU-authenticate cached imported KV bytes against committed consumer Λ_u (and producer Λ_p + prefix_ref)."""
        n_tok = len(imp_rows)
        dev = self.image.kv.device
        idx_slice = slice(imp_start, imp_start + n_tok)

        origins = np.full(n_tok, c3.ORIGIN_IMPORT, dtype=np.int32)
        ords = np.arange(imp_start, imp_start + n_tok, dtype=np.int32)
        slots_u32 = imp_rows[:, 3].astype(np.int32)
        req_i64 = st.req_ids[idx_slice].view(np.int64)
        pos_i32 = imp_rows[:, 1].astype(np.int32)
        tok_i32 = imp_rows[:, 2].astype(np.int32)
        btag_i64 = np.full(n_tok, st.batch_tag, dtype=np.int64)
        aux_bytes = np.ascontiguousarray(st.aux[idx_slice], dtype=np.uint8)

        rec_d = torch.empty((n_tok, 8), dtype=torch.int32, device=dev)
        kvd_d = torch.empty((n_tok, 8), dtype=torch.int32, device=dev)
        l3.gpu_kv_records(
            self.image.kv, self.image.layer_bytes, s3.LAYERS, s3.SLOT,
            torch.from_numpy(origins).to(dev),
            step_u,
            torch.from_numpy(slots_u32).to(dev),
            torch.from_numpy(ords).to(dev),
            torch.from_numpy(req_i64).to(dev),
            torch.from_numpy(pos_i32).to(dev),
            torch.from_numpy(tok_i32).to(dev),
            torch.from_numpy(btag_i64).to(dev),
            torch.from_numpy(aux_bytes.view(np.int32).reshape(n_tok, 8)).to(dev),
            self.image.publication.k_rec_d,
            ledger=None,
            out_recs=rec_d,
            out_kv_digs=kvd_d,
        )
        torch.cuda.current_stream().synchronize()
        recomp_kvd = kvd_d.cpu().numpy().view(np.uint8).reshape(n_tok, 32)
        recomp_rec = rec_d.cpu().numpy().view(np.uint8).reshape(n_tok, 32)
        del rec_d, kvd_d

        ltree, lact = self.get_led(step_u)
        sess = self.sessions[self.run.setup.session_id]
        _req(ltree.root() == sess.ledger_root(step_u), f"cached import auth: Λ_{step_u} root mismatch")

        cur_pref = prior_prefix_ref
        verified_prod_steps: Set[int] = set()
        for k in range(n_tok):
            slot = int(imp_rows[k, 3])
            pos_k = int(imp_rows[k, 1])
            tok_k = int(imp_rows[k, 2])
            cur_pref = c3.prefix_extend(cur_pref, tok_k)
            ent = lact.get(slot)
            _req(
                ent is not None and ent.origin_kind == c3.ORIGIN_IMPORT
                and ent.step == step_u and ent.batch_row_ord == imp_start + k,
                f"cached import slot {slot} missing from authenticated Λ_{step_u}",
            )
            kvd_b = recomp_kvd[k].tobytes()
            rec_b = recomp_rec[k].tobytes()
            _req(kvd_b == ent.kv_dig, f"cached import slot kv_dig mismatch at step {step_u} slot {slot}")
            _req(rec_b == ent.rec, f"cached import slot rec mismatch at step {step_u} slot {slot}")

            if self.producer_run is not None and self.get_prod_led is not None:
                psid = self.producer_run.setup.session_id
                _req(
                    ent.producer_session_id == psid
                    and ent.producer_step is not None
                    and ent.producer_slot is not None,
                    f"cached import slot {slot} missing producer linkage",
                )
                pstep = ent.producer_step
                ptree, pact = self.get_prod_led(pstep)
                if pstep not in verified_prod_steps:
                    _req(
                        ptree.root() == self.sessions[psid].ledger_root(pstep),
                        f"cached import auth: producer Λ_{pstep} root mismatch",
                    )
                    verified_prod_steps.add(pstep)
                pent = pact.get(ent.producer_slot)
                _req(
                    pent is not None and pent.origin_kind == c3.ORIGIN_LOCAL_FWD and pent.kv_dig == kvd_b,
                    f"cached import slot {slot} disagrees with producer Λ_{pstep} slot {ent.producer_slot} kv_dig",
                )
                prod_row = self.producer_run.steps[pstep].meta.local_rows[pent.batch_row_ord]
                _req(
                    prod_row.prefix_ref == cur_pref and prod_row.pos == pos_k and prod_row.tok == tok_k,
                    f"cached import slot {slot} producer inclusive prefix_ref/pos/tok mismatch at pos {pos_k}",
                )

        self.cached_import_slots_authenticated += n_tok
        return cur_pref

    def _replay_single_request(
        self,
        local_q: int,
        target_step: int,
        target_slot: int,
    ) -> Tuple[bytes, bytes, bytes, Tuple[int, ...], int, int, int]:
        key = (local_q, target_step, target_slot)
        if key in self._cache:
            return self._cache[key]

        # Clear KV pool to prove history-free selective replay independent of Check 1!
        f3.fill_kv_gpu(self.image.kv, self.run.setup.filler_seed, slot_bytes=s3.SLOT, L=s3.LAYERS)
        torch.cuda.current_stream().synchronize()

        self.single_req_replays += 1
        blocks: List[int] = []
        req_meta = self.run.requests[local_q]
        src_idx = req_meta.get("source")
        dev = self.image.kv.device

        # Accumulate the ACTUAL ordered (pos, tok) sequence fed to inject_into_gpu & model.forward!
        executed_pos: List[int] = []
        executed_tokens: List[int] = []
        running_pref = c3.prefix_root_empty()

        # Replay ONLY steps where `local_q` participates up to `target_step`, keeping ONLY {local_q} live!
        steps_for_q = [t for t in self.run.step_slots_by_q[local_q] if t <= target_step]
        _req(target_step in steps_for_q, f"request {local_q} not present at step {target_step}")

        for u in steps_for_q:
            st = self.run.steps[u]
            for bq, logical_b, phys_b in st.bind.tolist():
                if bq == local_q:
                    _req(logical_b == len(blocks), f"incomplete block table for q={local_q} at step {u}")
                    blocks.append(int(phys_b))

            # Inject imported prefix for `local_q` only if present at step u
            cursor = 0
            for iq, _, n_tok in st.inject.tolist():
                if iq == local_q:
                    imp_rows = st.rows[cursor:cursor + n_tok]
                    executed_pos.extend(int(x) for x in imp_rows[:, 1].tolist())
                    executed_tokens.extend(int(x) for x in imp_rows[:, 2].tolist())
                    used_cache = self.prefixes.inject_into_gpu(
                        self.image.kv, self.model, imp_rows, local_q, src_idx, blocks
                    )
                    if used_cache:
                        running_pref = self._authenticate_cached_imports(u, st, cursor, imp_rows, running_pref)
                    else:
                        for tk in imp_rows[:, 2].tolist():
                            running_pref = c3.prefix_extend(running_pref, int(tk))
                        self.recomputed_import_slots += n_tok
                cursor += n_tok

            fw = st.rows[st.ni:]
            fw_mask = fw[:, 0] == local_q
            if not fw_mask.any():
                continue

            live_fw = fw[fw_mask]
            executed_pos.extend(int(x) for x in live_fw[:, 1].tolist())
            executed_tokens.extend(int(x) for x in live_fw[:, 2].tolist())
            for tk in live_fw[:, 2].tolist():
                running_pref = c3.prefix_extend(running_pref, int(tk))

            if len(fw) > 512:
                torch.cuda.empty_cache()
            hidden = self.model.forward(fw, {local_q: blocks}, keep={local_q})
            self.single_req_steps_replayed += 1
            n_live = int(fw_mask.sum())
            self.single_req_live_rows += n_live
            self.single_req_inert_rows += len(fw) - n_live

            if u != target_step:
                del hidden
                continue

            # Extract and hash ONLY the targeted slot row at target_step (10 KiB instead of 84 MiB on 8k prefill)
            matches = np.flatnonzero(fw_mask & (fw[:, 3] == target_slot))
            _req(len(matches) == 1, f"selective replay missing slot {target_slot} at step {u} for q={local_q}")
            row_idx = int(matches[0])
            row_pos = int(fw[row_idx, 1])
            row_tok = int(fw[row_idx, 2])
            _req(
                executed_pos == list(range(len(executed_tokens))) and row_pos < len(executed_tokens),
                f"non-contiguous executed positions during selective replay for q={local_q} at step {u}",
            )
            exec_pref_toks = tuple(executed_tokens[:row_pos + 1])

            sel_h = hidden[row_idx:row_idx + 1].contiguous()
            del hidden
            hid_d = torch.empty((1, 8), dtype=torch.int32, device=dev)
            l3.gpu_hid_digests(sel_h, out=hid_d)

            sel_slots = np.array([target_slot], dtype=np.int32)
            z_i32 = torch.zeros(1, dtype=torch.int32, device=dev)
            z_i64 = torch.zeros(1, dtype=torch.int64, device=dev)
            z_aux = torch.zeros((1, 8), dtype=torch.int32, device=dev)
            rec_tmp = torch.empty((1, 8), dtype=torch.int32, device=dev)
            kvd_d = torch.empty((1, 8), dtype=torch.int32, device=dev)
            l3.gpu_kv_records(
                self.image.kv, self.image.layer_bytes, s3.LAYERS, s3.SLOT,
                z_i32, u, torch.from_numpy(sel_slots).to(dev), z_i32,
                z_i64, z_i32, z_i32, z_i64, z_aux, self.image.publication.k_rec_d,
                ledger=None, out_recs=rec_tmp, out_kv_digs=kvd_d,
            )
            torch.cuda.current_stream().synchronize()

            hd_b = hid_d.cpu().numpy().view(np.uint8).tobytes()
            kvd_b = kvd_d.cpu().numpy().view(np.uint8).tobytes()
            hr_b = sel_h.cpu().view(torch.uint8).numpy().tobytes()
            self._cache[key] = (kvd_b, hd_b, hr_b, exec_pref_toks, row_pos, row_tok, st.batch_tag)
            del sel_h, hid_d, kvd_d, rec_tmp

        return self._cache[key]

    def set_target(self, step_u: int, local_q: int, slot: int) -> None:
        self._active_target = (step_u, local_q, slot)

    def forward_oracle(self, w_root: bytes, prefix_tokens: Sequence[int], pos: int, tok: int, batch_tag: int) -> Tuple[bytes, bytes]:
        _req(w_root == self.run.setup.w_root, "ForwardOracle w_root mismatch")
        _req(self._active_target is not None, "ForwardOracle called without active target")
        step_u, local_q, slot = self._active_target
        kvd_b, hd_b, _, exec_pref_toks, row_pos, row_tok, row_btag = self._replay_single_request(local_q, step_u, slot)
        # Non-circular binding: verify the ACTUAL executed rows/tokens/metadata match the authenticated claim!
        _req(row_pos == pos, f"ForwardOracle executed pos {row_pos} != claimed pos {pos}")
        _req(row_tok == tok, f"ForwardOracle executed tok {row_tok} != claimed tok {tok}")
        _req(row_btag == batch_tag, f"ForwardOracle executed batch_tag {row_btag} != claimed {batch_tag}")
        _req(
            exec_pref_toks == tuple(int(t) for t in prefix_tokens),
            f"ForwardOracle executed token prefix disagrees with authenticated claim prefix_tokens (len={len(prefix_tokens)})",
        )
        return kvd_b, hd_b

    def get_hidden_row_bytes(self, step_u: int, local_q: int, slot: int) -> bytes:
        _, _, hr_b, _, _, _, _ = self._replay_single_request(local_q, step_u, slot)
        return hr_b

    def output_oracle(self, w_root: bytes, hidden_row_bytes: bytes, gen_settings_tag: int, emitted_tok: int) -> bool:
        _req(w_root == self.run.setup.w_root, "OutputOracle w_root mismatch")
        _req(gen_settings_tag == 0, f"unsupported gen_settings_tag={gen_settings_tag}")
        _req(len(hidden_row_bytes) == s3.HIDDEN * 2, "invalid BF16 hidden row byte length")
        row_u8 = np.frombuffer(hidden_row_bytes, dtype=np.uint8).copy()
        row_bf16 = torch.from_numpy(row_u8).view(torch.bfloat16).to(self.image.kv.device).unsqueeze(0)
        got = int(self.model.greedy_tokens(row_bf16)[0])
        self.output_checks += 1
        return got == emitted_tok


# ---------------------------------------------------------------------------
# Build canonical check2_v3 claims from LoadedLiveRun
# ---------------------------------------------------------------------------

def _build_local_fwd_claim(
    run: LoadedLiveRun,
    step_u: int,
    slot: int,
    led_tree_at_u: IncrementalLedgerTree,
    active_at_u: Dict[int, ActiveSlotEntry],
    all_runs_by_sid: Dict[bytes, LoadedLiveRun],
) -> Tuple[ck2.LocalFwdClaim, int]:
    st = run.steps[step_u]
    ent = active_at_u[slot]
    _req(ent.origin_kind == c3.ORIGIN_LOCAL_FWD and ent.step == step_u, "slot is not LOCAL_FWD at step_u")
    j = ent.batch_row_ord
    loc_row = st.meta.local_rows[j]
    pref_toks = tuple(run.tokens_by_q[ent.local_q][:loc_row.prefix_len])
    fb_open: Optional[ck2.PrevGenFeedbackOpening] = None
    if loc_row.prev_gen_step != c3.NO_PREV_GEN:
        emit_run = all_runs_by_sid.get(loc_row.prev_gen_session_id)
        if emit_run is not None:
            est = emit_run.steps[loc_row.prev_gen_step]
            fb_open = ck2.PrevGenFeedbackOpening(
                meta_open=est.meta_opening(),
                output_row=est.meta.outputs[loc_row.prev_gen_out_ord],
                output_path=tuple(c3.merkle_path(est.out_lvls, loc_row.prev_gen_out_ord)),
            )
    claim = ck2.LocalFwdClaim(
        session_id=run.setup.session_id,
        k_w=run.k_w,
        k_rec=run.k_rec,
        k_resp=run.k_resp,
        rec=ent.rec,
        kv_dig=ent.kv_dig,
        aux_dig=ent.aux_dig,
        hdr_bytes=ent.hdr_bytes,
        rec_path_in_lam_u=led_tree_at_u.path(slot),
        meta_open=st.meta_opening(),
        local_row=loc_row,
        local_row_path=tuple(c3.merkle_path(st.row_lvls, j)),
        prefix_tokens=pref_toks,
        prev_gen_feedback=fb_open,
    )
    return claim, ent.local_q


def _build_import_claim(
    run: LoadedLiveRun,
    step_u: int,
    slot: int,
    led_tree_at_u: IncrementalLedgerTree,
    active_at_u: Dict[int, ActiveSlotEntry],
    producer_run: Optional[LoadedLiveRun],
    prod_led_cache: Dict[int, Tuple[IncrementalLedgerTree, Dict[int, ActiveSlotEntry]]],
) -> ck2.ImportClaim:
    st = run.steps[step_u]
    ent = active_at_u[slot]
    _req(ent.origin_kind == c3.ORIGIN_IMPORT and ent.step == step_u, "slot is not IMPORT at step_u")
    _req(
        ent.producer_session_id is not None and ent.producer_step is not None
        and ent.producer_slot is not None and ent.producer_prefix_ref is not None
        and ent.producer_pos is not None,
        f"IMPORT slot {slot} at step {step_u} lacks real V3 producer metadata (prepared-bank placeholder ref?)",
    )
    imp_row = st.meta.import_rows[ent.batch_row_ord]

    kw_p = krec_p = kresp_p = prod_rec = prod_path = prod_kvd = prod_aux = prod_hdr = None
    if producer_run is not None and producer_run.setup.session_id == ent.producer_session_id:
        pstep = ent.producer_step
        if pstep not in prod_led_cache:
            prod_led_cache[pstep] = producer_run.build_ledger_state(pstep)
        p_tree, p_active = prod_led_cache[pstep]
        pent = p_active[ent.producer_slot]
        kw_p, krec_p, kresp_p = producer_run.k_w, producer_run.k_rec, producer_run.k_resp
        prod_rec = pent.rec
        prod_path = p_tree.path(ent.producer_slot)
        prod_kvd = pent.kv_dig
        prod_aux = pent.aux_dig
        prod_hdr = pent.hdr_bytes

    return ck2.ImportClaim(
        consumer_session_id=run.setup.session_id,
        k_w_consumer=run.k_w,
        k_rec_consumer=run.k_rec,
        k_resp_consumer=run.k_resp,
        rec=ent.rec,
        kv_dig=ent.kv_dig,
        aux_dig=ent.aux_dig,
        hdr_bytes=ent.hdr_bytes,
        rec_path_in_lam_u=led_tree_at_u.path(slot),
        meta_open=st.meta_opening(),
        import_row=imp_row,
        import_row_path=tuple(c3.merkle_path(st.imp_lvls, ent.batch_row_ord)),
        producer_session_id=ent.producer_session_id,
        producer_step=ent.producer_step,
        producer_slot=ent.producer_slot,
        producer_prefix_ref=ent.producer_prefix_ref,
        producer_pos=ent.producer_pos,
        k_w_producer=kw_p,
        k_rec_producer=krec_p,
        k_resp_producer=kresp_p,
        prod_rec=prod_rec,
        prod_rec_path_in_lam_p=prod_path,
        prod_kv_dig=prod_kvd,
        prod_aux_dig=prod_aux,
        prod_hdr_bytes=prod_hdr,
    )


# ---------------------------------------------------------------------------
# Full Live Worker Verification Pass (Check 1 + Selective Check 2)
# ---------------------------------------------------------------------------

def _audit_single_worker_on_gpu(
    run: LoadedLiveRun,
    *,
    sessions: Dict[bytes, ck2.AuthenticatedSession],
    all_runs_by_sid: Dict[bytes, LoadedLiveRun],
    producer_run: Optional[LoadedLiveRun],
    kv_source_dir: Optional[Path],
    recompute_imports: bool,
    cids: Optional[Sequence[int]],
    policy: aud3.AuditPolicy,
    allow_local_receipt: bool,
    allow_unverified_bank_imports: bool,
    allow_pending: bool,
    check_partial_import_boundaries: bool,
    extra_active_residency_probes: bool,
    extra_final_output_probe: bool,
    standalone_check2_probes: Sequence[Tuple[int, int]],
    producer_obligations_to_close: Sequence[ck2.ProducerObligation],
    rng: random.Random,
    live_connector: bool = False,
    tamper_hook=None,
    engine: Optional[VerifierEngine] = None,
) -> Tuple[dict, List[ck2.ProducerObligation]]:
    """Run full GPU live audit on one worker session (Check 1 + Check 2 + obligation closure)."""
    t0 = time.perf_counter()
    owns_engine = engine is None
    eng = VerifierEngine(
        run.plan_cfg, engine_profile=run.profile.get("engine"), live_connector=live_connector,
    ) if owns_engine else engine
    if live_connector and not eng.live_connector:
        raise ValueError("the supplied verifier engine was opened without the live connector")
    image: Optional[ImageV3] = None
    try:
        image = eng.mount_image(run)
        llm, model = eng.llm, eng.model
        pub = run.verify_public(
            image.f_kv_root,
            image.f_pad_root,
            timing=policy.timing,
            strict_single_socket=policy.strict_single_socket,
        )
        sessions[run.setup.session_id] = run.auth_session  # type: ignore[assignment]
        # SPEC §5.3: authenticate EVERY committed step's StepMetaOpening (M_u & S_u) BEFORE sampling!
        all_outs = run.authenticate_all_steps()

        w_pm, f_kv_pm, f_pad_pm = _build_paged_merkle_regions(image, run.setup, engine=eng)
        prefixes = PrefixProviderV3(llm, kv_source_dir, recompute_imports=recompute_imports)
        setup_s = time.perf_counter() - t0

        # Select challenges to verify via Check 1
        selection_mode = "deliberate_cids" if cids is not None else "random_sample"
        if cids is not None:
            by_cid = {c.cid: c for c in pub.challenges}
            selected_ch = []
            for cid in cids:
                _req(cid in by_cid, f"requested cid={cid} not found in witness log")
                selected_ch.append(by_cid[cid])
        else:
            want_m = policy.m_replies if policy.m_replies is not None else max(1, int(round(len(pub.challenges) * policy.reply_fraction)))
            k = min(want_m, len(pub.challenges))
            selected_ch = rng.sample(pub.challenges, k) if k > 0 else []
        print(
            f"[LiveAudit] {run.unit} (C={run.setup.C}): engine+weights+paged_merkle verified in {setup_s:.1f}s "
            f"(challenges={len(pub.challenges)}, mode={selection_mode}, selected={[c.cid for c in selected_ch]})",
            flush=True,
        )

        # Cache incremental ledger states on demand (up to each queried step)
        led_cache: Dict[int, Tuple[IncrementalLedgerTree, Dict[int, ActiveSlotEntry]]] = {}
        prod_led_cache: Dict[int, Tuple[IncrementalLedgerTree, Dict[int, ActiveSlotEntry]]] = {}

        def get_led(u: int) -> Tuple[IncrementalLedgerTree, Dict[int, ActiveSlotEntry]]:
            if u not in led_cache:
                led_cache[u] = run.build_ledger_state(u)
            return led_cache[u]

        def get_prod_led(u: int) -> Tuple[IncrementalLedgerTree, Dict[int, ActiveSlotEntry]]:
            assert producer_run is not None
            if u not in prod_led_cache:
                prod_led_cache[u] = producer_run.build_ledger_state(u)
            return prod_led_cache[u]

        check1_reports: List[dict] = []
        check1_replayed_qs: Set[int] = set()
        coupled_tasks: List[Tuple[int, ck1.DrawOutput]] = []
        residency_tasks: List[Tuple[log3.ResolvedChallenge, Optional[lay3.ValidatedStepPlan], int, int]] = []
        deliberate_active_tasks: List[Tuple[log3.ResolvedChallenge, Optional[lay3.ValidatedStepPlan], int, int, str]] = []
        partial_import_tasks: List[Tuple[log3.ResolvedChallenge, lay3.ValidatedStepPlan, dict]] = []
        lay = run.setup.layout
        intervals_per_reply = policy.intervals_per_reply
        coupled_draws_per_reply = policy.coupled_draws_per_reply
        residency_draws_per_reply = policy.residency_draws_per_reply
        output_draws = policy.output_draws_per_session

        # ---- STAGE 2: LIVE CHECK 1 (Paused-Image Reconstruction + GPU Answer + Interval Proofs) ----
        for ch in selected_ch:
            t_c1 = time.perf_counter()
            pending = ch.l != c3.IDLE_LAYER_SENTINEL
            end_step = ch.T + 1 if pending else ch.T
            tree_T, active_T = get_led(ch.T)
            _req(tree_T.root() == ch.lam_T, f"cid={ch.cid}: reconstructed Λ_{ch.T} != committed lam_T")
            tree_T1, active_T1 = get_led(ch.T + 1) if pending else (None, None)
            if pending:
                _req(tree_T1.root() == ch.lam_T1, f"cid={ch.cid}: reconstructed Λ_{ch.T + 1} != committed lam_T1")
            vp = (
                lay3.validate_step_plan(run.steps[ch.T + 1].plan, ch.s_T1, ch.n_T1, lay.n_slots)
                if pending and ch.s_T1 is not None and ch.n_T1 is not None
                else None
            )

            # Minimal resident request set `keep` at paused boundary (T, l, r_done, i_done)
            keep: Set[int] = {ent.local_q for ent in active_T.values()}
            if pending:
                keep.update(int(x) for x in run.steps[ch.T + 1].rows[:, 0].tolist())
            check1_replayed_qs.update(keep)

            # Reconstruct exact paused GPU KV image from fresh deterministic filler F_kv
            f3.fill_kv_gpu(image.kv, run.setup.filler_seed, slot_bytes=s3.SLOT, L=s3.LAYERS)
            torch.cuda.current_stream().synchronize()

            tables: Dict[int, List[int]] = {}
            replayed_steps = 0
            replayed_live_rows = 0
            replayed_inert_rows = 0
            prior_slots_T_bytes: Dict[int, bytes] = {}
            pending_slots_T1_bytes: Dict[int, bytes] = {}

            for u in range(1, end_step + 1):
                st = run.steps[u]
                for bq, logical_b, phys_b in st.bind.tolist():
                    if bq in keep:
                        blks = tables.setdefault(int(bq), [])
                        _req(logical_b == len(blks), f"step {u}: incomplete block table for q={bq}")
                        blks.append(int(phys_b))

                is_pend_step = pending and (u == ch.T + 1)
                if is_pend_step:
                    # Capture prior bytes of any active_T slot that step T+1 will overwrite/reset (for lam_T Check 1 paths!)
                    touched_slots = set(st.rs.tolist()) | set(st.rows[:, 3].tolist())
                    for sl in touched_slots:
                        if sl in active_T:
                            prior_slots_T_bytes[int(sl)] = _copy_slot_to_cpu(image.kv, int(sl))

                rs_apply = st.rs[:ch.r_done] if is_pend_step else st.rs
                if len(rs_apply):
                    f3.reset_kv_slots_gpu(
                        image.kv,
                        torch.from_numpy(rs_apply.astype(np.int32)).to(image.kv.device),
                        run.setup.filler_seed,
                        nslots=lay.n_slots, slot_bytes=s3.SLOT, L=s3.LAYERS,
                    )

                mask = np.isin(st.rows[:, 0], list(keep))
                if not mask.any():
                    continue

                old_in = _save_tail(image.kv, st.rows[ch.i_done:st.ni], 0) if (is_pend_step and ch.i_done < st.ni) else None
                cursor = 0
                for iq, _, n_tok in st.inject.tolist():
                    if iq in keep:
                        src_idx = run.requests[int(iq)].get("source")
                        prefixes.inject_into_gpu(image.kv, model, st.rows[cursor:cursor + n_tok], int(iq), src_idx, tables[int(iq)])
                    cursor += n_tok

                fw = st.rows[st.ni:]
                fw_mask = mask[st.ni:]
                old_fw = _save_tail(image.kv, fw, ch.l) if (is_pend_step and ch.l < e.LAYERS) else None
                hidden = None
                if fw_mask.any():
                    if len(fw) > 512:
                        torch.cuda.empty_cache()
                    hidden = model.forward(fw, tables, keep)
                    replayed_steps += 1
                    n_live = int(fw_mask.sum())
                    replayed_live_rows += n_live
                    replayed_inert_rows += len(fw) - n_live

                _verify_gpu_records_for_step(image, st, mask, hidden, fw_mask, model, check_outputs=True)
                del hidden

                if is_pend_step:
                    # Save full 64-layer step-(T+1) slot bytes BEFORE restoring paused layers >= ch.l!
                    for sl in st.rows[:, 3].tolist():
                        pending_slots_T1_bytes[int(sl)] = _copy_slot_to_cpu(image.kv, int(sl))
                    _restore_tail(image.kv, fw, old_fw, ch.l)
                    _restore_tail(image.kv, st.rows[ch.i_done:st.ni], old_in, 0)

            if tamper_hook is not None:
                tamper_hook("after_paused_rebuild", image=image, ch=ch)

            # Full 4,224-lane GPU challenge on reconstructed paused image!
            if replayed_steps > 0:
                eng.gates.validate(require_cut=True)
            rebuilt_root = image.chal.answer(ch.eff_nonce)
            torch.cuda.current_stream().synchronize()
            _req(
                rebuilt_root == ch.response_root,
                f"cid={ch.cid}: reconstructed paused-image GPU response_root mismatch!",
            )
            print(
                f"[LiveAudit]   cid={ch.cid} (T={ch.T}, l={ch.l}, r={ch.r_done}, i={ch.i_done}): "
                f"paused image rebuilt ({replayed_steps} steps, keep={len(keep)}) & GPU response_root EXACT MATCH!",
                flush=True,
            )
            ck_raw = image.chal.ck.cpu().numpy().view(np.uint8).tobytes()
            ck_lvls = l3.gpu_merkle_levels_bytes(ck_raw, leaf_key=run.k_resp)
            _req(ck_lvls[-1][0] == ch.response_root, f"cid={ch.cid}: ck Merkle root != response_root")

            # Sample Check 1 intervals & coupled DrawTargets BEFORE inspecting any read bytes (SPEC §6.3)
            intervals = _sample_intervals(rng, run.setup.nlanes, run.setup.nck, lay.G, intervals_per_reply)
            candidates = [
                (iv_idx, lane, r_off, pick_ord)
                for iv_idx, (lane, _ck_idx) in enumerate(intervals)
                for r_off in range(run.setup.C)
                for pick_ord in range(c3.READS_PER_ROUND)
            ]
            picked = rng.sample(candidates, min(coupled_draws_per_reply, len(candidates))) if candidates else []
            targets_by_iv: Dict[int, List[ck1.DrawTarget]] = defaultdict(list)
            for d_ord, (iv_idx, _lane, r_off, pick_ord) in enumerate(picked, start=1):
                targets_by_iv[iv_idx].append(ck1.DrawTarget(draw_id=d_ord, r_off=r_off, pick_ord=pick_ord))

            # Pre-walk sampled intervals to snapshot ONLY touched active KV slots (~10-80 slots) before resetting KV to F_kv
            fold_keys = c3.fold_keys_v3(ch.eff_nonce)
            nck = run.setup.nck
            iv_addrs: List[List[List[Tuple[int, int]]]] = []
            active_slot_bytes: Dict[Tuple[int, int], bytes] = {}  # (lver, slot) -> 128 KiB bytes
            need_filler_kv = False

            for iv_idx, (lane, ck_idx) in enumerate(intervals):
                if ck_idx == 0:
                    x0, x1 = c3.lane_x0_v3(ch.eff_nonce, lane)
                else:
                    off = (lane * nck + (ck_idx - 1)) * 16
                    x0, x1 = struct.unpack_from("<QQ", ck_raw, off)
                g = lane % lay.G
                rounds_a: List[List[Tuple[int, int]]] = []
                for _r in range(run.setup.C):
                    addrs = c3.round_addrs_v3(x0, x1, g, lay.G, lay.npages)
                    rounds_a.append(addrs)
                    # Snapshot active KV chunks & advance state using actual reconstructed bytes
                    r_chunks: List[bytes] = []
                    for page, ch_in_p in addrs:
                        region, ridx = lay.locate_chunk(page, ch_in_p)
                        if region == "w":
                            c_bytes = w_pm.read_chunk_only(ridx)
                        elif region == "pad":
                            c_bytes = f_pad_pm.read_chunk_only(ridx)
                        else:
                            layer, slot, sub = lay.kv_chunk_coords(ridx)
                            src, _, _ = lay3.resolve_kv_coordinate(slot, layer, ch.l, ch.r_done, ch.i_done, vp, lay.L)
                            if src == "F_kv":
                                need_filler_kv = True
                                c_bytes = image.kv[layer, slot, sub * c3.CHUNK_BYTES:(sub + 1) * c3.CHUNK_BYTES].cpu().numpy().tobytes()
                            else:
                                lver = ch.T if src == "lam_T" else (ch.T + 1)
                                act_map = active_T if src == "lam_T" else active_T1
                                assert act_map is not None
                                if slot not in act_map:
                                    need_filler_kv = True
                                    c_bytes = image.kv[layer, slot, sub * c3.CHUNK_BYTES:(sub + 1) * c3.CHUNK_BYTES].cpu().numpy().tobytes()
                                else:
                                    skey = (lver, slot)
                                    if skey not in active_slot_bytes:
                                        if src == "lam_T1":
                                            active_slot_bytes[skey] = pending_slots_T1_bytes[slot]
                                        elif slot in prior_slots_T_bytes:
                                            active_slot_bytes[skey] = prior_slots_T_bytes[slot]
                                        else:
                                            active_slot_bytes[skey] = _copy_slot_to_cpu(image.kv, slot)
                                    sbytes = active_slot_bytes[skey]
                                    sch = lay.kv_slot_chunk_idx(layer, sub)
                                    c_bytes = sbytes[sch * c3.CHUNK_BYTES:(sch + 1) * c3.CHUNK_BYTES]
                        r_chunks.append(c_bytes)
                    x0, x1 = c3.round_fold_v3(x0, x1, r_chunks, fold_keys)
                iv_addrs.append(rounds_a)

            # Snapshot both sides of partial-import boundary BEFORE restoring image.kv back to F_kv!
            pi_snap = None
            if check_partial_import_boundaries and pending and vp is not None and 0 < ch.i_done < len(vp.plan.incoming_slots):
                comp_ord = ch.i_done - 1
                uncomp_ord = ch.i_done
                comp_slot = int(vp.plan.incoming_slots[comp_ord])
                uncomp_slot = int(vp.plan.incoming_slots[uncomp_ord])
                comp_gpu = _copy_slot_to_cpu(image.kv, comp_slot)
                uncomp_gpu = _copy_slot_to_cpu(image.kv, uncomp_slot)
                if uncomp_slot not in active_T:
                    need_filler_kv = True
                pi_snap = (comp_ord, uncomp_ord, comp_slot, uncomp_slot, comp_gpu, uncomp_gpu)

            # Restore image.kv back to F_kv so f_kv_pm can open any touched filler KV 2-MiB page directly from GPU!
            if need_filler_kv:
                f3.fill_kv_gpu(image.kv, run.setup.filler_seed, slot_bytes=s3.SLOT, L=s3.LAYERS)
                torch.cuda.current_stream().synchronize()
                f_kv_pm._page_cache.clear()

            # Now construct canonical Check1Witness & run check1_v3.verify_check1_interval for EVERY interval!
            slot_tree_cache: Dict[Tuple[int, int], List[List[bytes]]] = {}

            def ck_chunk_and_path(lane_v: int, cki: int) -> Tuple[bytes, Tuple[bytes, ...]]:
                boff = (lane_v * nck + cki) * 16
                cidx = boff // c3.CHUNK_BYTES
                s0 = cidx * c3.CHUNK_BYTES
                return ck_raw[s0:min(len(ck_raw), s0 + c3.CHUNK_BYTES)], tuple(c3.merkle_path(ck_lvls, cidx))

            iv_verified = 0
            for iv_idx, (lane, ck_idx) in enumerate(intervals):
                dts = tuple(targets_by_iv.get(iv_idx, ()))
                dt_by_pos = {(dt.r_off, dt.pick_ord): dt for dt in dts}
                prev_chunk, prev_path = ck_chunk_and_path(lane, ck_idx - 1) if ck_idx > 0 else (None, None)
                next_chunk, next_path = ck_chunk_and_path(lane, ck_idx)

                rounds_ops: List[Tuple[ck1.ChunkOpening, ...]] = []
                draw_outs: List[ck1.DrawOutput] = []

                for r_off, addrs in enumerate(iv_addrs[iv_idx]):
                    ops: List[ck1.ChunkOpening] = []
                    for b, (page, ch_in_p) in enumerate(addrs):
                        region, ridx = lay.locate_chunk(page, ch_in_p)
                        branch_kind = c3.BRANCH_NON_KV_OR_FILLER
                        d_slot = d_layer = d_sub = d_lver = 0
                        d_rec = d_kvd = d_aux = c3.ZERO32
                        d_hdr = bytes(40)

                        if region == "w":
                            c_bytes, lpath = w_pm.open_chunk(ridx)
                            op = ck1.ChunkOpening(page, ch_in_p, c_bytes, lpath)
                        elif region == "pad":
                            c_bytes, lpath = f_pad_pm.open_chunk(ridx)
                            op = ck1.ChunkOpening(page, ch_in_p, c_bytes, lpath)
                        else:
                            layer, slot, sub = lay.kv_chunk_coords(ridx)
                            src, _, _ = lay3.resolve_kv_coordinate(slot, layer, ch.l, ch.r_done, ch.i_done, vp, lay.L)
                            if src == "F_kv":
                                c_bytes, lpath = f_kv_pm.open_chunk(ridx)
                                op = ck1.ChunkOpening(page, ch_in_p, c_bytes, lpath)
                            else:
                                lver = ch.T if src == "lam_T" else (ch.T + 1)
                                ltree = tree_T if src == "lam_T" else tree_T1
                                act_map = active_T if src == "lam_T" else active_T1
                                assert ltree is not None and act_map is not None
                                rec_path = ltree.path(slot)
                                ent = act_map.get(slot)
                                if ent is None:
                                    c_bytes, lpath = f_kv_pm.open_chunk(ridx)
                                    op = ck1.ChunkOpening(
                                        page, ch_in_p, c_bytes, lpath,
                                        kv_rec_leaf=c3.ZERO32, kv_rec_path=rec_path,
                                    )
                                else:
                                    skey = (lver, slot)
                                    sbytes = active_slot_bytes[skey]
                                    if skey not in slot_tree_cache:
                                        slot_tree_cache[skey] = l3.gpu_merkle_levels_bytes(sbytes, leaf_key=None)
                                    sl_lvls = slot_tree_cache[skey]
                                    sch = lay.kv_slot_chunk_idx(layer, sub)
                                    c_bytes = sbytes[sch * c3.CHUNK_BYTES:(sch + 1) * c3.CHUNK_BYTES]
                                    op = ck1.ChunkOpening(
                                        page, ch_in_p, c_bytes, tuple(c3.merkle_path(sl_lvls, sch)),
                                        kv_rec_leaf=ent.rec, kv_rec_path=rec_path,
                                        kv_dig=ent.kv_dig, kv_aux_dig=ent.aux_dig, kv_hdr=ent.hdr_bytes,
                                    )
                                    branch_kind = (
                                        c3.BRANCH_LOCAL_FWD if ent.origin_kind == c3.ORIGIN_LOCAL_FWD else c3.BRANCH_IMPORT
                                    )
                                    d_slot, d_layer, d_sub, d_lver = slot, layer, sub, lver
                                    d_rec, d_kvd, d_aux, d_hdr = ent.rec, ent.kv_dig, ent.aux_dig, ent.hdr_bytes

                        dt = dt_by_pos.get((r_off, b))
                        if dt is not None:
                            blind = secrets.token_bytes(32)
                            cdraw = c3.draw_commitment(
                                blind, ch.cid, dt.draw_id, branch_kind,
                                d_slot, d_layer, d_sub, d_lver, d_rec, d_kvd, d_aux, d_hdr,
                            )
                            draw_outs.append(
                                ck1.DrawOutput(
                                    draw_id=dt.draw_id, branch_kind=branch_kind, commitment=cdraw, blind=blind,
                                    slot=d_slot, layer=d_layer, chunk_in_layer=d_sub, ledger_ver=d_lver,
                                    rec=d_rec, kv_dig=d_kvd, aux_dig=d_aux, hdr=d_hdr,
                                )
                            )
                        ops.append(op)
                    rounds_ops.append(tuple(ops))

                pub_in = ck1.Check1PublicInputs(
                    setup=run.setup, nonce=ch.nonce, eff_nonce=ch.eff_nonce,
                    obs_id=ch.cid, T=ch.T, l=ch.l, r_done=ch.r_done, i_done=ch.i_done,
                    lam_T=ch.lam_T, lam_T1=ch.lam_T1, s_T1=ch.s_T1, n_T1=ch.n_T1,
                    response_root=ch.response_root, lane=lane, ck_idx=ck_idx, draw_targets=dts,
                )
                wit = ck1.Check1Witness(
                    k_w=run.k_w, k_rec=run.k_rec, k_resp=run.k_resp,
                    plan_T1=run.steps[ch.T + 1].plan if pending else None,
                    prev_ck_chunk=prev_chunk, prev_ck_path=prev_path,
                    next_ck_chunk=next_chunk, next_ck_path=next_path,
                    rounds_openings=tuple(rounds_ops), draw_outputs=tuple(draw_outs),
                )
                ok1, why1 = ck1.verify_check1_interval(pub_in, wit, validated_plan=vp)
                _req(ok1, f"cid={ch.cid} interval ({lane},{ck_idx}) Check 1 failed: {why1}")
                iv_verified += 1
                for do in draw_outs:
                    coupled_tasks.append((ch.cid, do))

            # Pure random independent byte-weighted residency draws (deliberate probes kept strictly separate!)
            for _ in range(residency_draws_per_reply):
                residency_tasks.append((ch, vp, rng.randrange(lay.n_slots), rng.randrange(lay.L)))

            if extra_active_residency_probes:
                if active_T:
                    loc_slots = [s for s, e_s in active_T.items() if e_s.origin_kind == c3.ORIGIN_LOCAL_FWD]
                    imp_slots = [s for s, e_s in active_T.items() if e_s.origin_kind == c3.ORIGIN_IMPORT]
                    if loc_slots:
                        deliberate_active_tasks.append((ch, vp, rng.choice(loc_slots), rng.randrange(lay.L), "active_T_local_fwd"))
                    if imp_slots:
                        deliberate_active_tasks.append((ch, vp, rng.choice(imp_slots), rng.randrange(lay.L), "active_T_import"))
                elif pending and vp is not None and ch.i_done > 0:
                    comp_slot = vp.plan.incoming_slots[ch.i_done - 1]
                    deliberate_active_tasks.append((ch, vp, comp_slot, 0, "completed_T1_import"))

            # Deliberate SPEC §5.2 partial-import boundary verification (both sides of i_done!)
            if pi_snap is not None:
                comp_ord, uncomp_ord, comp_slot, uncomp_slot, comp_gpu, uncomp_gpu = pi_snap
                _req(
                    comp_gpu == pending_slots_T1_bytes[comp_slot],
                    f"cid={ch.cid}: partial-import completed slot {comp_slot} paused GPU bytes != Λ_{ch.T+1} import",
                )
                if uncomp_slot in active_T:
                    _req(
                        uncomp_gpu == prior_slots_T_bytes[uncomp_slot],
                        f"cid={ch.cid}: partial-import uncompleted slot {uncomp_slot} paused GPU bytes != retained Λ_{ch.T}",
                    )
                    uncomp_kind = "retained_lam_T"
                    uncomp_ent = active_T[uncomp_slot]
                    uncomp_step = uncomp_ent.step
                    uncomp_q = uncomp_ent.local_q
                else:
                    # Verify every 1-KiB chunk of uncomp_slot in paused GPU image equals deterministic F_kv filler!
                    for h_l in range(lay.L):
                        for sub_c in range(lay.chunks_per_layer_slot):
                            ridx_f = lay.kv_chunk_idx(h_l, uncomp_slot, sub_c)
                            exp_chunk = f_kv_pm.read_chunk_only(ridx_f)
                            sch_f = lay.kv_slot_chunk_idx(h_l, sub_c)
                            got_chunk = uncomp_gpu[sch_f * c3.CHUNK_BYTES:(sch_f + 1) * c3.CHUNK_BYTES]
                            _req(
                                got_chunk == exp_chunk,
                                f"cid={ch.cid}: partial-import uncompleted filler slot {uncomp_slot} disagrees with F_kv at ({h_l},{sub_c})",
                            )
                    uncomp_kind = "filler_F_kv"
                    uncomp_step = None
                    uncomp_q = None
                partial_import_tasks.append((
                    ch,
                    vp,
                    dict(
                        cid=ch.cid, T=ch.T, l=ch.l, r_done=ch.r_done, i_done=ch.i_done,
                        n_import=len(vp.plan.incoming_slots),
                        completed_ordinal=comp_ord, completed_slot=comp_slot,
                        uncompleted_ordinal=uncomp_ord, uncompleted_slot=uncomp_slot,
                        uncompleted_expected=uncomp_kind,
                        uncompleted_retained_step=uncomp_step,
                        uncompleted_retained_local_q=uncomp_q,
                        gpu_paused_bytes_verified=True,
                    ),
                ))

            check1_reports.append(
                dict(
                    cid=ch.cid, T=ch.T, l=ch.l, r_done=ch.r_done, i_done=ch.i_done,
                    reply_ms=round(ch.latency_ns / 1e6, 3),
                    resident_requests=len(keep),
                    replayed_steps=replayed_steps,
                    replayed_live_rows=replayed_live_rows,
                    replayed_inert_rows=replayed_inert_rows,
                    gpu_response_root_match=True,
                    check1_intervals_verified=iv_verified,
                    seconds=round(time.perf_counter() - t_c1, 2),
                )
            )
            print(
                f"[LiveAudit]   cid={ch.cid}: {iv_verified} Check 1 intervals verified in {time.perf_counter()-t_c1:.2f}s",
                flush=True,
            )

        # Free Check 1-only GPU buffers (~8.07 GiB pad + chal ck + filler trees) before Check 2 replays
        for attr in ("pad", "chal"):
            if hasattr(image, attr):
                delattr(image, attr)
        del f_kv_pm, f_pad_pm
        gc.collect()
        torch.cuda.empty_cache()

        # ---- STAGE 3: LIVE CHECK 2 (True Selective Qwen3-32B FP8 Replay & IMPORT Closure) ----
        t_c2 = time.perf_counter()
        oracle = SelectiveReplayOracleV3(
            run, image, model, prefixes,
            sessions=sessions, get_led=get_led,
            producer_run=producer_run, get_prod_led=(get_prod_led if producer_run is not None else None),
        )
        new_obligations: Dict[Tuple[bytes, int, int, bytes], ck2.ProducerObligation] = {}

        def record_obl(obl: ck2.ProducerObligation) -> None:
            prev = new_obligations.get(obl.key)
            if prev is not None:
                _req(prev == obl, f"conflicting IMPORT obligations for {obl.key}")
            else:
                new_obligations[obl.key] = obl

        c2_stats = dict(
            coupled_total=0, coupled_non_kv_or_filler=0, coupled_local_fwd=0,
            coupled_import_verified=0, coupled_import_skipped_bank=0,
            residency_total=0, residency_filler=0, residency_local_fwd=0,
            residency_import_verified=0, residency_import_skipped_bank=0,
            output_draws=0, obligations_opened=0, obligations_closed=0, obligations_pending=0,
        )

        def _verify_one_residency(
            ch: log3.ResolvedChallenge,
            vp: Optional[lay3.ValidatedStepPlan],
            slot: int,
            layer: int,
            *,
            count_in_random: bool,
        ) -> str:
            if count_in_random:
                c2_stats["residency_total"] += 1
            src, _, _ = lay3.resolve_kv_coordinate(slot, layer, ch.l, ch.r_done, ch.i_done, vp, lay.L)
            if src == "F_kv":
                rw = ck2.ResidencyDrawWitness(slot=slot, layer=layer, is_filler=True)
                okr, whyr, _ = ck2.verify_residency_draw(
                    run.setup.session_id, ch.T, ch.l, ch.r_done, ch.i_done, vp, rw, sessions, oracle.forward_oracle
                )
                _req(okr, f"residency F_kv ({slot},{layer}) failed: {whyr}")
                if count_in_random:
                    c2_stats["residency_filler"] += 1
                return "filler_reset"

            lver = ch.T if src == "lam_T" else (ch.T + 1)
            ltree, lact = get_led(lver)
            ent = lact.get(slot)
            if ent is None:
                rw = ck2.ResidencyDrawWitness(
                    slot=slot, layer=layer, is_filler=True,
                    lam_T_leaf=c3.ZERO32, lam_T_path=ltree.path(slot),
                )
                okr, whyr, _ = ck2.verify_residency_draw(
                    run.setup.session_id, ch.T, ch.l, ch.r_done, ch.i_done, vp, rw, sessions, oracle.forward_oracle
                )
                _req(okr, f"residency inactive ({slot},{layer}) failed: {whyr}")
                if count_in_random:
                    c2_stats["residency_filler"] += 1
                return "filler_inactive"

            if ent.origin_kind == c3.ORIGIN_LOCAL_FWD:
                wt, wa = get_led(ent.step)
                cl, lq = _build_local_fwd_claim(run, ent.step, slot, wt, wa, all_runs_by_sid)
                rw = ck2.ResidencyDrawWitness(
                    slot=slot, layer=layer, is_filler=False,
                    lam_T_leaf=(ent.rec if src == "lam_T" else None),
                    lam_T_path=(ltree.path(slot) if src == "lam_T" else None),
                    local_claim=cl,
                )
                oracle.set_target(ent.step, lq, slot)
                okr, whyr, _ = ck2.verify_residency_draw(
                    run.setup.session_id, ch.T, ch.l, ch.r_done, ch.i_done, vp, rw, sessions, oracle.forward_oracle
                )
                _req(okr, f"residency LOCAL_FWD ({slot},{layer}) failed: {whyr}")
                if count_in_random:
                    c2_stats["residency_local_fwd"] += 1
                return f"local_fwd(step={ent.step},q={lq})"

            # ORIGIN_IMPORT
            if producer_run is None:
                if allow_unverified_bank_imports:
                    if count_in_random:
                        c2_stats["residency_import_skipped_bank"] += 1
                    return "import_skipped_bank"
                if allow_pending:
                    c2_stats["obligations_pending"] += 1
                    return "import_pending_producer"
                raise LiveAuditReject(
                    f"missing authenticated producer session for sampled IMPORT draw at slot {slot} (layer {layer})"
                )
            wt, wa = get_led(ent.step)
            cl = _build_import_claim(run, ent.step, slot, wt, wa, producer_run, prod_led_cache)
            rw = ck2.ResidencyDrawWitness(
                slot=slot, layer=layer, is_filler=False,
                lam_T_leaf=(ent.rec if src == "lam_T" else None),
                lam_T_path=(ltree.path(slot) if src == "lam_T" else None),
                import_claim=cl,
            )
            okr, whyr, obl = ck2.verify_residency_draw(
                run.setup.session_id, ch.T, ch.l, ch.r_done, ch.i_done, vp, rw, sessions, oracle.forward_oracle
            )
            _req(okr, f"residency IMPORT ({slot},{layer}) failed: {whyr}")
            if count_in_random:
                c2_stats["residency_import_verified"] += 1
            if obl is not None:
                record_obl(obl)
            return f"import_verified(pstep={ent.producer_step},pslot={ent.producer_slot})"

        # 3a. Coupled Check 2 draws from Check 1
        for obs_id, do in coupled_tasks:
            c2_stats["coupled_total"] += 1
            if do.branch_kind == c3.BRANCH_NON_KV_OR_FILLER:
                c2_stats["coupled_non_kv_or_filler"] += 1
            elif do.branch_kind == c3.BRANCH_LOCAL_FWD:
                c2_stats["coupled_local_fwd"] += 1
                hdr = c3.KvHeader.unpack(do.hdr)
                ltree, lact = get_led(hdr.write_step)
                cl, lq = _build_local_fwd_claim(run, hdr.write_step, hdr.slot, ltree, lact, all_runs_by_sid)
                oracle.set_target(hdr.write_step, lq, hdr.slot)
                ok2, why2 = ck2.verify_local_fwd_claim(cl, sessions, oracle.forward_oracle, coupled_draw=(obs_id, do))
                _req(ok2, f"coupled LOCAL_FWD draw {do.draw_id} failed: {why2}")
            elif do.branch_kind == c3.BRANCH_IMPORT:
                if producer_run is None:
                    if allow_unverified_bank_imports:
                        c2_stats["coupled_import_skipped_bank"] += 1
                        continue
                    if allow_pending:
                        c2_stats["obligations_pending"] += 1
                        continue
                    raise LiveAuditReject(
                        f"missing authenticated producer session for coupled IMPORT draw {do.draw_id}"
                    )
                hdr = c3.KvHeader.unpack(do.hdr)
                ltree, lact = get_led(hdr.write_step)
                cl = _build_import_claim(run, hdr.write_step, hdr.slot, ltree, lact, producer_run, prod_led_cache)
                ok2, why2, obl = ck2.verify_import_claim(cl, sessions, coupled_draw=(obs_id, do))
                _req(ok2, f"coupled IMPORT draw {do.draw_id} failed: {why2}")
                c2_stats["coupled_import_verified"] += 1
                if obl is not None:
                    record_obl(obl)

        # 3b. Pure random independent byte-weighted KV residency draws
        for ch, vp, slot, layer in residency_tasks:
            _verify_one_residency(ch, vp, slot, layer, count_in_random=True)

        # 3c. Separate M_u output draws (from all-step authenticated `all_outs` population!)
        def _verify_one_output(u: int, oi: int) -> dict:
            st = run.steps[u]
            orow = st.meta.outputs[oi]
            _req(0 <= orow.producing_row_ord < st.nw, "invalid producing row ordinal")
            slot = st.meta.local_rows[orow.producing_row_ord].slot
            producing, lq = _build_local_fwd_claim(run, u, slot, *get_led(u), all_runs_by_sid)
            oracle.set_target(u, lq, slot)
            # The forward oracle and head share the same cached single-request replay.
            ocl = ck2.OutputDrawClaim(
                producing=producing,
                output_row=orow,
                output_path=tuple(c3.merkle_path(st.out_lvls, oi)),
                hidden_row_bytes=oracle.get_hidden_row_bytes(u, lq, slot),
            )
            oko, whyo = ck2.verify_output_draw(
                ocl, sessions, oracle.forward_oracle, oracle.output_oracle,
                selected=(run.setup.session_id, u, oi),
            )
            _req(oko, f"output draw (step={u}, out_ord={oi}) failed: {whyo}")
            return dict(step=u, out_ord=oi, is_final=orow.is_final, emitted_tok=orow.emitted_tok)

        if all_outs and output_draws > 0:
            chosen_outs = rng.sample(all_outs, min(output_draws, len(all_outs)))
            for u, oi in chosen_outs:
                _verify_one_output(u, oi)
                c2_stats["output_draws"] += 1

        # 3d. Close incoming ProducerObligations (when auditing the producer worker!)
        for obl in producer_obligations_to_close:
            _req(obl.producer_session_id == run.setup.session_id, "obligation directed to wrong producer session")
            ltree, lact = get_led(obl.producer_step)
            cl, lq = _build_local_fwd_claim(run, obl.producer_step, obl.producer_slot, ltree, lact, all_runs_by_sid)
            _req(
                cl.rec == obl.prod_rec and cl.kv_dig == obl.prod_kv_dig
                and cl.aux_dig == obl.prod_aux_dig and cl.hdr_bytes == obl.prod_hdr_bytes,
                "producer archive disagrees with ProducerObligation",
            )
            _req(cl.local_row.prefix_ref == obl.producer_prefix_ref, "producer prefix_ref disagrees with IMPORT")
            oracle.set_target(obl.producer_step, lq, obl.producer_slot)
            okp, whyp = ck2.verify_local_fwd_claim(cl, sessions, oracle.forward_oracle)
            _req(okp, f"producer obligation closure failed (step={obl.producer_step}, slot={obl.producer_slot}): {whyp}")
            c2_stats["obligations_closed"] += 1

        # 3e. Deliberate boundary & standalone checks (reported strictly separate from CSPRNG random draws!)
        deliberate_report: dict = {}
        if partial_import_tasks:
            pi_out = []
            for ch, vp, info in partial_import_tasks:
                comp_res = _verify_one_residency(ch, vp, info["completed_slot"], 0, count_in_random=False)
                uncomp_res = _verify_one_residency(ch, vp, info["uncompleted_slot"], 0, count_in_random=False)
                info["completed_residency_check"] = comp_res
                info["uncompleted_residency_check"] = uncomp_res
                pi_out.append(info)
            deliberate_report["partial_import_boundaries"] = pi_out

        if deliberate_active_tasks:
            ar_out = []
            for ch, vp, slot, layer, label in deliberate_active_tasks:
                res_s = _verify_one_residency(ch, vp, slot, layer, count_in_random=False)
                ar_out.append(dict(cid=ch.cid, slot=slot, layer=layer, probe=label, result=res_s))
            deliberate_report["active_residency_probes"] = ar_out

        if extra_final_output_probe and all_outs:
            finals = [(u, oi) for u, oi in all_outs if run.steps[u].meta.outputs[oi].is_final == 1]
            if finals:
                fu, foi = rng.choice(finals)
                deliberate_report["final_output_probe"] = _verify_one_output(fu, foi)

        if standalone_check2_probes:
            sc2_out = []
            for u, slot in standalone_check2_probes:
                ltree, lact = get_led(u)
                cl, lq = _build_local_fwd_claim(run, u, slot, ltree, lact, all_runs_by_sid)
                oracle.set_target(u, lq, slot)
                oks, whys = ck2.verify_local_fwd_claim(cl, sessions, oracle.forward_oracle)
                _req(oks, f"standalone Check 2 probe (step={u}, slot={slot}) failed: {whys}")
                sc2_out.append(dict(
                    step=u, slot=slot, local_q=lq,
                    replayed_in_check1=(lq in check1_replayed_qs),
                    verified=True,
                ))
            deliberate_report["standalone_check2"] = sc2_out

        c2_stats["obligations_opened"] = len(new_obligations)
        c2_seconds = time.perf_counter() - t_c2

        # Compute worker verdict cleanly (SPEC §5.4 vs separate ControlPass for bank controls)
        if allow_unverified_bank_imports:
            worker_verdict = VERDICT_CONTROL_PASS
        elif c2_stats["obligations_pending"] > 0:
            worker_verdict = VERDICT_PENDING
        elif len(pub.challenges) < policy.min_challenges:
            worker_verdict = VERDICT_INSUFFICIENT
        else:
            worker_verdict = VERDICT_ACCEPT

        replay_mode = (
            "recompute_imports"
            if recompute_imports
            else (
                "cached_authenticated_producer"
                if producer_run is not None
                else ("cached_authenticated_bank" if kv_source_dir is not None else "direct_no_imports")
            )
        )
        report = dict(
            verdict=worker_verdict,
            run_dir=str(run.run_dir),
            unit=run.unit,
            stride=run.setup.C,
            session_id=run.setup.session_id.hex()[:16],
            receipt=run.receipt.hex(),
            receipt_source=run.receipt_source,
            replay_mode=replay_mode,
            live_connector=eng.live_connector,
            kv_cache_files_read=prefixes.kv_files_read,
            selection_mode=selection_mode,
            selected_cids=[c.cid for c in selected_ch],
            policy=_policy_summary(
                policy,
                allow_local_receipt=allow_local_receipt,
                allow_unverified_bank_imports=allow_unverified_bank_imports,
                allow_pending=allow_pending,
            ),
            setup_seconds=round(setup_s, 2),
            public_log_ok=True,
            all_steps_meta_authenticated=len(pub.commits_by_step),
            total_authenticated_outputs=len(all_outs),
            total_challenges=len(pub.challenges),
            crossing_replies=pub.crossing_reply_count,
            check1_replies=check1_reports,
            check2=dict(
                **c2_stats,
                cached_import_slots_authenticated=oracle.cached_import_slots_authenticated,
                recomputed_import_slots=oracle.recomputed_import_slots,
                selective_single_req_replays=oracle.single_req_replays,
                selective_steps_replayed=oracle.single_req_steps_replayed,
                selective_live_rows=oracle.single_req_live_rows,
                selective_inert_rows=oracle.single_req_inert_rows,
                lm_head_greedy_checks=oracle.output_checks,
                seconds=round(c2_seconds, 2),
            ),
            deliberate_checks=deliberate_report,
        )
        return report, list(new_obligations.values())
    finally:
        VerifierEngine.release_image(image)
        if owns_engine:
            eng.close()


# ---------------------------------------------------------------------------
# Public Entry Points: Single-Worker or Producer->Consumer Handoff Live Audit
# ---------------------------------------------------------------------------

def _check_compatible_workers(run: LoadedLiveRun, producer_run: LoadedLiveRun) -> None:
    """Enforce compatible-worker key scope BEFORE GPU setup."""
    _req(run.setup.session_id != producer_run.setup.session_id, "producer and consumer session_id must differ")
    _req(run.setup.w_root == producer_run.setup.w_root, "linked workers W root mismatch")
    _req(run.setup.kv_encoding_tag == producer_run.setup.kv_encoding_tag, "linked workers kv_encoding_tag mismatch")
    _req(
        run.profile["weight_tails_digest"] == producer_run.profile["weight_tails_digest"],
        "linked workers authenticated weight_tails_digest mismatch",
    )
    _req(run.k_w == producer_run.k_w, "linked workers K_w must match")
    _req(run.k_rec != producer_run.k_rec, "linked workers K_rec must be distinct")
    _req(run.k_resp != producer_run.k_resp, "linked workers K_resp must be distinct")


def audit_single_worker(
    run_dir: Path,
    *,
    producer_dir: Optional[Path] = None,
    bank_dir: Optional[Path] = None,
    expected_receipt: Optional[bytes] = None,
    producer_receipt: Optional[bytes] = None,
    allow_local_receipt: bool = False,
    allow_unverified_bank_imports: bool = False,
    allow_pending: bool = False,
    recompute_imports: bool = False,
    live_connector: bool = False,
    cids: Optional[Sequence[int]] = None,
    policy: Optional[aud3.AuditPolicy] = None,
    sample_replies: int = 2,
    intervals_per_reply: int = 16,
    coupled_draws_per_reply: int = 16,
    residency_draws_per_reply: int = 8,
    output_draws: int = 4,
    min_challenges: int = 1,
    check_partial_import_boundaries: bool = False,
    extra_active_residency_probes: bool = False,
    extra_final_output_probe: bool = False,
    standalone_check2_probes: Sequence[Tuple[int, int]] = (),
    producer_obligations_to_close: Sequence[ck2.ProducerObligation] = (),
    audit_seed: Optional[bytes] = None,
    tamper_hook=None,
    engine: Optional[VerifierEngine] = None,
) -> Tuple[dict, List[ck2.ProducerObligation]]:
    """Audit one live worker session on GPU, returning (worker_report, producer_obligations)."""
    pol = policy or make_audit_policy(
        m_replies=sample_replies,
        intervals_per_reply=intervals_per_reply,
        coupled_draws_per_reply=coupled_draws_per_reply,
        residency_draws_per_reply=residency_draws_per_reply,
        output_draws_per_session=output_draws,
        min_challenges=min_challenges,
        audit_seed=audit_seed,
    )
    seed_b = audit_seed if audit_seed is not None else pol.audit_seed
    rng = (
        secrets.SystemRandom()
        if seed_b is None
        else random.Random(int.from_bytes(blake3.blake3(seed_b).digest(), "little"))
    )
    run = LoadedLiveRun(
        run_dir,
        expected_receipt=expected_receipt,
        allow_local_receipt=allow_local_receipt,
        producer_dir=producer_dir,
    )
    producer_run = (
        LoadedLiveRun(
            producer_dir,
            expected_receipt=producer_receipt,
            allow_local_receipt=allow_local_receipt,
        )
        if producer_dir is not None
        else None
    )
    sessions: Dict[bytes, ck2.AuthenticatedSession] = {}
    all_runs_by_sid: Dict[bytes, LoadedLiveRun] = {run.setup.session_id: run}
    if producer_run is not None:
        _check_compatible_workers(run, producer_run)
        all_runs_by_sid[producer_run.setup.session_id] = producer_run
        # Apply the SAME timing/socket policy & all-step M_u authentication to the linked producer!
        producer_run.verify_public(
            producer_run.setup.f_kv_root,
            producer_run.setup.f_pad_root,
            timing=pol.timing,
            strict_single_socket=pol.strict_single_socket,
        )
        producer_run.authenticate_all_steps()
        sessions[producer_run.setup.session_id] = producer_run.auth_session  # type: ignore[assignment]

    kv_source_dir = producer_dir if producer_dir is not None else bank_dir
    return _audit_single_worker_on_gpu(
        run,
        sessions=sessions,
        all_runs_by_sid=all_runs_by_sid,
        producer_run=producer_run,
        kv_source_dir=kv_source_dir,
        recompute_imports=recompute_imports,
        live_connector=live_connector,
        cids=cids,
        policy=pol,
        allow_local_receipt=allow_local_receipt,
        allow_unverified_bank_imports=allow_unverified_bank_imports,
        allow_pending=allow_pending,
        check_partial_import_boundaries=check_partial_import_boundaries,
        extra_active_residency_probes=extra_active_residency_probes,
        extra_final_output_probe=extra_final_output_probe,
        standalone_check2_probes=standalone_check2_probes,
        producer_obligations_to_close=producer_obligations_to_close,
        rng=rng,
        tamper_hook=tamper_hook,
        engine=engine,
    )


def _combine_verdicts(
    cons_report: dict,
    prod_report: Optional[dict],
    *,
    allow_unverified_bank_imports: bool,
) -> str:
    if allow_unverified_bank_imports:
        return VERDICT_CONTROL_PASS
    vs = [cons_report["verdict"]] + ([prod_report["verdict"]] if prod_report is not None else [])
    if VERDICT_REJECT in vs:
        return VERDICT_REJECT
    if VERDICT_PENDING in vs:
        return VERDICT_PENDING
    if VERDICT_INSUFFICIENT in vs:
        return VERDICT_INSUFFICIENT
    return VERDICT_ACCEPT


def _spawn_worker_entry(q, kwargs: dict) -> None:
    try:
        res = audit_single_worker(**kwargs)
        q.put(("ok", res))
    except LiveAuditReject as exc:
        q.put(("reject", str(exc)))
    except ValueError as exc:
        q.put(("value", str(exc)))
    except BaseException as exc:
        import traceback
        q.put(("err", traceback.format_exc()))


def _run_in_spawned_worker(**kwargs) -> Tuple[dict, List[ck2.ProducerObligation]]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_spawn_worker_entry, args=(q, kwargs))
    proc.start()
    kind, payload = q.get()
    proc.join()
    if kind == "ok":
        return payload
    if kind == "reject":
        raise LiveAuditReject(payload)
    if kind == "value":
        raise ValueError(payload)
    raise RuntimeError(f"spawned verifier worker failed:\n{payload}")


def audit_live_run(
    run_dir: Path,
    *,
    producer_dir: Optional[Path] = None,
    bank_dir: Optional[Path] = None,
    expected_receipt: Optional[bytes] = None,
    producer_receipt: Optional[bytes] = None,
    allow_local_receipt: bool = False,
    allow_unverified_bank_imports: bool = False,
    allow_pending: bool = False,
    recompute_imports: bool = False,
    live_connector: bool = False,
    cids: Optional[Sequence[int]] = None,
    producer_cids: Optional[Sequence[int]] = None,
    policy: Optional[aud3.AuditPolicy] = None,
    sample_replies: int = 2,
    intervals_per_reply: int = 16,
    coupled_draws_per_reply: int = 16,
    residency_draws_per_reply: int = 8,
    output_draws: int = 4,
    min_challenges: int = 1,
    check_partial_import_boundaries: bool = False,
    extra_active_residency_probes: bool = False,
    extra_final_output_probe: bool = False,
    standalone_check2_probes: Sequence[Tuple[int, int]] = (),
    audit_seed: Optional[bytes] = None,
    tamper_hook=None,
    engine: Optional[VerifierEngine] = None,
) -> dict:
    """Full end-to-end live verification of a saved Qwen3-32B V3 run (plus real producer if supplied)."""
    pol = policy or make_audit_policy(
        m_replies=sample_replies,
        intervals_per_reply=intervals_per_reply,
        coupled_draws_per_reply=coupled_draws_per_reply,
        residency_draws_per_reply=residency_draws_per_reply,
        output_draws_per_session=output_draws,
        min_challenges=min_challenges,
        audit_seed=audit_seed,
    )
    run = LoadedLiveRun(
        run_dir,
        expected_receipt=expected_receipt,
        allow_local_receipt=allow_local_receipt,
        producer_dir=producer_dir,
    )
    producer_run = (
        LoadedLiveRun(
            producer_dir,
            expected_receipt=producer_receipt,
            allow_local_receipt=allow_local_receipt,
        )
        if producer_dir is not None
        else None
    )
    if producer_run is not None:
        _check_compatible_workers(run, producer_run)

    same_schedule = producer_run is None or (
        _canonical_plan_key(run.plan_cfg) == _canonical_plan_key(producer_run.plan_cfg)
        and run.profile.get("engine") == producer_run.profile.get("engine")
    )
    cons_seed = audit_seed if audit_seed is not None else pol.audit_seed
    prod_seed = (cons_seed + b":producer") if cons_seed is not None else None

    if same_schedule:
        owns = engine is None
        eng = VerifierEngine(
            run.plan_cfg, engine_profile=run.profile.get("engine"), live_connector=live_connector,
        ) if owns else engine
        try:
            cons_report, prod_obligations = audit_single_worker(
                run_dir,
                producer_dir=producer_dir,
                bank_dir=bank_dir,
                expected_receipt=expected_receipt,
                producer_receipt=producer_receipt,
                allow_local_receipt=allow_local_receipt,
                allow_unverified_bank_imports=allow_unverified_bank_imports,
                allow_pending=allow_pending,
                recompute_imports=recompute_imports,
                live_connector=live_connector,
                cids=cids,
                policy=pol,
                check_partial_import_boundaries=check_partial_import_boundaries,
                extra_active_residency_probes=extra_active_residency_probes,
                extra_final_output_probe=extra_final_output_probe,
                standalone_check2_probes=standalone_check2_probes,
                audit_seed=cons_seed,
                tamper_hook=tamper_hook,
                engine=eng,
            )
            prod_report = None
            if producer_run is not None:
                prod_report, _ = audit_single_worker(
                    producer_dir,
                    expected_receipt=producer_receipt,
                    allow_local_receipt=allow_local_receipt,
                    allow_unverified_bank_imports=allow_unverified_bank_imports,
                    allow_pending=allow_pending,
                    cids=producer_cids,
                    policy=pol,
                    check_partial_import_boundaries=check_partial_import_boundaries,
                    extra_active_residency_probes=extra_active_residency_probes,
                    extra_final_output_probe=extra_final_output_probe,
                    producer_obligations_to_close=prod_obligations,
                    audit_seed=prod_seed,
                    engine=eng,
                )
            verdict = _combine_verdicts(cons_report, prod_report, allow_unverified_bank_imports=allow_unverified_bank_imports)
            result = dict(verdict=verdict, worker=cons_report)
            if prod_report is not None:
                result["producer"] = prod_report
                result["producer_obligations_opened"] = len(prod_obligations)
                result["producer_obligations_closed"] = prod_report["check2"]["obligations_closed"]
            return result
        finally:
            if owns:
                eng.close()

    # Cross-schedule producer->consumer handoff (e.g., prefill 'repeat' -> decode 'cooperative_step'):
    # isolate each schedule's vLLM V1 engine in a spawned child process so 100% of VRAM is reclaimed.
    if engine is not None:
        raise ValueError(
            "cannot reuse a single VerifierEngine across different producer/consumer schedules; "
            "pass engine=None or call audit_single_worker() per schedule"
        )
    if tamper_hook is not None:
        raise ValueError("tamper_hook cannot be pickled across spawned processes; call audit_single_worker(engine=...) directly")

    cons_report, prod_obligations = _run_in_spawned_worker(
        run_dir=run_dir,
        live_connector=live_connector,
        producer_dir=producer_dir,
        bank_dir=bank_dir,
        expected_receipt=expected_receipt,
        producer_receipt=producer_receipt,
        allow_local_receipt=allow_local_receipt,
        allow_unverified_bank_imports=allow_unverified_bank_imports,
        allow_pending=allow_pending,
        recompute_imports=recompute_imports,
        cids=cids,
        policy=pol,
        check_partial_import_boundaries=check_partial_import_boundaries,
        extra_active_residency_probes=extra_active_residency_probes,
        extra_final_output_probe=extra_final_output_probe,
        standalone_check2_probes=standalone_check2_probes,
        audit_seed=cons_seed,
    )
    prod_report, _ = _run_in_spawned_worker(
        run_dir=producer_dir,
        live_connector=live_connector,
        expected_receipt=producer_receipt,
        allow_local_receipt=allow_local_receipt,
        allow_unverified_bank_imports=allow_unverified_bank_imports,
        allow_pending=allow_pending,
        cids=producer_cids,
        policy=pol,
        check_partial_import_boundaries=check_partial_import_boundaries,
        extra_active_residency_probes=extra_active_residency_probes,
        extra_final_output_probe=extra_final_output_probe,
        producer_obligations_to_close=prod_obligations,
        audit_seed=prod_seed,
    )
    verdict = _combine_verdicts(cons_report, prod_report, allow_unverified_bank_imports=allow_unverified_bank_imports)
    return dict(
        verdict=verdict,
        worker=cons_report,
        producer=prod_report,
        producer_obligations_opened=len(prod_obligations),
        producer_obligations_closed=prod_report["check2"]["obligations_closed"],
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path, help="Persisted live V3 run directory to audit")
    p.add_argument("--producer", type=Path, default=None, help="Real V3 producer run directory for IMPORT closure")
    p.add_argument("--bank", type=Path, default=None, help="Prepared KV bank directory (untrusted cache for bank controls)")
    p.add_argument("--receipt", type=str, default=None, help="Pinned 64-hex external witness receipt (required unless --allow-local-receipt)")
    p.add_argument("--producer-receipt", type=str, default=None, help="Pinned 64-hex external producer witness receipt")
    p.add_argument("--allow-local-receipt", action="store_true", help="Demo/test opt-in: read witness.receipt from run_dir")
    p.add_argument("--allow-unverified-bank-imports", action="store_true", help="Bank-control opt-in: skip unlinked bank IMPORT draws and return ControlPass (never Accept)")
    p.add_argument("--allow-pending", action="store_true", help="Return Pending instead of Reject when producer session is absent")
    p.add_argument("--recompute-imports", action="store_true", help="Recompute imported prefixes from raw tokens on GPU (0 .kv files read)")
    p.add_argument(
        "--live-connector", action="store_true",
        help="Use the serving worker's KV connector configuration for compilation. Leave expandable_segments off.",
    )
    p.add_argument("--cid", type=int, nargs="+", default=None, help="Specific challenge IDs to verify via Check 1")
    p.add_argument("--producer-cid", type=int, nargs="+", default=None, help="Specific producer challenge IDs")
    p.add_argument("--sample", type=int, default=2, help="Number of random challenges to verify via Check 1")
    p.add_argument("--intervals", type=int, default=16, help="Check 1 intervals per verified challenge")
    p.add_argument("--coupled-draws", type=int, default=16, help="Coupled read-position draws per challenge")
    p.add_argument("--residency-draws", type=int, default=8, help="Independent residency draws per challenge")
    p.add_argument("--output-draws", type=int, default=4, help="Separate M_u output / lm_head draws per worker")
    p.add_argument("--min-challenges", type=int, default=1, help="Minimum challenges required for Accept (else Insufficient evidence)")
    p.add_argument("--max-slightly-late", type=int, default=0, help="Timing policy max replies in (D_1, D_2]")
    p.add_argument("--max-very-late", type=int, default=0, help="Timing policy max replies in (D_2, hard_close]")
    p.add_argument("--max-crossing-replies", type=int, default=None, help="Optional cap on replies whose commit(T) or announce(T+1) crossed between nonce and reply")
    p.add_argument("--check-partial-import-boundaries", action="store_true", help="Verify both sides of i_done on partial-import challenges")
    p.add_argument("--seed", type=str, default=None, help="Optional deterministic audit seed (default: OS CSPRNG)")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON report output path")
    a = p.parse_args()

    pol = make_audit_policy(
        timing=log3.TimingPolicy(
            d1_ns=15_000_000,
            d2_ns=50_000_000,
            hard_close_ns=500_000_000,
            max_slightly_late=a.max_slightly_late,
            max_very_late=a.max_very_late,
            max_crossing_replies=a.max_crossing_replies,
        ),
        m_replies=a.sample,
        intervals_per_reply=a.intervals,
        coupled_draws_per_reply=a.coupled_draws,
        residency_draws_per_reply=a.residency_draws,
        output_draws_per_session=a.output_draws,
        min_challenges=a.min_challenges,
        audit_seed=(a.seed.encode() if a.seed else None),
    )
    res = audit_live_run(
        a.run_dir,
        producer_dir=a.producer,
        bank_dir=a.bank,
        expected_receipt=bytes.fromhex(a.receipt) if a.receipt else None,
        producer_receipt=bytes.fromhex(a.producer_receipt) if a.producer_receipt else None,
        allow_local_receipt=a.allow_local_receipt,
        allow_unverified_bank_imports=a.allow_unverified_bank_imports,
        allow_pending=a.allow_pending,
        recompute_imports=a.recompute_imports,
        live_connector=a.live_connector,
        cids=a.cid,
        producer_cids=a.producer_cid,
        policy=pol,
        check_partial_import_boundaries=a.check_partial_import_boundaries,
    )
    txt = json.dumps(res, indent=2)
    if a.out is not None:
        a.out.write_text(txt + "\n")
    print(txt, flush=True)


if __name__ == "__main__":
    main()
