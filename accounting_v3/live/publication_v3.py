"""Accounting Protocol v3 — Forward-stream staged KV publication (SPEC §3.4–3.5 & §4.2).

Single forward-stream publication boundary preserving full GPU interruptibility:
  1. Park gate (PARK = 0x7fffffff) before commit staging.
  2. On-the-fly pre-lm_head hidden-row BLAKE3 digest via merkle_v3.hid_digests_v3_kernel (NO challenged hid buffer!).
  3. Canonical unkeyed kv_dig + keyed 104-byte typed KV records via merkle_v3.kv_records_v3_kernel into staging buffer.
  4. Single commit gate (responder.commit_gate(step.t)) separating pre-commit and post-commit images.
  5. Zero reset slots in unchallenged led (no hid bf512 refill!), scatter staged records into led,
     compute unkeyed Λ_t = merkle_root_v3(led), sync forward stream.
  6. Compute selectively openable M_t (using compiled C K5 odd-carry Merkle reducer) and chain R_t.
"""
from __future__ import annotations

import struct
from typing import List, Optional, Tuple

import blake3
import numpy as np
import torch

from accounting_v3.core import crypto_v3 as c3
from accounting_v3.core import lane_v3 as l3
from accounting_v3.kernels import gate_v3
from accounting_v3.kernels import schedule_v3 as s3
from .placement_v3 import StepV3

PARK = 0x7FFFFFFF  # gate_v3 writes id+1 = 0x80000000 (RSP_V3_COMMIT_PARK) without advancing word 2
RECORD_CHUNK = 528  # Interruptible KV record chunk size (matches V2's staged publication pause granularity)


class PublicationV3:
    """Zero-allocation-per-step GPU publication engine for V3 online commitments."""

    def __init__(self, image, max_step_rows: int | None = None):
        self.img = image
        self.max_rows = int(image.n_slots if max_step_rows is None else max_step_rows)
        self.max_write_rows = min(self.max_rows, s3.STEP)
        dev = image.kv.device
        n_slots = image.n_slots

        # Preallocated device + pinned host staging buffers (accounted in protocol_buffers remainder)
        self.origin_h = torch.empty(self.max_rows, dtype=torch.int32, pin_memory=True)
        self.slot_u32_h = torch.empty(self.max_rows, dtype=torch.int32, pin_memory=True)
        self.slot_i64_h = torch.empty(self.max_rows, dtype=torch.int64, pin_memory=True)
        self.ord_h = torch.empty(self.max_rows, dtype=torch.int32, pin_memory=True)
        self.req_h = torch.empty(self.max_rows, dtype=torch.int64, pin_memory=True)
        self.pos_h = torch.empty(self.max_rows, dtype=torch.int32, pin_memory=True)
        self.tok_h = torch.empty(self.max_rows, dtype=torch.int32, pin_memory=True)
        self.btag_h = torch.empty(self.max_rows, dtype=torch.int64, pin_memory=True)
        self.aux_h = torch.empty((self.max_rows, 8), dtype=torch.int32, pin_memory=True)
        self.rs_h = torch.empty(n_slots, dtype=torch.int32, pin_memory=True)

        self.origin_d = torch.empty_like(self.origin_h, device=dev)
        self.slot_u32_d = torch.empty_like(self.slot_u32_h, device=dev)
        self.slot_i64_d = torch.empty_like(self.slot_i64_h, device=dev)
        self.ord_d = torch.empty_like(self.ord_h, device=dev)
        self.req_d = torch.empty_like(self.req_h, device=dev)
        self.pos_d = torch.empty_like(self.pos_h, device=dev)
        self.tok_d = torch.empty_like(self.tok_h, device=dev)
        self.btag_d = torch.empty_like(self.btag_h, device=dev)
        self.aux_d = torch.empty_like(self.aux_h, device=dev)
        self.rs_d = torch.empty(n_slots, dtype=torch.int32, device=dev)

        self.rec_d = torch.empty((self.max_rows, 8), dtype=torch.int32, device=dev)
        self.rec_h = torch.empty((self.max_rows, 8), dtype=torch.int32, pin_memory=True)
        self.hid_dig_h = torch.empty((self.max_write_rows, 8), dtype=torch.int32, pin_memory=True)
        self.lam_d = torch.empty(8, dtype=torch.int32, device=dev)
        self.lam_h = torch.empty(8, dtype=torch.int32, pin_memory=True)

        # Ledger Merkle root scratch: direct unkeyed odd-carry reduction over n_slots 32-byte leaves
        half = (n_slots + 1) // 2
        self.led_sa = torch.empty(max(half, 1) * 8, dtype=torch.int32, device=dev)
        self.led_sb = torch.empty(max((half + 1) // 2, 1) * 8, dtype=torch.int32, device=dev)
        self.k_rec_d = torch.from_numpy(np.frombuffer(image.k_rec, dtype=np.int32).copy()).to(dev)

        self._prepared_step: Optional[StepV3] = None
        self._staged_n: int = 0
        self._mev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))

    def _ensure_capacity(self, n: int) -> None:
        if n > self.max_rows:
            raise ValueError(f"step row count {n} exceeds PublicationV3 max_rows={self.max_rows}")

    def warm(self, ctl_ptr: int) -> None:
        """Warm all publication kernels on unchallenged staging buffers before opening the witness."""
        dummy_hid = torch.zeros((4, s3.HIDDEN), dtype=torch.bfloat16, device=self.img.kv.device)
        l3.gpu_hid_digests(dummy_hid, out=self.aux_d[:4])
        self.origin_d[:4].zero_()
        self.slot_u32_d[:4].zero_()
        self.slot_i64_d[:4].zero_()
        self.ord_d[:4].zero_()
        self.req_d[:4].zero_()
        self.pos_d[:4].zero_()
        self.tok_d[:4].zero_()
        self.btag_d[:4].zero_()
        l3.gpu_kv_records(
            self.img.kv, self.img.layer_bytes, s3.LAYERS, s3.SLOT,
            self.origin_d[:4], 0, self.slot_u32_d[:4], self.ord_d[:4],
            self.req_d[:4], self.pos_d[:4], self.tok_d[:4], self.btag_d[:4],
            self.aux_d[:4], self.k_rec_d, ledger=None, out_recs=self.rec_d[:4],
        )
        l3.gpu_zero_ledger_slots(self.rec_d, self.slot_u32_d[:1])
        l3.merkle_lib().launch_merkle_leaves_root_v3(
            self.img.led.data_ptr(), self.img.n_slots,
            self.led_sa.data_ptr(), self.led_sb.data_ptr(), self.lam_d.data_ptr(), l3._stream(),
        )
        # Warm C K5 CPU Merkle reducer & batch M_t hashers too
        c3.merkle_root_leaves_bytes(bytes(64), 2)
        c3.step_imps_root_fast(
            np.zeros((2, 4), dtype=np.int32),
            np.zeros((2, 32), dtype=np.uint8),
            np.zeros((2, 32), dtype=np.uint8),
        )
        torch.cuda.current_stream().synchronize()

    def prepare(self, step: StepV3) -> None:
        """Private CPU staging (can run before pre-step announcement)."""
        n = len(step.rows)
        self._ensure_capacity(n)
        ni, nw = step.ni, step.nw
        assert n == ni + nw

        # Vectorized fill into pinned host buffers
        orig = self.origin_h.numpy()[:n]
        if ni:
            orig[:ni] = c3.ORIGIN_IMPORT
        if nw:
            orig[ni:] = c3.ORIGIN_LOCAL_FWD

        ords = self.ord_h.numpy()[:n]
        if ni:
            ords[:ni] = np.arange(ni, dtype=np.int32)
        if nw:
            ords[ni:] = np.arange(nw, dtype=np.int32)

        self.req_h.numpy()[:n] = step.rows[:, 0].astype(np.int64)
        self.pos_h.numpy()[:n] = step.rows[:, 1]
        self.tok_h.numpy()[:n] = step.rows[:, 2]
        self.slot_u32_h.numpy()[:n] = step.rows[:, 3]
        self.slot_i64_h.numpy()[:n] = step.rows[:, 3].astype(np.int64)
        self.btag_h.numpy()[:n] = step.batch_tag
        if ni:
            self.aux_h.numpy().view(np.uint8).reshape(self.max_rows, 32)[:ni] = step.import_prod_refs
        if len(step.rs):
            self.rs_h.numpy()[:len(step.rs)] = step.rs
        self._prepared_step = step

    def stage_gpu(self, step: StepV3, hidden: torch.Tensor, ctl_ptr: int) -> None:
        """Stage GPU record hashing BEFORE commit_gate (does not mutate led yet)."""
        if self._prepared_step is not step:
            self.prepare(step)
        n = len(step.rows)
        ni, nw = step.ni, step.nw
        assert hidden.shape == (nw, s3.HIDDEN) and hidden.dtype == torch.bfloat16 and hidden.is_cuda

        gate_v3.gate(ctl_ptr, PARK)

        self.origin_d[:n].copy_(self.origin_h[:n], non_blocking=True)
        self.slot_u32_d[:n].copy_(self.slot_u32_h[:n], non_blocking=True)
        self.slot_i64_d[:n].copy_(self.slot_i64_h[:n], non_blocking=True)
        self.ord_d[:n].copy_(self.ord_h[:n], non_blocking=True)
        self.req_d[:n].copy_(self.req_h[:n], non_blocking=True)
        self.pos_d[:n].copy_(self.pos_h[:n], non_blocking=True)
        self.tok_d[:n].copy_(self.tok_h[:n], non_blocking=True)
        self.btag_d[:n].copy_(self.btag_h[:n], non_blocking=True)
        if ni:
            self.aux_d[:ni].copy_(self.aux_h[:ni], non_blocking=True)
        if nw:
            l3.gpu_hid_digests(hidden, out=self.aux_d[ni:n])
            self.hid_dig_h[:nw].copy_(self.aux_d[ni:n], non_blocking=True)
        if len(step.rs):
            self.rs_d[:len(step.rs)].copy_(self.rs_h[:len(step.rs)], non_blocking=True)

        # Compute canonical unkeyed kv_dig + keyed 104 B typed KV records in interruptible RECORD_CHUNK groups
        # with a PARK pause gate between chunks so 32K-row import bursts still park in <0.5 ms!
        if n > 0:
            for a in range(0, n, RECORD_CHUNK):
                b = min(a + RECORD_CHUNK, n)
                if a > 0:
                    gate_v3.gate(ctl_ptr, PARK)
                l3.gpu_kv_records(
                    self.img.kv, self.img.layer_bytes, s3.LAYERS, s3.SLOT,
                    self.origin_d[a:b], step.t, self.slot_u32_d[a:b], self.ord_d[a:b],
                    self.req_d[a:b], self.pos_d[a:b], self.tok_d[a:b], self.btag_d[a:b],
                    self.aux_d[a:b], self.k_rec_d, ledger=None, out_recs=self.rec_d[a:b],
                )
            self.rec_h[:n].copy_(self.rec_d[:n], non_blocking=True)
        self._staged_n = n

    def finalize_commit(
        self,
        step: StepV3,
        prev_r: bytes,
        responder,
        emitted_by_req: List[Tuple[int, int]],
        gen_settings_tag: int = 0,
        *,
        already_synced: bool = False,
    ) -> Tuple[bytes, bytes, bytes, List[c3.StepOutputRow]]:
        """Compute M_t BEFORE commit_gate (fast C OpenMP), then cross commit_gate -> led -> Λ_t -> R_t (<0.3 ms critical section)."""
        n = self._staged_n
        ni, nw = step.ni, step.nw
        assert self._prepared_step is step
        self._prepared_step = None

        # During live serving, sample_tokens already synced the forward stream on D2H sampled token copy;
        # standalone callers pass already_synced=False so rec_h/hid_dig_h copies complete before CPU reads.
        if not already_synced:
            torch.cuda.current_stream().synchronize()

        recs_u8 = self.rec_h.numpy().view(np.uint8).reshape(self.max_rows, 32)
        hids_u8 = self.hid_dig_h.numpy().view(np.uint8).reshape(self.max_write_rows, 32)

        # Build M_t BEFORE commit_gate using fast C OpenMP batch BLAKE3 (~0.1-0.4 ms even for 32K imports!)
        if nw > 0:
            rows_root = c3.step_rows_root_fast(
                step.rows[ni:n],
                step.write_prefix_refs, step.write_prefix_lens,
                step.write_prev_gen_sids, step.write_prev_gen_steps, step.write_prev_gen_ords,
                recs_u8[ni:n],
            )
        else:
            rows_root = c3.ZERO32

        if ni > 0:
            imps_root = c3.step_imps_root_fast(step.rows[:ni], step.import_prod_refs, recs_u8[:ni])
        else:
            imps_root = c3.ZERO32

        out_rows: List[c3.StepOutputRow] = []
        out_leaves = bytearray()
        for q_id, emitted_tok in emitted_by_req:
            prod_ord = step.last_row_ord_by_req.get(q_id)
            if prod_ord is None:
                continue
            pred_pos = step.last_pos_by_req[q_id] + 1
            is_fin = 1 if step.req_finished_on_emit.get(q_id, False) else 0
            hd = hids_u8[prod_ord].tobytes()
            orow = c3.StepOutputRow(
                out_ord=len(out_rows),
                producing_row_ord=prod_ord,
                req_id=q_id,
                pred_pos=pred_pos,
                emitted_tok=int(emitted_tok),
                gen_settings_tag=gen_settings_tag,
                is_final=is_fin,
                hid_dig=hd,
            )
            out_rows.append(orow)
            out_leaves.extend(orow.leaf_digest())
        outs_root = c3.merkle_root_leaves_bytes(bytes(out_leaves), len(out_rows)) if out_rows else c3.ZERO32

        hdr_dig = blake3.blake3(
            c3.DOM_STEP_HDR
            + self.img.session_id
            + struct.pack("<I", step.t)
            + self.img.profile_hash
            + step.s_t
            + struct.pack("<QIIII", step.batch_tag, len(step.rs), ni, nw, len(out_rows))
        ).digest()
        m_t = c3.step_completion_root(hdr_dig, rows_root, imps_root, outs_root)

        # Single commit gate boundary: ONLY fast GPU ledger update + Λ_t + R_t (<0.2 ms) lies after this!
        responder.commit_gate(step.t)

        self._mev[0].record()
        if len(step.rs):
            l3.gpu_zero_ledger_slots(self.img.led, self.rs_d[:len(step.rs)])
        self._mev[1].record()

        if n > 0:
            self.img.led.index_copy_(0, self.slot_i64_d[:n], self.rec_d[:n])

        rc = l3.merkle_lib().launch_merkle_leaves_root_v3(
            self.img.led.data_ptr(), self.img.n_slots,
            self.led_sa.data_ptr(), self.led_sb.data_ptr(), self.lam_d.data_ptr(), l3._stream(),
        )
        if rc:
            raise RuntimeError(f"launch_merkle_leaves_root_v3(led) failed ({rc})")
        self.lam_h.copy_(self.lam_d, non_blocking=True)
        torch.cuda.current_stream().synchronize()

        lam_t = self.lam_h.numpy().view(np.uint8).tobytes()
        r_t = c3.chain_step(prev_r, step.t, nw, lam_t, m_t, s_t=step.s_t)
        return lam_t, m_t, r_t, out_rows

    def meta_reset_ns(self) -> int:
        return int(self._mev[0].elapsed_time(self._mev[1]) * 1e6)
