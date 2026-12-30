"""Accounting Protocol v3 — Forward-stream staged KV publication (SPEC §3.4–3.5 & §4.2).

Data-plane split publication boundary:
  1. Park gate (PARK = 0x7fffffff) before GPU staging.
  2. GPU hashes ONLY large HBM payloads:
       - On-the-fly pre-lm_head hidden-row BLAKE3 digest via coalesced merkle_v3.hid_digests_coalesced_v3_kernel.
       - Canonical unkeyed kv_dig via adaptive merkle_v3.launch_kv_dig_adaptive_v3
         (4-warp/slot dynamic smem for n <= 64, 1-warp/slot for n > 64) in interruptible RECORD_CHUNK=528
         batches with PARK pause gates between chunks, copying only hid_dig & kv_dig to pinned host memory.
     Zero outer rec, zero K_rec, zero 8-column headers, and zero Merkle ledger on GPU.
  3. Enqueue commit_gate(step.t) at the END of stage_gpu (before sample_tokens). Once commit_gate passes,
     ResponderV3 answers immediately at l = L on the stable pending image while holding C until serialized.
  4. After sample_tokens returns emitted tokens: verify imported kv_digs against producer, compute keyed
     104-byte KV records + update persistent L3-resident incremental CPU Merkle ledger Λ_t (AVX-512),
     build M_t with full 64-bit private req_ids, and chain R_t (zero GPU ledger launches, zero second GPU sync).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.core import lane_v3 as l3
from accounting_protocol.kernels import gate_v3
from accounting_protocol.kernels import schedule_v3 as s3
from .placement_v3 import StepV3

PARK = 0x7FFFFFFF  # gate_v3 writes id+1 = 0x80000000 (RSP_V3_COMMIT_PARK) without advancing word 2
RECORD_CHUNK = 528  # Interruptible KV digest chunk size


class PublicationV3:
    """Zero-allocation-per-step GPU/CPU split publication engine for V3 online commitments."""

    def __init__(self, image, max_step_rows: int | None = None):
        self.img = image
        self.max_rows = int(image.n_slots if max_step_rows is None else max_step_rows)
        self.max_write_rows = min(self.max_rows, s3.STEP)
        dev = image.kv.device
        n_slots = image.n_slots

        # Minimal GPU staging ONLY: slot_u32_d + hid_dig_d + kvd_d (~2.5 MiB total; zero K_rec / zero ledger on GPU)
        self.slot_u32_h = torch.empty(self.max_rows, dtype=torch.int32, pin_memory=True)
        self.slot_u32_d = torch.empty(self.max_rows, dtype=torch.int32, device=dev)
        self.hid_dig_d = torch.empty((self.max_write_rows, 8), dtype=torch.int32, device=dev)
        self.hid_dig_h = torch.empty((self.max_write_rows, 8), dtype=torch.int32, pin_memory=True)
        self.kvd_d = torch.empty((self.max_rows, 8), dtype=torch.int32, device=dev)
        self.kvd_h = torch.empty((self.max_rows, 8), dtype=torch.int32, pin_memory=True)

        # Pinned buffers for optional --check placement assertions (zero pageable D2H after commit_gate)
        self.chk_pos_h = torch.empty(self.max_write_rows, dtype=torch.int64, pin_memory=True)
        self.chk_tok_h = torch.empty(self.max_write_rows, dtype=torch.int32, pin_memory=True)
        self.chk_slot_h = torch.empty(self.max_write_rows, dtype=torch.int64, pin_memory=True)

        # Host-only record & persistent incremental CPU Merkle ledger state (K_rec never enters GPU memory)
        self._slot_u32_np = self.slot_u32_h.numpy()
        self._kvd_np = self.kvd_h.numpy().view(np.uint8).reshape(self.max_rows, 32)
        self._hid_np = self.hid_dig_h.numpy().view(np.uint8).reshape(self.max_write_rows, 32)
        self._rec_np = np.empty((self.max_rows, 32), dtype=np.uint8)
        self._lam_np = np.empty(32, dtype=np.uint8)
        self._slot_scratch = np.empty(self.max_rows, dtype=np.uint32)
        self._k_rec_u32 = np.frombuffer(image.k_rec, dtype=np.uint32).copy()

        self._cpu = c3._merkle_cpu_lib()
        if self._cpu is None:
            raise RuntimeError("merkle_cpu native library is required for PublicationV3")
        self._cpu_tree = self._cpu.inc_merkle_create_cpu(n_slots)
        if not self._cpu_tree:
            raise MemoryError(f"inc_merkle_create_cpu({n_slots}) failed")

        # Preallocated flat buffers for single-call AVX-512 M_t (session_id / profile_hash cached lazily)
        self._sid_arr: Optional[np.ndarray] = None
        self._prof_arr: Optional[np.ndarray] = None
        self._mt_out = np.empty(32, dtype=np.uint8)
        self._out_cap = max(32, s3.BATCH)
        self._out_prod_ords = np.empty(self._out_cap, dtype=np.uint32)
        self._out_req_ids = np.empty(self._out_cap, dtype=np.uint64)
        self._out_pred_pos = np.empty(self._out_cap, dtype=np.uint32)
        self._out_emitted_tok = np.empty(self._out_cap, dtype=np.uint32)
        self._out_is_final = np.empty(self._out_cap, dtype=np.uint32)

        self._prepared_step: Optional[StepV3] = None
        self._staged_n: int = 0
        self._cpu_applied_t: int = -1

    def __del__(self):
        t = getattr(self, "_cpu_tree", None)
        if t:
            self._cpu_tree = None
            try:
                self._cpu.inc_merkle_destroy_cpu(t)
            except Exception:
                pass

    def init_ledger_root(self) -> bytes:
        """Read Λ_0 from the initialized persistent incremental CPU Merkle tree."""
        self._cpu.inc_merkle_get_root_cpu(self._cpu_tree, self._lam_np.ctypes.data)
        return self._lam_np.tobytes()

    def _ensure_capacity(self, n: int) -> None:
        if n > self.max_rows:
            raise ValueError(f"step row count {n} exceeds PublicationV3 max_rows={self.max_rows}")

    def warm(self, ctl_ptr: int) -> None:
        """Warm GPU digest kernels and CPU AVX-512 ledger/commitment paths before opening the witness."""
        dummy_hid = torch.zeros((4, s3.HIDDEN), dtype=torch.bfloat16, device=self.img.kv.device)
        l3.gpu_hid_digests(dummy_hid, out=self.hid_dig_d[:4])
        warm_n = min(65, self.max_rows)
        self.slot_u32_d[:warm_n].zero_()
        l3.gpu_kv_digests(
            self.img.kv, self.img.layer_bytes, s3.LAYERS, s3.SLOT,
            self.slot_u32_d[:4], self.kvd_d[:4],
        )
        if warm_n > 64:
            l3.gpu_kv_digests(
                self.img.kv, self.img.layer_bytes, s3.LAYERS, s3.SLOT,
                self.slot_u32_d[:warm_n], self.kvd_d[:warm_n],
            )
        tmp_tree = self._cpu.inc_merkle_create_cpu(16)
        try:
            tmp_rows = np.zeros((16, 4), dtype=np.int32)
            tmp_reqs = np.zeros(16, dtype=np.uint64)
            tmp_kvd = np.zeros((16, 32), dtype=np.uint8)
            tmp_hid = np.zeros((16, 32), dtype=np.uint8)
            tmp_rec = np.zeros((16, 32), dtype=np.uint8)
            tmp_sc = np.zeros(16, dtype=np.uint32)
            tmp_lam = np.zeros(32, dtype=np.uint8)
            self._cpu.step_rec_and_ledger_cpu(
                tmp_tree, tmp_rows.ctypes.data, tmp_reqs.ctypes.data,
                tmp_kvd.ctypes.data, 0, tmp_hid.ctypes.data,
                0, 16, 1, 1, self._k_rec_u32.ctypes.data, 0, 0,
                tmp_rec.ctypes.data, tmp_sc.ctypes.data, tmp_lam.ctypes.data, 1,
            )
        finally:
            self._cpu.inc_merkle_destroy_cpu(tmp_tree)
        c3.merkle_root_leaves_bytes(bytes(64), 2)
        c3.step_imps_root_fast(
            np.zeros((2, 4), dtype=np.int32),
            np.zeros(2, dtype=np.uint64),
            np.zeros((2, 32), dtype=np.uint8),
            np.zeros((2, 32), dtype=np.uint8),
        )
        torch.cuda.current_stream().synchronize()

    def prepare(self, step: StepV3) -> None:
        """Minimal private CPU staging (copies only 4B/row physical slot indices for GPU kv_dig)."""
        n = len(step.rows)
        self._ensure_capacity(n)
        assert n == step.ni + step.nw and len(step.row_req_ids) == n
        if n > 0:
            self._slot_u32_np[:n] = step.rows[:, 3]
        self._prepared_step = step

    def stage_gpu(
        self,
        step: StepV3,
        hidden: torch.Tensor,
        ctl_ptr: int,
        responder=None,
        check_tensors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        """Stage chunked/gated GPU hid_dig + kv_dig hashing, then enqueue commit_gate(step.t) BEFORE sample_tokens."""
        if self._prepared_step is not step:
            self.prepare(step)
        n = len(step.rows)
        nw = step.nw
        assert hidden.shape == (nw, s3.HIDDEN) and hidden.dtype == torch.bfloat16 and hidden.is_cuda

        gate_v3.gate(ctl_ptr, PARK)

        if n > 0:
            self.slot_u32_d[:n].copy_(self.slot_u32_h[:n], non_blocking=True)
        if nw > 0:
            l3.gpu_hid_digests(hidden, out=self.hid_dig_d[:nw])
            self.hid_dig_h[:nw].copy_(self.hid_dig_d[:nw], non_blocking=True)
            if check_tensors is not None:
                pos_g, tok_g, slot_g = check_tensors
                self.chk_pos_h[:nw].copy_(pos_g[:nw], non_blocking=True)
                self.chk_tok_h[:nw].copy_(tok_g[:nw], non_blocking=True)
                self.chk_slot_h[:nw].copy_(slot_g[:nw], non_blocking=True)

        if n > 0:
            for a in range(0, n, RECORD_CHUNK):
                b = min(a + RECORD_CHUNK, n)
                if a > 0:
                    gate_v3.gate(ctl_ptr, PARK)
                l3.gpu_kv_digests(
                    self.img.kv, self.img.layer_bytes, s3.LAYERS, s3.SLOT,
                    self.slot_u32_d[a:b], self.kvd_d[a:b],
                )
            self.kvd_h[:n].copy_(self.kvd_d[:n], non_blocking=True)

        if responder is not None:
            responder.commit_gate(step.t)
        self._staged_n = n

    def verify_staged_placement(self, step: StepV3) -> None:
        """Zero-pageable verification that GPU positions/tokens/slot_mapping matched StepV3."""
        nw = step.nw
        if nw == 0:
            return
        w = step.rows[step.ni:]
        if not np.array_equal(self.chk_pos_h.numpy()[:nw], w[:, 1]):
            raise ValueError("GPU positions diverged from scheduled StepV3")
        if not np.array_equal(self.chk_tok_h.numpy()[:nw], w[:, 2]):
            raise ValueError("GPU input_ids diverged from scheduled StepV3")
        if not np.array_equal(self.chk_slot_h.numpy()[:nw], w[:, 3]):
            raise ValueError("GPU slot_mapping diverged from scheduled StepV3")

    def _apply_cpu_rec_and_ledger(self, step: StepV3) -> None:
        if self._cpu_applied_t == step.t:
            return
        n = len(step.rows)
        ni, nw = step.ni, step.nw
        nr = len(step.rs)
        rows_c = np.ascontiguousarray(step.rows, dtype=np.int32)
        reqs_c = np.ascontiguousarray(step.row_req_ids, dtype=np.uint64)
        imp_ptr = 0
        if ni > 0:
            imp_c = np.ascontiguousarray(step.import_prod_refs, dtype=np.uint8)
            imp_ptr = imp_c.ctypes.data
        hid_ptr = self._hid_np.ctypes.data if nw > 0 else 0
        rs_ptr = 0
        if nr > 0:
            rs_c = np.ascontiguousarray(step.rs, dtype=np.int32)
            rs_ptr = rs_c.ctypes.data
        nthreads = 4 if (n + nr) >= 256 else 1
        rc = self._cpu.step_rec_and_ledger_cpu(
            self._cpu_tree,
            rows_c.ctypes.data if n > 0 else 0,
            reqs_c.ctypes.data if n > 0 else 0,
            self._kvd_np.ctypes.data if n > 0 else 0,
            imp_ptr,
            hid_ptr,
            ni,
            nw,
            int(step.t),
            int(step.batch_tag),
            self._k_rec_u32.ctypes.data,
            rs_ptr,
            nr,
            self._rec_np.ctypes.data if n > 0 else 0,
            self._slot_scratch.ctypes.data if n > 0 else 0,
            self._lam_np.ctypes.data,
            nthreads,
        )
        if rc != 0:
            raise RuntimeError(f"step_rec_and_ledger_cpu failed ({rc})")
        self._cpu_applied_t = step.t

    def finalize_commit(
        self,
        step: StepV3,
        prev_r: bytes,
        responder,
        emitted_by_req: List[Tuple[int, int]],
        gen_settings_tag: int = 0,
        *,
        already_synced: bool = False,
        expected_due_local_qs: Optional[set] = None,
        expected_import_kv_digs: Optional[bytes] = None,
        commit_gate_in_finalize: bool = False,
    ) -> Tuple[bytes, bytes, bytes, List[c3.StepOutputRow], np.ndarray, np.ndarray, np.ndarray]:
        """Compute outer rec + incremental CPU Λ_t, build M_t -> R_t, and return step digests for persistence."""
        n = self._staged_n
        ni, nw = step.ni, step.nw
        assert self._prepared_step is step
        self._prepared_step = None

        if not already_synced:
            torch.cuda.current_stream().synchronize()

        kvds_u8 = self._kvd_np[:n]
        hids_u8 = self._hid_np[:nw]

        if ni > 0 and expected_import_kv_digs is not None:
            if memoryview(kvds_u8[:ni]).cast("B") != memoryview(expected_import_kv_digs):
                raise ValueError("imported KV digest mismatch against producer manifest")

        # Fail closed on missing/unmapped/duplicate emissions before mutating the persistent CPU ledger!
        seen_q: set[int] = set()
        for local_q, _ in emitted_by_req:
            if local_q in seen_q:
                raise ValueError(f"duplicate emission for local request {local_q} at step {step.t}")
            seen_q.add(local_q)
            if step.last_row_ord_by_req.get(local_q) is None:
                raise ValueError(f"emitted token for unscheduled local request {local_q} at step {step.t}")
        if expected_due_local_qs is not None and seen_q != expected_due_local_qs:
            raise ValueError(
                f"emitted request set {sorted(seen_q)} != expected due set {sorted(expected_due_local_qs)} at step {step.t}"
            )

        # Compute keyed 104-B rec + incremental CPU Merkle Λ_t (zero GPU launches, zero second GPU sync!)
        self._apply_cpu_rec_and_ledger(step)
        recs_u8 = self._rec_np[:n]
        lam_t = self._lam_np.tobytes()

        # Build StepOutputRow objects and fill flat C buffers for single-call AVX-512 M_t
        no = len(emitted_by_req)
        if no > self._out_cap:
            self._out_cap = max(no, self._out_cap * 2)
            self._out_prod_ords = np.empty(self._out_cap, dtype=np.uint32)
            self._out_req_ids = np.empty(self._out_cap, dtype=np.uint64)
            self._out_pred_pos = np.empty(self._out_cap, dtype=np.uint32)
            self._out_emitted_tok = np.empty(self._out_cap, dtype=np.uint32)
            self._out_is_final = np.empty(self._out_cap, dtype=np.uint32)

        out_rows: List[c3.StepOutputRow] = []
        pords = self._out_prod_ords
        orids = self._out_req_ids
        pposs = self._out_pred_pos
        etoks = self._out_emitted_tok
        ifins = self._out_is_final
        last_ord = step.last_row_ord_by_req
        last_pos = step.last_pos_by_req
        req_fin = step.req_finished_on_emit
        row_req_ids = step.row_req_ids
        for j, (local_q, emitted_tok) in enumerate(emitted_by_req):
            prod_ord = last_ord[local_q]
            req_uid = int(row_req_ids[ni + prod_ord])
            pred_pos = last_pos[local_q] + 1
            is_fin = 1 if req_fin.get(local_q, False) else 0
            etok_i = int(emitted_tok)
            pords[j] = prod_ord
            orids[j] = req_uid
            pposs[j] = pred_pos
            etoks[j] = etok_i
            ifins[j] = is_fin
            out_rows.append(
                c3.StepOutputRow(
                    out_ord=j,
                    producing_row_ord=prod_ord,
                    req_id=req_uid,
                    pred_pos=pred_pos,
                    emitted_tok=etok_i,
                    gen_settings_tag=gen_settings_tag,
                    is_final=is_fin,
                    hid_dig=hids_u8[prod_ord].tobytes(),
                )
            )

        if self._sid_arr is None:
            if len(self.img.session_id) != 32:
                raise ValueError("expected a 32-byte session_id")
            self._sid_arr = np.frombuffer(self.img.session_id, dtype=np.uint8).copy()
        if self._prof_arr is None:
            if len(self.img.profile_hash) != 32:
                raise ValueError("expected a 32-byte profile_hash")
            self._prof_arr = np.frombuffer(self.img.profile_hash, dtype=np.uint8).copy()
        m_t = c3.step_commit_all_fast(
            self._sid_arr, step.t, self._prof_arr, step.s_t, step.batch_tag, len(step.rs),
            step.rows[:ni], step.row_req_ids[:ni], step.import_prod_refs, recs_u8[:ni],
            step.rows[ni:n], step.row_req_ids[ni:n],
            step.write_prefix_refs, step.write_prefix_lens,
            step.write_prev_gen_sids, step.write_prev_gen_steps, step.write_prev_gen_ords,
            recs_u8[ni:n],
            pords, orids, pposs, etoks, gen_settings_tag, ifins, hids_u8, no,
            out_buf=self._mt_out,
        )

        if commit_gate_in_finalize and responder is not None:
            responder.commit_gate(step.t)

        r_t = c3.chain_step(prev_r, step.t, nw, lam_t, m_t, s_t=step.s_t)

        aux_u8 = np.empty((n, 32), dtype=np.uint8)
        if ni:
            aux_u8[:ni] = step.import_prod_refs
        if nw:
            aux_u8[ni:] = hids_u8
        return lam_t, m_t, r_t, out_rows, recs_u8.copy(), kvds_u8.copy(), aux_u8

    def meta_reset_ns(self) -> int:
        return 0
