"""Accounting Protocol v3 — Live 3-region GPU memory image [w | kv | pad] (SPEC §2, §4.1, §7)."""
from __future__ import annotations

import gc
import json
import os
import secrets
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Tuple

import blake3
import numpy as np
import torch

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.core import filler_v3 as f3
from accounting_protocol.core import lane_v3 as l3
from accounting_protocol.kernels import schedule_v3 as s3
from accounting_protocol.verifier import layout_v3 as lay3
from accounting_protocol.verifier import log_v3 as log3
from . import engine_v3 as e
from . import remainder_v3 as rem
from .publication_v3 import PublicationV3

G_DEFAULT = 16
NLANES_DEFAULT = 4224
S_DEFAULT = 150
C_DEFAULT = 1


def canonical_json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=bytes.hex).encode()


def save_setup_json(path: Path, setup: lay3.SetupRecord) -> None:
    path.write_bytes(canonical_json(asdict(setup)))


def read_setup_json(path: Path) -> lay3.SetupRecord:
    data = json.loads(path.read_bytes())
    data["layout"] = lay3.ChallengedLayout(**data["layout"])
    bytes_fields = {"session_id", "profile_hash", "k_commit", "filler_seed", "w_root", "f_kv_root", "f_pad_root"}
    for k in bytes_fields:
        if isinstance(data[k], str):
            data[k] = bytes.fromhex(data[k])
    return lay3.SetupRecord(**data)


def _storage_flat_u8(t: torch.Tensor) -> torch.Tensor:
    """Raw physical storage-order uint8 view of a validated dense (C- or F-contiguous) tensor."""
    if not (t.is_contiguous() or (t.ndim == 2 and t.T.is_contiguous())):
        raise ValueError(f"non-dense weight storage: shape={tuple(t.shape)} stride={tuple(t.stride())}")
    flat = t.detach().as_strided((t.numel(),), (1,)).view(torch.uint8)
    assert flat.data_ptr() == t.data_ptr() and flat.numel() == t.nbytes
    return flat


def _collect_weight_pages(runner) -> Tuple[List[int], int, int, bytes, List[list]]:
    """Collect whole 2-MiB weight pages in physical storage order + exact physical-order tail digest.

    Fixes Round 08 transposed-tensor tail bug: pages and tails both follow raw physical storage order
    so challenged pages + physical tail partition every tensor's [0, nbytes) exactly once.
    Note: the ~72.13 MiB of sub-2 MiB tensors and tails sit outside timed memory challenges (W).
    """
    tensors = sorted(runner.get_model().named_parameters())
    if sum(t.dtype == torch.float8_e4m3fn for _, t in tensors) != 4 * s3.LAYERS:
        raise ValueError("not a Qwen3-32B W8A8 FP8 profile")
    methods = [
        m.quant_method for m in runner.get_model().modules()
        if getattr(getattr(m, "quant_method", None), "activation_quant_key", None) is not None
    ]
    if len(methods) != 4 * s3.LAYERS or any(
        m.activation_quant_key.dtype != torch.float8_e4m3fn or m.activation_quant_key.scale.group_shape.row != 1
        for m in methods
    ):
        raise ValueError("expected per-token activation scaling for subset replay")

    pages: List[int] = []
    ranges: List[Tuple[int, int]] = []
    weight_meta: List[list] = []
    total_wbytes = 0
    total_tail_bytes = 0
    tail_hasher = blake3.blake3(b"PoE/v3/weight_tails\0")

    for name, t in tensors:
        if not t.is_cuda:
            raise ValueError(f"weight not on CUDA: {name}")
        flat = _storage_flat_u8(t)
        ptr, nb = t.data_ptr(), t.nbytes
        total_wbytes += nb
        ranges.append((ptr, ptr + nb))
        count = nb // c3.PAGE_BYTES
        challenged_nb = count * c3.PAGE_BYTES
        weight_meta.append([name, str(t.dtype), list(t.shape), list(t.stride()), nb, challenged_nb])
        if count > 0:
            if ptr % 16:
                raise ValueError(f"unaligned weight pages: {name}")
            pages.extend(range(ptr, ptr + challenged_nb, c3.PAGE_BYTES))
        tail_len = nb - challenged_nb
        assert challenged_nb + tail_len == nb
        if tail_len > 0:
            tail = flat[challenged_nb:].cpu().numpy().tobytes()
            assert len(tail) == tail_len
            total_tail_bytes += tail_len
            tail_hasher.update(name.encode() + b"\0" + tail)

    ranges.sort()
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("overlapping weight storage")
    assert len(pages) * c3.PAGE_BYTES + total_tail_bytes == total_wbytes
    return pages, total_wbytes, total_tail_bytes, tail_hasher.digest(), weight_meta


def _compute_weights_root_gpu(w_page_ptrs: List[int], k_w: bytes, device) -> bytes:
    """Exact K_w-leaf-keyed, unkeyed-parent BLAKE3 Merkle root W over all challenged 2-MiB weight pages."""
    P = len(w_page_ptrs)
    assert P >= 2, "expected multiple weight pages"
    mlib = l3.merkle_lib()
    st = l3._stream()
    sa = torch.empty(c3.PAGE_CHUNKS * 8, dtype=torch.int32, device=device)
    sb = torch.empty((c3.PAGE_CHUNKS // 2) * 8, dtype=torch.int32, device=device)
    k_dev = torch.from_numpy(np.frombuffer(k_w, dtype=np.int32).copy()).to(device)
    page_cvs = torch.empty((P, 8), dtype=torch.int32, device=device)
    for p, ptr in enumerate(w_page_ptrs):
        rc = mlib.launch_subtree_cv_v3(
            int(ptr), c3.PAGE_BYTES, p * c3.PAGE_CHUNKS, k_dev.data_ptr(),
            sa.data_ptr(), sb.data_ptr(), page_cvs[p].data_ptr(), st,
        )
        if rc:
            raise RuntimeError(f"launch_subtree_cv_v3(w page {p}) failed ({rc})")
    torch.cuda.current_stream().synchronize()
    cvs_bytes = page_cvs.cpu().numpy().view(np.uint8).tobytes()
    return c3.merkle_root_leaves_bytes(cvs_bytes, P)


class ImageV3:
    """Live 3-region V3 GPU memory image [w | kv | pad] (no challenged led or hid)."""

    def __init__(
        self,
        llm,
        unit: str,
        filler_seed: bytes,
        *,
        k_w: bytes | None = None,
        k_rec: bytes | None = None,
        k_resp: bytes | None = None,
        producer_dir: Path | None = None,
        age: int = 0,
        plan: dict | None = None,
        account: str = "fixed",
        ingress_chunk: int = s3.PULL_ROWS,
        G: int = G_DEFAULT,
        nlanes: int = NLANES_DEFAULT,
        S: int = S_DEFAULT,
        C: int = C_DEFAULT,
        kv_encoding_tag: int = 0,
        profile_name: str | None = None,
        engine_profile: dict | None = None,
    ):
        assert len(filler_seed) == 32 and unit in ("prefill", "decode") and account in ("fixed", "profile")
        assert S > 0 and C > 0 and S % C == 0
        self.unit = unit
        self.account_mode = account
        self.ingress_chunk = int(ingress_chunk)
        self.filler_seed = filler_seed
        self.age = int(age)
        self.plan = dict(plan) if plan is not None else dict(s3.COVERAGE[unit])

        parent_setup: Optional[lay3.SetupRecord] = None
        parent_profile: Optional[dict] = None
        if producer_dir is not None:
            pdir = Path(producer_dir)
            parent_setup = read_setup_json(pdir / "setup.json")
            parent_profile = json.loads((pdir / "profile.json").read_text())
            pkeys = (pdir / "keys.bin").read_bytes()
            if len(pkeys) != 96 or c3.key_commitment(pkeys[:32], pkeys[32:64], pkeys[64:96]) != parent_setup.k_commit:
                raise ValueError("producer keys.bin does not match producer setup.json K_commit")
            # Compatible V3 handoff shares (W, K_w) while keeping K_rec and K_resp strictly independent per worker!
            k_w = pkeys[:32] if k_w is None else k_w
            if k_w != pkeys[:32]:
                raise ValueError("explicit k_w differs from producer K_w")

        self.k_w = k_w or secrets.token_bytes(32)
        self.k_rec = k_rec or secrets.token_bytes(32)
        self.k_resp = k_resp or secrets.token_bytes(32)
        if producer_dir is not None:
            # Guard against accidental K_rec or K_resp reuse across workers
            pkeys = (Path(producer_dir) / "keys.bin").read_bytes()
            if self.k_rec == pkeys[32:64] or self.k_resp == pkeys[64:96]:
                raise ValueError("consumer must use independent K_rec and K_resp from producer")
        self.session_id = secrets.token_bytes(32)

        self.stages = [rem.device_snapshot("before setup")]
        self.timing: dict[str, float] = {}
        t0 = time.perf_counter()

        runner = e.runner_of(llm)
        w_page_ptrs, self.wbytes, self.weight_tails_bytes, self.tails_digest, self.weight_meta = _collect_weight_pages(runner)
        self.kv = e.pool(llm)  # [64, N_SLOTS, 2048] uint8 = 48 GiB
        dev = self.kv.device
        self.n_slots = s3.N_SLOTS
        self.layer_bytes = self.n_slots * s3.SLOT
        assert self.kv.nbytes == s3.LAYERS * self.layer_bytes and self.kv.nbytes % c3.PAGE_BYTES == 0
        kv_pages = self.kv.nbytes // c3.PAGE_BYTES

        # Compute exact W over all challenged weight pages
        self.w_root = _compute_weights_root_gpu(w_page_ptrs, self.k_w, dev)
        if parent_setup is not None and self.w_root != parent_setup.w_root:
            raise ValueError("consumer W root does not match producer W root")
        if parent_profile is not None and parent_profile.get("weight_tails_digest") != self.tails_digest.hex():
            raise ValueError("consumer physical weight_tails_digest does not match producer")
        self.timing["weights"] = time.perf_counter() - t0

        # Allocate unchallenged V3 protocol buffers (led, temp ck, publication staging, reset buffer) BEFORE sizing pad!
        self.led = torch.zeros((self.n_slots, 8), dtype=torch.int32, device=dev)
        self.chal = l3.LaneChallengeV3(
            torch.empty(G, dtype=torch.int64, device=dev),
            G=G, nlanes=nlanes, S=S, C=C, k_resp=self.k_resp,
        )
        self.publication = PublicationV3(self, max_step_rows=65536)
        self._reset_ids_h = torch.empty(self.n_slots, dtype=torch.int32, pin_memory=True)
        self._reset_ids_d = torch.empty(self.n_slots, dtype=torch.int32, device=dev)
        # Release any cached allocator blocks from engine init / warmup before sizing pad
        gc.collect()
        torch.cuda.empty_cache()
        self.stages.append(rem.device_snapshot("protocol buffers"))

        # Size pad to exhaust free VRAM down to remainder budget (multiple of G 2-MiB pages)
        gpu_total = rem.gpu_total_bytes()
        base_pages = len(w_page_ptrs) + kv_pages
        if account == "fixed":
            prof_name, max_rem = rem.fixed_budget(unit, profile_name)
            exp_rem = max_rem
            tol = 0
            target_pages = (gpu_total - max_rem + G * c3.PAGE_BYTES - 1) // (G * c3.PAGE_BYTES) * G
        else:
            prof_name = rem.profile_name(unit)
            pr = rem.PROFILES[prof_name]
            exp_rem = rem.expected_remainder(pr, G)["total"]
            tol = pr["tolerance"]
            free = torch.cuda.mem_get_info()[0] - pr["growth"] - pr["margin"]
            target_pages = (base_pages + free // c3.PAGE_BYTES) // G * G

        pad_pages = target_pages - base_pages
        cuda_free = torch.cuda.mem_get_info()[0]
        if pad_pages <= 0 or pad_pages * c3.PAGE_BYTES >= cuda_free:
            raise ValueError(
                f"insufficient free device memory for pad_pages={pad_pages} "
                f"(need {pad_pages * c3.PAGE_BYTES / (1<<20):.1f} MiB, free {cuda_free / (1<<20):.1f} MiB; "
                f"ensure CUDA_MODULE_LOADING=LAZY and a warm torch.compile cache)"
            )

        self.pad = torch.empty(pad_pages * c3.PAGE_BYTES, dtype=torch.uint8, device=dev)
        self.stages.append(rem.device_snapshot("pad"))

        # Build contiguous 3-region page table: [w | kv | pad]
        kv_base = self.kv.data_ptr()
        pad_base = self.pad.data_ptr()
        all_pages = (
            list(w_page_ptrs)
            + [kv_base + p * c3.PAGE_BYTES for p in range(kv_pages)]
            + [pad_base + p * c3.PAGE_BYTES for p in range(pad_pages)]
        )
        assert len(all_pages) == target_pages and target_pages % G == 0
        self.chal.pt = torch.tensor(all_pages, dtype=torch.int64, device=dev)
        self.chal.npages = target_pages

        # Fill kv & pad with standalone bf512_v3.cu and compute public F_kv, F_pad
        t_fill = time.perf_counter()
        f3.fill_kv_gpu(self.kv, filler_seed, slot_bytes=s3.SLOT, L=s3.LAYERS)
        f3.fill_pad_gpu(self.pad, filler_seed)
        self.f_kv_root = f3.public_filler_root_gpu(self.kv)
        self.f_pad_root = f3.public_filler_root_gpu(self.pad)
        torch.cuda.current_stream().synchronize()
        self.timing["filler"] = time.perf_counter() - t_fill

        # Compute & cross-check Λ_0 (empty ledger root) GPU == CPU exact!
        rc = l3.merkle_lib().launch_merkle_leaves_root_v3(
            self.led.data_ptr(), self.n_slots,
            self.publication.led_sa.data_ptr(), self.publication.led_sb.data_ptr(),
            self.publication.lam_d.data_ptr(), l3._stream(),
        )
        if rc:
            raise RuntimeError(f"launch_merkle_leaves_root_v3(lam0) failed ({rc})")
        torch.cuda.current_stream().synchronize()
        self.lam0 = self.publication.lam_d.cpu().numpy().view(np.uint8).tobytes()
        assert self.lam0 == log3.empty_ledger_root(self.n_slots), "GPU Λ_0 != CPU empty_ledger_root"

        # Assemble immutable SetupRecord & verify setup account check (SPEC §7)
        self.profile_name = prof_name
        self.profile_dict = dict(
            profile_name=prof_name,
            engine=dict(engine_profile) if engine_profile is not None else e.unit_profile(unit),
            version=e.VLLM,
            unit=unit,
            age=self.age,
            schedule=self.plan,
            weights=self.weight_meta,
            weight_tails_bytes=self.weight_tails_bytes,
            weight_tails_digest=self.tails_digest.hex(),
            weight_tails_note="Physical storage-order sub-2 MiB weight tensors and tails; outside timed memory challenges (W).",
            sampling=dict(temperature=0, ignore_eos=True, tag=0),
            hidden="canonical unkeyed BLAKE3 Merkle root of BF16 pre-lm_head hidden row (little endian)",
            kv_dig="canonical unkeyed BLAKE3 Merkle root of 1-KiB KV chunks across all layers",
        )
        self.profile_bytes = canonical_json(self.profile_dict)
        self.profile_hash = blake3.blake3(self.profile_bytes).digest()
        self.layout = lay3.ChallengedLayout(
            w_pages=len(w_page_ptrs), kv_pages=kv_pages, pad_pages=pad_pages,
            L=s3.LAYERS, n_slots=self.n_slots, slot_bytes=s3.SLOT, G=G,
        )
        self.setup = lay3.SetupRecord(
            session_id=self.session_id,
            role=unit,
            profile_hash=self.profile_hash,
            layout=self.layout,
            gpu_total_bytes=gpu_total,
            profile_expected_remainder=exp_rem,
            remainder_tolerance=tol,
            nlanes=nlanes,
            S=S,
            C=C,
            k_commit=c3.key_commitment(self.k_w, self.k_rec, self.k_resp),
            filler_seed=filler_seed,
            w_root=self.w_root,
            f_kv_root=self.f_kv_root,
            f_pad_root=self.f_pad_root,
            kv_encoding_tag=kv_encoding_tag,
        )
        acct_ok, unchallenged, limit = self.setup.check_account()
        self.account = dict(
            ok=acct_ok, profile=prof_name, total=gpu_total,
            challenged=self.layout.challenged_bytes, remainder=unchallenged, limit=limit,
        )
        if not acct_ok:
            raise RuntimeError(f"V3 setup account check failed: {self.account}")

        # Pre-warm challenge kernel on real 88+ GiB page table
        self.chal.answer(bytes(32))
        torch.cuda.current_stream().synchronize()
        self.stages.append(rem.device_snapshot("setup end"))
        self.memory = self.measure()

    def save_artifacts(self, out_dir: Path) -> None:
        """Persist canonical setup.json, profile.json, and private keys.bin (0o600) for post-exit audit."""
        out_dir = Path(out_dir)
        save_setup_json(out_dir / "setup.json", self.setup)
        (out_dir / "profile.json").write_bytes(self.profile_bytes)
        keys_path = out_dir / "keys.bin"
        keys_path.write_bytes(self.k_w + self.k_rec + self.k_resp)
        os.chmod(keys_path, 0o600)

    def gated_reset(self, rs: np.ndarray, chunk: int, gate_cb) -> None:
        """Interruptible chunked bf512 KV reset on forward stream (pause gate after each chunk)."""
        n = len(rs)
        if n == 0:
            return
        self._reset_ids_h.numpy()[:n] = rs
        self._reset_ids_d[:n].copy_(self._reset_ids_h[:n], non_blocking=True)
        k = 0
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            k += 1
            f3.reset_kv_slots_gpu(
                self.kv, self._reset_ids_d[a:b], self.filler_seed,
                nslots=self.n_slots, slot_bytes=s3.SLOT, L=s3.LAYERS,
            )
            gate_cb(k)

    def measure(self) -> dict:
        free, total = torch.cuda.mem_get_info()
        return dict(
            free=free, cuda_visible=total,
            torch_allocated=torch.cuda.memory_allocated(),
            torch_reserved=torch.cuda.memory_reserved(),
            torch_peak=torch.cuda.max_memory_allocated(),
            weights=self.wbytes, weight_tails=self.weight_tails_bytes,
            kv=self.kv.nbytes, pad=self.pad.nbytes,
            checkpoints=self.chal.ck.nbytes, ledger=self.led.nbytes,
            filler="bf512", host=rem.host_memory(), **self.account,
        )

    def detail(self) -> dict:
        pools: dict[str, dict] = {}
        for sg in torch.cuda.memory_snapshot():
            p = pools.setdefault(str(sg.get("segment_pool_id")), dict(reserved=0, allocated=0, segments=0))
            p["reserved"] += sg["total_size"]
            p["allocated"] += sg["allocated_size"]
            p["segments"] += 1
        state = rem.device_snapshot("after serving")
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch._C._cuda_clearCublasWorkspaces()
        return dict(
            pools=pools, state=state,
            cublas_workspaces=before - torch.cuda.memory_allocated(),
            cublas_workspace_size=torch._C._cuda_getCublasWorkspaceSize(),
            cublaslt_workspace_size=torch._C._cuda_getCublasLtWorkspaceSize(),
        )
