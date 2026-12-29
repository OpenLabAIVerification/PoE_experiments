"""Fast nvcc shared-library loader & PyTorch wrappers for lane_v3.cu and merkle_v3.cu."""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
import subprocess
from functools import cache
from pathlib import Path

import numpy as np
import torch

from . import crypto_v3 as c3
from . import paths as p3

HERE = Path(__file__).resolve().parent


def _compile_cu(cu_path: Path, name: str) -> ct.CDLL:
    src = cu_path.read_bytes()
    tag = hashlib.sha256(src).hexdigest()[:12]
    bdir = p3.build_dir(name)
    so_path = bdir / f"{name}_{tag}.so"
    if not so_path.exists():
        tmp_so = bdir / f"{name}_{tag}.{os.getpid()}.tmp.so"
        cmd = [
            "nvcc", "-O3", "-arch=sm_90", "-std=c++17",
            "--shared", "-Xcompiler", "-fPIC", "-Xptxas=-v",
            str(cu_path), "-o", str(tmp_so),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc failed for {cu_path}:\n{res.stdout}\n{res.stderr}")
        os.replace(tmp_so, so_path)
    return ct.CDLL(str(so_path))


@cache
def lane_lib() -> ct.CDLL:
    lib = _compile_cu(HERE / "lane_v3.cu", "lane_v3")
    p, u64, u32 = ct.c_void_p, ct.c_uint64, ct.c_uint32
    lib.launch_lane_v3.argtypes = [p, u64, u32, u32, u32, u32, p, p, p, p, p, p, ct.c_int, p]
    lib.launch_lane_v3.restype = ct.c_int
    return lib


@cache
def merkle_lib() -> ct.CDLL:
    lib = _compile_cu(HERE / "merkle_v3.cu", "merkle_v3")
    p, u64, u32 = ct.c_void_p, ct.c_uint64, ct.c_uint32
    lib.launch_merkle_root_v3.argtypes = [p, u64, p, p, p, p, p]
    lib.launch_merkle_root_v3.restype = ct.c_int
    lib.launch_subtree_cv_v3.argtypes = [p, u64, u64, p, p, p, p, p]
    lib.launch_subtree_cv_v3.restype = ct.c_int
    lib.launch_subtree_levels_v3.argtypes = [p, u64, u64, p, p, p]
    lib.launch_subtree_levels_v3.restype = ct.c_int
    lib.launch_merkle_levels_v3.argtypes = [p, u64, p, p, p]
    lib.launch_merkle_levels_v3.restype = ct.c_int
    lib.launch_hid_digests_v3.argtypes = [p, u64, u32, u32, p, p]
    lib.launch_hid_digests_v3.restype = ct.c_int
    lib.launch_kv_records_v3.argtypes = [
        p, u64, u32, u32,
        p, u32, p, p,
        p, p, p, p,
        p, u32, p,
        p, p, p, p,
    ]
    lib.launch_kv_records_v3.restype = ct.c_int
    lib.launch_zero_ledger_slots_v3.argtypes = [p, p, u32, p]
    lib.launch_zero_ledger_slots_v3.restype = ct.c_int
    lib.launch_merkle_leaves_root_v3.argtypes = [p, u64, p, p, p, p]
    lib.launch_merkle_leaves_root_v3.restype = ct.c_int
    lib.launch_kv_dig_adaptive_v3.argtypes = [p, u64, u32, u32, p, u32, p, p]
    lib.launch_kv_dig_adaptive_v3.restype = ct.c_int
    return lib


def _stream() -> int:
    return int(torch.cuda.current_stream().cuda_stream)


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed with CUDA error {rc}")


def gpu_merkle_root(
    data: torch.Tensor,
    nbytes: int | None = None,
    leaf_key: bytes | None = None,
    scratch_a: torch.Tensor | None = None,
    scratch_b: torch.Tensor | None = None,
    out_root: torch.Tensor | None = None,
) -> bytes:
    """Compute v3 Merkle root of device buffer `data` (1-KiB chunks, optional leaf_key, unkeyed parents)."""
    assert data.is_cuda and data.is_contiguous()
    nb = data.numel() * data.element_size() if nbytes is None else int(nbytes)
    nchunks = max(1, (nb + 1023) // 1024)
    if scratch_a is None or scratch_a.numel() < nchunks * 8:
        scratch_a = torch.empty(nchunks * 8, dtype=torch.int32, device=data.device)
    half = (nchunks + 1) // 2
    if scratch_b is None or scratch_b.numel() < half * 8:
        scratch_b = torch.empty(max(half, 1) * 8, dtype=torch.int32, device=data.device)
    if out_root is None:
        out_root = torch.empty(8, dtype=torch.int32, device=data.device)
    k_ptr = 0
    k_dev = None
    if leaf_key is not None:
        assert len(leaf_key) == 32
        k_dev = torch.from_numpy(np.frombuffer(leaf_key, dtype=np.int32).copy()).to(data.device)
        k_ptr = k_dev.data_ptr()
    _check(
        merkle_lib().launch_merkle_root_v3(
            data.data_ptr(), nb, k_ptr, scratch_a.data_ptr(), scratch_b.data_ptr(), out_root.data_ptr(), _stream()
        ),
        "launch_merkle_root_v3",
    )
    return out_root.cpu().numpy().view(np.uint8).tobytes()


def gpu_merkle_root_streaming(
    data: torch.Tensor,
    nbytes: int | None = None,
    leaf_key: bytes | None = None,
    slice_chunks: int = 1 << 18,
) -> bytes:
    """Exact level-by-level odd-carry Merkle root over ANY size GPU buffer using ~12 MiB scratch."""
    assert data.is_cuda and data.is_contiguous()
    assert (slice_chunks & (slice_chunks - 1)) == 0
    nb = data.numel() * data.element_size() if nbytes is None else int(nbytes)
    total_chunks = max(1, (nb + 1023) // 1024)
    if total_chunks <= slice_chunks:
        return gpu_merkle_root(data, nbytes=nb, leaf_key=leaf_key)

    dev = data.device
    sa = torch.empty(slice_chunks * 8, dtype=torch.int32, device=dev)
    sb = torch.empty((slice_chunks // 2) * 8, dtype=torch.int32, device=dev)
    out1 = torch.empty(8, dtype=torch.int32, device=dev)
    k_ptr = 0
    k_dev = None
    if leaf_key is not None:
        assert len(leaf_key) == 32
        k_dev = torch.from_numpy(np.frombuffer(leaf_key, dtype=np.int32).copy()).to(dev)
        k_ptr = k_dev.data_ptr()

    mlib = merkle_lib()
    st = _stream()
    base_ptr = data.data_ptr()
    level_k_cvs: list[bytes] = []
    chunk_off = 0
    while chunk_off < total_chunks:
        cnt = min(slice_chunks, total_chunks - chunk_off)
        byte_off = chunk_off * 1024
        slice_nb = min(cnt * 1024, nb - byte_off)
        _check(
            mlib.launch_subtree_cv_v3(
                base_ptr + byte_off, slice_nb, chunk_off, k_ptr,
                sa.data_ptr(), sb.data_ptr(), out1.data_ptr(), st,
            ),
            "launch_subtree_cv_v3",
        )
        level_k_cvs.append(out1.cpu().numpy().view(np.uint8).tobytes())
        chunk_off += cnt
    return c3.merkle_levels_from_leaves(level_k_cvs)[-1][0]


def gpu_merkle_levels_bytes(data: bytes, leaf_key: bytes | None = None, device: str = "cuda") -> list[list[bytes]]:
    """Build full v3 Merkle tree levels on GPU (3-7 ms for 10-20 MB ck buffers)."""
    nb = len(data)
    nchunks = max(1, (nb + 1023) // 1024)
    sizes: list[int] = []
    cur = nchunks
    while True:
        sizes.append(cur)
        if cur == 1:
            break
        cur = (cur + 1) // 2
    total_nodes = sum(sizes)
    dev_data = (
        torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy()).to(device)
        if nb > 0
        else torch.empty(1, dtype=torch.uint8, device=device)
    )
    flat = torch.empty((total_nodes, 8), dtype=torch.int32, device=device)
    k_ptr = 0
    k_dev = None
    if leaf_key is not None:
        assert len(leaf_key) == 32
        k_dev = torch.from_numpy(np.frombuffer(leaf_key, dtype=np.int32).copy()).to(device)
        k_ptr = k_dev.data_ptr()
    _check(
        merkle_lib().launch_merkle_levels_v3(dev_data.data_ptr(), nb, k_ptr, flat.data_ptr(), _stream()),
        "launch_merkle_levels_v3",
    )
    arr = flat.cpu().numpy().view(np.uint8).reshape(total_nodes, 32)
    levels: list[list[bytes]] = []
    off = 0
    for sz in sizes:
        blk = arr[off:off + sz]
        levels.append([blk[i].tobytes() for i in range(sz)])
        off += sz
    return levels


def gpu_hid_digests(hidden: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Hash [n_rows, ...] contiguous CUDA hidden tensor into [n_rows, 8] int32 unkeyed BLAKE3 digests."""
    assert hidden.is_cuda and hidden.ndim >= 2
    n_rows = int(hidden.shape[0])
    row_bytes = int(np.prod(hidden.shape[1:])) * hidden.element_size()
    row_stride_bytes = int(hidden.stride(0)) * hidden.element_size()
    assert hidden.stride(-1) == 1
    if out is None:
        out = torch.empty((n_rows, 8), dtype=torch.int32, device=hidden.device)
    if n_rows == 0:
        return out
    _check(
        merkle_lib().launch_hid_digests_v3(
            hidden.data_ptr(), row_stride_bytes, row_bytes, n_rows, out.data_ptr(), _stream()
        ),
        "launch_hid_digests_v3",
    )
    return out


def gpu_kv_digests(
    kv: torch.Tensor,
    layer_bytes: int,
    L: int,
    slot_bytes: int,
    slots_u32: torch.Tensor,
    out_kv_digs: torch.Tensor,
) -> torch.Tensor:
    """Compute canonical unkeyed kv_dig [n_rows, 8] int32 on GPU (adaptive 4-warp <=64, 1-warp >64)."""
    n_rows = int(slots_u32.numel())
    if n_rows == 0:
        return out_kv_digs
    assert kv.is_cuda and slots_u32.is_cuda and slots_u32.is_contiguous()
    assert out_kv_digs.is_cuda and out_kv_digs.is_contiguous()
    _check(
        merkle_lib().launch_kv_dig_adaptive_v3(
            kv.data_ptr(), int(layer_bytes), int(L), int(slot_bytes),
            slots_u32.data_ptr(), n_rows, out_kv_digs.data_ptr(), _stream(),
        ),
        "launch_kv_dig_adaptive_v3",
    )
    return out_kv_digs


def gpu_zero_ledger_slots(ledger: torch.Tensor, reset_slots_u32: torch.Tensor) -> None:
    if reset_slots_u32.numel() == 0:
        return
    assert ledger.is_cuda and reset_slots_u32.is_cuda and reset_slots_u32.is_contiguous()
    _check(
        merkle_lib().launch_zero_ledger_slots_v3(
            ledger.data_ptr(), reset_slots_u32.data_ptr(), int(reset_slots_u32.numel()), _stream()
        ),
        "launch_zero_ledger_slots_v3",
    )


def gpu_kv_records(
    kv: torch.Tensor,
    layer_bytes: int,
    L: int,
    slot_bytes: int,
    origin_kinds: np.ndarray | torch.Tensor,
    write_step: int,
    slots: np.ndarray | torch.Tensor,
    batch_row_ords: np.ndarray | torch.Tensor,
    req_ids: np.ndarray | torch.Tensor,
    pos: np.ndarray | torch.Tensor,
    tok: np.ndarray | torch.Tensor,
    batch_tags: np.ndarray | torch.Tensor,
    aux_digs: np.ndarray | torch.Tensor,
    k_rec: bytes | torch.Tensor,
    ledger: torch.Tensor | None = None,
    out_kv_digs: torch.Tensor | None = None,
    out_recs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute canonical unkeyed kv_dig + keyed 104-byte typed KV records on GPU. Returns [n_rows, 8] int32."""
    assert kv.is_cuda
    dev = kv.device
    n_rows = int(slots.numel()) if isinstance(slots, torch.Tensor) else len(slots)
    out = out_recs if out_recs is not None else torch.empty((n_rows, 8), dtype=torch.int32, device=dev)
    if n_rows == 0:
        return out

    def to_i32(x, u_dtype):
        if isinstance(x, torch.Tensor):
            return x.to(dev).contiguous()
        return torch.from_numpy(np.ascontiguousarray(x, dtype=u_dtype).view(np.int32 if u_dtype == np.uint32 else np.int64)).to(dev)

    ok_t = to_i32(origin_kinds, np.uint32)
    sl_t = to_i32(slots, np.uint32)
    ord_t = to_i32(batch_row_ords, np.uint32)
    req_t = to_i32(req_ids, np.uint64)
    pos_t = to_i32(pos, np.uint32)
    tok_t = to_i32(tok, np.uint32)
    bt_t = to_i32(batch_tags, np.uint64)
    if isinstance(aux_digs, torch.Tensor):
        aux_t = aux_digs.to(dev).contiguous()
    else:
        aux_t = torch.from_numpy(np.ascontiguousarray(aux_digs, dtype=np.uint8).reshape(n_rows, 32).copy().view(np.int32)).to(dev)
    if isinstance(k_rec, torch.Tensor):
        k_t = k_rec.to(dev).contiguous()
    else:
        assert len(k_rec) == 32
        k_t = torch.from_numpy(np.frombuffer(k_rec, dtype=np.int32).copy()).to(dev)
    kvd_ptr = out_kv_digs.data_ptr() if out_kv_digs is not None else 0
    led_ptr = ledger.data_ptr() if ledger is not None else 0
    _check(
        merkle_lib().launch_kv_records_v3(
            kv.data_ptr(), layer_bytes, L, slot_bytes,
            ok_t.data_ptr(), int(write_step), sl_t.data_ptr(), ord_t.data_ptr(),
            req_t.data_ptr(), pos_t.data_ptr(), tok_t.data_ptr(), bt_t.data_ptr(),
            aux_t.data_ptr(), n_rows, k_t.data_ptr(),
            out.data_ptr(), kvd_ptr, led_ptr, _stream(),
        ),
        "launch_kv_records_v3",
    )
    return out


class LaneChallengeV3:
    """GPU runner for lane128_v3 (sole V3 reference challenge: 8 x 1-KiB chunks, Toeplitz Native Goldilocks)."""

    def __init__(self, pt: torch.Tensor, G: int = 16, nlanes: int = 4224, S: int = 150, C: int = 1, k_resp: bytes | None = None):
        assert pt.is_cuda and pt.is_contiguous()
        assert pt.numel() % G == 0
        assert S % C == 0 and C >= 1
        self.pt = pt
        self.npages = int(pt.numel())
        self.G = int(G)
        self.nlanes = int(nlanes)
        self.S = int(S)
        self.C = int(C)
        self.nck = self.S // self.C
        dev = pt.device
        self.qcnt = torch.zeros(max(G, 64), dtype=torch.int32, device=dev)
        self.ks_buf = torch.empty((17 * 32, 4), dtype=torch.int32, device=dev)
        self.x0_buf = torch.empty((nlanes, 2), dtype=torch.int64, device=dev)
        self.ck = torch.empty((nlanes, self.nck, 2), dtype=torch.int64, device=dev)
        self.sink = torch.zeros(nlanes, dtype=torch.int64, device=dev)
        nchunks = max(1, (self.ck_bytes + 1023) // 1024)
        self._sa = torch.empty(nchunks * 8, dtype=torch.int32, device=dev)
        self._sb = torch.empty(((nchunks + 1) // 2) * 8, dtype=torch.int32, device=dev)
        self._root = torch.empty(8, dtype=torch.int32, device=dev)
        self._k_resp_dev = None
        if k_resp is not None:
            assert len(k_resp) == 32
            self._k_resp_dev = torch.from_numpy(np.frombuffer(k_resp, dtype=np.int32).copy()).to(dev)
        lane_lib()
        merkle_lib()

    @property
    def bytes_read(self) -> int:
        return self.nlanes * self.S * c3.READS_PER_ROUND * c3.CHUNK_BYTES

    @property
    def ck_bytes(self) -> int:
        return self.nlanes * self.nck * 16

    def run_kernel(self, eff_nonce: bytes, mode: int = 1) -> None:
        assert len(eff_nonce) == 32
        nw = (ct.c_uint32 * 8).from_buffer_copy(eff_nonce)
        _check(
            lane_lib().launch_lane_v3(
                self.pt.data_ptr(), self.npages, self.G, self.nlanes, self.S, self.C,
                ct.byref(nw),
                self.ks_buf.data_ptr(), self.x0_buf.data_ptr(),
                self.qcnt.data_ptr(), self.ck.data_ptr(), self.sink.data_ptr(),
                int(mode), _stream(),
            ),
            "launch_lane_v3",
        )

    def response_root(self) -> bytes:
        k_ptr = self._k_resp_dev.data_ptr() if self._k_resp_dev is not None else 0
        _check(
            merkle_lib().launch_merkle_root_v3(
                self.ck.data_ptr(), self.ck_bytes, k_ptr,
                self._sa.data_ptr(), self._sb.data_ptr(), self._root.data_ptr(), _stream(),
            ),
            "launch_merkle_root_v3(ck)",
        )
        return self._root.cpu().numpy().view(np.uint8).tobytes()

    def answer(self, eff_nonce: bytes) -> bytes:
        self.run_kernel(eff_nonce, mode=1)
        return self.response_root()
