"""Standalone bf512 deterministic filler & public Merkle root F (zero V2 imports)."""
from __future__ import annotations

import ctypes as ct
import struct
from functools import cache
from pathlib import Path

import blake3
import torch

from . import lane_v3 as l3

DOMAIN = b"PoE/accounting-filler/bf512/v1\0"
BLOCK = 32768  # 512 cells x 64 B per bf512 butterfly block
BF_L = 9
BF_T = 1 << BF_L  # 512

KERNELS_DIR = Path(__file__).resolve().parent.parent / "kernels"


@cache
def bf512_lib() -> ct.CDLL:
    lib = l3._compile_cu(KERNELS_DIR / "bf512_v3.cu", "bf512_v3")
    p, u32 = ct.c_void_p, ct.c_uint32
    lib.launch_bf512_linear.argtypes = [p, u32, u32, p, p]
    lib.launch_bf512_linear.restype = ct.c_int
    lib.launch_bf512_kv_slots.argtypes = [p, p, u32, u32, u32, u32, p, p]
    lib.launch_bf512_kv_slots.restype = ct.c_int
    return lib


def region_key(seed: bytes, kind: str) -> bytes:
    assert len(seed) == 32 and kind in ("pad", "kv")
    return blake3.blake3(DOMAIN + kind.encode(), key=seed).digest()


def fill_pad_gpu(buf: torch.Tensor, seed: bytes, first_block: int = 0) -> None:
    """Fill contiguous pad GPU buffer (multiple of 32 KiB) with deterministic bf512 filler."""
    assert buf.is_cuda and buf.is_contiguous() and buf.nbytes % BLOCK == 0 and len(seed) == 32
    nblocks = buf.nbytes // BLOCK
    key = (ct.c_uint32 * 8).from_buffer_copy(region_key(seed, "pad"))
    rc = bf512_lib().launch_bf512_linear(buf.data_ptr(), first_block, nblocks, ct.byref(key), l3._stream())
    if rc:
        raise RuntimeError(f"launch_bf512_linear failed ({rc})")


def fill_kv_gpu(kv: torch.Tensor, seed: bytes, slot_bytes: int = 2048, L: int = 64) -> None:
    """Fill layer-major KV pool [L, nslots, slot_bytes] with deterministic bf512 filler."""
    assert kv.is_cuda and kv.is_contiguous() and len(seed) == 32
    assert (L * slot_bytes) % BLOCK == 0 and kv.nbytes % (L * slot_bytes) == 0
    nslots = kv.nbytes // (L * slot_bytes)
    ids = torch.arange(nslots, dtype=torch.int32, device=kv.device)
    reset_kv_slots_gpu(kv, ids, seed, nslots=nslots, slot_bytes=slot_bytes, L=L)


def reset_kv_slots_gpu(
    kv: torch.Tensor,
    slots_i32: torch.Tensor,
    seed: bytes,
    nslots: int,
    slot_bytes: int = 2048,
    L: int = 64,
) -> None:
    """Reset listed KV slots back to deterministic bf512 filler."""
    if slots_i32.numel() == 0:
        return
    assert kv.is_cuda and slots_i32.is_cuda and slots_i32.is_contiguous() and len(seed) == 32
    key = (ct.c_uint32 * 8).from_buffer_copy(region_key(seed, "kv"))
    rc = bf512_lib().launch_bf512_kv_slots(
        kv.data_ptr(), slots_i32.data_ptr(), int(slots_i32.numel()),
        int(nslots), int(L), int(slot_bytes), ct.byref(key), l3._stream(),
    )
    if rc:
        raise RuntimeError(f"launch_bf512_kv_slots failed ({rc})")


def public_filler_root_gpu(buf: torch.Tensor, slice_chunks: int = 1 << 18) -> bytes:
    """Compute public unkeyed v3 Merkle root F over a GPU filler buffer (~12 MiB scratch even for 48 GiB)."""
    return l3.gpu_merkle_root_streaming(buf, leaf_key=None, slice_chunks=slice_chunks)


def bf512_block_cpu(key: bytes, start_cell: int) -> bytes:
    """Exact CPU oracle for one 32-KiB (512-cell x 64-B) bf512 butterfly block starting at `start_cell`."""
    def h(m: bytes, counter: int = 0) -> bytes:
        return blake3.blake3(m, key=key).digest(length=64, seek=counter * 64)

    x = [h(struct.pack("<I", start_cell + i)) for i in range(BF_T)]
    for stage in range(BF_L):
        bit = 1 << stage
        y = []
        for i in range(BF_T):
            sl = slice(32, 64) if (i & bit) else slice(0, 32)
            msg = x[i & ~bit][sl] + x[i | bit][sl]
            y.append(h(msg, ((stage + 1) << 32) + start_cell + i))
        x = y
    return b"".join(x)


def filler_chunk_cpu(seed: bytes, region: str, chunk_idx: int, slot_bytes: int = 2048, L: int = 64, nslots: int = 0) -> bytes:
    """Exact CPU oracle for 1-KiB chunk `chunk_idx` of bf512 filler in `pad` or layer-major `kv`."""
    key = region_key(seed, region)
    if region == "pad":
        blk_idx = chunk_idx // 32
        off_in_blk = (chunk_idx % 32) * 1024
        raw = bf512_block_cpu(key, blk_idx * BF_T)
        return raw[off_in_blk:off_in_blk + 1024]
    elif region == "kv":
        assert nslots > 0 and (L * slot_bytes) % BLOCK == 0 and slot_bytes % 1024 == 0
        cpl = slot_bytes // 1024
        chunks_per_layer = nslots * cpl
        layer = chunk_idx // chunks_per_layer
        rem = chunk_idx % chunks_per_layer
        slot = rem // cpl
        sub = rem % cpl
        cells_per_layer = slot_bytes // 64
        cells_per_slot = L * cells_per_layer
        local_cell = layer * cells_per_layer + sub * 16
        blk_in_slot = local_cell // BF_T
        off_in_blk = (local_cell % BF_T) * 64
        raw = bf512_block_cpu(key, slot * cells_per_slot + blk_in_slot * BF_T)
        return raw[off_in_blk:off_in_blk + 1024]
    else:
        raise ValueError(f"unknown filler region: {region}")
