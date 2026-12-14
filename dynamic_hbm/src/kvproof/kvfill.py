"""Regenerate position-bound padding for specified physical KV blocks."""

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import blake3
import numpy as np
import torch

from .kvhash import _buffer, _layout

_SRC = Path(__file__).resolve().parent
_BUILD = _SRC.parents[1] / "build" / "kvfill"
_STRIDES = (32768, 2048, 128, 256, 1)
BYTES_PER_BLOCK = 36 * 65536


def reference_slot(slot: int, key: bytes) -> bytes:
    """CPU reconstruction of one physical slot in KVHasher's canonical order.

    Seek directly to each of the 36 slot segments. No full block is built.
    """
    if type(slot) is not int or not 0 <= slot < (1 << 68):
        raise ValueError("slot must contain an unsigned 64-bit block ID and 4-bit offset")
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("key must be exactly 32 bytes")
    block, offset = divmod(slot, 16)
    xof = blake3.blake3(block.to_bytes(8, "little"), key=key)
    physical = b"".join(
        xof.digest(length=4096, seek=65536 * layer + 4096 * offset) for layer in range(36)
    )
    words = np.frombuffer(physical, dtype="<u2").reshape(36, 8, 2, 128)
    return words.transpose(0, 2, 1, 3).copy().tobytes()


@functools.cache
def build(sm: int | None = 90) -> Path:
    """Compile the CUDA kernel, or the host expansion test with sm=None."""
    if sm is not None and (type(sm) is not int or sm <= 0):
        raise ValueError("sm must be a positive integer or None")
    compiler = "nvcc" if sm else "c++"
    path = shutil.which(compiler)
    if not path:
        raise RuntimeError(f"{compiler} is required to build kvfill")
    args = [path, "-O3", "-std=c++17", "-shared"]
    args += ["-Xcompiler=-fPIC", f"-arch=sm_{sm}"] if sm else ["-fPIC", "-x", "c++"]
    source = _SRC / "kvfill.cu"
    digest = hashlib.sha256(repr(args).encode())
    digest.update(subprocess.check_output([path, "--version"]))
    for src in [source, _SRC / "kvhash_core.h"]:
        digest.update(src.read_bytes())
    _BUILD.mkdir(parents=True, exist_ok=True)
    libpath = _BUILD / f"kvfill_{sm or 'cpu'}_{digest.hexdigest()[:16]}.so"
    if not libpath.exists():
        with tempfile.TemporaryDirectory(dir=_BUILD) as directory:
            tmp = Path(directory) / "kvfill.so"
            subprocess.run(
                [*args, "-o", str(tmp), str(source)],
                check=True,
                env={**os.environ, "TMPDIR": directory},
            )
            tmp.replace(libpath)
    return libpath


@functools.cache
def _launch(sm):
    run = ctypes.CDLL(str(build(sm))).kvfill_run
    ptr = ctypes.c_void_p
    run.argtypes = [ptr, ctypes.c_uint64, ptr, ctypes.c_uint32, ptr, ptr, ptr]
    run.restype = ctypes.c_char_p
    return run


def _physical(layers, device):
    rows, slots, aligned = _layout(layers, device)
    if not aligned or any(row[1:] != _STRIDES for row in rows):
        raise ValueError(f"expected 16-byte aligned FLASH_ATTN layer views with strides {_STRIDES}")
    blocks = slots // 16
    bases = [row[0] for row in rows]
    ordered = sorted(bases)
    if any(a + blocks * 65536 > b for a, b in zip(ordered, ordered[1:], strict=False)):
        raise ValueError("KV layers must be disjoint")
    return bases, blocks


class KVFiller:
    """Overwrite distinct whole blocks of a Qwen3-4B BF16 FLASH_ATTN pool.

    Each block p receives blake3(p.to_bytes(8, 'little'), key=key).digest(
    length=2359296) in contiguous [layer, offset, head, K/V, dim] order.
    Use a dedicated padding key. The caller must guarantee exclusive ownership
    of the target blocks and prevent storage resizing while work is in flight.
    """

    def __init__(self, layers, key: bytes):
        if not isinstance(key, bytes) or len(key) != 32:
            raise ValueError("key must be exactly 32 bytes")
        layers = tuple(layers)
        if not layers or not isinstance(layers[0], torch.Tensor) or not layers[0].is_cuda:
            raise ValueError("expected CUDA layer views")
        self.device = layers[0].device
        bases, self._capacity = _physical(layers, self.device)
        self._layers = tuple(t.detach() for t in layers)
        storage = {t.untyped_storage().data_ptr(): t.untyped_storage() for t in self._layers}
        self._storage = tuple((s, p, s.nbytes()) for p, s in storage.items())
        self._origin = torch.cuda.current_stream(self.device)
        major, minor = torch.cuda.get_device_capability(self.device)
        self._run = _launch(10 * major + minor)
        self._bases = torch.tensor(bases, device=self.device, dtype=torch.int64)
        self._key = torch.tensor(list(key), device=self.device, dtype=torch.uint8)

    @property
    def capacity(self):
        return self._capacity

    def fill(self, blocks: torch.Tensor, *, status: torch.Tensor | None = None) -> None:
        """Write distinct blocks on the current stream. Empty input does nothing.

        Invalid indices skip their writes. Valid indices are still written.
        With a zeroed CUDA int32 scalar, status sticks at 1 on error and
        the call is asynchronous. Without it this raises IndexError on error.
        """
        if not _buffer(blocks, self.device, torch.int64) or blocks.ndim != 1:
            raise ValueError("blocks must be a contiguous 1-D CUDA int64 tensor on the pool device")
        n = blocks.numel()
        if n > 0x7FFFFFFF // 288:
            raise ValueError("too many blocks for a single launch")
        strict = status is None
        if not strict and (not _buffer(status, self.device, torch.int32) or status.numel() != 1):
            raise ValueError("status must be one CUDA int32 on the pool device")
        if not n:
            return
        stream = torch.cuda.current_stream()
        if stream.device != self.device:
            raise ValueError("the current CUDA device must match the KV pool")
        if strict:
            status = blocks.new_zeros((), dtype=torch.int32)
        flag = status.data_ptr()
        start = blocks.data_ptr()
        end = start + 8 * n
        if start <= flag < end:
            raise ValueError("status must not alias blocks")
        for storage, p, size in self._storage:
            if storage.data_ptr() != p or storage.nbytes() != size:
                raise RuntimeError("KV storage changed after KVFiller initialization")
            if p <= flag < p + size or (start < p + size and p < end):
                raise ValueError("blocks and status must not alias the KV pool")
        blocks.record_stream(stream)
        status.record_stream(stream)
        if stream != self._origin:
            for t in (*self._layers, self._bases, self._key):
                t.record_stream(stream)
        err = self._run(
            self._bases.data_ptr(),
            self._capacity,
            start,
            n,
            self._key.data_ptr(),
            flag,
            stream.cuda_stream,
        )
        if err:
            raise RuntimeError(f"kvfill CUDA launch failed: {err.decode()}")
        if strict and status.item():
            raise IndexError(f"physical KV block must lie in [0, {self._capacity})")
