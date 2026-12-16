"""Keyed BLAKE3 of selected Qwen3-4B BF16 KV rows on the current CUDA stream.

One physical slot is block * 16 + offset. Bytes are ordered by input slot,
layer, K then V, KV head and head dimension. The digest covers only those
bytes. Protocol metadata, including the slot IDs, must be bound separately.
"""

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import blake3
import torch

from .opening import index_bytes

_SRC = Path(__file__).resolve().parent
_BUILD = _SRC.parents[1] / "build" / "kvhash"
_SHAPE = (16, 2, 8, 128)
_LAYERS = 36
_LEAVES = 128
_PARENTS = 512
_CHUNKS = _LAYERS * 4
BYTES_PER_TOKEN = _CHUNKS * 1024


@functools.cache
def build(sm: int = 90) -> Path:
    """Compile the CUDA shared library. Does not require a visible GPU."""
    if type(sm) is not int or sm <= 0:
        raise ValueError("sm must be a positive integer")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("nvcc is required to build kvhash")
    args = [nvcc, "-O3", "-std=c++17", "-shared", "-Xcompiler=-fPIC", f"-arch=sm_{sm}"]
    source = _SRC / "kvhash.cu"
    digest = hashlib.sha256(repr(args).encode())
    digest.update(subprocess.check_output([nvcc, "--version"]))
    for path in [source, _SRC / "kvhash_core.h"]:
        digest.update(path.read_bytes())
    _BUILD.mkdir(parents=True, exist_ok=True)
    libpath = _BUILD / f"kvhash_sm{sm}_{digest.hexdigest()[:16]}.so"
    if not libpath.exists():
        # A concurrent worker always sees either nothing or a complete library.
        with tempfile.TemporaryDirectory(dir=_BUILD) as directory:
            tmp = Path(directory) / "kvhash.so"
            subprocess.run(
                [*args, "-o", str(tmp), str(source)],
                check=True,
                env={**os.environ, "TMPDIR": directory},
            )
            tmp.replace(libpath)
    return libpath


@functools.cache
def _launch(sm):
    run = ctypes.CDLL(str(build(sm))).kvhash_run
    ptr = ctypes.c_void_p
    run.argtypes = [
        ptr,
        ctypes.c_uint64,
        ptr,
        ctypes.c_uint32,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ctypes.c_int,
        ctypes.c_int,
    ]
    run.restype = ctypes.c_char_p
    return run


def _layout(layers, device):
    """Validate the entire address range before exporting raw tensor pointers."""
    if len(layers) != _LAYERS:
        raise ValueError(f"expected {_LAYERS} layer views")
    if sys.byteorder != "little":
        raise RuntimeError("kvhash requires a little-endian host")
    rows = []
    capacity = None
    vectorized = True
    for layer in layers:
        if (
            not isinstance(layer, torch.Tensor)
            or layer.device != device
            or layer.layout != torch.strided
            or layer.dtype != torch.bfloat16
            or layer.is_neg()
            or layer.is_conj()
        ):
            raise ValueError(f"expected ordinary strided BF16 layer views on {device}")
        if (
            layer.ndim != 5
            or layer.shape[1:] != _SHAPE
            or layer.shape[0] <= 0
            or (capacity is not None and capacity != layer.shape[0] * 16)
        ):
            raise ValueError("expected same-sized [blocks, 16, 2, 8, 128] layer views")
        capacity = layer.shape[0] * 16
        strides = layer.stride()
        highest = layer.storage_offset() + sum(
            (n - 1) * s for n, s in zip(layer.shape, strides, strict=True)
        )
        if (
            min(strides) < 0
            or (highest + 1) * 2 > layer.untyped_storage().nbytes()
            or capacity >= 1 << 63
            or not layer.data_ptr()
            or layer.data_ptr() % 2
        ):
            raise ValueError("invalid KV layer storage or strides")
        vectorized &= (
            layer.data_ptr() % 16 == 0
            and strides[-1] == 1
            and all(s % 8 == 0 for s in strides[:-1])
        )
        rows.append((layer.data_ptr(), *strides))
    return rows, capacity, vectorized


def _buffer(t, device, dtype):
    return (
        isinstance(t, torch.Tensor)
        and t.device == device
        and t.dtype == dtype
        and t.layout == torch.strided
        and t.is_contiguous()
        and not t.is_neg()
        and (t.storage_offset() + t.numel()) * t.element_size() <= t.untyped_storage().nbytes()
        and (t.numel() == 0 or (t.data_ptr() and t.data_ptr() % t.element_size() == 0))
    )


class KVHasher:
    """Hold references to a single GPU's KV pool and read its live contents.

    The caller orders writes before the hash and prevents concurrent rewrites
    or storage resizing during the hash. Duplicate slots are hashed in order.
    Use the separate scheduler trace to reject duplicate writes.
    """

    def __init__(self, layers, key: bytes, max_tokens: int):
        if not isinstance(key, bytes) or len(key) != 32:
            raise ValueError("key must be exactly 32 bytes")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 0xFFFFFFFF // _CHUNKS:
            raise ValueError("max_tokens is outside the 32-bit chunk range")
        layers = tuple(layers)
        if not layers or not isinstance(layers[0], torch.Tensor) or not layers[0].is_cuda:
            raise ValueError("expected CUDA layer views")
        self.device = layers[0].device
        self.max_tokens = max_tokens
        rows, self.capacity, self.vectorized = _layout(layers, self.device)
        self._layers = tuple(t.detach() for t in layers)
        # Keep storage alive. A later resize_ of an alias can invalidate a
        # cached pointer even though this class never changes its own views.
        storage = {t.untyped_storage().data_ptr(): t.untyped_storage() for t in self._layers}
        self._storage = tuple((s, p, s.nbytes()) for p, s in storage.items())
        self._origin = torch.cuda.current_stream(self.device)
        major, minor = torch.cuda.get_device_capability(self.device)
        self._run = _launch(10 * major + minor)
        self._views = torch.tensor(rows, device=self.device, dtype=torch.int64)
        self._key = torch.tensor(list(key), device=self.device, dtype=torch.uint8)
        empty = blake3.blake3(key=key).digest()
        self._empty = torch.tensor(list(empty), device=self.device, dtype=torch.uint8)

    def digest(
        self,
        slots: torch.Tensor,
        *,
        status: torch.Tensor | None = None,
        device_key: torch.Tensor | None = None,
        with_index: bool = False,
    ) -> torch.Tensor:
        """Return CUDA uint8[32]. Invalid slots never dereference KV data.

        When with_index is true, the root is followed by aligned subtree
        hashes that allow opening any subset of whole token rows later.
        For a nonempty challenge, device_key can override the default key.
        By default this checks the device error flag and raises IndexError.
        To avoid a host sync, pass a separate zeroed CUDA int32 scalar as
        status. It sticks at 1 on error. Read it once after the batch, and
        discard all affected digests if nonzero.
        """
        if not _buffer(slots, self.device, torch.int64) or slots.ndim != 1:
            raise ValueError("slots must be a contiguous 1-D CUDA int64 tensor on the pool device")
        if type(with_index) is not bool:
            raise ValueError("with_index must be boolean")
        n = slots.numel()
        if n > self.max_tokens:
            raise ValueError("slot count exceeds max_tokens")
        strict = status is None
        if not strict and (not _buffer(status, self.device, torch.int32) or status.numel() != 1):
            raise ValueError("status must be one CUDA int32 on the pool device")
        key = self._key if device_key is None else device_key
        if not _buffer(key, self.device, torch.uint8) or key.shape != (32,) or key.data_ptr() % 4:
            raise ValueError("device key must be 32 aligned CUDA bytes")
        if not n:
            if device_key is not None:
                raise ValueError("empty challenges are unsupported")
            return self._empty.clone()
        stream = torch.cuda.current_stream()
        if stream.device != self.device:
            raise ValueError("the current CUDA device must match the KV pool")
        if strict:
            status = slots.new_zeros((), dtype=torch.int32)
        flag = status.data_ptr()
        if key.data_ptr() < flag + 4 and flag < key.data_ptr() + 32:
            raise ValueError("status must not alias the key")
        if slots.data_ptr() <= flag < slots.data_ptr() + 8 * n:
            raise ValueError("status must not alias slots")
        for storage, p, size in self._storage:
            if storage.data_ptr() != p or storage.nbytes() != size:
                raise RuntimeError("KV storage changed after KVHasher initialization")
            if p <= flag < p + size:
                raise ValueError("status must not alias the KV pool")
        if device_key is not None:
            device_key.record_stream(stream)
        slots.record_stream(stream)
        status.record_stream(stream)
        if stream != self._origin:
            for t in (*self._layers, self._views, self._key):
                t.record_stream(stream)

        groups = (n * _CHUNKS + _LEAVES - 1) // _LEAVES
        extra = (groups + _PARENTS - 1) // _PARENTS if groups > _PARENTS else 0
        scratch = self._key.new_empty((groups + extra, 32))
        out = self._key.new_empty(32 + index_bytes(n) if with_index else 32)
        err = self._run(
            self._views.data_ptr(),
            self.capacity,
            slots.data_ptr(),
            n,
            key.data_ptr(),
            scratch.data_ptr(),
            out.data_ptr(),
            flag,
            stream.cuda_stream,
            self.vectorized,
            with_index,
        )
        if err:
            raise RuntimeError(f"kvhash CUDA launch failed: {err.decode()}")
        if strict and status.item():
            raise IndexError(f"physical KV slot must lie in [0, {self.capacity})")
        return out
