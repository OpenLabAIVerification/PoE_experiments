"""Fill released FLASH_ATTN pages directly from a pinned, random CPU corpus."""

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
import weakref
from pathlib import Path

import blake3
import torch

from .kvfill import BYTES_PER_BLOCK, _physical
from .kvhash import _buffer

_SRC = Path(__file__).resolve().with_suffix(".cu")
_BUILD = _SRC.parents[2] / "build" / "hostfill"
_CTA_PER_BLOCK = 144


def _allocate(count):
    tensor = torch.empty((count, 36, 65536), device="cpu", dtype=torch.uint8, pin_memory=True)
    if not tensor.is_pinned():
        raise RuntimeError("HostCorpus requires CUDA-pinned host memory")
    return tensor


def _read_random(source, dest):
    """Fill a byte view directly, handling short reads without a second copy."""
    pos = 0
    while pos < len(dest):
        n = source.readinto(dest[pos : pos + (8 << 20)])
        if n is None or n <= 0:
            raise OSError("incomplete read from the OS random source")
        pos += n


class HostCorpus:
    """One fresh corpus in [physical block, layer, 65536 raw bytes] order.

    The digest identifies this in-memory run. It cannot regenerate the corpus.
    Keep the object alive for as long as CPU verification needs its bytes.
    """

    def __init__(self, block_count: int, *, source_path=None):
        if (
            type(block_count) is not int
            or not 1 <= block_count <= ((1 << 63) - 1) // BYTES_PER_BLOCK
        ):
            raise ValueError("invalid physical block count")
        self._block_count = block_count
        self._data = _allocate(block_count)
        self._ptr = self._data.data_ptr()
        self._check()
        raw = memoryview(self._data.numpy()).cast("B")
        if source_path is not None and Path(source_path).stat().st_size != len(raw):
            raise ValueError("private reference file size mismatch")
        with open(source_path or "/dev/urandom", "rb", buffering=0) as source:
            _read_random(source, raw)
        self._digest = blake3.blake3(raw).hexdigest()

    def save_private(self, path):
        """Keep a local CPU reference for the fresh-process audit, never the public log."""
        self._check()
        with Path(path).open("xb") as file:
            file.write(memoryview(self._data.numpy()).cast("B"))

    @property
    def block_count(self):
        return self._block_count

    @property
    def digest(self):
        return self._digest

    def _check(self):
        data = self._data
        if (
            data.device.type != "cpu"
            or data.dtype != torch.uint8
            or data.shape != (self._block_count, 36, 65536)
            or not data.is_contiguous()
            or data.storage_offset() != 0
            or data.untyped_storage().nbytes() != self._block_count * BYTES_PER_BLOCK
            or not self._ptr
            or self._ptr % 16
            or data.data_ptr() != self._ptr
        ):
            raise RuntimeError("host corpus storage changed or has an invalid layout")

    def reference_block(self, block: int) -> bytes:
        """Return one complete block in physical byte order."""
        if type(block) is not int or not 0 <= block < self._block_count:
            raise IndexError("invalid physical block")
        self._check()
        return self._data[block].numpy().tobytes()

    def reference_slot(self, slot: int) -> bytes:
        """Return raw bytes in KVHasher order [layer, K/V, head, dim]."""
        if type(slot) is not int or not 0 <= slot < self._block_count * 16:
            raise IndexError("invalid physical slot")
        self._check()
        block, offset = divmod(slot, 16)
        raw = self._data[block, :, offset * 4096 : (offset + 1) * 4096]
        words = raw.view(torch.int16).view(36, 8, 2, 128)
        return words.transpose(1, 2).contiguous().numpy().tobytes()


@functools.cache
def build(sm: int = 90) -> Path:
    """Build the kernel without initializing CUDA or requiring a visible device."""
    if type(sm) is not int or sm <= 0:
        raise ValueError("sm must be a positive integer")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("nvcc is required to build hostfill")
    args = [nvcc, "-O3", "-std=c++17", "-shared", "-Xcompiler=-fPIC", f"-arch=sm_{sm}"]
    digest = hashlib.sha256(repr(args).encode())
    digest.update(subprocess.check_output([nvcc, "--version"]))
    digest.update(_SRC.read_bytes())
    _BUILD.mkdir(parents=True, exist_ok=True)
    libpath = _BUILD / f"hostfill_sm{sm}_{digest.hexdigest()[:16]}.so"
    if not libpath.exists():
        with tempfile.TemporaryDirectory(dir=_BUILD) as directory:
            tmp = Path(directory) / "hostfill.so"
            subprocess.run(
                [*args, "-o", str(tmp), str(_SRC)],
                check=True,
                env={**os.environ, "TMPDIR": directory},
            )
            tmp.replace(libpath)
    return libpath


@functools.cache
def _library(sm):
    lib = ctypes.CDLL(str(build(sm)))
    ptr = ctypes.c_void_p
    lib.hostfill_map.argtypes = [ptr, ctypes.POINTER(ptr)]
    lib.hostfill_map.restype = ctypes.c_char_p
    lib.hostfill_run.argtypes = [ptr, ctypes.c_uint64, ptr, ctypes.c_uint32, ptr, ptr, ptr]
    lib.hostfill_run.restype = ctypes.c_char_p
    return lib


def _drain(streams, *_keepalive):
    # The host allocation is accessed via a raw pointer. PyTorch's pinned
    # allocator is unaware of these reads and could otherwise reuse it early.
    for stream in streams.values():
        stream.synchronize()


class HostFiller:
    """Copy distinct whole blocks from a pinned CPU corpus on the current stream.

    Keep the filler alive through the last replay of any graph holding its
    addresses. Close it only after those replays have completed.
    """

    def __init__(self, layers, corpus: HostCorpus):
        if not isinstance(corpus, HostCorpus):
            raise TypeError("expected a HostCorpus")
        layers = tuple(layers)
        if not layers or not isinstance(layers[0], torch.Tensor) or not layers[0].is_cuda:
            raise ValueError("expected CUDA layer views")
        self.device = layers[0].device
        bases, self._capacity = _physical(layers, self.device)
        if self._capacity != corpus.block_count:
            raise ValueError("host corpus and GPU pool must have the same number of blocks")
        corpus._check()
        if not corpus._data.is_pinned():
            raise ValueError("host corpus must use pinned memory")
        self._corpus = corpus
        self._layers = tuple(t.detach() for t in layers)
        storage = {t.untyped_storage().data_ptr(): t.untyped_storage() for t in self._layers}
        self._storage = tuple((s, p, s.nbytes()) for p, s in storage.items())
        with torch.cuda.device(self.device):
            major, minor = torch.cuda.get_device_capability(self.device)
            lib = _library(10 * major + minor)
            mapped = ctypes.c_void_p()
            err = lib.hostfill_map(corpus._ptr, ctypes.byref(mapped))
            if err:
                raise RuntimeError(f"hostfill mapping failed: {err.decode()}")
            self._source = mapped.value
            self._limit = self._source + self._capacity * BYTES_PER_BLOCK
            if any(self._source < p + size and p < self._limit for _, p, size in self._storage):
                raise ValueError("mapped host corpus must not alias the GPU pool")
            self._run = lib.hostfill_run
            self._bases = torch.tensor(bases, device=self.device, dtype=torch.int64)
        self._streams = {}
        self._lock = threading.Lock()
        self._finalize = weakref.finalize(
            self, _drain, self._streams, corpus, self._layers, self._bases
        )

    @property
    def capacity(self):
        return self._capacity

    def close(self):
        """Wait for ordinary launches using the host allocation, then disable fills."""
        with self._lock:
            if self._finalize.alive:
                self._finalize()
                self._streams.clear()
                self._corpus = self._bases = None
                self._layers = self._storage = ()

    def fill(self, blocks: torch.Tensor, *, status: torch.Tensor | None = None) -> None:
        """Write selected distinct physical blocks. The caller owns these pages.

        Invalid indices skip their writes. Valid indices are still written.
        With a zeroed CUDA int32 scalar, status sticks at 1 on error and
        the call is asynchronous. Without it this raises IndexError on error.
        """
        with self._lock:
            if not self._finalize.alive:
                raise RuntimeError("HostFiller is closed")
            self._fill(blocks, status)

    def _fill(self, blocks, status):
        if not _buffer(blocks, self.device, torch.int64) or blocks.ndim != 1:
            raise ValueError("blocks must be a contiguous 1-D CUDA int64 tensor on the pool device")
        n = blocks.numel()
        if n > 0x7FFFFFFF // _CTA_PER_BLOCK:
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
        self._corpus._check()
        table = self._bases.data_ptr()
        if table <= flag < table + 36 * 8 or (start < table + 36 * 8 and table < end):
            raise ValueError("blocks and status must not alias the layer address table")
        if self._source <= flag < self._limit or (start < self._limit and self._source < end):
            raise ValueError("blocks and status must not alias the host corpus")
        for storage, p, size in self._storage:
            if storage.data_ptr() != p or storage.nbytes() != size:
                raise RuntimeError("KV storage changed after HostFiller initialization")
            if p <= flag < p + size or (start < p + size and p < end):
                raise ValueError("blocks and status must not alias the KV pool")
        blocks.record_stream(stream)
        status.record_stream(stream)
        self._streams[stream.cuda_stream] = stream
        err = self._run(
            self._bases.data_ptr(), self._capacity, start, n, self._source, flag, stream.cuda_stream
        )
        if err:
            raise RuntimeError(f"hostfill CUDA launch failed: {err.decode()}")
        if strict and status.item():
            raise IndexError(f"physical KV block must lie in [0, {self._capacity})")
