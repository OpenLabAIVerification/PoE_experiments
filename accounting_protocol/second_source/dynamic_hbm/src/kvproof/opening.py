"""Selective openings of a step's actual BLAKE3 update, on the replay path.

A proof consists solely of 32-byte chaining values. The verifier derives the
row indices from the anchored trace and supplies its own recomputed bytes.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import hmac
import os
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

_SRC = Path(__file__).resolve().parent
_BUILD = _SRC.parents[1] / "build" / "opening"
ROW = 147456
CV_PER_ROW = 9
_LIMIT = (2**32 - 1) // 144


@cache
def _native(sm=None):
    if sys.byteorder != "little":
        raise RuntimeError("little-endian host required")
    if sm:
        cmd = ["nvcc", "-O3", "-shared", "-std=c++17", "-Xcompiler=-fPIC", f"-arch=sm_{sm}"]
        src = _SRC / "opening.cu"
    else:
        cmd = ["g++", "-O3", "-shared", "-std=c++17", "-fPIC"]
        src = _SRC / "opening.cpp"
    key = hashlib.sha256(repr(cmd).encode())
    key.update(src.read_bytes())
    key.update((_SRC / "kvhash_core.h").read_bytes())
    key.update(subprocess.check_output([cmd[0], "--version"]))
    _BUILD.mkdir(parents=True, exist_ok=True)
    libpath = _BUILD / f"opening-{sm or 'cpu'}-{key.hexdigest()[:16]}.so"
    if not libpath.exists():
        with tempfile.TemporaryDirectory(dir=_BUILD) as d:
            tmp = Path(d) / "build.so"
            subprocess.run(
                [*cmd, str(src), "-o", str(tmp)], check=True, env={**os.environ, "TMPDIR": d}
            )
            tmp.replace(libpath)
    lib = ct.CDLL(str(libpath))
    ptr, ui = ct.c_void_p, ct.c_uint32
    if sm:
        lib.groups_cuda.argtypes = [ptr, ct.c_uint64, ptr, ui, ptr, ptr, ptr, ptr]
        lib.groups_cuda.restype = ct.c_char_p
    else:
        lib.groups_cpu.argtypes = [ptr, ptr, ui, ptr]
        lib.groups_cpu.restype = None
        lib.pack_index.argtypes = [ptr, ui, ptr, ui, ptr]
        lib.pack_index.restype = ct.c_int64
        lib.walk_tree.argtypes = [ptr, ui, ptr, ui, ptr, ptr, ptr, ui, ptr, ui]
        lib.walk_tree.restype = ct.c_int64
    return lib


def _check(key, count):
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("expected 32-byte key")
    if type(count) is not int or count < 1 or count > _LIMIT:
        raise ValueError("invalid row count")


def cpu_groups(key: bytes, raw: bytes) -> bytes:
    count = len(raw) // ROW
    _check(key, count)
    if not isinstance(raw, bytes) or len(raw) != count * ROW:
        raise ValueError("expected complete KV rows")
    out = ct.create_string_buffer(count * CV_PER_ROW * 32)
    _native().groups_cpu(key, raw, count, out)
    return out.raw


def _indices(count, positions):
    if not 1 <= len(positions) <= count or any(
        type(i) is not int or not 0 <= i < count for i in positions
    ):
        raise ValueError("invalid row indices")
    if any(a >= b for a, b in zip(positions, positions[1:], strict=False)):
        raise ValueError("positions must be strictly increasing")
    return (ct.c_uint32 * len(positions))(*positions)


# Cumulative maximal aligned subtree counts for 0..7 rows. The eighth
# row ends on an aligned group of eight and the pattern repeats.
_PREFIX = (0, 2, 6, 10, 13, 16, 20, 24)
INDEX_FORMAT = "aligned-row-cvs-v1"


def index_bytes(count: int) -> int:
    if type(count) is not int or not 0 <= count <= _LIMIT:
        raise ValueError("invalid row count")
    return 32 * (26 * (count // 8) + _PREFIX[count % 8])


def pack_index(key: bytes, groups: bytes) -> bytes:
    """Reference compression from nine chaining values per token."""
    count = len(groups) // (32 * CV_PER_ROW)
    _check(key, count)
    if not isinstance(groups, bytes) or len(groups) != 32 * count * CV_PER_ROW:
        raise ValueError("expected complete rows of chaining values")
    size = index_bytes(count)
    out = ct.create_string_buffer(size)
    if 32 * _native().pack_index(key, count, groups, size // 32, out) != size:
        raise RuntimeError("row index capacity mismatch")
    return out.raw


def prove(key: bytes, groups: bytes, positions: list[int]) -> tuple[bytes, bytes]:
    """Recover a root and proof using nine temporary groups per replayed row."""
    count = len(groups) // (32 * CV_PER_ROW)
    return _prove(key, count, groups, positions, False)


def prove_indexed(
    key: bytes, count: int, index: bytes, positions: list[int]
) -> tuple[bytes, bytes]:
    """Open whole rows from the index generated during the original serving run."""
    return _prove(key, count, index, positions, True)


def _prove(key, count, groups, positions, indexed):
    _check(key, count)
    size = index_bytes(count) if indexed else 32 * count * CV_PER_ROW
    if not isinstance(groups, bytes) or len(groups) != size:
        raise ValueError("incorrect chaining value count")
    ids = _indices(count, positions)
    # A missing subtree contains at least one group. Each requested range
    # also needs at most two boundaries per tree level.
    bound = min(count * CV_PER_ROW, 2 * len(positions) * (count * CV_PER_ROW).bit_length())
    result = ct.create_string_buffer(32)
    siblings = ct.create_string_buffer(32 * bound)
    used = _native().walk_tree(
        key,
        count,
        ids,
        len(ids),
        groups,
        None,
        siblings,
        bound,
        result,
        size // 32 if indexed else 0,
    )
    if not 0 <= used <= bound:
        raise RuntimeError("invalid group tree")
    return result.raw, siblings.raw[: 32 * used]


def verify(
    root: bytes, key: bytes, count: int, positions: list[int], reconstructed: bytes, siblings: bytes
) -> bool:
    _check(key, count)
    ids = _indices(count, positions)
    if not isinstance(root, bytes) or len(root) != 32:
        raise ValueError("invalid expected root")
    if not isinstance(reconstructed, bytes) or len(reconstructed) != len(ids) * ROW:
        raise ValueError("expected one reconstructed row per selected position")
    if (
        not isinstance(siblings, bytes)
        or len(siblings) % 32
        or len(siblings) > count * CV_PER_ROW * 32
    ):
        raise ValueError("invalid sibling list")
    result = ct.create_string_buffer(32)
    used = _native().walk_tree(
        key, count, ids, len(ids), reconstructed, siblings, None, len(siblings) // 32, result, 0
    )
    return used >= 0 and hmac.compare_digest(root, result.raw)


class GroupExporter:
    """GPU replay helper. Supported on the aligned BF16 strided KV profile."""

    def __init__(self, layers, key):
        import torch

        from .kvhash import _layout

        _check(key, 1)
        self.layers = [layer.detach() for layer in layers]
        self.device = self.layers[0].device
        desc, self.capacity, aligned = _layout(self.layers, self.device)
        if not aligned:
            raise ValueError("aligned layers required for group export")
        self.storage = [
            (x.untyped_storage(), x.untyped_storage().data_ptr(), x.untyped_storage().nbytes())
            for x in self.layers
        ]
        major, minor = torch.cuda.get_device_capability(self.device)
        self.run = _native(10 * major + minor).groups_cuda
        self.views = torch.tensor(desc, device=self.device, dtype=torch.int64)
        self.key = torch.tensor(list(key), device=self.device, dtype=torch.uint8)
        self.stream = torch.cuda.current_stream(self.device)
        self.status = torch.zeros((), device=self.device, dtype=torch.int32)

    def export(self, slots):
        import torch

        from .kvhash import _buffer

        if (
            not _buffer(slots, self.device, torch.int64)
            or slots.ndim != 1
            or not 1 <= slots.numel() <= _LIMIT
        ):
            raise ValueError("expected a nonempty CUDA slot vector")
        if self.stream != torch.cuda.current_stream():
            raise ValueError("group export requires its creation stream")
        for storage, p, n in self.storage:
            if storage.data_ptr() != p or storage.nbytes() != n:
                raise RuntimeError("pool storage changed")
        out = self.key.new_empty((slots.numel(), CV_PER_ROW, 32))
        self.status.zero_()
        err = self.run(
            self.views.data_ptr(),
            self.capacity,
            slots.data_ptr(),
            slots.numel(),
            self.key.data_ptr(),
            out.data_ptr(),
            self.status.data_ptr(),
            self.stream.cuda_stream,
        )
        if err:
            raise RuntimeError(err.decode())
        payload = out.cpu().numpy().tobytes()
        if self.status.item():
            raise IndexError("invalid physical slot for group export")
        return payload
