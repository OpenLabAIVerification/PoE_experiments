"""Experimental, public-seed, addressable KV reset on the current CUDA stream."""
import ctypes as ct
import functools
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import blake3
import numpy as np
import torch

import b3k
import engine
import paths

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
S2W = REPO / "incompressible_encodings/demo/decoder/kernels/s2w.cu"
SLOTS = engine.BLOCKS * engine.BS
SLOT_BYTES = 64 * 2048
CELL = 64
# name -> (kernel code, L stages per pass, P passes, S2-64 on the leaves). L = 0: the plain keyed XOF.
GEOMETRY = {"xof": (0, 0, 1, False), "bf32": (1, 5, 1, False), "bf128": (2, 7, 1, False), "bf512": (3, 9, 1, False),
            "sbf32": (4, 5, 2, False), "sbf512": (5, 9, 2, False), "s2bf32": (6, 5, 1, True)}
METHODS = {k: v[0] for k, v in GEOMETRY.items()}
DOMAIN = b"PoE/KV-reset/v2\0"
assert (engine.LAYERS, engine.SLOT) == (64, 2048)


def counts(method):
    """Exact counts of the construction, per 64-byte cell (honest) and per 128-byte line rebuilt from the seed alone.

    Honest: one leaf compression and P*L node compressions per cell; with S2-64 leaves, 16 roots per cell.
    Cheater, one line (two cells that differ in bit 0): the passes before the last in full (T*(1 + (P-1)*L)
    compressions), then the last pass's cone, T + T/2 + ... + 2 = 2T - 2 nodes; roots for all T leaves."""
    _, L, P, sl = GEOMETRY[method]
    if not L:
        return dict(block_bytes=CELL, cells=1, compress_cell=1, roots_cell=0, compress_line=2, roots_line=0,
                    compress_block=1, roots_block=0)
    T = 1 << L
    return dict(block_bytes=T * CELL, cells=T, compress_cell=1 + P * L, roots_cell=16 if sl else 0,
                compress_line=T * (1 + (P - 1) * L) + 2 * T - 2, roots_line=16 * T if sl else 0,
                compress_block=T * (1 + P * L), roots_block=16 * T if sl else 0)


def commit(method, slots, setup_digest):
    """Commit first, before the independent public coin. Exclude filler digests."""
    if len(setup_digest) != 32 or not 1 <= slots <= SLOTS:
        raise ValueError("invalid setup")
    code, L, P, sl = GEOMETRY[method]
    geometry = struct.pack("<7I", code, L, P, int(sl), slots, engine.LAYERS, engine.SLOT)
    return blake3.blake3(DOMAIN + b"setup\0" + geometry + setup_digest).digest()


def derive(commitment, coin):
    """Public transcript hash. A binding and fresh coin are external assumptions."""
    if len(commitment) != 32 or len(coin) != 32:
        raise ValueError("expected 32-byte inputs")
    return blake3.blake3(DOMAIN + b"seed\0" + commitment + coin).digest()


def s2_source():
    """The exact S2-64 arithmetic of the decoder demo (mulmod, sigma_inv_exact, pi_fwd), spliced in unchanged."""
    text = S2W.read_text()
    return text[text.index("#define P64"):text.index("__device__ __forceinline__ u64 dec_exact")]


def sources():
    prefix = b3k.SRC.replace("@ROUNDS@", b3k._rounds_src())
    prefix = prefix[prefix.index("typedef unsigned long long"):prefix.index("void compress(")]
    prefix = prefix[:prefix.rindex("__device__")]
    return "#include <cuda_runtime.h>\n" + prefix + s2_source() + (HERE / "fill.cu").read_text()


@functools.cache
def library():
    src = sources()
    opts = ["-O3", "-arch=sm_90", "-lineinfo", "-std=c++17", "--shared", "-Xcompiler=-fPIC"]
    version = subprocess.check_output(["nvcc", "--version"])
    tag = hashlib.sha256(version + repr(opts).encode() + src.encode()).hexdigest()[:20]
    folder = Path(paths.build_dir("reset_lab"))
    output = folder / (tag + ".so")
    if not output.exists():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / "reset.cu"
            path.write_text(src)
            so = path.with_suffix(".so")
            subprocess.run(["nvcc", *opts, str(path), "-o", str(so)], check=True)
            os.replace(so, output)
    lib = ct.CDLL(str(output))
    i, p = ct.c_int, ct.c_void_p
    lib.run.argtypes = [i, i, p, p, ct.c_uint, ct.c_uint, p, p, p]
    lib.run.restype = i
    return lib


class Reset:
    """One fixed setup. The benchmark supplies prevalidated, unique slot lists."""

    def __init__(self, pool, method, seed):
        if (len(seed) != 32 or not pool.is_cuda or pool.dtype != torch.uint8 or not pool.is_contiguous()
                or pool.ndim != 3 or pool.shape[0] != 64 or pool.shape[2] != 2048
                or not 1 <= pool.shape[1] <= SLOTS or pool.data_ptr() % 16
                or pool.device.index != torch.cuda.current_device()):
            raise ValueError("expected a 32-byte seed and the live KV layout on this GPU")
        self.pool = pool
        self.slots = pool.shape[1]
        self.method = method
        self.code, self.level, self.passes, self.sloth = GEOMETRY[method]
        self.key = (ct.c_uint32 * 8).from_buffer_copy(seed)
        self.run = library().run

    def checkpoints(self):
        """The saved half-stage of the one-pass butterflies; None where it does not apply."""
        if not self.level or self.passes != 1:
            return None
        return self.pool.new_empty(self.pool.numel() // 2)

    def launch(self, op, ids, dst, aux=None, n=None, offset=0):
        """Raw kernel interface for trusted in-bounds device indices on the current stream."""
        n = ids.numel() - offset if n is None else n
        status = self.run(op, self.code, dst.data_ptr(), ids.data_ptr() + 4 * offset, n,
                          self.slots, ct.byref(self.key), aux.data_ptr() if aux is not None else None,
                          torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"CUDA reset kernel failed ({status})")

    def reset(self, rs):
        if len(rs):
            if (rs.ndim != 1 or rs.dtype != np.int32 or rs.min() < 0 or rs.max() >= self.slots
                    or np.any(rs[1:] <= rs[:-1])):
                raise ValueError("expected increasing int32 slots within the pool")
            self.launch(0, torch.from_numpy(rs).to(self.pool.device, non_blocking=True), self.pool)

    def setup(self, saved=None):
        ids = torch.arange(self.slots, dtype=torch.int32, device=self.pool.device)
        self.launch(0, ids, self.pool, saved)


if __name__ == "__main__":
    library()
