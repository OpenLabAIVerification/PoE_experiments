"""Private per-row record scratch for the live FP8 layout. Build without importing vLLM."""
import ctypes as ct
from functools import cache
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import torch

import b3k
import paths

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "staged.cu"
FLAGS = ["-O3", "-arch=sm_90", "-lineinfo", "-std=c++17", "--shared", "-Xcompiler=-fPIC"]


def source(double_buffer=False):
    """Reuse the compression, chunk, tree and gate functions of the measured baseline."""
    s = b3k.SRC.replace("@ROUNDS@", b3k._rounds_src())
    common = s[:s.index("#define RT 288")]
    common = common.replace("#include <torch/extension.h>", "").replace("#include <ATen/cuda/CUDAContext.h>", "")
    gate = s[s.index("__global__ void gate_kernel"):s.index("void gate(int64_t")]
    return ("#define B3K_DB 1\n" if double_buffer else "") + common + gate + SOURCE.read_text()


@cache
def library(double_buffer=False):
    src = source(double_buffer)
    version = subprocess.check_output(["nvcc", "--version"])
    digest = hashlib.sha256(version + repr(FLAGS).encode() + src.encode()).hexdigest()
    folder = Path(paths.build_dir("stage_records"))
    output = folder / (digest[:20] + ".so")
    if not output.exists():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / "stage.cu"
            path.write_text(src)
            so = path.with_suffix(".so")
            subprocess.run(["nvcc", *FLAGS, str(path), "-o", str(so)], check=True)
            os.replace(so, output)
    lib = ct.CDLL(str(output))
    i, u, p = ct.c_int, ct.c_uint64, ct.c_void_p
    lib.staged_launch.argtypes = [p, u, p, u] + [p]*9 + [i]*4 + [p]
    lib.staged_publish.argtypes = [i, i] + [p]*6
    lib.staged_launch.restype = lib.staged_publish.restype = i
    return lib, digest


def _digest_rows(x, n):
    return x.is_cuda and x.is_contiguous() and x.dtype == torch.int32 and x.shape == (n, 8)


class Staged:
    """Stage rows privately on one stream. Publish after the last gate and any metadata reset.

    Same trusted inputs as Image.records, with KV laid out as [64, nslots, 2048].
    Keeping all stock outputs requires 32 additional bytes per row for hiddig.
    """
    def __init__(self, double_buffer=False):
        self.lib, self.digest = library(double_buffer)

    def stage(self, kv_ptr, layer_bytes, hidden, tok, pos, slots, req, key, rec, hiddig, kvd, ctl_ptr,
              chunk=1584, final_gate=True, gate_base=None):
        """gate_base=None uses the commit park word. Nonnegative bases number the gates in the lab."""
        n = len(slots)
        if not n:
            return
        if not (0 < chunk < 2**30 and n < 2**28 and layer_bytes % 2048 == 0 and kv_ptr and kv_ptr % 16 == 0):
            raise ValueError("invalid shape or chunk size")
        if not (hidden.is_cuda and hidden.dtype == torch.bfloat16 and hidden.shape == (n, 5120)
                and hidden.stride(1) == 1 and hidden.stride(0) in (0, 5120) and hidden.data_ptr() % 16 == 0):
            raise ValueError("invalid hidden layout")
        if any(not (x.is_cuda and x.is_contiguous() and x.shape == (n,) and x.dtype == dtype)
               for x, dtype in ((tok, torch.int32), (pos, torch.int64), (slots, torch.int64), (req, torch.int32))):
            raise ValueError("invalid headers")
        if not (key.is_cuda and key.is_contiguous() and key.nbytes == 32
                and _digest_rows(rec, n) and _digest_rows(hiddig, n) and _digest_rows(kvd, n)):
            raise ValueError("invalid key or scratch")
        if gate_base is not None and not 0 <= gate_base < 2**31 - 1 - n:
            raise ValueError("invalid gate base")
        rc = self.lib.staged_launch(kv_ptr, layer_bytes, hidden.data_ptr(), 2*hidden.stride(0),
                                    tok.data_ptr(), pos.data_ptr(), slots.data_ptr(), req.data_ptr(),
                                    key.data_ptr(), rec.data_ptr(), hiddig.data_ptr(), kvd.data_ptr(), ctl_ptr, n, chunk,
                                    int(final_gate), -1 if gate_base is None else gate_base,
                                    torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"stage_rows launch status {rc}")

    def publish(self, slots, rec, hiddig, ledger, hid):
        n = len(slots)
        if not n:
            return
        if not (slots.is_cuda and slots.is_contiguous() and slots.shape == (n,) and slots.dtype == torch.int64
                and _digest_rows(rec,n) and _digest_rows(hiddig,n) and _digest_rows(ledger,len(ledger))
                and _digest_rows(hid,len(ledger))
                and all(x.data_ptr() % 16 == 0 for x in (rec,hiddig,ledger,hid))):
            raise ValueError("invalid destination or scratch")
        rc = self.lib.staged_publish(n, len(ledger), slots.data_ptr(), rec.data_ptr(), hiddig.data_ptr(),
                                     ledger.data_ptr(), hid.data_ptr(), torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"publish_rows launch status {rc}")
