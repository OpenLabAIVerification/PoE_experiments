"""The verifier's filler generated on the GPU from a public 32-byte seed: `bf512` of reset_lab (SPEC §§3.2, 4, examples).

The bytes are fixed by the seed and the address, with no reset counter: a slot gets the same bytes at every reset.
- KV pool: reset_lab's kernel as measured (`reset_lab/fill.cu`, `run`, method bf512); a block is one slot across 16
  layers (32 KiB), 4 blocks per slot, so resets stay per slot.
- The pad and the output-digest array (`hid`): 32 KiB blocks of consecutive bytes, numbered by offset in the region
  (`seedfill.cu`). A reset of digest-array entries generates the blocks that cover them and writes only those entries.
Each region has its own key, keyed BLAKE3 of the domain and the region's kind under the seed.
"""
import ctypes as ct
import functools
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile

import blake3
import numpy as np
import torch

import engine as e
import paths

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("reset_lab_filler", HERE.parent / "reset_lab" / "filler.py")
lab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab)

METHOD = "bf512"
DOMAIN = b"PoE/accounting-filler/bf512/v1\0"
BLOCK = 32768                     # bytes per butterfly block (512 cells of 64 B)
ENTRY = 32                        # bytes per digest-array entry
PER_BLOCK = BLOCK // ENTRY        # 1,024 entries per block
REGIONS = ("kv", "hid", "pad")
SOURCES = [HERE.parent / "reset_lab" / "fill.cu", HERE / "seedfill.cu"]


def region_key(seed, kind):
    return blake3.blake3(DOMAIN + kind.encode(), key=seed).digest()


def record(seed, entries):
    """The public record's filler field: the construction, the seed and where the filler lies (no digests)."""
    if len(seed) != 32:
        raise ValueError("expected a 32-byte seed")
    regions = [{k: x[k] for k in ("kind", "idx", "lo", "hi")} for x in entries]
    if sorted(x["kind"] for x in regions) != sorted(REGIONS) or any(x["lo"] or x["hi"] % BLOCK for x in regions):
        raise ValueError("bf512 filler needs whole regions kv, hid and pad in 32 KiB blocks")
    return dict(method=METHOD, domain=DOMAIN.rstrip(b"\0").decode(), seed=seed, block_bytes=BLOCK,
                kv_block="one slot x 16 layers", other_blocks="32 KiB of consecutive bytes by offset",
                regions=regions)


@functools.cache
def library():
    src = lab.sources() + (HERE / "seedfill.cu").read_text()
    opts = ["-O3", "-arch=sm_90", "-lineinfo", "-std=c++17", "--shared", "-Xcompiler=-fPIC"]
    version = subprocess.check_output(["nvcc", "--version"])
    tag = hashlib.sha256(version + repr(opts).encode() + src.encode()).hexdigest()[:20]
    folder = Path(paths.build_dir("live_seedfill"))
    output = folder / (tag + ".so")
    if not output.exists():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / "seedfill.cu"
            path.write_text(src)
            so = path.with_suffix(".so")
            subprocess.run(["nvcc", *opts, str(path), "-o", str(so)], check=True)
            os.replace(so, output)
    lib = ct.CDLL(str(output))
    i, u, p = ct.c_int, ct.c_uint, ct.c_void_p
    lib.run.argtypes = [i, i, p, p, u, u, p, p, p]
    lib.run.restype = i
    lib.live_fill.argtypes = [i, p, p, u, u, p, p]
    lib.live_fill.restype = i
    return lib


def units(rs):
    """(block, lo, hi) per block that a run of consecutive slots touches, entries numbered from the region's start."""
    out = []
    for _, i, n in e.runs(rs):
        for b in range(i // PER_BLOCK, (i + n - 1) // PER_BLOCK + 1):
            out.append((b, max(i, b * PER_BLOCK), min(i + n, (b + 1) * PER_BLOCK)))
    return np.asarray(out, np.int32).reshape(-1, 3)


class SeedFiller:
    """Generates the filler of the KV pool, the digest array and the pad on the current CUDA stream.

    Slot lists go through pinned host buffers that are only rewritten once the previous copy has passed."""

    def __init__(self, kv, hid):
        """The slot-list buffers, allocated with the prover's other buffers before the pad is sized."""
        if (kv.dtype != torch.uint8 or kv.ndim != 3 or kv.shape[0] != e.LAYERS or kv.shape[2] != e.SLOT
                or hid.nbytes < kv.shape[1] * ENTRY):
            raise ValueError("expected the live KV layout and a 32-byte entry per slot")
        self.lib = library()
        self.code = lab.METHODS[METHOD]
        self.kv, self.hid, self.pad, self.keys = kv, hid, None, None
        self.slots = kv.shape[1]
        self.ids_host = torch.empty(self.slots, dtype=torch.int32, pin_memory=True)
        self.ids = torch.empty(self.slots, dtype=torch.int32, device=kv.device)
        n = hid.nbytes // ENTRY + hid.nbytes // BLOCK      # at most one unit per run and one per block crossed
        self.units_host = torch.empty((n, 3), dtype=torch.int32, pin_memory=True)
        self.units = torch.empty((n, 3), dtype=torch.int32, device=kv.device)
        self.copied = [torch.cuda.Event(), torch.cuda.Event()]

    def bind(self, seed, pad):
        """The session's seed (from the verifier, at setup) and the pad."""
        if len(seed) != 32:
            raise ValueError("expected a 32-byte seed")
        for x in (self.kv, self.hid, pad):
            if not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16 or x.nbytes % BLOCK:
                raise ValueError("filler regions must be whole 32 KiB blocks on this GPU")
        self.pad = pad
        self.keys = {k: (ct.c_uint32 * 8).from_buffer_copy(region_key(seed, k)) for k in REGIONS}
        return self

    def nbytes(self):
        """GPU bytes of the slot-list buffers (outside the layout)."""
        return self.ids.nbytes + self.units.nbytes

    def _upload(self, i, host, dev, arr):
        self.copied[i].synchronize()
        host.numpy()[:len(arr)] = arr
        dev[:len(arr)].copy_(host[:len(arr)], non_blocking=True)
        self.copied[i].record()

    def _check(self, rc):
        if rc:
            raise RuntimeError(f"filler kernel failed ({rc})")

    def _kv(self, n, offset=0):
        self._check(self.lib.run(0, self.code, self.kv.data_ptr(), self.ids.data_ptr() + 4*offset, n, self.slots,
                                 ct.byref(self.keys["kv"]), None, torch.cuda.current_stream().cuda_stream))

    def _linear(self, kind, x, first, n):
        self._check(self.lib.live_fill(1, x.data_ptr(), None, n, first, ct.byref(self.keys[kind]),
                                       torch.cuda.current_stream().cuda_stream))

    @staticmethod
    def _valid(rs, n):
        if rs.ndim != 1 or rs.dtype != np.int32 or rs[0] < 0 or rs[-1] >= n or np.any(rs[1:] <= rs[:-1]):
            raise ValueError("expected increasing int32 slots within the region")

    def reset(self, rs):
        """KV slots rs (increasing int32) back to filler, all 64 layers."""
        if len(rs):
            self._valid(rs, self.slots)
            self._upload(0, self.ids_host, self.ids, rs)
            self._kv(len(rs))

    def gated_reset(self, rs, width, gate):
        """Upload once and issue disjoint runs on the same stream. A gate names an exact prefix."""
        if len(rs):
            self._valid(rs, self.slots)
            self._upload(0, self.ids_host, self.ids, rs)
            for i, a in enumerate(range(0, len(rs), width), 1):
                self._kv(min(width, len(rs) - a), a)
                gate(i)

    def entries(self, rs):
        """The digest array's entries of slots rs (increasing) back to filler."""
        if len(rs):
            self._valid(rs, self.hid.nbytes // ENTRY)
            u = units(rs)
            self._upload(1, self.units_host, self.units, u)
            self._check(self.lib.live_fill(2, self.hid.data_ptr(), self.units.data_ptr(), len(u), 0,
                                           ct.byref(self.keys["hid"]), torch.cuda.current_stream().cuda_stream))

    def setup(self, kinds=REGIONS):
        """Every block of the given regions."""
        if "kv" in kinds:
            torch.arange(self.slots, dtype=torch.int32, out=self.ids)
            self._kv(self.slots)
        for kind in ("hid", "pad"):
            if kind in kinds:
                x = getattr(self, kind)
                self._linear(kind, x, 0, x.nbytes // BLOCK)

    def warm(self):
        """First launch of each kernel before serving (lazy module loading). Slot 0 is vLLM's null block and holds
        filler; rewriting it writes the same bytes."""
        zero = np.zeros(1, np.int32)
        self.reset(zero)
        self.entries(zero)
        torch.cuda.current_stream().synchronize()
