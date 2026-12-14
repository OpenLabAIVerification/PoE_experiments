"""Single-device implementation. Timing includes local key setup and result transfer."""

import ctypes as c
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns

import torch

from ..kvfill import _physical
from .spec import NAMES

HERE = Path(__file__).parent
BUILD = HERE.parents[2] / "build" / "challenge"
P = c.c_void_p
U = c.c_uint32


class _Input(c.Structure):
    _fields_ = [
        ("base", P * 36),
        ("key", c.c_uint64 * 4),
        ("slots", U),
        ("lanes", U),
        ("steps", U),
        ("contiguous", U),
    ]


@functools.cache
def library(name):
    is_cuda = name.endswith(".cu")
    tool = shutil.which("nvcc" if is_cuda else "c++")
    args = [tool, "-O3", "-shared", "-std=c++17"]
    args += ["-arch=sm_90", "-Xcompiler=-fPIC"] if is_cuda else ["-fPIC", "-fopenmp"]
    h = hashlib.sha256(repr(args).encode())
    h.update(subprocess.check_output([tool, "--version"]))
    if name == "paths.cpp":
        h.update((HERE.parent / "kvhash_core.h").read_bytes())
    for p in sorted(HERE.glob("*")):
        if p.suffix in (".h", ".cu", ".cpp"):
            h.update(p.read_bytes())
    BUILD.mkdir(parents=True, exist_ok=True)
    lib = BUILD / f"{name}-{h.hexdigest()[:16]}.so"
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=BUILD) as d:
            tmp = Path(d) / "lib.so"
            subprocess.run(
                [*args, str(HERE / name), "-o", str(tmp)],
                check=True,
                env={**os.environ, "TMPDIR": d},
            )
            tmp.replace(lib)
    return c.CDLL(str(lib))


class Arena:
    """Hold references to the original layer allocations. Calls are serialized."""

    def __init__(self, layers):
        layers = tuple(layers)
        device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(device) != (9, 0):
            raise ValueError("this build targets SM90")
        bases, blocks = _physical(layers, device)
        self.layers = tuple(layer.detach() for layer in layers)
        storages = {t.untyped_storage().data_ptr(): t.untyped_storage() for t in self.layers}
        self._storage = tuple((st, addr, st.nbytes()) for addr, st in storages.items())
        self.slots = blocks * 16
        flat = len(storages) == 1 and all(
            base == bases[0] + i * self.slots * 4096 for i, base in enumerate(bases)
        )
        self.input = _Input(base=(P * 36)(*bases), slots=self.slots, contiguous=flat)
        self.device = device
        self.stream = torch.cuda.current_stream()
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.workspace = torch.empty(65536 * 16, dtype=torch.uint8, device=device)
        self.host = torch.empty_like(self.workspace, device="cpu", pin_memory=True)
        self.run = library("read.cu").kv_read
        self.run.restype = c.c_char_p
        self.run.argtypes = [P, c.c_int, c.c_int, P, P]

    def _invoke(self, recipe, root, nonce):
        a = self.input
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("use the bound stream")
        if any(st.data_ptr() != addr or st.nbytes() != n for st, addr, n in self._storage):
            raise ValueError("the bound KV storage was resized or moved")
        key = recipe.key(self.slots, root, nonce)
        c.memmove(a.key, key, 32)
        a.lanes, a.steps = recipe.lanes, recipe.steps
        self.start.record(self.stream)
        err = self.run(
            c.byref(a),
            NAMES.index(recipe.pattern),
            recipe.width,
            self.workspace.data_ptr(),
            self.stream.cuda_stream,
        )
        if err:
            raise RuntimeError(err.decode())
        self.end.record(self.stream)
        n = a.lanes * 16
        self.host[:n].copy_(self.workspace[:n], non_blocking=True)
        self.stream.synchronize()
        return key, memoryview(self.host.numpy())[:n]

    def measure(self, recipe, root, nonce):
        before = perf_counter_ns()
        _, host = self._invoke(recipe, root, nonce)
        result = bytes(host)
        elapsed = perf_counter_ns() - before
        return result, elapsed, self.start.elapsed_time(self.end) * 1e6


def random_pool(blocks, seed):
    """Native K/V pairs. All 256 byte patterns allowed, including BF16 specials."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    buf = torch.empty((36, blocks, 16, 8, 2, 128), dtype=torch.bfloat16, device="cuda")
    buf.view(torch.uint8).random_(0, 256, generator=gen)
    return list(buf.transpose(3, 4).unbind())
