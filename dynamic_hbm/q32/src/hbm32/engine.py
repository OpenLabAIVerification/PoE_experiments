"""One fixed layout and one keyed reply across the entire challengeable image."""

import ctypes as ct
import functools
import hashlib
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from kvproof.ledger import derive

HERE = Path(__file__).parent
PROJECT = HERE.parents[2]
BUILD = PROJECT / "build" / "q32"
U = ct.c_uint32
P = ct.c_void_p
BIG = 1 << 18
KINDS = ("bulk", "scatter", "chunk")


@functools.cache
def library(name="kernels.cu"):
    cuda = name.endswith(".cu")
    compiler = shutil.which("nvcc" if cuda else "c++")
    args = [compiler, "-O3", "-std=c++17", "-shared", "-I", str(PROJECT / "src")]
    args += ["-arch=sm_90", "-Xcompiler=-fPIC"] if cuda else ["-fPIC", "-fopenmp"]
    key = hashlib.sha256(repr(args).encode() + subprocess.check_output([compiler, "--version"]))
    for p in (
        HERE / name,
        PROJECT / "src/kvproof/kvhash_core.h",
        *(
            PROJECT / "src/kvproof/challenges" / n
            for n in ("answer.cu", "read.cu", "reference.cpp")
        ),
    ):
        key.update(p.read_bytes())
    BUILD.mkdir(parents=True, exist_ok=True)
    lib = BUILD / f"{name}-{key.hexdigest()[:16]}.so"
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=BUILD) as d:
            tmp = Path(d) / "lib.so"
            subprocess.run([*args, str(HERE / name), "-o", str(tmp)], check=True)
            tmp.replace(lib)
    return ct.CDLL(str(lib))


def bind(name, *args):
    f = getattr(library(), name)
    f.argtypes = args
    f.restype = ct.c_char_p
    return f


def checked(code):
    if code:
        raise RuntimeError(code.decode())


def fixture(base, nbytes, key=777):
    if nbytes % 16 or base % 16:
        raise ValueError("fixture alignment")
    fill = bind("q32_fixture", P, ct.c_uint64, ct.c_uint64, P)
    checked(fill(base, nbytes, key, torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize()


@dataclass(frozen=True)
class Recipe:
    pattern: str
    steps: int = 600
    lanes: int = 4224
    slices: int = 8
    stride: int = 0

    @property
    def width(self):
        return 8 if self.pattern == "chunk" else 16

    @property
    def records(self):
        return self.lanes * (self.steps // self.stride if self.stride else 1)

    @property
    def label(self):
        return self.pattern + (f"_c{self.stride}" if self.stride else "")

    def volume(self, nbytes):
        return nbytes if self.pattern == "bulk" else self.steps * self.lanes * self.width * 128

    def header(self, nbytes):
        if any(
            type(n) is not int or not 0 <= n < 2**32
            for n in (self.lanes, self.steps, self.slices, self.stride)
        ):
            raise ValueError("integer fields")
        if type(nbytes) is not int or not 2048 <= nbytes < 2**39 or nbytes % 2048:
            raise ValueError("image geometry")
        if (
            self.lanes < 128
            or self.lanes % 64
            or not 1 <= self.slices <= 64
            or self.lanes % self.slices
        ):
            raise ValueError("lane geometry")
        if self.pattern == "bulk":
            if self.steps or self.stride or self.slices != 1:
                raise ValueError("bulk geometry")
        elif (
            not 0 < self.steps <= 65536
            or self.slices > nbytes // 1024
            or (self.stride and self.steps % self.stride)
        ):
            raise ValueError("sparse geometry")
        if self.records > 65536 * 64:
            raise ValueError("too many records")
        return struct.pack(
            "<7I",
            KINDS.index(self.pattern),
            self.width,
            self.steps,
            self.lanes,
            self.slices,
            self.stride,
            nbytes // 128,
        )

    def seed(self, nbytes, root, nonce):
        if len(root) != 32 or len(nonce) != 32:
            raise ValueError("nonce/checkpoint size")
        return derive("q32/v1/seed", self.header(nbytes), root, nonce)


BULK = Recipe("bulk", steps=0, slices=1)
SCATTER = Recipe("scatter")
CHUNK = Recipe("chunk")
AUDIT = Recipe("chunk", stride=2)
RECIPES = {r.label: r for r in (BULK, SCATTER, CHUNK, AUDIT)}


class Image(ct.Structure):
    _fields_ = [
        ("direct", P),
        ("pages", P),
        ("key", ct.c_uint64 * 4),
        ("seal", U * 8),
        ("sectors", U),
        ("large", U),
        ("lanes", U),
        ("steps", U),
        ("slices", U),
        ("stride", U),
        ("queue", P),
        ("records", P),
        ("tmp", P),
        ("digest", P),
        ("trace", P),
    ]


class Engine:
    """Hold tensor references for the complete challenge. Mutable buffers require serialization."""

    def __init__(self, nbytes, blind, *, direct=None, large=(), small=(), max_records=4224):
        if torch.cuda.get_device_capability() != (9, 0):
            raise ValueError("SM90 only")
        if not isinstance(blind, bytes) or len(blind) != 32 or not 0 < max_records <= 65536 * 64:
            raise ValueError("key or records")
        BULK.header(nbytes)
        self.nbytes = nbytes
        self.blind = blind
        self.stream = torch.cuda.current_stream()
        self.image = Image(sectors=nbytes // 128)
        self.table = None
        self.direct = direct
        self.tensors = tuple(large) + tuple(small)
        self.storages = []
        self.max_records = max_records
        if direct is not None:
            if self.tensors or not direct.base or direct.base % 16 or direct.nbytes < nbytes:
                raise ValueError("direct layout")
            self.image.direct = direct.base
        else:
            pieces = []
            intervals = []
            for unit, items in ((BIG, large), (256, small)):
                for t in items:
                    if (
                        not t.is_contiguous()
                        or not t.nbytes
                        or t.nbytes % unit
                        or t.data_ptr() % 16
                        or t.device != self.stream.device
                    ):
                        raise ValueError("page or tensor geometry")
                    addr = t.data_ptr()
                    st = t.untyped_storage()
                    if not st.data_ptr() <= addr < addr + t.nbytes <= st.data_ptr() + st.nbytes():
                        raise ValueError("tensor bounds")
                    self.storages.append((st, st.data_ptr(), st.nbytes()))
                    intervals.append((addr, addr + t.nbytes))
                    pieces.append(np.arange(0, t.nbytes, unit, dtype=np.int64) + addr)
            self.image.large = sum(t.nbytes for t in large) // 128
            intervals.sort()
            if (
                not intervals
                or sum(b - a for a, b in intervals) != nbytes
                or any(a[1] > b[0] for a, b in zip(intervals, intervals[1:], strict=False))
            ):
                raise ValueError("size or alias in the advertised universe")
            self.table = torch.from_numpy(np.concatenate(pieces)).to("cuda")
            self.image.pages = self.table.data_ptr()
        self.queue = torch.empty(64, device="cuda", dtype=torch.int32)
        self.records = torch.empty(max_records * 16, dtype=torch.uint8, device="cuda")
        self.tmp = torch.empty(256 * 32, dtype=torch.uint8, device="cuda")
        self.digest = torch.empty(32, dtype=torch.uint8, device="cuda")
        self.image.records = self.records.data_ptr()
        self.image.tmp = self.tmp.data_ptr()
        self.image.digest = self.digest.data_ptr()
        self.launch = bind("q32_launch", P, ct.c_int, ct.c_int, P)
        self.finish = bind("q32_hash", P, P)
        self.host = torch.empty(32, pin_memory=True, dtype=torch.uint8)
        self.cpu = self.host.numpy()
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]

    def check_layout(self):
        if self.direct is not None and self.direct.base != self.image.direct:
            raise ValueError("image moved")
        if any(s.data_ptr() != p or s.nbytes() != n for s, p, n in self.storages):
            raise ValueError("storage reallocated")
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("use the bound stream")

    def run(self, recipe, root, nonce, *, read=False, schedule=True, trace=False):
        before = perf_counter_ns()
        self.check_layout()
        seed = recipe.seed(self.nbytes, root, nonce)
        num = recipe.lanes if read else recipe.records
        if num > self.max_records:
            raise ValueError("insufficient record space")
        key = derive("q32/v1/reply", seed, self.blind)
        a = self.image
        a.queue = self.queue.data_ptr() if schedule and recipe.slices > 1 else None
        a.lanes, a.steps, a.slices = recipe.lanes, recipe.steps, recipe.slices
        a.stride = 0 if read else recipe.stride
        ct.memmove(a.key, seed, 32)
        ct.memmove(a.seal, key, 32)
        indices = None
        if trace:
            indices = torch.empty(
                recipe.volume(self.nbytes) // 128, device="cuda", dtype=torch.int32
            )
        a.trace = indices.data_ptr() if trace else None
        stream = self.stream
        start, mid, end = self.events
        start.record(stream)
        checked(
            self.launch(ct.byref(a), KINDS.index(recipe.pattern), int(read), stream.cuda_stream)
        )
        mid.record(stream)
        if not read:
            checked(self.finish(ct.byref(a), stream.cuda_stream))
        end.record(stream)
        self.host.copy_(self.records[:32] if read else self.digest, non_blocking=True)
        stream.synchronize()
        output = self.cpu.tobytes()
        wall = perf_counter_ns() - before
        result = dict(
            answer=output.hex(),
            elapsed_ns=wall,
            main_ns=round(start.elapsed_time(mid) * 1e6),
            gpu_ns=round(start.elapsed_time(end) * 1e6),
        )
        if trace:
            result["indices"] = indices.cpu().numpy().view(np.uint32)
            result["records"] = self.records[: num * 16].cpu().numpy().tobytes()
        return result
