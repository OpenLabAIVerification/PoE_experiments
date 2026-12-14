"""Private, untimed read accounting and one fixed 16 KiB substitution.

The recorded service never imports this module. The alternate reply uses the
original binary on four shadow pages. A separate trace-only build observes
the unmodified state. Neither path writes to the inference tensors.
"""

import ctypes as ct
import functools
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from .engine import BIG, BUILD, HERE, KINDS, PROJECT, RECIPES, Image, P, checked
from .layer_clock import SPACING, token

KERNEL_SHA = "9ac9388a2487a6c776bc84193e97fcf681ce62dd96ae8010258856ec08d8ba18"
LAYERS = 64
PIECE = 4096
SECTOR = 128
NSECTORS = PIECE // SECTOR
PER_PAGE = BIG // PIECE

# The trace descriptor holds first KV sector, slot count, one-based row
# index by slot (zero if unscheduled), then the [rows,64] output masks.
MARK = """
                (void)id;
                const u32 rel=sector-a.trace[0], slots=a.trace[1];
                const u32 piece=rel>>5;
                if (piece < slots*64) {
                    const u32 layer=piece/slots;
                    const u32 row=a.trace[2+piece-layer*slots];
                    if (row) atomicOr(a.trace+2+slots+(row-1)*64+layer,1u<<(rel&31));
                }
"""


@functools.cache
def trace_kernel():
    """Only substitute the flat-address store in the original trace branch."""
    src = (HERE / "kernels.cu").read_bytes()
    marker = b"a.trace[id*W+b]=sector;"
    if hashlib.sha256(src).hexdigest() != KERNEL_SHA or src.count(marker) != 1:
        raise ValueError("unapproved trace source")
    variant = src.replace(marker, MARK.encode("ascii"))
    nvcc = shutil.which("nvcc")
    args = [
        nvcc,
        "-O3",
        "-std=c++17",
        "-shared",
        "-arch=sm_90",
        "-Xcompiler=-fPIC",
        "-I",
        str(PROJECT / "src"),
    ]
    key = hashlib.sha256(variant)
    key.update(repr(args).encode())
    key.update(subprocess.check_output([nvcc, "--version"]))
    for h in (
        "kvhash_core.h",
        "challenges/answer.cu",
        "challenges/read.cu",
        "challenges/reference.cpp",
    ):
        key.update((PROJECT / "src/kvproof" / h).read_bytes())
    BUILD.mkdir(parents=True, exist_ok=True)
    lib = BUILD / f"layer_hits-{key.hexdigest()[:20]}.so"
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=BUILD) as d:
            code = Path(d) / "trace.cu"
            code.write_bytes(variant)
            obj = Path(d) / "trace.so"
            subprocess.run([*args, str(code), "-o", str(obj)], check=True)
            obj.replace(lib)
    fn = ct.CDLL(str(lib)).q32_launch
    fn.argtypes = [P, ct.c_int, ct.c_int, P]
    fn.restype = ct.c_char_p
    return fn


def valid_rows(slots, capacity):
    if (
        not 0 < len(slots) <= 128
        or min(slots) < 0
        or max(slots) >= capacity
        or len(set(slots)) != len(slots)
        or not 1 <= capacity <= 1 << 20
        or capacity % PER_PAGE
    ):
        raise ValueError("unexpected physical row selection")


def descriptor(start, capacity, slots):
    valid_rows(slots, capacity)
    if start < 0 or start % BIG:
        raise ValueError("invalid KV offset")
    words = np.zeros(2 + capacity + len(slots) * LAYERS, dtype=np.uint32)
    words[:2] = [start // SECTOR, capacity]
    words[2 + np.asarray(slots, dtype=int)] = np.arange(1, len(slots) + 1)
    return words


def expand(masks):
    if masks.dtype != np.uint32 or masks.ndim != 2 or masks.shape[1] != LAYERS:
        raise ValueError("invalid mask geometry")
    raw = masks.view(np.uint8).reshape(-1, LAYERS, 4)
    return np.unpackbits(raw, axis=2, bitorder="little").astype(bool)


def compare_hits(k, masks, old, new, changed_answer):
    """Classify first divergences without assuming hits always change the answer."""
    token(1, k)
    bits = expand(masks)
    n = len(masks)
    if not n or any(v.dtype != np.uint8 or v.shape != (n, LAYERS, PIECE) for v in (old, new)):
        raise ValueError("unexpected versions")
    different = np.any(
        old.reshape(n, LAYERS, NSECTORS, SECTOR) != new.reshape(n, LAYERS, NSECTORS, SECTOR),
        axis=-1,
    )
    useful = bits & different
    suffix = bits[:, k:, :]
    stats = dict(
        rows=n,
        read_sectors=int(bits.sum()),
        read_pieces=int(bits.any(axis=2).sum()),
        read_rows=int(bits.any(axis=(1, 2)).sum()),
        distinct_pieces=int(different.any(axis=2).sum()),
        read_differences=int(useful.any(axis=2).sum()),
        suffix_sectors=int(suffix.sum()),
        suffix_chunks=int(suffix.reshape(n, LAYERS - k, 4, 8).any(axis=3).sum()),
        suffix_pieces=int(suffix.any(axis=2).sum()),
        suffix_capacity=n * (LAYERS - k) * PIECE,
    )
    if k:
        block = slice(k - SPACING, k)
        if type(changed_answer) is not bool:
            raise ValueError("missing intervention")
        hit = bool(useful[0, block].any())
        if changed_answer and not hit:
            raise ValueError("a digest changed without an observed changed input")
        stats.update(
            modified_sectors=int(different[0, block].sum()),
            affected_sectors=int(useful[0, block].sum()),
            affected_rows=int(useful[:, block].any(axis=(1, 2)).sum()),
            changed_answer=changed_answer,
        )
    elif changed_answer is not None:
        raise ValueError("there are no completed layers")
    return stats


class Probe:
    """Reuse the challenge just configured and executed by Engine.run."""

    def __init__(self, img):
        e = img.engine
        e.check_layout()
        self.engine = e
        self.layers = img.native
        self.start = img.profile["big"]
        self.capacity = img.profile["slots"]
        valid_rows([0], self.capacity)
        if (
            len(self.layers) != LAYERS
            or self.start % BIG
            or self.start + self.capacity * LAYERS * PIECE > e.image.large * SECTOR
            or e.direct is not None
            or any(
                x.dtype != torch.bfloat16
                or not x.is_contiguous()
                or x.nbytes != self.capacity * PIECE
                for x in self.layers
            )
        ):
            raise ValueError("unsupported physical layout")
        expected = np.concatenate(
            [x.data_ptr() + np.arange(self.capacity // PER_PAGE) * BIG for x in self.layers]
        )
        page = self.start // BIG
        if not np.array_equal(e.table[page : page + len(expected)].cpu().numpy(), expected):
            raise ValueError("wrong physical layer order")
        self.launch = trace_kernel()

    def _invoke(self, recipe, *, pages=None, trace=None):
        e = self.engine
        e.check_layout()
        a = Image.from_buffer_copy(e.image)
        if (a.lanes, a.steps, a.stride, a.slices) != (
            recipe.lanes,
            recipe.steps,
            recipe.stride,
            recipe.slices,
        ):
            raise ValueError("missing reference launch")
        if (trace is None) == (pages is None):
            raise ValueError("specify one diagnostic")
        if pages is not None:
            a.pages = pages.data_ptr()
        a.trace = trace.data_ptr() if trace is not None else None
        launch = self.launch if trace is not None else e.launch
        stream = e.stream.cuda_stream
        checked(launch(ct.byref(a), KINDS.index(recipe.pattern), 0, stream))
        checked(e.finish(ct.byref(a), stream))
        e.host.copy_(e.digest, non_blocking=True)
        e.stream.synchronize()
        return e.cpu.tobytes().hex()

    def masks(self, recipe, slots, answer):
        buf = descriptor(self.start, self.capacity, slots)
        if recipe.pattern == "bulk":
            return np.full((len(slots), LAYERS), 0xFFFFFFFF, dtype=np.uint32)
        words = torch.from_numpy(buf.view(np.int32)).to(self.engine.stream.device)
        if self._invoke(recipe, trace=words) != answer:
            raise ValueError("trace changed the receipt")
        return words[2 + self.capacity :].cpu().numpy().view(np.uint32).reshape(len(slots), LAYERS)

    def alternative(self, recipe, slot, k, prior):
        """Four private 256 KiB copies. Only one 4 KiB position changes in each."""
        valid_rows([slot], self.capacity)
        token(1, k)
        if not k or prior.shape != (LAYERS, PIECE) or prior.dtype != np.uint8:
            raise ValueError("wrong alternative")
        first = k - SPACING
        row_page, offset = divmod(slot, PER_PAGE)
        begin = row_page * PER_PAGE
        e = self.engine
        dev = e.stream.device
        # These copies never alias the vLLM KV or overwrite its page table.
        pages = e.table.clone()
        shadow = torch.empty((SPACING, PER_PAGE, PIECE // 2), device=dev, dtype=torch.bfloat16)
        pointers = []
        indices = []
        for j in range(SPACING):
            layer = first + j
            native = self.layers[layer].view(self.capacity, PIECE // 2)
            shadow[j].copy_(native[begin : begin + PER_PAGE])
            indices.append(self.start // BIG + layer * (self.capacity // PER_PAGE) + row_page)
            pointers.append(shadow[j].data_ptr())
        replaced = torch.from_numpy(prior[first:k]).to(dev)
        shadow.view(torch.uint8)[:, offset, :].copy_(replaced)
        pages.index_copy_(
            0,
            torch.tensor(indices, dtype=torch.int64, device=dev),
            torch.tensor(pointers, dtype=torch.int64, device=dev),
        )
        return self._invoke(recipe, pages=pages)


class Diagnostics:
    def __init__(self, img):
        self.probe = Probe(img)
        self.pending = {}
        self.rows = []

    def observe(self, q, slots, old):
        key, k = q["id"], q["k"]
        if key in self.pending:
            raise ValueError("duplicate observation")
        recipe = RECIPES[q["label"]]
        masks = self.probe.masks(recipe, slots, q["digest"])
        changed = None
        if k:
            changed = self.probe.alternative(recipe, slots[0], k, old[0]) != q["digest"]
        self.pending[key] = masks, changed

    def compare(self, q, old, new):
        masks, changed = self.pending.pop(q["id"])
        counts = compare_hits(q["k"], masks, old, new, changed)
        self.rows.append(dict(id=q["id"], label=q["label"], k=q["k"], **counts))

    def result(self, evidence, board):
        if self.pending:
            raise ValueError("unfinished observations")
        return dict(
            version=1, board=board, evidence=evidence, kernel_sha=KERNEL_SHA, rows=self.rows
        )
