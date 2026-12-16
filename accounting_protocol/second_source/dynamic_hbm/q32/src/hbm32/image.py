"""One ordered image over the actual vLLM tensors, without recopying them into HBM."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from blake3 import blake3
from cuda.bindings import driver as cu

from kvproof.ledger import encode
from kvproof.serve import runner_of

from .engine import BIG, PROJECT, Engine
from .placement import driver
from .runner import REVISION, ROW, WEIGHT_BYTES, MiB, layers_of, validate_ranges, weights_of

PRIVATE = PROJECT / "private/q32"
RESULTS = PROJECT / "q32/results"


def digest(data):
    return blake3(data, max_threads=8).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def ring_weights(weights):
    """Schedule every parameter exactly once. Norms go after all full-size pages."""
    return sorted(weights, key=lambda k: (weights[k].nbytes < BIG, k))


def layout(model, slots, pad):
    return dict(
        order=["large_weights", "kv", "pad", "small_weights"],
        big=model["big_bytes"],
        kv=slots * ROW,
        pad=pad,
        small=model["small_bytes"],
        weights=model["blake3"],
        packing=model["layout"],
        revision=model["revision"],
        slots=slots,
        total=WEIGHT_BYTES + slots * ROW + pad,
    )


def host_bytes(t):
    if not t.is_cuda or not t.is_contiguous():
        raise ValueError("use contiguous device bytes")
    raw = np.empty(t.nbytes, dtype=np.uint8)
    driver(cu.cuMemcpyDtoH(raw.ctypes.data, t.data_ptr(), t.nbytes))
    return raw


def compare(t, buf):
    ref = np.frombuffer(buf, np.uint8)
    if t.nbytes != ref.size or not t.is_contiguous():
        raise ValueError("tensor/reference layout")
    # Check every byte. Cap transient host storage at 64 MiB.
    tmp = np.empty(min(t.nbytes, 64 * MiB), np.uint8)
    for i in range(0, t.nbytes, tmp.size):
        n = min(tmp.size, t.nbytes - i)
        driver(cu.cuMemcpyDtoH(tmp.ctypes.data, t.data_ptr() + i, n))
        if not np.array_equal(tmp[:n], ref[i : i + n]):
            raise ValueError(f"{n} B chunk differs at {i}")


def blit(buf, tensors):
    a = np.frombuffer(buf, dtype=np.uint8)
    if len(a) != sum(t.nbytes for t in tensors):
        raise ValueError("corpus/tensor mismatch")
    start = 0
    torch.cuda.synchronize()
    for t in tensors:
        if not t.is_contiguous() or not t.is_cuda:
            raise ValueError("non-contiguous target")
        driver(cu.cuMemcpyHtoD(t.data_ptr(), a.ctypes.data + start, t.nbytes))
        start += t.nbytes
    torch.cuda.synchronize()


class ServingImage:
    def __init__(
        self,
        llm,
        blind,
        pad_mib,
        *,
        max_records=4224,
        verify_weights=False,
        corpus=PRIVATE / "corpus.bin",
        issuer=RESULTS / "issuer.json",
        model=RESULTS / "model.json",
        challenge_order=None,
    ):
        self.info = read(model)
        if self.info["revision"] != REVISION or self.info["bytes"] != WEIGHT_BYTES:
            raise ValueError("unexpected weight manifest")
        self.layers = layers_of(llm)
        self.slots = len(self.layers[0]) * 16
        self.native = tuple(t.transpose(2, 3) for t in self.layers)
        self.llm = llm
        self.weights = weights_of(runner_of(llm))
        self.issuer = read(issuer)
        names = ring_weights(self.weights)
        offset = 0
        if blake3(encode(self.info["weights"])).hexdigest() != self.info["layout"]:
            raise ValueError("packing hash")
        for name, (expected, pos, n, _) in zip(names, self.info["weights"], strict=True):
            if (name, offset, self.weights[name].nbytes) != (expected, pos, n):
                raise ValueError(f"model mapping: {name} vs {expected} at {pos}")
            offset += n
        self.profile = layout(self.info, self.slots, pad_mib * MiB)
        self.profile["issuer"] = self.issuer["blake3"]
        self.profile["issuer_size"] = self.issuer["bytes"]
        self.costs = {}
        start = perf_counter()
        if verify_weights:
            ref = np.memmap(PRIVATE / "weights.bin", mode="r", dtype=np.uint8)
            if ref.size != WEIGHT_BYTES or digest(ref) != self.info["blake3"]:
                raise ValueError("independent model image corrupted")
            for name, pos, n, _ in self.info["weights"]:
                try:
                    compare(self.weights[name], ref[pos : pos + n])
                except Exception as e:
                    raise ValueError(f"GPU and HF disagree at {name}") from e
            self.costs["complete_weight_comparison_s"] = perf_counter() - start
        self.corpus = np.memmap(corpus, mode="r", dtype=np.uint8)
        if (
            self.corpus.size != self.issuer["bytes"]
            or self.corpus.size < self.profile["kv"] + pad_mib * MiB
        ):
            raise ValueError("issuer size")
        start = perf_counter()
        if digest(self.corpus) != self.issuer["blake3"]:
            raise ValueError("setup corpus changed")
        self.costs["check_issuer_s"] = perf_counter() - start
        # The pad is an independent ordinary allocation, never an allocator-owned hole.
        if type(pad_mib) is not int or pad_mib < 0 or pad_mib % 2:
            raise ValueError("use an even nonnegative number of MiB")
        self.pads = (
            (torch.empty(pad_mib * MiB, device="cuda", dtype=torch.uint8),) if pad_mib else ()
        )
        sizes = validate_ranges(self.weights, self.layers, self.pads)
        big = [self.weights[k] for k in names if self.weights[k].nbytes >= BIG]
        small = [self.weights[k] for k in names if self.weights[k].nbytes < BIG]
        if (
            sum(sizes.values()) != self.profile["total"]
            or sum(t.nbytes for t in big) != self.profile["big"]
            or sum(t.nbytes for t in small) != self.profile["small"]
        ):
            raise ValueError("bad partition")
        layers = self.native
        if challenge_order is not None:
            order = list(challenge_order)
            if sorted(order) != list(range(len(layers))) or any(type(i) is not int for i in order):
                raise ValueError("challenge layer order must be a permutation")
            self.profile["kv_layer_order"] = order
            layers = tuple(self.native[i] for i in order)
        self.engine = Engine(
            self.profile["total"],
            blind,
            large=(*big, *layers, *self.pads),
            small=small,
            max_records=max_records,
        )
        self.initialize()
        self.verify_initial()

    def initialize(self):
        start = perf_counter()
        blit(self.corpus[: self.profile["kv"] + self.profile["pad"]], (*self.native, *self.pads))
        self.costs["initial_fill_s"] = perf_counter() - start

    def verify_initial(self):
        start = perf_counter()
        pos = 0
        for t in (*self.native, *self.pads):
            compare(t, self.corpus[pos : pos + t.nbytes])
            pos += t.nbytes
        self.costs["initial_readback_s"] = perf_counter() - start

    def verify_pad(self):
        off = self.profile["kv"]
        for t in self.pads:
            compare(t, self.corpus[off : off + t.nbytes])
            off += t.nbytes

    def check_layout(self):
        self.engine.check_layout()
        live = weights_of(runner_of(self.llm))
        if (
            list(live) != list(self.weights)
            or any(t.data_ptr() != self.weights[k].data_ptr() for k, t in live.items())
            or any(
                t.data_ptr() != ref.data_ptr()
                for t, ref in zip(layers_of(self.llm), self.layers, strict=True)
            )
        ):
            raise ValueError("serving layout changed")

    def snapshot(self, path):
        """Private layer-major copy for bounded-window proof construction only."""
        with Path(path).open("xb") as f:
            torch.cuda.synchronize()
            for t in self.native:
                f.write(host_bytes(t))

    def restore(self, path):
        buf = np.memmap(path, mode="r", dtype=np.uint8)
        blit(buf, self.native)
