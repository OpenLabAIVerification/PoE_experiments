"""Last-layer BF16 projection with a checkpoint before sampling.

Use the measured vocabulary kernel and its per-tile mask. Keep progress off
the four responder words. Eager dispatch reads the unfinished count after
the gate and submits only the remaining tiles on the next pass.
"""
from collections import Counter
from functools import cache, wraps
from pathlib import Path
import sys

import torch

import combined

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "interrupt_lab"
SOURCES = [HERE / "vocabulary.py", *[LAB / "vocab" / name for name in
           ("bulk.py", "common.py", "row_loop.py", "relay.py")],
           LAB / "resume/loop.py", LAB / "resume/resume_ext.py", LAB.parent / "fast_start/tile_ext.py",
           LAB.parent / "pause_lab/pause_host.py"]
WIDTH, HIDDEN, TILE = 151936, 5120, 128


@cache
def kernel():
    # Import the unchanged measured Triton program, without activating
    # the laboratory's conditional graph or host diagnostics.
    path = sys.path[:]
    saved = {k: sys.modules.pop(k, None) for k in ("common", "row_loop", "relay", "bulk", "loop", "pause_host")}
    try:
        sys.path.insert(0, str(LAB / "vocab"))
        import bulk
        if Path(bulk.__file__).resolve() != LAB / "vocab/bulk.py":
            raise RuntimeError("incorrect vocabulary kernel")
        return bulk._project
    finally:
        sys.path[:] = path
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


def remaining(submit, read, gate, tiles):
    """Only a successful pass clears a pending tile. Never impose a retry limit."""
    passes, previous = 0, tiles
    while True:
        submit(passes > 0)
        passes += 1
        gate()
        n = read()
        if not 0 <= n <= previous:
            raise RuntimeError("invalid vocabulary tile count")
        if n == 0:
            return passes
        previous = n


def bands(x, w, out, gate, groups=8):
    """The measured library alternative, also usable during graph capture."""
    stops = [TILE*round(i*len(w)/(TILE*groups)) for i in range(groups+1)]
    if stops[-1] != len(w) or any(a >= b for a, b in zip(stops, stops[1:])):
        raise ValueError("invalid vocabulary partition")
    for lo, hi in zip(stops, stops[1:]):
        torch.mm(x, w[lo:hi].t(), out=out[:, lo:hi])
        gate()


def program(x, w, y, ptr, state, more):
    """Same specialization keys for warmup, first pass, and retry."""
    from triton.tools.tensor_descriptor import TensorDescriptor
    m = 16 if len(x) <= 16 else 32
    a = TensorDescriptor.from_tensor(x, [m, TILE])
    b = TensorDescriptor.from_tensor(w, [TILE, TILE])
    return a, b, y, ptr, state, WIDTH, len(x), m, TILE, TILE, 128, more, 16


def eligible(processor, head, hidden, bias, methods):
    w = getattr(head, "weight", None)
    if (type(getattr(head, "quant_method", None)) not in methods or bias is not None
            or getattr(processor, "head_dtype", None) not in (None, torch.bfloat16)
            or getattr(head, "tp_size", None) != 1 or not isinstance(w, torch.Tensor)
            or w.shape != (WIDTH, HIDDEN) or hidden.ndim != 2 or hidden.size(1) != HIDDEN
            or not 1 <= hidden.size(0) <= 256):
        return False
    return all(t.is_cuda and t.device == w.device and t.dtype == torch.bfloat16
               and t.is_contiguous() and t.data_ptr() and t.data_ptr()%16 == 0 for t in (w, hidden))


class Vocabulary:
    def __init__(self, gate, ptr):
        if not ptr or gate is None:
            raise ValueError("expected a registered control word")
        self.ptr, self.gate = ptr, gate
        # _flag casts a signed 64-bit scalar back to a pointer. Triton
        # specializes small integer arguments as i32, which cannot be cast.
        self.tma = 1 << 32 <= ptr < 1 << 63 and ptr % 16 == 0
        self.calls = Counter()
        self.original = None

    def install(self):
        from vllm.model_executor.layers.logits_processor import (
            LogitsProcessor, UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        if self.original is not None or hasattr(LogitsProcessor._apply_head, "_poe_vocab"):
            raise RuntimeError("vocabulary hook already installed")
        self.project = kernel()
        self.state = torch.zeros(256 + WIDTH//TILE, dtype=torch.int32, device="cuda")
        self.count = torch.empty(1, dtype=torch.int32, pin_memory=True)
        if self.tma:
            self.warm()
        self.hook(LogitsProcessor, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod))

    def warm(self):
        # Do not compile the retry branch on the first live interrupt. One
        # tile is enough to load each program before opening the witness.
        x = torch.zeros((32, HIDDEN), dtype=torch.bfloat16, device=self.state.device)
        w = x.new_zeros((TILE, HIDDEN))
        y = x.new_empty((32, WIDTH))
        first = self.project[(1,)]
        for n in range(1, 33):
            for more in (False, True):
                if more:
                    self.state[256:257].fill_(1)
                first(*program(x[:n], w, y[:n], self.ptr, self.state, more),
                      num_warps=4, num_stages=5)
        self.state.zero_()
        torch.cuda.current_stream().synchronize()

    def hook(self, cls, methods):
        original = cls._apply_head

        @wraps(original)
        def apply(processor, lm_head, hidden_states, embedding_bias):
            if eligible(processor, lm_head, hidden_states, embedding_bias, methods):
                return self.run(hidden_states, lm_head.weight)
            self.calls["stock"] += 1
            return original(processor, lm_head, hidden_states, embedding_bias)

        apply._poe_vocab = self
        self.original = cls, original
        cls._apply_head = apply

    def checkpoint(self):
        self.gate(self.ptr, combined.VOCAB_GATE)

    def run(self, x, w):
        y = torch.empty((len(x), WIDTH), dtype=x.dtype, device=x.device)
        if not self.tma or len(x) > 32 or torch.cuda.is_current_stream_capturing():
            bands(x, w, y, self.checkpoint)
            self.calls["bands"] += 1
            return y
        tiles = WIDTH//TILE
        self.state.zero_()

        def submit(more):
            if more:
                self.state[:256].zero_()  # clear only count and relay, retaining the per-tile mask
            self.project[(tiles,)](*program(x, w, y, self.ptr, self.state, more),
                                   num_warps=4, num_stages=5)

        def read():
            self.count.copy_(self.state[:1], non_blocking=True)
            torch.cuda.current_stream().synchronize()
            return int(self.count.numpy()[0])

        passes = remaining(submit, read, self.checkpoint, tiles)
        self.calls.update(tma=1, additional_passes=passes-1)
        return y

    def uninstall(self):
        cls, original = self.original
        if getattr(cls._apply_head, "_poe_vocab", None) is not self:
            raise RuntimeError("unexpected vocabulary hook")
        cls._apply_head = original
        self.original = None

    def report(self):
        return dict(calls=dict(self.calls), tma_eligible=self.tma,
                    device_bytes=self.state.nbytes, pinned_bytes=self.count.nbytes)
