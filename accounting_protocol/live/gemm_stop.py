"""Cooperative prefill GEMMs for one serial, in-process V1 worker (combined plan).

Bind each gate at weight load. vLLM still quantizes the weights and activations
and chooses the output dtype. Only its final FP8 CUTLASS call changes. The
opaque op in gemm_gates.py chooses a schedule at execution/capture time using
the actual, possibly padded token count. A graph replays that exact schedule.

One device buffer suffices because every projection and its resume run on the
forward stream. Each step writes fresh CTA positions. Mode 3 or the repeat
loop's pass boundary clears the relay. Nothing reads this scratch from the
response stream. Keep it and the pinned control words alive until all
captured graphs have been destroyed.
"""
from collections import Counter
import functools
from pathlib import Path
import sys

import torch

import engine

# Qwen3-32B (K, N) after online tensorwise quantization and W.t(), TP=1.
SHAPES = {804: (5120, 10240), 801: (8192, 5120), 802: (5120, 51200), 803: (25600, 5120)}
COOPERATIVE = 1
RESUME = 3


def _extensions():
    # tile_ext imports igemm from pause_lab and prepends its study paths.
    # Do not let the lab's modules shadow the server or audit modules.
    old = sys.path[:]
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fast_start"))
        import tile_ext
        import igemm
    finally:
        sys.path[:] = old
    step, boundary = tile_ext.ext(), igemm.ext()
    hashes = dict(step=tile_ext.digest(tile_ext.sources()), boundary=tile_ext.digest(igemm.patched_sources()))
    return step.igemm, igemm.gemm, dict(generated_sha256=hashes, modules=[step.__name__, boundary.__name__])


def fallback(a, b, sa, sb, gid):
    """Host metadata only. The stock kernel handles all decode batches."""
    if a.shape[0] <= engine.BATCH:
        return "small_or_decode"
    if b.shape != SHAPES[gid % 1000]:
        return "weight_shape"
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        return "input_dtype"
    if not a.is_contiguous() or b.stride() != (1, b.shape[0]):
        return "layout"
    if (sa.dtype != torch.float32 or sb.dtype != torch.float32 or sa.numel() != a.shape[0]
            or sb.numel() != 1 or not sa.is_contiguous() or not sb.is_contiguous()):
        return "scales"
    return None


class Projections:
    def __init__(self, gate, ptr, *, repeat=False):
        if (gate is None) != (not ptr):
            raise ValueError("supply both a GEMM gate and its control word, or neither")
        if not ptr:
            # Offline replay. The step kernel polls a real mapped word, forever clear.
            import b3k
            self.control = torch.zeros(4, dtype=torch.int32, pin_memory=True)
            gate, ptr = b3k.ext().gate, self.control.data_ptr()
        self.gate, self.ptr = gate, ptr
        self.repeat = None
        if repeat:
            from repeat_gemm import Repeat
            self.repeat = Repeat()
        else:
            self.step, self.resume, self.info = _extensions()
        self.stock = torch.ops._C.cutlass_scaled_mm
        self.progress = torch.zeros(512, dtype=torch.int32, device="cuda")
        self.cooperative = Counter()
        self.stock_reasons = Counter()

    def after_stock(self, gid, reason):
        self.gate(self.ptr, gid)
        self.stock_reasons[reason] += 1

    def project(self, out, a, b, sa, sb, gid):
        reason = fallback(a, b, sa, sb, gid)
        if reason is not None:
            self.stock(out, a, b, sa, sb, None)
            self.after_stock(gid, reason)
            return
        if self.repeat is not None:
            self.repeat.project(out, a, b, sa, sb, gid, self.ptr, self.progress)
            self.cooperative[gid] += 1
            return
        # gemm_schedules/bench.py co_step. The gate is reached on every call,
        # even if no CTA stopped. Mode 3 recomputes any partially granted tile.
        self.step(out, a, b, sa, sb, COOPERATIVE, self.ptr, self.progress, -1)
        self.gate(self.ptr, gid)
        self.resume(out, a, b, sa, sb, COOPERATIVE, RESUME, self.ptr, self.progress)
        self.cooperative[gid] += 1

    def report(self):
        by_pos = Counter()
        for gid, calls in self.cooperative.items():
            by_pos[str(gid % 1000)] += calls
        info = self.repeat.report() if self.repeat is not None else self.info
        schedule = "repeat" if self.repeat is not None else "co_step"
        return dict(**info, schedule=schedule, stock_through_tokens=engine.BATCH,
                    progress_bytes=self.progress.nbytes, cooperative_calls=self.cooperative.total(),
                    cooperative_sites=len(self.cooperative), cooperative_by_position=dict(by_pos),
                    stock_calls=self.stock_reasons.total(), stock_reasons=dict(self.stock_reasons),
                    counts_include_graph_replay=False)


def patch(kernel, ids):
    """Hook the per-layer CutlassFP8ScaledMMLinearKernel before engine construction."""
    load = kernel.process_weights_after_loading
    apply = kernel.apply_scaled_mm

    @functools.wraps(load)
    def loaded(self, layer):
        load(self, layer)
        self._poe_gid = ids.get(getattr(layer, "prefix", None))

    @functools.wraps(apply)
    def scaled(self, *, A, B, out_dtype, As, Bs, bias, output_shape):
        gid = getattr(self, "_poe_gid", None)
        if (gid is None or bias is not None or out_dtype != torch.bfloat16
                or A.shape[1] != B.shape[0] or B.shape[1] != self.logical_output_size):
            out = apply(self, A=A, B=B, out_dtype=out_dtype, As=As, Bs=Bs, bias=bias, output_shape=output_shape)
            if gid is not None:
                torch.ops.poe_live.gemm_gate(out, gid)
            return out
        out = torch.empty((A.shape[0], B.shape[1]), dtype=out_dtype, device=A.device)
        torch.ops.poe_live.cooperative_mm(out, A, B, As, Bs, gid)
        return out.view(*output_shape[:-1], self.logical_output_size)

    def restore():
        kernel.process_weights_after_loading, kernel.apply_scaled_mm = load, apply

    kernel.process_weights_after_loading, kernel.apply_scaled_mm = loaded, scaled
    return restore
