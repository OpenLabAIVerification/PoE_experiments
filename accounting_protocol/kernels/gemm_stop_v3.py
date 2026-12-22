"""Standalone V3 interruptible cooperative prefill GEMMs (zero V2 imports)."""
from __future__ import annotations

import functools
import sys
from collections import Counter
from pathlib import Path

import torch

from . import gate_v3
from . import schedule_v3 as s3

VENDOR = Path(__file__).resolve().parent / "vendor"
SHAPES = {804: (5120, 10240), 801: (8192, 5120), 802: (5120, 51200), 803: (25600, 5120)}
COOPERATIVE = 1
RESUME = 3


def _extensions():
    old = sys.path[:]
    try:
        sys.path.insert(0, str(VENDOR / "fast_start"))
        import tile_ext
        import igemm
    finally:
        sys.path[:] = old
    step, boundary = tile_ext.ext(), igemm.ext()
    hashes = dict(step=tile_ext.digest(tile_ext.sources()), boundary=tile_ext.digest(igemm.patched_sources()))
    return step.igemm, igemm.gemm, dict(generated_sha256=hashes, modules=[step.__name__, boundary.__name__])


def fallback(a, b, sa, sb, gid):
    if a.shape[0] <= s3.BATCH:
        return "small_or_decode"
    if b.shape != SHAPES[gid % 1000]:
        return "weight_shape"
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        return "input_dtype"
    if not a.is_contiguous() or b.stride() != (1, b.shape[0]):
        return "layout"
    if (
        sa.dtype != torch.float32
        or sb.dtype != torch.float32
        or sa.numel() != a.shape[0]
        or sb.numel() != 1
        or not sa.is_contiguous()
        or not sb.is_contiguous()
    ):
        return "scales"
    return None


class Projections:
    def __init__(self, gate, ptr: int, *, repeat: bool = False):
        if (gate is None) != (not ptr):
            raise ValueError("supply both a GEMM gate and its control word, or neither")
        if not ptr:
            self.control = torch.zeros(4, dtype=torch.int32, pin_memory=True)
            gate, ptr = gate_v3.gate, self.control.data_ptr()
        self.gate, self.ptr = gate, ptr
        self.repeat = None
        if repeat:
            from . import repeat_gemm_v3
            self.repeat = repeat_gemm_v3.Repeat()
        else:
            self.step, self.resume, self.info = _extensions()
        self.stock = torch.ops._C.cutlass_scaled_mm
        self.progress = torch.zeros(512, dtype=torch.int32, device="cuda")
        self.cooperative = Counter()
        self.stock_reasons = Counter()

    def after_stock(self, gid: int, reason: str) -> None:
        self.gate(self.ptr, gid)
        self.stock_reasons[reason] += 1

    def project(self, out, a, b, sa, sb, gid: int) -> None:
        reason = fallback(a, b, sa, sb, gid)
        if reason is not None:
            self.stock(out, a, b, sa, sb, None)
            self.after_stock(gid, reason)
            return
        if self.repeat is not None:
            self.repeat.project(out, a, b, sa, sb, gid, self.ptr, self.progress)
            self.cooperative[gid] += 1
            return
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
        return dict(
            **info, schedule=schedule, stock_through_tokens=s3.BATCH,
            progress_bytes=self.progress.nbytes, cooperative_calls=self.cooperative.total(),
            cooperative_sites=len(self.cooperative), cooperative_by_position=dict(by_pos),
            stock_calls=self.stock_reasons.total(), stock_reasons=dict(self.stock_reasons),
            counts_include_graph_replay=False,
        )


def patch(kernel, ids):
    load = kernel.process_weights_after_loading
    apply = kernel.apply_scaled_mm

    @functools.wraps(load)
    def loaded(self, layer):
        load(self, layer)
        self._poe_gid = ids.get(getattr(layer, "prefix", None))

    @functools.wraps(apply)
    def scaled(self, *, A, B, out_dtype, As, Bs, bias, output_shape):
        gid = getattr(self, "_poe_gid", None)
        if (
            gid is None
            or bias is not None
            or out_dtype != torch.bfloat16
            or A.shape[1] != B.shape[0]
            or B.shape[1] != self.logical_output_size
        ):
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
