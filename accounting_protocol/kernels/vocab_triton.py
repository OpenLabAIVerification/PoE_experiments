"""Standalone interruptible BF16 TMA vocabulary projection Triton kernel (zero V2 lab imports)."""
from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _flag(ctl, P, pid, LANES: tl.constexpr, STEP: tl.constexpr):
    lane = tl.arange(0, LANES)
    req = tl.max(tl.load(P + 255 + lane, mask=lane == 0, other=0, volatile=True), 0)
    if pid % STEP == 0 and req == 0:
        ptr = ctl.to(tl.pointer_type(tl.int32))
        signal = tl.max(tl.load(ptr + lane, mask=lane == 0, other=0, volatile=True), 0)
        if signal == 1:
            tl.atomic_or(P + 255, 1, sem="relaxed")
        req = signal
    return req


@triton.jit
def vocab_project_kernel(
    X, W, Y, ctl, P, n, m,
    M: tl.constexpr, B: tl.constexpr, D: tl.constexpr,
    LANES: tl.constexpr, MORE: tl.constexpr, STEP: tl.constexpr,
):
    pid = tl.program_id(0)
    if MORE:
        if tl.load(P + 256 + pid) == 0:
            return
    req = _flag(ctl, P, pid, LANES, STEP)
    if req > 0 and pid >= req - 1:
        tl.store(P + 256 + pid, 1)
        tl.atomic_add(P, 1, sem="relaxed")
        return
    if MORE:
        tl.store(P + 256 + pid, 0)
    total = tl.full((B, M), 0, tl.float32)
    for part in range(0, 5120 // D):
        w = W.load([pid * B, part * D])
        x = X.load([0, part * D])
        total = tl.dot(w, tl.trans(x), total)
    j = pid * B + tl.arange(0, B)
    i = tl.arange(0, M)
    tl.store(Y + i[None, :] * n + j[:, None], total, i[None, :] < m)
