"""First RMSNorm on this BF16 5120-wide vLLM build at 16 rows per forward."""

import numpy as np
from poc.bf16 import bf16_to_f32, f32_to_bf16, fma32


def sum_squares(input_bits, reverse=False):
    x = bf16_to_f32(input_bits).reshape(-1, 5120)
    # 640 threads each load a vector of 8 consecutive BF16. On these
    # embeddings every squared element is exactly representable in FP32.
    sq = (x * x).reshape(-1, 20, 32, 8)
    sums = sq[:, :, :, 0]
    for i in range(1, 8):
        sums = sums + sq[:, :, :, i]
    # Warp shuffles with offsets 1, 2, 4, 8, 16. Lane 0 receives the sum.
    for _ in range(5):
        h = sums.shape[-1] // 2
        if reverse:
            sums = sums[:, :, :h] + sums[:, :, h:]
        else:
            sums = sums[:, :, ::2] + sums[:, :, 1::2]
    total = sums[:, 0, 0].copy()
    for i in range(1, 20):
        total += sums[:, i, 0]
    return total


def normalized(E, input_bits, weight_bits, sums=None, mode="division"):
    x = bf16_to_f32(input_bits).reshape(-1, 5120)
    w = bf16_to_f32(weight_bits).reshape(5120)
    if sums is None:
        sums = sum_squares(input_bits)
    eps = np.float32(1e-6)
    inv = np.float32(1 / 5120)
    if mode == "division":
        var = sums / np.float32(5120) + eps
    elif mode == "multiply":
        var = sums * inv + eps
    elif mode == "fused":
        var = fma32(sums, inv, eps)
    else:
        raise ValueError(mode)
    r = E.mufu.rsq(var)
    return f32_to_bf16((x * r[:, None]) * w).reshape(input_bits.shape)
