"""On the private host compare the model's real first V to arithmetic variants."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from hbm32.decode_weights import DIMS, checkpoint
from poc import decode, emu
from poc.bf16 import bf16_to_f32, f32_to_bf16
from poc.slices import rmsnorm


def gpu(a):
    return torch.from_numpy(a.copy()).view(torch.bfloat16).cuda()


def bits(t):
    return t.cpu().view(torch.uint16).numpy()


def compare(path):
    from vllm import _custom_ops as ops

    ck = checkpoint()
    E = emu.Emulator()
    with np.load(path) as a:
        x = ck.group("embed.w")[a["tokens"]]
        y = a["kv"].view("<u2").reshape(16, 64, 8, 2, 128)[:, 0, :, 1, :].reshape(16, 1024).copy()
    norm = ck.group("L0/rms1.w").reshape(-1)
    target = ck.group("L0/v.w")
    normalized = np.stack([rmsnorm(E, row, norm, DIMS.eps, 16) for row in x])
    rms = torch.empty_like(gpu(x))
    ops.rms_norm(rms, gpu(x), gpu(norm), DIMS.eps)
    actual = bits(rms)
    W = gpu(np.vstack([ck.group("L0/" + z + ".w") for z in ("q", "k", "v")]))

    def mismatch(u, v):
        return int((u != v).sum())

    def replay(n):
        return bits(torch.nn.functional.linear(n, W)[:, -1024:])

    out = dict(
        values=int(y.size),
        inputs=int(x.size),
        norm_diff=mismatch(normalized, actual),
        v_from_kernel=mismatch(y, replay(rms)),
        v_from_emu_norm=mismatch(y, replay(gpu(normalized))),
        default_bf16_reduced=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    )
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    out["v_no_bf16_reduction"] = mismatch(y, replay(rms))
    out["first_row_candidates"] = {}
    j = 1
    for s in range(1, 21):
        try:
            bounds = decode.splitk_chunks(5120, s)
        except AssertionError:
            continue
        p = decode.gemm(E, normalized[j], target, s)
        q = decode.gemm(E, actual[j], target, s)
        acc = np.zeros(1024, dtype=np.float32)
        h = bf16_to_f32(actual[j])
        for lo, hi in bounds:
            mul = E.tc.matmul(
                np.ascontiguousarray(h[None, lo:hi]),
                np.ascontiguousarray(bf16_to_f32(target[:, lo:hi]).T),
            )[0]
            acc = bf16_to_f32(f32_to_bf16(acc + mul))
        out["first_row_candidates"][s] = dict(
            emu=mismatch(p, y[j]),
            actual=mismatch(q, y[j]),
            reduced=mismatch(f32_to_bf16(acc), y[j]),
        )
    return out


if __name__ == "__main__":
    root = Path(os.environ["POE_DIR"])
    res = compare(root / "private/q32/proof/window_1088/1092.npz")
    print(json.dumps(res, indent=2))
    (root / "private/q32/proof/v_candidates.json").write_text(json.dumps(res, indent=2))
