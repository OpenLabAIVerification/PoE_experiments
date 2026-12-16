"""Characterize which first-layer arithmetic reproduces the deployed kernel."""

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from hbm32.decode_weights import DIMS, checkpoint
from hbm32.norm import normalized, sum_squares
from poc import emu
from vllm import _custom_ops as ops


def gpu(x):
    return torch.from_numpy(x.copy()).cuda().view(torch.bfloat16)


def check(E, w, rows):
    count = Counter()
    gw = gpu(w)
    for k in range(0, len(rows), 1024):
        inp = rows[k : k + 1024]
        x = gpu(inp)
        y = torch.empty_like(x)
        for i in range(0, len(x), 16):
            ops.rms_norm(y[i : i + 16], x[i : i + 16], gw, DIMS.eps)
        expected = y.view(torch.uint16).cpu().numpy()
        sums = sum_squares(inp)
        count["scalars"] += expected.size
        count["rows"] += len(inp)
        for mode in ("division", "multiply", "fused"):
            actual = normalized(E, inp, w, sums, mode)
            count[mode + "_diff"] += int((actual != expected).sum())
            count[mode + "_rows_diff"] += int(np.any(actual != expected, axis=1).sum())
        if k % 32768 == 0:
            print(dict(count))
    return dict(count)


if __name__ == "__main__":
    ck = checkpoint()
    E = emu.Emulator()
    w = ck.group("L0/rms1.w").reshape(-1)
    rng = np.random.default_rng(38)
    inp = (rng.normal(size=(2048, 5120)) * np.exp2(rng.uniform(-15, 8, (2048, 1)))).astype(
        np.float32
    )
    test = (inp.view("<u4") >> 16).astype("<u2")
    out = dict(device=torch.cuda.get_device_name(), forward_rows=16)
    out["synthetic"] = check(E, w, test)
    out["embeddings"] = check(E, w, ck.group("embed.w"))
    print(out)
    (Path(os.environ["Q32"]) / "results/norm.json").write_text(json.dumps(out, indent=2) + "\n")
