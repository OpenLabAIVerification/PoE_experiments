"""Standalone V3 interruptible chunked KV ingress pulls (zero V2 imports)."""
from __future__ import annotations

import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np
import torch

from . import gate_v3
from . import schedule_v3 as s3

SOURCE = Path(__file__).resolve().parent / "vendor" / "interrupt_lab" / "ingress" / "pull.cu"


@cache
def library():
    lib = gate_v3.build_native("ingress_pull_v3", SOURCE.read_text())
    p, i = ct.c_void_p, ct.c_int
    lib.mapped.argtypes = [p, ct.POINTER(p)]
    lib.launch.argtypes = [p, ct.c_size_t, p, i, p, i, p, i, i, i, p]
    lib.mapped.restype = lib.launch.restype = i
    return lib


_ARANGE_BS = np.arange(s3.BS, dtype=np.int64)


def validate(parts, lengths, capacity: int):
    starts = []
    bs = s3.BS
    for source, slots in parts:
        if (
            source not in lengths
            or slots.ndim != 1
            or slots.dtype != np.int64
            or not len(slots)
            or len(slots) != lengths[source]
            or len(slots) % bs
        ):
            raise ValueError("invalid imported block or source")
        blk = slots.reshape(-1, bs)
        s0 = blk[:, 0]
        # s0 % bs == 0 and blk == s0[:, None] + [0..bs-1] implies slots % bs == [0..bs-1] and min/max bounds
        if (
            int(s0.min()) < bs
            or int(s0.max()) + (bs - 1) >= capacity
            or (s0 % bs).any()
            or not np.array_equal(blk, s0[:, None] + _ARANGE_BS)
        ):
            raise ValueError("invalid imported block or source")
        starts.append(s0)
    if not starts:
        raise ValueError("empty or overlapping imported blocks")
    all_starts = starts[0] if len(starts) == 1 else np.concatenate(starts)
    if len(np.unique(all_starts)) != len(all_starts):
        raise ValueError("empty or overlapping imported blocks")
    return parts[0][1] if (len(parts) == 1 and parts[0][1].flags.c_contiguous) else np.concatenate([slots for _, slots in parts])


def groups(lengths, width: int):
    start = offset = 0
    total = sum(lengths)
    for pair in range(0, len(lengths), 2):
        end = offset + sum(lengths[pair:pair + 2])
        while start < end:
            k = start // width + 1
            stop = min(end, width * k)
            gate = k if stop == total or stop == k * width else None
            yield pair, offset, start - offset, stop - start, gate
            start = stop
        offset = end


class Pull:
    def __init__(self, bank, kv):
        if (
            not kv.is_cuda
            or not kv.is_contiguous()
            or kv.dtype != torch.uint8
            or kv.ndim != 3
            or kv.shape[0] != s3.LAYERS
            or kv.shape[2] != s3.SLOT
            or kv.shape[1] > s3.BLOCKS * s3.BS
            or kv.data_ptr() % 16
            or kv.shape[1] % s3.BS
        ):
            raise ValueError("invalid destination KV layout")
        self.lib, self.kv, self.bank = library(), kv, dict(bank)
        self.inputs, self.lengths = {}, {}
        for key, x in self.bank.items():
            if (
                x.device.type != "cpu"
                or not x.is_pinned()
                or not x.is_contiguous()
                or x.dtype != torch.uint8
                or x.ndim != 3
                or x.shape[0] != s3.LAYERS
                or x.shape[2] != s3.SLOT
                or not 0 < x.shape[1] <= s3.CONTEXT
                or x.shape[1] % s3.BS
            ):
                raise ValueError("invalid pinned KV bank")
            dev = ct.c_void_p()
            rc = self.lib.mapped(x.data_ptr(), ct.byref(dev))
            if rc or not dev.value or dev.value % 16:
                raise RuntimeError(f"unmapped KV prefix ({rc})")
            self.inputs[key] = (dev.value, x.shape[1])
            self.lengths[key] = x.shape[1]

    def warm(self) -> None:
        if self.inputs:
            tmp = torch.empty((s3.LAYERS, 2 * s3.BS, s3.SLOT), dtype=torch.uint8, device=self.kv.device)
            s = np.arange(s3.BS, 2 * s3.BS, dtype=np.int64)
            rc = self.lib.launch(
                tmp.data_ptr(), tmp.stride(0), *next(iter(self.inputs.values())), None, 0,
                s.ctypes.data, 0, s3.BS, 2, torch.cuda.current_stream().cuda_stream,
            )
            if rc:
                raise RuntimeError(f"failed to warm pulled KV ({rc})")
            torch.cuda.current_stream().synchronize()

    def prepare(self, parts):
        slots = validate(parts, self.lengths, self.kv.shape[1])
        lengths = [len(sl) for _, sl in parts]
        inputs = [self.inputs[key] for key, _ in parts] + [(None, 0)]
        return slots, lengths, inputs

    def receive(self, kv, prepared, chunk: int, gate) -> None:
        if (
            kv.data_ptr() != self.kv.data_ptr()
            or kv.stride() != self.kv.stride()
            or kv.shape != self.kv.shape
            or kv.dtype != self.kv.dtype
            or chunk != s3.PULL_ROWS
        ):
            raise ValueError("connector and prepared destination differ")
        slots, lengths, inputs = prepared
        stream = torch.cuda.current_stream().cuda_stream
        launch = self.lib.launch
        dst, pitch, src = kv.data_ptr(), kv.stride(0), slots.ctypes.data
        for pair, base, start, n, k in groups(lengths, chunk):
            rc = launch(dst, pitch, *inputs[pair], *inputs[pair + 1], src + 8 * base, start, n, 2, stream)
            if rc:
                raise RuntimeError(f"pull failed ({rc})")
            if k is not None:
                gate(k)
