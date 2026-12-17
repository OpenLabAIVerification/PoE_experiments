"""Move announced KV blocks from the pinned bank directly into the FP8 pool."""
import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np
import torch

import combined
import engine as e
from native_build import build

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "interrupt_lab" / "ingress" / "pull.cu"
SOURCES = [HERE / "ingress.py", HERE / "native_build.py", SOURCE]


@cache
def library():
    lib = build("ingress_pull", SOURCE.read_text())
    p, i = ct.c_void_p, ct.c_int
    lib.mapped.argtypes = [p, ct.POINTER(p)]
    lib.launch.argtypes = [p, ct.c_size_t, p, i, p, i, p, i, i, i, p]
    lib.mapped.restype = lib.launch.restype = i
    return lib


def validate(parts, lengths, capacity):
    """Validate the entire copy before its first write, including later sources."""
    starts = []
    for source, slots in parts:
        if (source not in lengths or slots.ndim != 1 or slots.dtype != np.int64
                or not len(slots) or len(slots) != lengths[source] or len(slots) % e.BS
                or slots.min() < e.BS or slots.max() >= capacity
                or not (slots.reshape(-1, e.BS) % e.BS == np.arange(e.BS)).all()
                or not (slots.reshape(-1, e.BS) == slots[::e.BS, None] + np.arange(e.BS)).all()):
            raise ValueError("invalid imported block or source")
        starts.append(slots[::e.BS])
    if not starts or len(np.unique(np.concatenate(starts))) != sum(map(len, starts)):
        raise ValueError("empty or overlapping imported blocks")
    return np.concatenate([slots for _, slots in parts])


def groups(lengths, width):
    """The native op accepts two independent sources. A gate can span a pair boundary."""
    start = offset = 0
    total = sum(lengths)
    for pair in range(0, len(lengths), 2):
        end = offset + sum(lengths[pair:pair+2])
        while start < end:
            k = start//width + 1
            stop = min(end, width*k)
            gate = k if stop == total or stop == k*width else None
            yield pair, offset, start-offset, stop-start, gate
            start = stop
        offset = end


class Pull:
    def __init__(self, bank, kv):
        if (not kv.is_cuda or not kv.is_contiguous() or kv.dtype != torch.uint8 or kv.ndim != 3
                or kv.shape[0] != e.LAYERS or kv.shape[2] != e.SLOT or kv.shape[1] > e.BLOCKS*e.BS
                or kv.data_ptr() % 16 or kv.shape[1] % e.BS):
            raise ValueError("invalid destination KV layout")
        self.lib, self.kv, self.bank = library(), kv, dict(bank)
        self.inputs, self.lengths = {}, {}
        for key, x in self.bank.items():
            if (x.device.type != "cpu" or not x.is_pinned() or not x.is_contiguous() or x.dtype != torch.uint8
                    or x.ndim != 3 or x.shape[0] != e.LAYERS or x.shape[2] != e.SLOT
                    or not 0 < x.shape[1] <= e.CONTEXT or x.shape[1] % e.BS):
                raise ValueError("invalid pinned KV bank")
            dev = ct.c_void_p()
            rc = self.lib.mapped(x.data_ptr(), ct.byref(dev))
            if rc or not dev.value or dev.value % 16:
                raise RuntimeError(f"unmapped KV prefix ({rc})")
            self.inputs[key] = (dev.value, x.shape[1])
            self.lengths[key] = x.shape[1]

    def warm(self):
        # Exercise the lazy CUDA entry point without writing to the real pool.
        if self.inputs:
            tmp = torch.empty((e.LAYERS, 2*e.BS, e.SLOT), dtype=torch.uint8, device=self.kv.device)
            s = np.arange(e.BS, 2*e.BS, dtype=np.int64)
            rc = self.lib.launch(tmp.data_ptr(), tmp.stride(0), *next(iter(self.inputs.values())), None, 0,
                                 s.ctypes.data, 0, e.BS, 2, torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(f"failed to warm pulled KV ({rc})")
            torch.cuda.current_stream().synchronize()

    def prepare(self, parts):
        slots = validate(parts, self.lengths, self.kv.shape[1])
        lengths = [len(sl) for _, sl in parts]
        inputs = [self.inputs[key] for key, _ in parts] + [(None, 0)]
        return slots, lengths, inputs

    def receive(self, kv, prepared, chunk, gate):
        if (kv.data_ptr() != self.kv.data_ptr() or kv.stride() != self.kv.stride()
                or kv.shape != self.kv.shape or kv.dtype != self.kv.dtype or chunk != combined.PULL_ROWS):
            raise ValueError("connector and prepared destination differ")
        slots, lengths, inputs = prepared
        stream = torch.cuda.current_stream().cuda_stream
        launch = self.lib.launch
        dst, pitch, src = kv.data_ptr(), kv.stride(0), slots.ctypes.data
        for pair, base, start, n, k in groups(lengths, chunk):
            rc = launch(dst, pitch, *inputs[pair], *inputs[pair+1], src+8*base, start, n, 2, stream)
            if rc:
                raise RuntimeError(f"pull failed ({rc})")
            if k is not None:
                gate(k)
