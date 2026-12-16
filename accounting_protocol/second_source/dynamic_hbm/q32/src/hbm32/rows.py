"""Bind the KV physically addressed by the worker and its actual input and hidden rows."""

import ctypes as c

import numpy as np
import torch

from kvproof.ledger import derive

from .engine import P, U, checked, library

OUT = np.dtype([("slot", "<u4"), ("token", "<u4"), ("kv", "V32"), ("hidden", "V32")])


class Config(c.Structure):
    _fields_ = [("layer", P * 64), ("kvkey", U * 8), ("hkey", U * 8), ("capacity", U)]


class Rows:
    def __init__(self, layers, blind, limit):
        layers = tuple(layers)
        if len(layers) != 64 or not 1 <= limit <= 1 << 20 or len(blind) != 32:
            raise ValueError("invalid row profile")
        self.layers = layers
        self.stream = torch.cuda.current_stream()
        self.slots = int(layers[0].size(0)) * 16
        if not 16 <= self.slots <= 1 << 20:
            raise ValueError("unsupported slot count")
        for t in layers:
            if (
                t.dtype != torch.bfloat16
                or t.device != self.stream.device
                or tuple(t.shape) != (self.slots // 16, 16, 2, 8, 128)
                or t.stride() != (32768, 2048, 128, 256, 1)
                or t.data_ptr() % 16
            ):
                raise ValueError("expected native Qwen3 slot layout")
        self.kvkey = derive("q32/v1/row", blind)
        self.hkey = derive("q32/v1/hidden", blind)
        self.cfg = Config(layer=(P * 64)(*[t.data_ptr() for t in layers]), capacity=self.slots)
        c.memmove(self.cfg.kvkey, self.kvkey, 32)
        c.memmove(self.cfg.hkey, self.hkey, 32)
        self.run = library("rows.cu").q32_rows
        self.run.argtypes = [P, P, P, P, U, P, U, P]
        self.run.restype = c.c_char_p
        self.size = limit
        self.out = torch.zeros((limit, OUT.itemsize), dtype=torch.uint8, device="cuda")
        self.host = torch.empty_like(self.out, device="cpu", pin_memory=True)
        self.view = self.host.numpy().reshape(-1).view(OUT)
        self.done = torch.cuda.Event()
        self.n = 0

    def _invoke(self, slots, ids, hidden, n, start):
        if self.n or not 0 < n <= self.size or torch.cuda.current_stream() != self.stream:
            raise ValueError("pending rows, invalid batch size or changed stream")
        if any(t.data_ptr() != p for t, p in zip(self.layers, self.cfg.layer, strict=True)):
            raise ValueError("KV allocation changed")
        self.n = n
        checked(
            self.run(
                c.byref(self.cfg),
                slots,
                ids,
                hidden,
                n,
                self.out.data_ptr(),
                start,
                self.stream.cuda_stream,
            )
        )
        self.host[:n].copy_(self.out[:n], non_blocking=True)
        self.done.record(self.stream)

    def launch(self, slots, tokens, hidden):
        n = slots.numel()
        for t, dtype, shape in (
            (slots, torch.int64, (n,)),
            (tokens, torch.int32, (n,)),
            (hidden, torch.bfloat16, (n, 5120)),
        ):
            if (
                t.device != self.stream.device
                or t.dtype != dtype
                or t.shape != shape
                or not t.is_contiguous()
                or t.data_ptr() % t.element_size()
                or t.is_neg()
            ):
                raise ValueError(f"invalid input {t.shape} {t.dtype} {t.stride()}")
        if hidden.data_ptr() % 16:
            raise ValueError("hidden row alignment")
        self.hold = (slots, tokens, hidden)
        self._invoke(slots.data_ptr(), tokens.data_ptr(), hidden.data_ptr(), n, 0)

    def read(self):
        if not self.n:
            raise ValueError("no batch")
        self.done.synchronize()
        data = self.view[: self.n].copy()
        self.n = 0
        self.hold = None
        if np.any(data["slot"] >= self.slots):
            raise ValueError("invalid worker slot")
        return data

    def all(self):
        values = np.empty(self.slots, dtype="V32")
        for start in range(0, self.slots, self.size):
            n = min(self.size, self.slots - start)
            self._invoke(None, None, None, n, start)
            batch = self.read()
            if not np.array_equal(batch["slot"], np.arange(start, start + n)):
                raise ValueError("index mismatch")
            values[start : start + n] = batch["kv"]
        return values
