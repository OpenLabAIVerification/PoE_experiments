"""Standalone V3 mid-forward pause gates (zero V2/b3k imports)."""
from __future__ import annotations

import functools
import time

import torch

from . import gate_v3


class GateBank:
    def __init__(self, depth: int = 64, stride: int = 1, cut=None, *, decode_guard: bool = False):
        if not (1 <= stride <= depth) or (cut is not None and stride != 1):
            raise ValueError("invalid layer depth or gate stride")
        self.depth, self.stride, self.cut = depth, stride, cut
        after = 0 if cut is None else cut.plan["gate_after_attention"]
        self.gate_ids = tuple(1000 * k + after for k in range(1, depth + 1) if k % stride == 0 or k == depth)
        self._layers = {f"model.layers.{k - 1}.self_attn.attn": k * 1000 + after for k in range(1, depth + 1)}
        self._seen: set[int] = set()
        self._original = None
        # Allocate before capture and retain this address for the forward and responder graphs.
        # In schedule-only mode there is no responder and the hint stays clear.
        self.armed = torch.zeros(1, dtype=torch.int32, device="cuda") if decode_guard else None
        self._gate = self._decode_gate if decode_guard else gate_v3.gate
        # Host-mapped UVA control words: [0]=pause_req, [1]=parked_gid+1 (or 0x80000000 for commit), [2]=commit_passed_step
        self._ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
        self._ptr = self._ctl.data_ptr()
        self._words = self._ctl.numpy()
        self._events: list[torch.cuda.Event] = []
        self._next_event = 0

    def _decode_gate(self, ptr: int, gid: int) -> None:
        # Keep a direct host check at every QKV boundary (804), all inter-attention group
        # boundaries, and guarded after-attention (800); skip redundant captured GEMM gates
        # (o_proj=801, gate_up=802, down=803) inside decode graphs (< 2.3 ms max at 16 Hz).
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and (gid % 1000) in (801, 802, 803):
            return
        guarded = gid % 1000 != 804 and capturing
        gate_v3.gate(ptr, gid, armed_ptr=self.armed.data_ptr() if guarded else 0)

    def limit_submissions(self, window: int) -> None:
        self._events = [torch.cuda.Event(blocking=True) for _ in range(window)]
        for event in self._events:
            event.record()
        if self._events:
            self._events[-1].synchronize()

    def checkpoint(self) -> None:
        if self._events and not torch.cuda.is_current_stream_capturing():
            event = self._events[self._next_event]
            event.synchronize()
            event.record()
            self._next_event = (self._next_event + 1) % len(self._events)

    def install(self):
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        if self.cut is not None:
            self.cut.install(self._gate, self._ptr)
        orig = FlashAttentionImpl.forward
        if self._original is not None or hasattr(orig, "_accounting_protocol_gates"):
            raise RuntimeError("V3 pause gates already installed")
        self._original = orig
        wanted = frozenset(self.gate_ids)

        @functools.wraps(orig)
        def gated(impl, layer, *args, **kwargs):
            result = orig(impl, layer, *args, **kwargs)
            gid = self._layers[layer.layer_name]
            if gid in wanted:
                self._gate(self._ptr, gid)
                self._seen.add(gid)
                self.checkpoint()
            return result

        gated._accounting_protocol_gates = self
        FlashAttentionImpl.forward = gated
        return self

    def validate(self, *, require_cut: bool = True) -> None:
        if self._seen != set(self.gate_ids):
            raise RuntimeError(f"unvisited pause gates: {sorted(set(self.gate_ids) - self._seen)[:8]}")
        if self.cut is not None:
            self.cut.validate(require_cut=require_cut)

    def uninstall(self) -> None:
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        if getattr(FlashAttentionImpl.forward, "_accounting_protocol_gates", None) is not self:
            raise RuntimeError("current gate patch is not this bank's")
        FlashAttentionImpl.forward = self._original
        self._original = None
        self._seen.clear()
        if self.cut is not None:
            self.cut.uninstall()

    def request(self) -> None:
        if self.armed is not None:
            raise RuntimeError("guarded decode gates require the native responder")
        if self._words[0] or self._words[1]:
            raise RuntimeError("an earlier pause is still pending")
        self._words[0] = 1

    def parked(self):
        word = int(self._words[1])
        return word - 1 if word else None

    def release(self) -> None:
        self._words[0] = 0
        if self._words[1]:
            until = time.monotonic() + 5.0
            while self._words[1]:
                if time.monotonic() > until:
                    raise RuntimeError("GPU did not release its pause gate")
