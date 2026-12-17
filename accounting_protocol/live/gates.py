"""Mid-forward pauses in a single in-process vLLM FlashAttention worker.

Call GateBank(...).install() before constructing the engine. FlashAttention's
implementation runs inside vLLM's opaque attention op. A gate appended to that
op enters the same CUDA stream as the KV write, both in eager pieces and in
full decoder graphs. Keep the bank alive until the engine and its graphs go
away. The setup or verifier can check the list of legal IDs via gate_ids.

One listener owns request(), parked() and release(). The engine brackets its
forward, including its final CUDA completion event, with a state lock shared
with the listener. It must not change memory at commit while the listener is
answering. A request missing the final gate can be withdrawn by release()
*after* the completion event, with the answer then at gate -1. No GPU-wide
synchronization, allocation, or dependency on the forward stream is safe
while parked. Use another, pre-warmed nonblocking CUDA stream for the reply.

The live demo's native responder (responder.py) uses the same words from
C++ instead of request(), parked() and release(), arms them at any time and
adds a commit gate after the forward (gate -1), which also writes word 2.

With a decode attention cut (cut.py), the bank also places a gate between
the attention op's groups of requests (ids 1000 * layer + 1 .. groups - 1),
and its gate after the attention op takes position cut.AFTER (800), so the
ids of a step increase in the order of the forward.
"""

import functools
import time

import torch

import b3k


class GateBank:
    def __init__(self, depth=64, stride=1, cut=None):
        if not (1 <= stride <= depth) or (cut is not None and stride != 1):
            raise ValueError("invalid layer depth or gate stride")
        self.depth, self.stride, self.cut = depth, stride, cut
        after = 0 if cut is None else cut.plan["gate_after_attention"]
        self.gate_ids = tuple(1000 * k + after for k in range(1, depth + 1)
                              if k % stride == 0 or k == depth)
        self._layers = {f"model.layers.{k - 1}.self_attn.attn": k * 1000 + after
                        for k in range(1, depth + 1)}
        self._seen = set()
        self._original = None
        self._gate = b3k.ext().gate
        # The existing gate kernel reads the pause flag at index 0 over UVA.
        # Index 1 is zero between parks, or the parked gate number plus one.
        self._ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
        self._ptr = self._ctl.data_ptr()
        self._words = self._ctl.numpy()
        self._events = []
        self._next_event = 0

    def limit_submissions(self, window):
        """Keep space for the responder in the CUDA launch queue during eager prefill.

        Called after warmup. Wait on a previously submitted event, never the whole
        device or a future submission. The native responder needs no Python to release
        a parked forward. No event is inserted into a captured graph.
        """
        self._events = [torch.cuda.Event(blocking=True) for _ in range(window)]
        for event in self._events:
            event.record()
        if self._events:
            self._events[-1].synchronize()

    def checkpoint(self):
        if self._events and not torch.cuda.is_current_stream_capturing():
            event = self._events[self._next_event]
            event.synchronize()
            event.record()
            self._next_event = (self._next_event + 1) % len(self._events)

    def install(self):
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        if self.cut is not None:
            # decode attention in groups, a gate between groups (cut.py); this bank's gate follows the whole op
            self.cut.install(self._gate, self._ptr)
        orig = FlashAttentionImpl.forward
        if self._original is not None or hasattr(orig, "_accounting_gates"):
            raise RuntimeError("pause gates already installed")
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

        gated._accounting_gates = self
        FlashAttentionImpl.forward = gated
        return self

    def validate(self):
        """Check startup profiling and capture reached the requested layers."""
        if self._seen != set(self.gate_ids):
            raise RuntimeError(f"unvisited pause gates: {sorted(set(self.gate_ids) - self._seen)}")
        if self.cut is not None:
            self.cut.validate()

    def uninstall(self):
        """Only after shutdown. Captured graphs contain the control address."""
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        if getattr(FlashAttentionImpl.forward, "_accounting_gates", None) is not self:
            raise RuntimeError("current gate patch is not this bank's")
        FlashAttentionImpl.forward = self._original
        self._original = None
        self._seen.clear()
        if self.cut is not None:
            self.cut.uninstall()

    def request(self):
        if self._words[0] or self._words[1]:
            raise RuntimeError("an earlier pause is still pending")
        self._words[0] = 1

    def parked(self):
        word = int(self._words[1])
        return word - 1 if word else None

    def release(self):
        self._words[0] = 0
        # A queued nonce may arrive immediately. Do not let the listener
        # observe this gate's old acknowledgement on the subsequent pause.
        if self._words[1]:
            until = time.monotonic() + 5.0
            while self._words[1]:
                if time.monotonic() > until:
                    raise RuntimeError("GPU did not release its pause gate")
