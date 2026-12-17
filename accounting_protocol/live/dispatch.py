"""Keep the preceding image available until the first announced work is ready.

On the pinned V1 runner the connector handles synchronous imports before
_model_forward, and empty loads after it. Only the import callback or model
dispatch may open a delayed step. Reject paths which could change KV earlier.
"""
import contextlib
from functools import wraps
import gc

import torch


def observations(lengths, responder, warm, final):
    """Count Python dispatches after warmup. Graph replays can bypass these counters.

    Check against the large-prefill and synchronous decode shapes of this
    experiment. A mismatch flags missing observations, including a compiler
    that stopped going through the wrapped entry point.
    """
    import engine

    def delta(group, key):
        a = warm[group].get(key, {})
        b = final[group].get(key, {})
        return {k: b.get(k, 0)-a.get(k, 0) for k in sorted(a.keys() | b.keys()) if b.get(k) != a.get(k)}

    large = sum(n > engine.BATCH for n in lengths)
    n = len(lengths)
    fused = delta("fused", "calls")
    head = delta("vocabulary", "calls")
    attn = delta("prefill", "counts")
    observed = dict(announcements=sum(responder.get(k, 0) for k in
                     ("announced_at_import", "announced_at_model", "entry_steps")),
                    head=head.get("tma", 0)+head.get("bands", 0),
                    attention=attn.get("layer_calls", 0),
                    **{op: fused.get(op, 0) for op in ("qk", "pack", "norm", "activation", "residual")})
    expected = dict(announcements=n, head=n, attention=large*engine.LAYERS,
                    qk=large*engine.LAYERS, pack=large*engine.LAYERS, norm=large*engine.LAYERS,
                    activation=large*engine.LAYERS, residual=large*(engine.LAYERS-1))
    return dict(steps=n, large_steps=large, expected=expected, observed=observed,
                mismatches=[k for k in expected if expected[k] != observed[k]],
                fused_fallback=delta("fused", "fallback"), attention_fallback=delta("prefill", "fallback"),
                vocabulary=head, prefill=attn, counts_include_graph_replay=False)


def preflight(so):
    if (getattr(so, "new_block_ids_to_zero", True) or getattr(so, "kv_cache_block_copies", True)
            or getattr(so, "scheduled_encoder_inputs", True) or getattr(so, "scheduled_spec_decode_tokens", True)
            or not getattr(so, "total_num_scheduled_tokens", 0)):
        raise ValueError("unannounced work before V1 model dispatch")


class Dispatch:
    def __init__(self):
        self.pending = self.stream = None
        self.has_imports = self.forward = False
        self.models = self.imports = 0
        self.restore_gc = False
        self.deferred = 0

    def entering(self):
        # This is the private, synchronous worker. Keep automatic cyclic
        # collection in the intervals where the responder can answer at
        # once. Do not force a collection or enable a previously disabled GC.
        if gc.isenabled():
            gc.disable()
            self.restore_gc = True
            self.deferred += 1

    def published(self):
        if self.restore_gc:
            self.restore_gc = False
            gc.enable()

    def arm(self, has_imports, callback):
        if self.stream is not None or self.pending is not None:
            raise RuntimeError("previous dispatch unfinished")
        if (callback is not None or has_imports) and not callable(callback):
            raise ValueError("missing announcement")
        self.stream = torch.cuda.current_stream()
        self.pending, self.has_imports = callback, has_imports

    def _open(self, imports):
        if (self.pending is None or self.has_imports != imports or self.forward
                or torch.cuda.current_stream() != self.stream):
            raise RuntimeError("unexpected dispatch order or stream")
        callback, self.pending = self.pending, None
        callback()

    def load(self):
        self._open(True)
        self.imports += 1

    def model(self):
        if self.pending is not None:
            self._open(False)
            self.models += 1
        if self.forward or self.stream != torch.cuda.current_stream():
            raise RuntimeError("unannounced or repeated forward")
        self.forward = True

    def finish(self):
        if not self.forward or self.pending is not None or self.stream != torch.cuda.current_stream():
            raise RuntimeError("missing dispatch or wrong stream")
        self.stream, self.forward = None, False

    @contextlib.contextmanager
    def installed(self, runner):
        wrapped = "_model_forward" in vars(runner)
        original = runner._model_forward

        @wraps(original)
        def model(*args, **kwargs):
            self.model()
            return original(*args, **kwargs)

        runner._model_forward = model
        try:
            yield
        finally:
            if wrapped:
                runner._model_forward = original
            else:
                del runner._model_forward
