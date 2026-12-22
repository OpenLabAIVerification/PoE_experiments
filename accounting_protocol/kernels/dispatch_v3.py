"""Late step announcement so the preceding image remains answerable until first KV write (standalone V3)."""
from __future__ import annotations

import contextlib
import gc
from functools import wraps

import torch


def preflight(so) -> None:
    if (
        getattr(so, "new_block_ids_to_zero", True)
        or getattr(so, "kv_cache_block_copies", True)
        or getattr(so, "scheduled_encoder_inputs", True)
        or getattr(so, "scheduled_spec_decode_tokens", True)
        or not getattr(so, "total_num_scheduled_tokens", 0)
    ):
        raise ValueError("unannounced work before V1 model dispatch")


class Dispatch:
    def __init__(self):
        self.pending = self.stream = None
        self.has_imports = self.forward = False
        self.models = self.imports = 0
        self.restore_gc = False
        self.deferred = 0

    def entering(self) -> None:
        if gc.isenabled():
            gc.disable()
            self.restore_gc = True
            self.deferred += 1

    def published(self) -> None:
        if self.restore_gc:
            self.restore_gc = False
            gc.enable()

    def arm(self, has_imports: bool, callback) -> None:
        if self.stream is not None or self.pending is not None:
            raise RuntimeError("previous dispatch unfinished")
        if (callback is not None or has_imports) and not callable(callback):
            raise ValueError("missing announcement")
        self.stream = torch.cuda.current_stream()
        self.pending, self.has_imports = callback, has_imports

    def _open(self, imports: bool) -> None:
        if (
            self.pending is None
            or self.has_imports != imports
            or self.forward
            or torch.cuda.current_stream() != self.stream
        ):
            raise RuntimeError("unexpected dispatch order or stream")
        callback, self.pending = self.pending, None
        callback()

    def load(self) -> None:
        self._open(True)
        self.imports += 1

    def model(self) -> None:
        if self.pending is not None:
            self._open(False)
            self.models += 1
        if self.forward or self.stream != torch.cuda.current_stream():
            raise RuntimeError("unannounced or repeated forward")
        self.forward = True

    def finish(self) -> None:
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
