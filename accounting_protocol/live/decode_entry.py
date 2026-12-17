"""Use the first QKV image while a synchronous decode step prepares its model inputs.

engine.open_engine pins the V1 worker version, connector and model. The previous
commit synchronized its stream. On a clean step no challenge-visible writes
occur from the announcement up to the first QKV gate. GPUModelRunner enters
the connector and then calls _model_forward to dispatch either graph or eager
execution. Close *before* that call, even if dispatch itself takes a long time.
"""
import contextlib


def supported(runner):
    """Keep unfamiliar or already wrapped workers on the ordinary GPU gates."""
    cls = type(runner)
    return (cls.__module__ == "vllm.v1.worker.gpu_model_runner" and cls.__name__ == "GPUModelRunner"
            and callable(getattr(cls, "_model_forward", None))
            and hasattr(runner, "__dict__")
            and not {"execute_model", "_prepare_inputs", "_model_forward"}.intersection(vars(runner))
            and getattr(runner, "use_async_scheduling", None) is False
            and getattr(runner, "speculative_config", False) is None
            and getattr(getattr(runner, "cache_config", None), "mamba_cache_mode", None) == "none")


def stable(step, so):
    """Require a pure decode batch and empty imports on both sides of HostKVConnector."""
    meta = getattr(so, "kv_connector_metadata", None)
    return (len(step.rs) == 0 and len(step.inject) == 0 and getattr(so, "has_sync_kv_loads", None) is False
            and getattr(meta, "reqs_to_fill", None) == {} and getattr(meta, "sources", None) == {}
            and not getattr(so, "new_block_ids_to_zero", True) and not getattr(so, "kv_cache_block_copies", True)
            and not getattr(so, "scheduled_encoder_inputs", True) and not getattr(so, "scheduled_spec_decode_tokens", True)
            and 0 < len(step.rows) == getattr(so, "total_num_scheduled_tokens", 0)
            == len(getattr(so, "num_scheduled_tokens", ())))


class Entry:
    def __init__(self, responder):
        self.responder = responder
        self.active, self.t = False, None
        self.steps = self.waits = 0

    def announce(self, step, sched, so):
        if self.t is not None:
            raise RuntimeError("previous decode entry still open")
        use = self.active and stable(step, so)
        self.responder.announce(step.t, sched, decode_entry=use)
        if use:
            self.steps += 1
            self.t = step.t

    @contextlib.contextmanager
    def installed(self, runner):
        if self.active or "_model_forward" in vars(runner):
            raise RuntimeError("model dispatch already wrapped")
        original = runner._model_forward

        def dispatch(*args, **kwargs):
            if self.t is not None:
                self.waits += self.responder.close_entry(self.t)
                self.t = None
            return original(*args, **kwargs)

        runner._model_forward = dispatch
        self.active = True
        try:
            yield
        finally:
            self.active = False
            del runner._model_forward
