"""Synthetic clean decode step. The callable supplied by a test stands in for model dispatch."""
from types import SimpleNamespace


def clean(t):
    step = SimpleNamespace(t=t, rs=[], inject=[], rows=range(128))
    so = SimpleNamespace(has_sync_kv_loads=False, new_block_ids_to_zero=None, kv_cache_block_copies=None,
                         scheduled_encoder_inputs={}, scheduled_spec_decode_tokens={},
                         kv_connector_metadata=SimpleNamespace(reqs_to_fill={}, sources={}),
                         total_num_scheduled_tokens=len(step.rows), num_scheduled_tokens=dict.fromkeys(step.rows, 1))
    return step, so


class Runner:
    def __init__(self, submit):
        self.submit = submit

    def _model_forward(self, *args, **kwargs):
        return self.submit(*args, **kwargs)
