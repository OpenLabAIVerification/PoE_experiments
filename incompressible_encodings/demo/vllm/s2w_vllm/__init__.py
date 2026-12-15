"""S2-64-encoded weights in vLLM: an out-of-tree quantization method "s2w". Import this module before building the
engine; with VLLM_ENABLE_V1_MULTIPROCESSING=0 the engine core runs in this process, so the registration is seen.

- Every linear weight (qkv, o, gate_up, down; merged as vLLM stores them) and lm_head is registered with the panel op
  in process_weights_after_loading and, in mode s2w, encoded in place (mode copy keeps the plain bytes). The
  embedding table and the norms stay plain.
- apply() calls one torch custom op, s2wdemo::panel_linear(x, weight, matrix_id) (core.py): opaque to torch.compile
  (fake impl gives the shape), current stream only, allocates only its output, never syncs; CUDA graphs (FULL and
  PIECEWISE) capture its launches. Panel plans and the mode are looked up at run time by matrix_id, so the compiled
  graph (which holds only the matrix ids) is the same for every panel size and both modes.
See core.py for the options (S2W_MODE, S2W_DECODER, S2W_PANEL_MIB, S2W_PIPE, S2W_VERIFY).
"""
import torch

from . import core
from .core import LAYERS, MATS, VERIFY_ROWS, decode_full, summary  # noqa: F401

from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod  # noqa: E402
from vllm.model_executor.layers.quantization import register_quantization_config  # noqa: E402
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig  # noqa: E402
from vllm.model_executor.layers.vocab_parallel_embedding import (  # noqa: E402
    ParallelLMHead, UnquantizedEmbeddingMethod)


def _setup(layer, prefix):
    layer._s2w_mid = core.register(layer.weight.data, prefix=prefix, layer=layer)


def _apply(layer, x, bias):
    y = torch.ops.s2wdemo.panel_linear(x, layer.weight, layer._s2w_mid)
    return y if bias is None else y + bias


class S2WLinearMethod(UnquantizedLinearMethod):
    def __init__(self, prefix):
        super().__init__()
        self.prefix = prefix

    def process_weights_after_loading(self, layer):
        _setup(layer, self.prefix)

    def apply(self, layer, x, bias=None):
        return _apply(layer, x, bias)


class S2WLMHeadMethod(UnquantizedEmbeddingMethod):
    def __init__(self, prefix):
        super().__init__()
        self.prefix = prefix

    def process_weights_after_loading(self, layer):
        _setup(layer, self.prefix)

    def apply(self, layer, x, bias=None):
        return _apply(layer, x, bias)


@register_quantization_config("s2w")
class S2WConfig(QuantizationConfig):
    def __init__(self):
        super().__init__()

    def get_name(self):
        return "s2w"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 80

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, ParallelLMHead):
            return S2WLMHeadMethod(prefix)
        if isinstance(layer, LinearBase):
            return S2WLinearMethod(prefix)
        return None
