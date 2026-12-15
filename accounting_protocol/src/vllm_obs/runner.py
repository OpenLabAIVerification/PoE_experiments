"""One-device BF16 vLLM profile. Uses the existing placement recorder unmodified.

The profile is the study's tracing configuration (the parameters of scripts/vllm_memory.py's trace: 8,192 batched
tokens, 256 sequences, model length 32,768, 92% memory budget, prefix caching, seed 0) on vLLM's V1 model runner with
synchronous scheduling; CUDA graphs and compilation are vLLM's defaults. The model comes from the Hugging Face cache
by name and revision. Attention backend, block size, chunked prefill and tensor parallelism are left to vLLM (they
resolve to FLASH_ATTN, 16, on, 1; the layout checks below fail otherwise).
"""

import os
from collections import Counter
from dataclasses import asdict, dataclass

import torch

from .record import canonical
from .serve import runner_of

WEIGHT_BYTES = 65524246528
MiB = 1 << 20
ROW = 256 << 10
LAYERS = 64
REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
MODEL = "Qwen/Qwen3-32B"
# A decode unit's prompt KV, as if transferred: vLLM's DecodeBenchConnector fills the blocks of every new request's
# prompt but its last token, synchronously in the request's first step, with normal random values (std > 0, so that
# a refilled block changes and the tracer's fingerprint sees every fill).
DECODE_BENCH = dict(kv_connector="DecodeBenchConnector", kv_role="kv_both",
                    kv_connector_extra_config=dict(fill_mean=0.0, fill_std=0.5))


@dataclass(frozen=True)
class Profile:
    blocks: int | None = None          # num_gpu_blocks_override; None: vLLM sizes the pool from the memory budget
    batch: int = 256
    tokens: int = 8192
    context: int = 32768
    graph: bool = True                 # vLLM's default CUDA graphs (FULL_AND_PIECEWISE) and compilation
    prefix: bool = True
    util: float = 0.92
    connector: str | None = None       # "decode_bench": vLLM's DecodeBenchConnector (a decode unit's injected prompt KV)

    def open(self):
        # The V1 model runner and the in-process engine must be chosen before vLLM reads its environment.
        if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "0" or os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
            raise ValueError("set VLLM_USE_V2_MODEL_RUNNER=0 and VLLM_ENABLE_V1_MULTIPROCESSING=0 before importing vLLM")
        from vllm import LLM

        if not (1 <= self.batch <= self.tokens and 0 < self.context):
            raise ValueError(f"unsupported geometry {self}")
        extra = {} if self.blocks is None else dict(num_gpu_blocks_override=self.blocks)
        if self.connector == "decode_bench":
            extra["kv_transfer_config"] = DECODE_BENCH
        elif self.connector is not None:
            raise ValueError(f"unknown connector {self.connector}")
        return LLM(
            model=MODEL,
            revision=REVISION,
            tokenizer_revision=REVISION,
            dtype="bfloat16",
            enforce_eager=not self.graph,
            async_scheduling=False,
            enable_prefix_caching=self.prefix,
            max_model_len=self.context,
            max_num_seqs=self.batch,
            max_num_batched_tokens=self.tokens,
            gpu_memory_utilization=self.util,
            seed=0,
            **extra,
        )

    def json(self):
        return asdict(self)


def layers_of(llm):
    ctx = llm.llm_engine.vllm_config.compilation_config.static_forward_context
    return tuple(canonical(ctx[f"model.layers.{i}.self_attn.attn"].kv_cache) for i in range(LAYERS))


def weights_of(runner):
    return {n: p.detach() for n, p in sorted(runner.get_model().named_parameters())}


def validate_ranges(weights, layers, pads=()):
    """Only credit live tensor payloads. Storage spans, aliases or slack do not qualify."""
    if len(layers) != 64 or not weights:
        raise ValueError("unexpected layer or model count")
    entries = []
    for group, items in (("weight", weights.values()), ("kv", layers), ("pad", pads)):
        for t in items:
            if not t.is_cuda or t.device.index != torch.cuda.current_device() or t.data_ptr() % 16:
                raise ValueError(f"unaligned or nonlocal {group}")
            if group == "kv":
                if t.shape != layers[0].shape or t.stride() != (32768, 2048, 128, 256, 1):
                    raise ValueError(f"unexpected KV layout {t.shape} {t.stride()}")
            elif not t.is_contiguous():
                raise ValueError(f"non-contiguous {group}")
            if t.dtype != (torch.uint8 if group == "pad" else torch.bfloat16):
                raise ValueError(f"wrong dtype for {group}")
            p = t.untyped_storage().data_ptr()
            end = t.data_ptr() + t.nbytes
            if not (p <= t.data_ptr() < end <= p + t.untyped_storage().nbytes()):
                raise ValueError(f"out of range {group}")
            entries.append((t.data_ptr(), end, group))
    entries.sort()
    if any(a[1] > b[0] for a, b in zip(entries, entries[1:], strict=False)):
        raise ValueError("intersecting tensor extents")
    sizes = Counter()
    for lo, hi, group in entries:
        sizes[group] += hi - lo
    if sizes["weight"] != WEIGHT_BYTES or sizes["kv"] != ROW * 16 * len(layers[0]):
        raise ValueError(f"wrong inventory {sizes}")
    return dict(sizes)


def geometry(llm, pads=()):
    runner = runner_of(llm)
    layers, weights = layers_of(llm), weights_of(runner)
    sizes = validate_ranges(weights, layers, pads)
    return dict(
        sizes=sizes,
        weight_tensors=len(weights),
        weight_sizes=dict(Counter(t.nbytes for t in weights.values())),
        layers=len(layers),
        layer_shape=list(layers[0].shape),
        strides=list(layers[0].stride()),
        kv_storages=len({t.untyped_storage().data_ptr() for t in layers}),
        weight_storages=len({t.untyped_storage().data_ptr() for t in weights.values()}),
    )
