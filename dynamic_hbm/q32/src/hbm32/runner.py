"""One-device BF16 vLLM profile. Uses the existing placement recorder unmodified."""

import os
from collections import Counter
from dataclasses import asdict, dataclass
from random import Random

import torch

from kvproof.record import canonical
from kvproof.serve import runner_of
from kvproof.workloads import Request

WEIGHT_BYTES = 65524246528
MiB = 1 << 20
ROW = 256 << 10
LAYERS = 64
REVISION = "9216db5781bf21249d130ec9da846c4624c16137"


@dataclass(frozen=True)
class Profile:
    blocks: int = 7168
    batch: int = 64
    tokens: int = 1024
    context: int = 8192
    graph: bool = True
    prefix: bool = True

    def open(self):
        from vllm import LLM

        if not (1 <= self.batch <= self.tokens and 0 < self.context <= self.blocks * 16):
            raise ValueError(f"unsupported geometry {self}")
        graph = {}
        if self.graph:
            sizes = sorted(
                {1, self.batch}
                | {k for k in (2, 4, 8, 12, 16, 24, 32, 48, 64, 96) if k <= self.batch}
            )
            graph = dict(
                compilation_config=dict(
                    mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=sizes
                )
            )
        return LLM(
            model=os.environ["POE_MODEL"],
            dtype="bfloat16",
            tensor_parallel_size=1,
            attention_backend="FLASH_ATTN",
            enforce_eager=not self.graph,
            async_scheduling=False,
            enable_chunked_prefill=True,
            enable_prefix_caching=self.prefix,
            max_model_len=self.context,
            max_num_seqs=self.batch,
            max_num_batched_tokens=self.tokens,
            block_size=16,
            num_gpu_blocks_override=self.blocks,
            gpu_memory_utilization=0.90,
            seed=42,
            disable_log_stats=True,
            skip_tokenizer_init=True,
            **graph,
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


def demand(name="map", seed=8123):
    """Integer-only arrivals. No user prompts, chat template or sampling RNG."""
    rng = Random(seed)
    req = []

    def tokens(n):
        return tuple(rng.randrange(1000, 100000) for _ in range(n))

    def add(arrival, length, limit, common=()):
        req.append(Request(len(req) + 1, arrival, common + tokens(length - len(common)), limit))

    if name == "map":
        add(0, 49, 10)
        add(11, 4097, 12)
        common = tokens(128)
        for i in range(8):
            add(32 + int(i > 0), 150 + i * 64, 16 + i, common)
        for i in range(64):
            add(64 + i // 16, 640 + (i % 5) * 90, 18 + i % 20)
        for i in range(48):
            add(164 + i // 12, 1700 + (i % 9) * 50, 14 + i % 17)
    elif name == "tight":
        add(0, 2113, 12)
        for i in range(32):
            add(32 + i // 16, 169 + (i % 9) * 16, 24 + i % 11)
    elif name == "small":
        common = tokens(32)
        add(0, 36, 9, common)
        add(2, 49, 6, common)
        add(4, 17, 5)
        add(10, 45, 5, common)
    elif name == "decode":
        for _ in range(32):
            add(0, 64, 128)
    else:
        raise ValueError("unknown workload")
    return req
