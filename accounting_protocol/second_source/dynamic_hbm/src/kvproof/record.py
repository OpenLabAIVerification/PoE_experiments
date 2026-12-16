"""Small integration surface between vLLM and an append-only event sink.

The recorder observes deltas from the scheduler, row order from the worker and
nothing from the KV pool. This file targets the pinned vLLM V1 in-process runner.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from time import perf_counter_ns

from .serve import runner_of


def attention_layers(llm):
    ctx = llm.llm_engine.vllm_config.compilation_config.static_forward_context
    by_id = {}
    for name, layer in ctx.items():
        match = re.fullmatch(r"model\.layers\.(\d+)\.self_attn\.attn", name)
        if match and hasattr(layer, "kv_cache"):
            by_id[int(match[1])] = layer
    if len(by_id) != 36:
        raise ValueError(f"expected all 36 Qwen3-4B layers, got {len(by_id)}")
    return [by_id[i] for i in range(len(by_id))]


def canonical(cache):
    """No copies. The cache stores contiguous K||V pairs per head."""
    import torch

    if cache.dtype != torch.bfloat16 or tuple(cache.shape[1:]) != (8, 16, 256):
        raise ValueError(f"unsupported cache layout {cache.shape} {cache.dtype}")
    x = cache.unflatten(-1, (2, 128)).permute(0, 2, 3, 1, 4)
    if x.data_ptr() != cache.data_ptr() or x.stride(0) != 32768:
        raise ValueError("unexpected physical block packing")
    return x


def pool(llm):
    layers = [canonical(layer.kv_cache) for layer in attention_layers(llm)]
    if len({layer.data_ptr() for layer in layers}) != len(layers):
        raise ValueError("layer aliasing")
    if len({(tuple(layer.shape), tuple(layer.stride())) for layer in layers}) != 1:
        raise ValueError("heterogeneous layers")
    return layers


def header_for(layers, offload=False):
    b, s, _, h, d = layers[0].shape
    return dict(
        format="kvtrace2" if offload else "kvtrace1",
        blocks=b,
        block_size=s,
        layers=len(layers),
        kv_heads=h,
        head_dim=d,
        element_bytes=layers[0].element_size(),
    )


def slots_of(layers, slots):
    """Gather [slots,layers,K/V,heads,dim] for diagnostics, never the fast path."""
    import torch

    block, offset = slots // layers[0].size(1), slots % layers[0].size(1)
    return torch.stack([x[block, offset] for x in layers], dim=1)


def snapshot(layers):
    import torch

    return torch.stack(layers, dim=2).flatten(0, 1)


class Placement:
    def __init__(self, offload=False):
        self.offload = offload
        self.ids = {}
        self.lengths = {}
        self.steps = self.preemptions = self.resumes = 0

    def begin(self, so):
        if (
            so.new_block_ids_to_zero
            or so.scheduled_spec_decode_tokens
            or so.kv_cache_block_copies
            or (so.kv_connector_metadata and not self.offload)
            or so.scheduled_encoder_inputs
        ):
            raise ValueError("unsupported implicit KV write, connector, encoder or speculation")
        release, bind = [], []
        # vLLM can deliver an old completion from a previous workload. Only
        # mapped requests belonging to this workload can release physical pages.
        preempt = so.preempted_req_ids or set()
        self.preemptions += len(preempt)
        for rid in so.finished_req_ids | preempt:
            if rid in self.lengths:
                release.append(self.ids[rid])
                del self.lengths[rid]
        release.sort()
        for req in so.scheduled_new_reqs:
            if req.req_id in self.lengths:
                raise ValueError("new request already mapped")
            self._append(req.req_id, req.block_ids, bind)
        cached = so.scheduled_cached_reqs
        self.resumes += len(cached.resumed_req_ids)
        for rid, blocks in zip(cached.req_ids, cached.new_block_ids, strict=True):
            if rid in cached.resumed_req_ids:
                if rid in self.lengths:
                    raise ValueError("resume without release")
            elif rid not in self.lengths:
                raise ValueError("unknown cached request")
            if blocks is not None:
                self._append(rid, blocks, bind)
        extra = {}
        if self.offload:
            m = so.kv_connector_metadata
            if type(m).__name__ != "SimpleCPUOffloadMetadata":
                raise ValueError(f"unsupported metadata {type(m)}")
            extra = dict(
                load=[
                    [int(c), int(g)]
                    for c, g in zip(m.load_cpu_blocks, m.load_gpu_blocks, strict=True)
                ],
                store=[
                    [int(g), int(c)]
                    for g, c in zip(m.store_gpu_blocks, m.store_cpu_blocks, strict=True)
                ],
            )
        return release, bind, extra

    def _append(self, rid, groups, bind):
        (physical,) = groups
        offset = self.lengths.get(rid, 0)
        ident = self.ids[rid]
        for j, p in enumerate(physical, offset):
            bind.append([ident, j, int(p)])
        self.lengths[rid] = offset + len(physical)

    def end(self, so, batch, delta):
        release, bind, extra = delta
        positions = batch.num_computed_tokens_cpu
        counts = so.num_scheduled_tokens
        write = (
            [[self.ids[r], int(positions[i]), counts[r]] for i, r in enumerate(batch.req_ids)]
            if counts
            else []
        )
        if sum(w[2] for w in write) != so.total_num_scheduled_tokens:
            raise ValueError("incomplete worker row order")
        self.steps += 1
        return dict(
            step=self.steps,
            us=0,
            release=release,
            bind=bind,
            clear=[],
            restore=[],
            write=write,
            **extra,
        )

    def finish(self, us):
        self.steps += 1
        release = sorted(self.ids[r] for r in self.lengths)
        self.lengths.clear()
        return dict(
            step=self.steps,
            us=us,
            release=release,
            bind=[],
            clear=[],
            restore=[],
            write=[],
            **(dict(load=[], store=[]) if self.offload else {}),
        )


class Recorder:
    """One event per model invocation, plus a final release boundary."""

    def __init__(self, llm, sink):
        self.runner = runner_of(llm)
        self.placement = Placement(
            llm.llm_engine.vllm_config.cache_config.kv_offloading_size is not None
        )
        self.sink = sink
        self.padding = getattr(sink, "padding", None)
        self.pending = None
        self.finished = False

    @contextmanager
    def installed(self):
        runner = self.runner
        original = runner.execute_model

        def execute(*args, **kwargs):
            so = args[0] if args else kwargs["scheduler_output"]
            if self.pending is not None:
                raise RuntimeError("expected synchronous single-step engine")
            delta = self.placement.begin(so)
            if self.padding:
                cleared = self.padding.advance(delta[0], delta[1])
            result = original(*args, **kwargs)
            event = self.placement.end(so, runner.input_batch, delta)
            if self.padding:
                event["clear"] = cleared
                self.padding.record_writes(event["write"])
            n = so.total_num_scheduled_tokens
            slots = runner.input_batch.block_table[0].slot_mapping.gpu[:n]
            self.pending = event
            self.sink.after_forward(event, slots)
            return result

        runner.execute_model = execute
        try:
            yield self
        finally:
            runner.execute_model = original

    def settle(self, start_ns, accepted):
        event, self.pending = self.pending, None
        if event is not None:
            event["us"] = (perf_counter_ns() - start_ns) // 1000
            self.sink.settle(event, accepted)
        elif accepted:
            raise RuntimeError("outputs arrived outside a recorded forward")

    def finish(self, start_ns):
        if self.pending or self.finished:
            raise RuntimeError("invalid terminal boundary")
        self.finished = True
        event = self.placement.finish((perf_counter_ns() - start_ns) // 1000)
        if self.padding:
            event["clear"] = self.padding.advance(event["release"], [])
            self.padding.validate()
            event["us"] = (perf_counter_ns() - start_ns) // 1000
        self.sink.settle(event, [])
