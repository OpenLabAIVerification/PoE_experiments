"""One vLLM FULL graph for an 8,192-token Qwen3-32B prefill forward, compared to eager launches.

Offline worker microbenchmark. Give the synchronous V1 runner the chunk descriptions directly so the last
chunk ends at the native position limit. No admission, generation, sampling, connector, gates or live replay.
All model kernels and graph capture come from the installed vLLM. The eager control uses the same compiled
model with graph dispatch disabled and FA3's normal uncaptured split heuristic.

    live/job.sh "$GPU" python pause_lab/prefill_graph.py results/pause_lab/prefill_graph_1.json --splits 1
"""
import argparse
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
import random
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch

import engine
import paths
import rowmeta
import rows
from vllm_obs import serve

STEP = engine.STEP
PREFIXES = (24576, 32768)
MAX_LEN = PREFIXES[-1] + STEP
SEED = 153
FILES = [m.__file__ for m in (engine, paths, rowmeta, rows, serve)]


def footprint():
    """Device memory occupied after releasing unused allocator segments."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    return dict(total=total, free=free, used=total - free, reserved=torch.cuda.memory_reserved(),
                allocated=torch.cuda.memory_allocated())


def start(splits, demo_kv=False):
    import vllm
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    if not vllm.__version__.startswith(engine.VLLM):
        raise RuntimeError("Review the V1 runner and FA3 builder for this vLLM version")
    profile = dict(engine.PROFILE)
    profile.update(async_scheduling=False, max_model_len=MAX_LEN,
                   compilation_config=dict(cudagraph_mode="FULL", cudagraph_capture_sizes=[STEP]))
    if not demo_kv:
        profile["kv_cache_memory_bytes"] = 8 << 30
    if splits != 32:  # 32 is the installed default, measured without overriding it
        profile["attention_config"] = dict(flash_attn_max_num_splits_for_cuda_graph=splits)
    capture = GPUModelRunner.capture_model
    memory = {}

    def measured_capture(runner):
        memory["before"] = footprint()
        torch.cuda.reset_peak_memory_stats()
        memory["vllm_reported"] = capture(runner)
        memory["capture_extra_peak_reserved"] = torch.cuda.max_memory_reserved() - memory["before"]["reserved"]
        memory["after"] = footprint()
        return memory["vllm_reported"]

    with patch.object(GPUModelRunner, "capture_model", measured_capture):
        llm = vllm.LLM(**profile)
    return llm, profile, memory


def schedule(prefix, tokens):
    """One physical block per 16 tokens in sequence order. Leave block zero for padding."""
    from vllm import SamplingParams
    from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
    assert prefix in range(0, MAX_LEN, STEP) and len(tokens) == MAX_LEN
    req_id = "prefill"
    so = SchedulerOutput.make_empty()
    so.num_scheduled_tokens = {req_id: STEP}
    so.total_num_scheduled_tokens = STEP
    so.num_common_prefix_blocks = [0]
    if prefix == 0:
        so.scheduled_new_reqs = [NewRequestData(
            req_id=req_id, prompt_token_ids=tokens, mm_features=[], pooling_params=None, lora_request=None,
            sampling_params=SamplingParams(temperature=0, max_tokens=1, detokenize=False),
            block_ids=(list(range(1, MAX_LEN // engine.BS + 1)),), num_computed_tokens=0)]
    else:
        so.scheduled_cached_reqs = CachedRequestData(
            req_ids=[req_id], resumed_req_ids=set(), new_token_ids=[], all_token_ids={},
            new_block_ids=[None], num_computed_tokens=[prefix], num_output_tokens=[0])
    return so


class Probe:
    """Observe the actual replay and the metadata store, without synchronizing inside any timed step."""
    def __init__(self, r, splits):
        from vllm.forward_context import get_forward_context

        self.context = get_forward_context
        self.r = r
        self.splits = splits
        self.original_forward = r._model_forward
        self.dispatch = r._determine_batch_execution_and_padding
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        cfg = r.compilation_config
        assert cfg.cudagraph_mode.name == "FULL" and cfg.cudagraph_capture_sizes == [STEP]
        (entry,) = r.model.concrete_cudagraph_entries.values()
        self.graph = entry.cudagraph
        self.desc = entry.batch_descriptor
        assert self.graph is not None and self.desc.num_tokens == STEP and not self.desc.uniform
        ((group,),) = r.attn_groups
        self.builder = group.get_metadata_builder()
        self.store_md = self.builder._store_scheduler_metadata
        self.original_replay = self.graph.replay
        self.layer_name = group.layer_names[0]
        self.fa = cfg.static_forward_context[self.layer_name].impl.vllm_flash_attn_version
        assert self.fa == 3 and self.builder.aot_schedule and self.builder.max_num_splits == splits
        assert self.builder.max_cudagraph_size == STEP and r.max_model_len == MAX_LEN
        assert len(r.kv_caches) == engine.LAYERS and r.kv_cache_config.num_blocks > MAX_LEN // engine.BS
        assert all(k.dtype == torch.uint8 and k.shape[1:] == (8, engine.BS, 256) for k in r.kv_caches)
        self.tokens = np.random.default_rng(SEED).integers(1000, 100000, MAX_LEN).tolist()
        assert max(self.tokens) < r.model_config.get_vocab_size()

    def replay(self):
        self.sample["replays"] += 1
        self.original_replay()

    def store(self, scheduler_metadata):
        self.sample["refreshes"] += 1
        assert scheduler_metadata is not None
        stored = self.store_md(scheduler_metadata)
        assert stored.data_ptr() == self.builder.scheduler_metadata.data_ptr()
        if self.check:
            assert torch.equal(stored, scheduler_metadata)
        return stored

    def forward(self, *args, **kwargs):
        s = self.sample
        ctx = self.context()
        md = ctx.attn_metadata[self.layer_name]
        s.update(mode=ctx.cudagraph_runtime_mode.name, padded_reqs=md.seq_lens.numel(),
                 max_seq_len=md.max_seq_len, max_splits=md.max_num_splits,
                 scheduler_words=md.scheduler_metadata.numel())
        assert md.max_query_len == md.num_actual_tokens == STEP
        assert md.max_seq_len == s["prefix"] + STEP
        assert md.scheduler_metadata.data_ptr() == self.builder.scheduler_metadata.data_ptr()
        if s["mode"] == "FULL":
            assert ctx.batch_descriptor == self.desc
        if self.check:
            n, p = s["padded_reqs"], s["prefix"]
            assert md.seq_lens.tolist() == [p + STEP] + [0] * (n - 1)
            assert md.query_start_loc.tolist() == [0] + [STEP] * n
            assert md.slot_mapping.tolist() == list(range(p + engine.BS, p + engine.BS + STEP))
            assert kwargs["positions"].tolist() == list(range(p, p + STEP))
            assert kwargs["input_ids"].tolist() == self.tokens[p:p + STEP]
        begin, end = self.events
        begin.record()
        t = perf_counter_ns()
        out = self.original_forward(*args, **kwargs)
        s["model_enqueue_ms"] = (perf_counter_ns() - t) / 1e6
        end.record()
        return out

    def step(self, prefix, graph, check=False):
        self.sample = s = dict(prefix=prefix, replays=0, refreshes=0)
        self.check = check
        so = schedule(prefix, self.tokens)
        # force_eager removes request padding. Restore the demo's FA3 heuristic in that case too.
        self.r._determine_batch_execution_and_padding = partial(self.dispatch, force_eager=not graph)
        self.builder.max_cudagraph_size = STEP if graph else 0
        stream = torch.cuda.current_stream()
        stream.synchronize()
        s["utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        t = perf_counter_ns()
        result = self.r.execute_model(so)
        queued = perf_counter_ns()
        stream.synchronize()
        done = perf_counter_ns()
        s.update(step_ms=(done - t) / 1e6, step_enqueue_ms=(queued - t) / 1e6,
                 model_ms=self.events[0].elapsed_time(self.events[1]))
        assert result is None and s["refreshes"] == 1 and s["replays"] == int(graph)
        assert s["mode"] == ("FULL" if graph else "NONE")
        assert s["max_splits"] == (self.splits if graph else 0)
        assert s["padded_reqs"] == (self.desc.num_reqs if graph else 1)
        # Consume outputs here in place of sample_tokens(). No generation state is carried between steps.
        state, self.r.execute_model_state = self.r.execute_model_state, None
        return s, state

    def compare(self, p):
        """Clear all destinations before replay, and check every byte of the new KV in every layer."""
        b = p // engine.BS + 1
        kv = [layer[b:b + STEP // engine.BS] for layer in self.r.kv_caches]
        for x in kv:
            x.zero_()
        eager, state = self.step(p, False, check=True)
        hidden, logits = state.hidden_states.clone(), state.logits.clone()
        ref = [x.clone() for x in kv]
        # A skipped write must not inherit the same value as in the eager control.
        for x in kv:
            x.fill_(255)  # FP8 NaN, only in the destination slots of this step
        graph, state = self.step(p, True, check=True)
        assert hidden.shape == state.hidden_states.shape == (STEP, engine.HIDDEN)
        assert torch.isfinite(hidden).all() and torch.isfinite(state.hidden_states).all()
        assert torch.isfinite(logits).all() and torch.isfinite(state.logits).all()
        different = lambda x, y: int((x.view(torch.uint8) != y.view(torch.uint8)).sum())
        diff = dict(hidden=different(hidden, state.hidden_states), logits=different(logits, state.logits),
                    kv=sum(different(x, y) for x, y in zip(kv, ref)))
        for x, y in zip(kv, ref):
            x.copy_(y)
        return dict(eager=eager, graph=graph, differing_bytes=diff,
                    checked_bytes=dict(hidden=hidden.nbytes, logits=logits.nbytes, kv=sum(k.nbytes for k in kv)))

    def measure(self, rounds):
        # Populate the real prefix by eager prefill. Both modes overwrite only the step's own slots.
        for p in range(0, PREFIXES[0], STEP):
            self.step(p, False)
        checks = [self.compare(p) for p in PREFIXES]
        print("Differing bytes", [c["differing_bytes"] for c in checks], flush=True)
        # Device memory above the resident model, KV and captured graph, outside timing.
        extra = {}
        for graph in (False, True):
            before = footprint()
            torch.cuda.reset_peak_memory_stats()
            self.step(PREFIXES[-1], graph)
            extra["graph" if graph else "eager"] = {
                "before_free": before["free"], "after_free": torch.cuda.mem_get_info()[0],
                "allocated": torch.cuda.max_memory_allocated() - before["allocated"],
                "reserved": torch.cuda.max_memory_reserved() - before["reserved"]}
        clocks = rows.Clocks(every=0.5)
        warm = []
        t = perf_counter_ns()
        while perf_counter_ns() - t < 10_000_000_000:
            for graph in (False, True):
                warm.append(self.step(PREFIXES[-1], graph)[0])
        pairs = []
        clocks.on = True
        for i in range(rounds):
            order = list(PREFIXES)
            random.Random(SEED + i).shuffle(order)
            for p in order:
                samples = [self.step(p, mode)[0] for mode in (False, True, True, False)]
                pairs.append(samples)
                print(samples[0]["utc"], p, i, "step ms", [round(s["step_ms"], 2) for s in samples], flush=True)
        clocks.on = False
        return dict(checks=checks, step_extra_peak=extra, warm=warm, pairs=pairs, clocks=clocks.summary())


@torch.inference_mode()
def measure(runner, splits, rounds, memory):
    probe = Probe(runner, splits)
    memory["kv"] = sum(k.nbytes for k in runner.kv_caches)
    memory["demo_kv"] = engine.PROFILE["kv_cache_memory_bytes"]
    pool = torch.cuda.memory_snapshot(mempool_id=probe.graph.pool(), include_traces=False)
    memory["private_pool"] = sum(seg["total_size"] for seg in pool)
    assert memory["private_pool"] > 0
    with (patch.object(probe.graph, "replay", probe.replay),
          patch.object(probe.builder, "_store_scheduler_metadata", probe.store),
          patch.object(runner, "_model_forward", probe.forward),
          patch.object(runner, "_determine_batch_execution_and_padding", probe.dispatch),
          patch.object(probe.builder, "max_cudagraph_size", STEP)):
        return dict(fa=probe.fa, splits=splits, layers=len(runner.kv_caches), seed=SEED, memory=memory,
                    rounds=rounds, **probe.measure(rounds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", default=10, type=int)
    parser.add_argument("--splits", choices=[1, 32], type=int, required=True)
    parser.add_argument("--demo-kv", action="store_true", help="retain the full KV pool from the demo profile")
    args = parser.parse_args()
    if args.demo_kv and args.splits != 1:
        parser.error("Use --splits 1 for the demo pool. The default split cap exceeds the measured capacity.")
    if args.out.exists() or args.rounds < 1:
        parser.error("Use a new row and at least one round")
    if not os.environ.get("POE_JOB_ID") or os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        parser.error("Run through live/job.sh")
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    m0 = rows.meta(__file__, FILES)
    llm, profile, memory = start(args.splits, args.demo_kv)
    try:
        row = measure(serve.runner_of(llm), args.splits, args.rounds, memory)
        row.update(profile=profile, meta=rows.recheck(m0, __file__, FILES))
        with args.out.open("x") as f:
            json.dump(row, f, allow_nan=False)
        print("Wrote", args.out, flush=True)
    finally:
        serve.close_llm(llm)


if __name__ == "__main__":
    main()
