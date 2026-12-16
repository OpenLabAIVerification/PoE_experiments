"""Small single-device, in-process vLLM serving harness."""

import os


def new_llm(
    *,
    blocks=64,
    batch=8,
    tokens=128,
    context=512,
    prefix=True,
    backend="FLASH_ATTN",
    graph=False,
    offload_gib=None,
):
    if offload_gib:
        os.environ["VLLM_USE_SIMPLE_KV_OFFLOAD"] = "1"
    from vllm import LLM

    extra = {}
    if graph:
        sizes = sorted(
            {1, batch} | {n for n in [2, 4, 8, 12, 16, 24, 32, 48, 64, 96] if n <= batch}
        )
        extra["compilation_config"] = dict(
            mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=sizes
        )
    return LLM(
        model=os.environ["POE_MODEL"],
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=not graph,
        attention_backend=backend,
        enable_chunked_prefill=True,
        enable_prefix_caching=prefix,
        async_scheduling=False,
        max_model_len=context,
        max_num_seqs=batch,
        max_num_batched_tokens=tokens,
        block_size=16,
        num_gpu_blocks_override=blocks,
        gpu_memory_utilization=0.28,
        seed=42,
        disable_log_stats=True,
        skip_tokenizer_init=True,
        kv_offloading_size=offload_gib,
        **extra,
    )


def runner_of(llm):
    return llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner


def run_stream(llm, requests, sink=None, *, per_step=False, lean_baseline=False):
    """Run a closed, integer-token workload with predetermined arrivals.

    Arrival ticks are engine iterations. Gaps without work are skipped. A sink
    can see model invocation events, physical slots, and accepted output IDs.
    """
    from contextlib import nullcontext
    from time import perf_counter_ns

    import torch
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    from .record import Recorder

    engine = llm.llm_engine
    if engine.has_unfinished_requests() or not engine.reset_prefix_cache():
        raise RuntimeError("expected an empty engine and resettable prefix cache")
    rec = Recorder(llm, sink) if sink is not None else None
    outputs = {r.rid: [] for r in requests}
    if len(outputs) != len(requests):
        raise ValueError("duplicate request ID")
    prepared = [
        (
            r,
            SamplingParams(
                temperature=0,
                ignore_eos=True,
                max_tokens=r.limit,
                detokenize=False,
                output_kind=RequestOutputKind.DELTA,
            ),
        )
        for r in requests
    ]
    ticks = []
    tick = next_req = 0
    torch.cuda.synchronize()
    with rec.installed() if rec else nullcontext():
        start = perf_counter_ns()
        while next_req < len(requests) or engine.has_unfinished_requests():
            if not engine.has_unfinished_requests():
                tick = max(tick, requests[next_req].arrival)
            while next_req < len(requests) and requests[next_req].arrival <= tick:
                r, params = prepared[next_req]
                internal = engine.add_request(
                    str(r.rid), {"prompt_token_ids": list(r.prompt)}, params
                )
                if rec:
                    rec.placement.ids[internal] = r.rid
                next_req += 1
            if per_step:
                t = perf_counter_ns()
            reply = engine.step()
            accepted = []
            for item in reply:
                rid = int(item.request_id)
                for token in item.outputs[0].token_ids:
                    outputs[rid].append(int(token))
                    if rec or not lean_baseline:
                        accepted.append([rid, int(token)])
            if rec:
                rec.settle(start, accepted)
            if per_step:
                ticks.append((perf_counter_ns() - t) // 1000)
            tick += 1
            if tick > requests[-1].arrival + 50000:
                raise RuntimeError("engine made insufficient progress")
        if rec:
            rec.finish(start)
        torch.cuda.synchronize()
        if sink is not None and hasattr(sink, "finalize"):
            sink.finalize()
        elapsed = (perf_counter_ns() - start) / 1e9
    for r in requests:
        if len(outputs[r.rid]) != r.limit:
            raise RuntimeError("response length mismatch")
    stats = dict(
        seconds=elapsed, outputs=sum(map(len, outputs.values())), requests=len(outputs), ticks=ticks
    )
    if rec:
        stats.update(
            events=rec.placement.steps,
            preemptions=rec.placement.preemptions,
            resumes=rec.placement.resumes,
        )
    return stats, outputs


def close_llm(llm):
    """Release the worker process group before process exit."""
    core = llm.llm_engine.engine_core.engine_core
    core.shutdown()
    import torch.distributed as dist

    if dist.is_initialized():
        dist.destroy_process_group()
