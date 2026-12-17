"""Free unused vLLM graph captures in a verifier that only replays large prefill batches.

Construct the original worker, including its capture and compilation paths.
Forbid any graph dispatch after disposal. The evidence, model, input shapes,
opened layout, pad size and verifier operations stay as recorded.
"""
import gc
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import torch

import engine
import rowmeta
from vllm_obs.serve import runner_of


def only_eager(select, stats):
    def checked(*args, **kwargs):
        result = select(*args, **kwargs)
        mode, desc = result[:2]
        n = kwargs["num_tokens"]
        if mode.name != "NONE" or n != desc.num_tokens or n <= engine.BATCH:
            raise ValueError("prefill verifier requires uncaptured, unpadded dispatch")
        stats["eager_forwards"] += 1
        return result

    return checked


def snapshot():
    return dict(free=torch.cuda.mem_get_info()[0], reserved=torch.cuda.memory_reserved(),
                allocated=torch.cuda.memory_allocated())


def release(llm):
    from vllm.compilation.cuda_graph import CUDAGraphWrapper

    runner = runner_of(llm)
    wrappers = list(CUDAGraphWrapper._all_instances)
    torch.cuda.synchronize()
    stats = dict(entries=sum(len(w.concrete_cudagraph_entries) for w in wrappers),
                 before=snapshot(), eager_forwards=0)
    if not stats["entries"]:
        raise RuntimeError("no vLLM graph entries")
    CUDAGraphWrapper.clear_all_graphs()
    if any(w.concrete_cudagraph_entries for w in wrappers):
        raise RuntimeError("failed to release CUDA graphs")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    stats["after"] = snapshot()
    print("Released unused vLLM graphs", stats, flush=True)
    runner._determine_batch_execution_and_padding = only_eager(runner._determine_batch_execution_and_padding, stats)
    return stats


def main():
    if not os.getenv("POE_JOB_ID"):
        raise ValueError("use live/job.sh")
    target = sys.argv.pop(1)
    if target not in ("coverage_lab/full_replay.py", "live/audit.py"):
        raise ValueError("expected a replay or audit")
    if sys.argv.count("--unit") != 1 or sys.argv[sys.argv.index("--unit")+1] != "prefill":
        raise ValueError("this launcher is only for prefill verification")
    open_engine, meta, files = engine.open_engine, rowmeta.meta, rowmeta.src_files
    stats = {}

    def init(*, connector):
        if connector or stats:
            raise ValueError("dedicated verifier required")
        llm = open_engine(connector=False)
        stats["release"] = release(llm)
        return llm

    def record(*args, **kwargs):
        m = meta(*args, **kwargs)
        m["prefill_cache"] = stats["release"]
        m["command"] = "coverage_lab/replay_prefill.py " + m["command"]
        return m

    with (patch.object(engine, "open_engine", init), patch.object(rowmeta, "meta", record),
          patch.object(rowmeta, "src_files", lambda: files()+[__file__])):
        runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
