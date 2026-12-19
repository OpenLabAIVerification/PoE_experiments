"""The kernels of one Qwen3-32B layer as this vLLM build runs them, at the live demo's prefill and decode shapes.

Real engine and kernels with the demo's profile (live/engine.py: online FP8 per-tensor weights, FP8 KV, FLASH_ATTN,
block 16, 8,192 batched tokens, chunked prefill, default CUDA graphs, synchronous V1 runner), but synthetic weights
(load_format="dummy") and fewer layers (num_hidden_layers override), so that every layer's kernels are the 64-layer
model's. Prefix caching is on here only so that the decode batch can be built without re-running its prefill; the
kernels of a decode step do not depend on it.

Each selected forward runs under the CUDA profiler (CUPTI kernel records, also inside CUDA graphs); the row keeps every
kernel of those forwards with its duration, grid, block, registers and shared memory.

    live/job.sh $GPU python pause_lab/profile_vllm.py OUT.json [--layers 4]
"""
import argparse
import json
import os
import sys
import tempfile
os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "live"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import engine  # noqa: E402
import rows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--decode-seqs", type=int, default=26)
ap.add_argument("--decode-steps", type=int, default=6)
args = ap.parse_args()

FILES = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "live", "engine.py"),
         os.path.join(os.path.dirname(os.path.abspath(__file__)), "rows.py")]


def kernels_of(trace_file):
    ev = json.load(open(trace_file))["traceEvents"]
    out = []
    for e in ev:
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            a = e.get("args", {})
            out.append(dict(name=e["name"], cat=e["cat"], ts=e["ts"], us=e["dur"], grid=a.get("grid"),
                            block=a.get("block"), regs=a.get("registers per thread"), smem=a.get("shared memory"),
                            stream=a.get("stream")))
    out.sort(key=lambda k: k["ts"])
    t0 = out[0]["ts"] if out else 0
    for k in out:
        k["ts"] = round(k["ts"] - t0, 3)
    return out


def main():
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    m0 = rows.meta(__file__, FILES)
    prof = dict(engine.PROFILE)
    prof.update(enable_prefix_caching=True, load_format="dummy",
                hf_overrides={"num_hidden_layers": args.layers},
                kv_cache_memory_bytes=12 * 2 ** 30)
    llm = LLM(**prof, async_scheduling=False)
    runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    clocks = rows.Clocks(every=0.05)
    want = dict(mode=None, left=0)
    steps = []
    orig = runner.execute_model
    tmp = tempfile.mkdtemp(dir=os.environ.get("POE_SCRATCH"))

    def wrapped(so, *a, **kw):
        reqs = len(so.num_scheduled_tokens)
        n = so.total_num_scheduled_tokens
        ok = want["left"] > 0 and (want["mode"] == "prefill" or (reqs == args.decode_seqs and n == reqs))
        if not ok:
            return orig(so, *a, **kw)
        want["left"] -= 1
        done = {r.req_id: r.num_computed_tokens for r in so.scheduled_new_reqs}
        c = so.scheduled_cached_reqs
        done.update(zip(c.req_ids, c.num_computed_tokens))
        ctx = [int(done[r]) for r in so.num_scheduled_tokens]          # tokens already in the KV cache
        torch.cuda.synchronize()
        clocks.on = True
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
            r = orig(so, *a, **kw)
            torch.cuda.synchronize()
        clocks.on = False
        f = os.path.join(tmp, f"step{len(steps)}.json")
        p.export_chrome_trace(f)
        steps.append(dict(mode=want["mode"], tokens=n, reqs=reqs, computed_before=ctx,
                          scheduled=list(so.num_scheduled_tokens.values()), kernels=kernels_of(f)))
        os.remove(f)
        print(f"profiled {want['mode']} step: {n} tokens, {reqs} requests, computed before {ctx}", flush=True)
        return r

    runner.execute_model = wrapped
    rng = np.random.default_rng(5)
    sp = lambda k: SamplingParams(max_tokens=k, ignore_eos=True, temperature=0.0)
    # Warm the engine (prefill of a short and a long prompt, a few decode steps) outside the profile.
    llm.generate([TokensPrompt(prompt_token_ids=rng.integers(1000, 100000, 9000).tolist())], sp(4), use_tqdm=False)
    # Prefill: one 32,760-token prompt in chunks of 8,192: prefixes 0, 8,192, 16,384 and 24,576 tokens.
    want.update(mode="prefill", left=4)
    llm.generate([TokensPrompt(prompt_token_ids=rng.integers(1000, 100000, 32760).tolist())], sp(1), use_tqdm=False)
    # Decode: 26 prompts of 12,000-26,000 tokens, first cached, then decoded together.
    lens = np.linspace(12000, 26000, args.decode_seqs).astype(int)
    prompts = [TokensPrompt(prompt_token_ids=rng.integers(1000, 100000, int(n)).tolist()) for n in lens]
    llm.generate(prompts, sp(1), use_tqdm=False)
    want.update(mode="decode", left=args.decode_steps)
    llm.generate(prompts, sp(args.decode_steps + 4), use_tqdm=False)
    row = dict(what="kernels of profiled forwards, real vLLM engine and kernels, synthetic weights",
               layers=args.layers, profile={k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                            for k, v in prof.items()},
               decode_lens=lens.tolist(), steps=steps, clocks=clocks.summary(),
               cudagraph_mode=str(llm.llm_engine.vllm_config.compilation_config.cudagraph_mode),
               capture_sizes=llm.llm_engine.vllm_config.compilation_config.cudagraph_capture_sizes)
    row["meta"] = rows.recheck(m0, __file__, FILES)
    with open(args.out, "w") as f:
        json.dump(row, f)
    print("wrote", args.out, flush=True)
    os._exit(0)


main()
