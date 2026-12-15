"""Bare vLLM runs of the 30-minute workloads: scripts/vllm_memory.py, unchanged, with its workload list replaced by
src/vllm_obs/w30.py's (mixed, then saturating, on one engine, the prefix cache reset in between).

  python vllm_w30_bare.py --config NAME --out DIR [--round R] [--role TEXT] [--warmup] [vllm_memory.py options]

For vLLM's default configuration: --bare --async-scheduling auto (V2 model runner and async scheduling as vLLM
resolves them; no hooks, no step rows). --warmup: start the engine and run no workload (a discarded start that warms
the compile cache). Afterwards DIR/provenance.json: the command, the compile cache before and after, vLLM's
compilation counter, the GPU and versions, the hashes of this script, vllm_memory.py and w30.py.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)


def pop(flag, value=False):
    if flag not in sys.argv:
        return None
    i = sys.argv.index(flag)
    v = sys.argv[i + 1] if value else True
    del sys.argv[i:i + (2 if value else 1)]
    return v


def compile_cache():
    import vllm.envs as envs
    root = os.path.join(envs.VLLM_CACHE_ROOT, "torch_compile_cache")
    n = b = 0
    for d, _, fs in os.walk(root):
        for f in fs:
            try:
                b += os.path.getsize(os.path.join(d, f))
                n += 1
            except OSError:
                pass
    return dict(exists=os.path.isdir(root), files=n, bytes=b)


def main():
    warm = pop("--warmup")
    rnd = pop("--round", True)
    role = pop("--role", True)
    argv = list(sys.argv[1:])
    import rowmeta
    import vllm_memory as vm
    from vllm_obs import w30
    vm.workloads = (lambda cap_tokens, quick: []) if warm else (lambda cap_tokens, quick: w30.workloads(quick))
    out = argv[argv.index("--out") + 1]
    c0 = compile_cache()
    t0 = time.time()
    start = time.strftime("%H:%M:%S", time.gmtime())
    vm.main()
    from vllm.compilation.counter import compilation_counter
    import dataclasses
    m = rowmeta.meta(__file__, extra_files=[os.path.join(HERE, "vllm_memory.py"), os.path.join(SRC, "vllm_obs", "w30.py"),
                                            os.path.join(SRC, "rowmeta.py"), os.path.join(HERE, "gpu_free.sh")])
    cfg = argv[argv.index("--config") + 1]
    st = json.load(open(os.path.join(out, "startup.json")))
    prov = dict(run=cfg, round=rnd, role=role, warmup=bool(warm),
                configuration="vLLM's default runner and scheduling" if "--v1-runner" not in argv else "V1 runner",
                model_runner=st.get("model_runner"), async_scheduling=st.get("async_scheduling"),
                cudagraph_mode=st.get("cudagraph_mode"), kv_blocks=st["kv"]["num_blocks"],
                workloads="src/vllm_obs/w30.py" + (" (quick)" if "--quick" in argv else ""),
                workload_definitions=None if warm else w30.describe() if "--quick" not in argv else None,
                compile_cache=dict(before=c0, after=compile_cache(), counter=dataclasses.asdict(compilation_counter)),
                command=m["command"], python_command="scripts/vllm_memory.py " + " ".join(argv),
                environment={k: os.environ.get(k) for k in ("VLLM_NO_USAGE_STATS", "DO_NOT_TRACK", "HF_HUB_OFFLINE",
                                                              "CUDA_DEVICE_ORDER", "VLLM_USE_V2_MODEL_RUNNER")}
                | {"CUDA_VISIBLE_DEVICES": "<GPU> (the board's UUID, set in the shell; not recorded)",
                   "VLLM_ENABLE_V1_MULTIPROCESSING": "0 (set by vllm_memory.py)"},
                start_utc=start, end_utc=time.strftime("%H:%M:%S", time.gmtime()), seconds=round(time.time() - t0, 1),
                exit_code=0, date_utc_end=m["date_utc"],
                gpu={k: m.get(k) for k in ("gpu", "driver", "power_cap_w", "memory_total_mib", "sm_clock_max_mhz")},
                versions={k: m.get(k) for k in ("python", "torch", "cuda_runtime", "cublas", "numpy", "vllm")},
                script_sha256=m["script_sha256"], job_id=m.get("job_id") or "none (no scheduler)",
                placeholders="absolute local paths replaced by <POE_MODEL_CACHE>, <VLLM_CACHE_ROOT>, <TMPDIR>, "
                             "<POE_SCRATCH>, <STUDY>; nothing else changed")
    json.dump(prov, open(os.path.join(out, "provenance.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
