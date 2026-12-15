"""Forward-pass time of Qwen3-32B in vLLM with plain / copy / s2w weights, by tokens per pass; and the correctness runs.

  python bench.py --mode plain|copy|s2w --task timing  --round R --out results/raw/NAME.json
  python bench.py --mode plain|copy|s2w --task correct --out results/raw/NAME   (writes NAME.json and NAME.pt)

One in-process vLLM engine (VLLM_ENABLE_V1_MULTIPROCESSING=0, as the published baseline trace; all modes), settings of
the baseline trace (accounting_protocol/scripts/vllm_memory.py: bf16, max_model_len 32768, max_num_seqs 256,
max_num_batched_tokens 8192, prefix caching on, seed 0, async scheduling off, CUDA graphs FULL_AND_PIECEWISE), except
that the KV pool is fixed in bytes (kv_cache_memory_bytes = the baseline's 5,527 blocks) so it is the same in every
mode. Modes copy and s2w import s2w_vllm (quantization="s2w"); plain does not import it.

Time of one pass (pass_ms): host wall time from before the model runner's execute_model (synchronised) to after its
sample_tokens (synchronised): input preparation, the forward, lm_head (the V2 runner computes logits in
sample_tokens) and greedy sampling. No sync in between, so host work of one part overlaps GPU work of the other, as in
serving. exec_host_ms = host time until execute_model returned (no sync there; for information).

Configurations (tokens per pass): decode batch b in {1, 8, 32, 64} at ~1k context (b prompts of 1,024 random tokens,
prefilled first); prefill: one fresh C-token prompt per pass, C in {128, 512, 2048, 8192}; mixed: the 64 running
decodes + one fresh 2,048-token prompt per pass. Each configuration runs back to back: 1 s of passes dropped, then
>= MEAS s and >= 5 passes kept (only passes of the expected composition). NVML SM clock, power, temperature and clock
event reasons sampled every 50 ms in a thread.
"""
import argparse
import json
import os
import random
import statistics
import sys
import threading
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["plain", "copy", "s2w"])
ap.add_argument("--task", default="timing", choices=["timing", "correct"])
ap.add_argument("--round", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--configs", default="dec1,dec8,dec32,dec64+mix,pre128,pre512,pre2048,pre8192")
ap.add_argument("--warm", type=float, default=1.0)
ap.add_argument("--meas", type=float, default=2.5)
ap.add_argument("--min-kept", type=int, default=5)
ap.add_argument("--solo", action="store_true", help="correct task: run the prompts one at a time (batch 1)")
ap.add_argument("--postcheck", action="store_true", help="correct task: decode every matrix after the run and compare "
                "bit for bit with the checkpoint (safetensors)")
args = ap.parse_args()

if args.mode != "plain":
    os.environ["S2W_MODE"] = args.mode
import torch  # noqa: E402
import pynvml  # noqa: E402

if args.mode != "plain":
    import s2w_vllm  # noqa: E402,F401  (registers quantization "s2w" and the op)
from vllm import LLM, SamplingParams  # noqa: E402
import vllm  # noqa: E402

MODEL, REV = "Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"
KV_BYTES = 5527 * 64 * 2 * 16 * 8 * 128 * 2          # the baseline trace's pool: 5,527 blocks x 16 tokens
UUID = os.environ["CUDA_VISIBLE_DEVICES"]
T0 = time.perf_counter()


def now():
    return time.perf_counter() - T0


class Nvml(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByUUID(UUID)
        self.samples = []
        self.stop = False

    def run(self):
        h = self.h
        while not self.stop:
            try:
                self.samples.append((round(now(), 4), pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
                                     pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM),
                                     pynvml.nvmlDeviceGetPowerUsage(h) / 1e3,
                                     pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
                                     int(pynvml.nvmlDeviceGetCurrentClocksEventReasons(h))))
            except pynvml.NVMLError:
                pass
            time.sleep(0.05)

    def window(self, a, b):
        s = [x for x in self.samples if a <= x[0] <= b]
        if not s:
            return None
        return dict(n=len(s), sm_mhz_median=statistics.median(x[1] for x in s), sm_mhz_min=min(x[1] for x in s),
                    mem_mhz_median=statistics.median(x[2] for x in s), power_w_mean=statistics.fmean(x[3] for x in s),
                    power_w_max=max(x[3] for x in s), temp_c_max=max(x[4] for x in s),
                    clock_event_reasons=sorted({x[5] for x in s}))


class Probe:
    def __init__(self, llm):
        core = llm.llm_engine.engine_core.engine_core
        self.sched = core.scheduler
        self.runner = core.model_executor.driver_worker.worker.model_runner
        self.so = None
        self.t0 = self.te = self.t1 = None
        orig_s, orig_e, orig_t = self.sched.schedule, self.runner.execute_model, self.runner.sample_tokens

        def schedule(*a, **k):
            self.so = orig_s(*a, **k)
            return self.so

        def execute_model(*a, **k):
            torch.cuda.synchronize()
            self.t0 = now()
            r = orig_e(*a, **k)
            self.te = now()
            return r

        def sample_tokens(*a, **k):
            r = orig_t(*a, **k)
            torch.cuda.synchronize()
            self.t1 = now()
            return r
        self.sched.schedule, self.runner.execute_model, self.runner.sample_tokens = schedule, execute_model, sample_tokens

    def step(self, eng):
        self.so, self.t0, self.te, self.t1 = None, None, None, None
        eng.step()
        so = self.so
        nst = dict(so.num_scheduled_tokens) if so is not None else {}
        dec = sum(1 for v in nst.values() if v == 1)
        pre = sum(v for v in nst.values() if v > 1)
        if self.t0 is None or self.t1 is None:
            return dict(t0=None, tokens=sum(nst.values()), n_reqs=len(nst), n_dec=dec, pre_tok=pre)
        return dict(t0=round(self.t0, 5), t1=round(self.t1, 5), pass_ms=round((self.t1 - self.t0) * 1e3, 4),
                    exec_host_ms=round((self.te - self.t0) * 1e3, 4), tokens=sum(nst.values()), n_reqs=len(nst),
                    n_dec=dec, pre_tok=pre)


def rand_tokens(rng, n):
    return [rng.randrange(1000, 150000) for _ in range(n)]


def stats(v):
    v = sorted(v)
    if not v:
        return None
    q = statistics.quantiles(v, n=4) if len(v) > 1 else [v[0]] * 3
    return dict(n=len(v), median=statistics.median(v), p25=q[0], p75=q[2], min=v[0], max=v[-1],
                spread_pct=100 * (v[-1] - v[0]) / statistics.median(v))


def main():
    nv = Nvml()
    nv.start()
    t_start = time.time()
    llm = LLM(model=MODEL, revision=REV, tokenizer_revision=REV, dtype="bfloat16",
              quantization=None if args.mode == "plain" else "s2w",
              gpu_memory_utilization=0.92, kv_cache_memory_bytes=KV_BYTES, max_model_len=32768, max_num_seqs=256,
              max_num_batched_tokens=8192, enable_prefix_caching=True, seed=0, async_scheduling=False)
    init_s = time.time() - t_start
    eng = llm.llm_engine
    probe = Probe(llm)
    vc = eng.vllm_config
    pool = probe.sched.kv_cache_manager.block_pool
    h = nv.h
    meta = dict(mode=args.mode, task=args.task, round=args.round, date_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                command=" ".join(sys.argv), init_seconds=round(init_s, 1),
                gpu=dict(uuid=UUID, pci_bus_id=pynvml.nvmlDeviceGetPciInfo(h).busId if isinstance(pynvml.nvmlDeviceGetPciInfo(h).busId, str) else pynvml.nvmlDeviceGetPciInfo(h).busId.decode(),
                         name=pynvml.nvmlDeviceGetName(h), power_limit_w=pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1e3,
                         sm_clock_max_mhz=pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM),
                         driver=pynvml.nvmlSystemGetDriverVersion()),
                vllm=vllm.__version__, torch=torch.__version__, cuda_runtime=torch.version.cuda,
                model=MODEL, revision=REV,
                settings=dict(kv_cache_memory_bytes=KV_BYTES, kv_blocks=len(pool.blocks), block_size=probe.sched.block_size,
                              kv_capacity_tokens=(len(pool.blocks) - 1) * probe.sched.block_size,
                              max_model_len=vc.model_config.max_model_len,
                              max_num_batched_tokens=vc.scheduler_config.max_num_batched_tokens,
                              max_num_seqs=vc.scheduler_config.max_num_seqs, prefix_caching=True,
                              cudagraph_mode=str(vc.compilation_config.cudagraph_mode),
                              cudagraph_capture_sizes=list(vc.compilation_config.cudagraph_capture_sizes or []),
                              compile_mode=str(vc.compilation_config.mode),
                              model_runner=type(probe.runner).__module__,
                              torch_memory_allocated=torch.cuda.memory_allocated(),
                              torch_memory_reserved=torch.cuda.memory_reserved()))
    if args.mode != "plain":
        meta["plugin"] = s2w_vllm.summary()
        if s2w_vllm.VERIFY_ROWS:
            meta["load_verify"] = s2w_vllm.VERIFY_ROWS
    params = sum(p.numel() * p.element_size() for p in probe.runner.model.parameters())
    meta["param_bytes"] = params
    print(json.dumps({k: v for k, v in meta.items() if k != "load_verify"}, indent=1), flush=True)
    if args.task == "timing":
        res = timing(llm, eng, probe, nv)
    else:
        res = correct(llm, eng, probe, nv, meta)
    nv.stop = True
    out = dict(meta=meta, **res, nvml=nv.samples)
    path = args.out if args.out.endswith(".json") else args.out + ".json"
    json.dump(out, open(path, "w"))
    print("wrote", path, flush=True)


def timing(llm, eng, probe, nv):
    rng = random.Random(1000 + args.round)
    nid = [0]
    steps = []
    incomplete = set()
    configs = args.configs.split(",")
    r = args.round % len(configs)
    configs = configs[r:] + configs[:r]                           # rotate the order by round

    def add(n_prompt, max_tokens):
        rid = f"r{nid[0]}"
        nid[0] += 1
        eng.add_request(rid, {"prompt_token_ids": rand_tokens(rng, n_prompt)},
                        SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True))
        return rid

    def run(cfg, feed, expect, ctx0=None, stop=None):
        """Steps back to back; the first args.warm s of matching passes dropped; then >= meas s and >= min_kept.
        ctx0: prompt length of decode configurations (row ctx = context length of the pass). stop(row): end early
        (e.g. the decode requests reached max_tokens); the configuration is then marked incomplete."""
        t_first, kept, n = None, 0, 0
        while True:
            feed()
            row = probe.step(eng)
            row["cfg"] = cfg
            if ctx0 is not None:
                row["ctx"] = ctx0 + n
            n += 1
            ok = row.get("t0") is not None and expect(row)
            if ok and t_first is None:
                t_first = row["t0"]
            row["keep"] = bool(ok and row["t0"] >= t_first + args.warm)
            kept += row["keep"]
            steps.append(row)
            if t_first is not None and kept >= args.min_kept and row["t1"] >= t_first + args.warm + args.meas:
                return True
            if (stop is not None and stop(row)) or len(steps) > 100000:
                print(f"  {cfg}: stopped early after {kept} kept passes", flush=True)
                incomplete.add(cfg)
                return False

    def drain():
        while eng.has_unfinished_requests():
            row = probe.step(eng)
            row["cfg"] = "setup"
            steps.append(row)

    for unit in configs:
        print(f"{now():8.1f} s  {unit}", flush=True)
        if unit.startswith("dec"):
            # dec<b>[c<prompt>][+mix]: b prompts of <prompt> random tokens (default 1,024); max_tokens bounded so that
            # all b requests fit the KV pool without preemption (usable blocks // b blocks each, 8 tokens margin)
            spec = unit.split("+")[0][3:]
            b, plen = (int(spec.split("c")[0]), int(spec.split("c")[1])) if "c" in spec else (int(spec), 1024)
            usable = len(probe.sched.kv_cache_manager.block_pool.blocks) - 1
            maxt = min(4000, (usable // b) * probe.sched.block_size - plen - 8)
            ids = [add(plen, maxt) for _ in range(b)]
            while True:                                           # prefill the b prompts (setup, not measured)
                row = probe.step(eng)
                row["cfg"] = "setup"
                steps.append(row)
                if row["n_dec"] == b and row["pre_tok"] == 0:
                    break
            run(f"dec{b}", lambda: None, lambda x, b=b: x["n_dec"] == b and x["pre_tok"] == 0 and x["n_reqs"] == b,
                ctx0=plen + 1, stop=lambda x, b=b: x["n_reqs"] < b)
            if unit.endswith("+mix"):
                run(f"mix{b}+2048", lambda: add(2048, 1),
                    lambda x, b=b: x["n_dec"] == b and x["pre_tok"] == 2048 and x["n_reqs"] == b + 1)
            eng.abort_request(ids)
            drain()
        elif unit.startswith("pre"):
            c = int(unit[3:])
            run(f"pre{c}", lambda c=c: add(c, 1), lambda x, c=c: x["pre_tok"] == c and x["n_reqs"] == 1)
            drain()
    summ = {}
    for cfg in dict.fromkeys(s["cfg"] for s in steps if s["cfg"] != "setup"):
        k = [s for s in steps if s["cfg"] == cfg and s["keep"]]
        summ[cfg] = dict(tokens_per_pass=k[0]["tokens"] if k else None, complete=cfg not in incomplete,
                         context_tokens=[k[0]["ctx"], k[-1]["ctx"]] if k and "ctx" in k[0] else None,
                         pass_ms=stats([s["pass_ms"] for s in k]),
                         exec_host_ms=stats([s["exec_host_ms"] for s in k]),
                         t_window=[k[0]["t0"], k[-1]["t1"]] if k else None,
                         nvml=nv.window(k[0]["t0"], k[-1]["t1"]) if k else None)
        print(f"  {cfg:12s} tokens {summ[cfg]['tokens_per_pass']:5d}  pass median {summ[cfg]['pass_ms']['median']:9.3f} ms "
              f"(n={summ[cfg]['pass_ms']['n']}, spread {summ[cfg]['pass_ms']['spread_pct']:.1f}%)  "
              f"SM {summ[cfg]['nvml']['sm_mhz_median'] if summ[cfg]['nvml'] else None} MHz  "
              f"P {summ[cfg]['nvml']['power_w_mean'] if summ[cfg]['nvml'] else 0:.0f} W", flush=True)
    return dict(order=configs, summary=summ, steps=steps)


PROMPTS = [
    "The history of the printing press begins", "Explain in simple terms how a refrigerator keeps food cold.",
    "Write a short poem about the sea at night.", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "The three main causes of the French Revolution were", "Translate into German: The weather is nice today, so we are going for a walk.",
    "List five common mistakes people make when learning to cook:", "In linear algebra, an eigenvector of a matrix is",
    "Once upon a time, in a small village at the edge of a forest,", "The capital cities of the Nordic countries are",
    "Summarize the plot of Romeo and Juliet in three sentences.", "A good night's sleep is important because",
    "SELECT name, COUNT(*) FROM orders GROUP BY", "Photosynthesis converts light energy into",
    "Dear hiring manager, I am writing to apply for", "The main differences between TCP and UDP are",
    "Here is a recipe for a simple tomato soup:", "The theory of plate tectonics explains",
    "Q: What is the boiling point of water at sea level?\nA:", "import numpy as np\n\n# compute the mean of each column\n",
    "The most important events of the year 1969 included", "To change a flat tyre on a bicycle, first",
    "Gradient descent is an optimization algorithm that", "The Great Wall of China was built",
    "My favourite season is autumn because", "A prime number is a natural number greater than 1 that",
    "The water cycle consists of the following stages:", "In the year 2050, cities will",
    "Rust's ownership model guarantees memory safety by", "The difference between weather and climate is",
    "Write a limerick about a cat who learned to code.", "The human heart has four chambers:",
]


def correct(llm, eng, probe, nv, meta):
    """32 prompts x 64 greedy tokens; every pass's logits (as computed, bf16) and the request order saved."""
    runner = probe.runner
    model = runner.model
    rec = dict(order=None, logits=[], orders=[])
    orig_sample, orig_cl = runner.sample, model.compute_logits

    def sample(hidden_states, input_batch, *a, **k):
        rec["order"] = list(input_batch.req_ids[: input_batch.num_reqs])
        return orig_sample(hidden_states, input_batch, *a, **k)

    def compute_logits(hs, *a, **k):
        lg = orig_cl(hs, *a, **k)
        rec["logits"].append(lg.detach().to("cpu", copy=True))
        rec["orders"].append(rec["order"])
        return lg
    runner.sample, model.compute_logits = sample, compute_logits
    tok = llm.get_tokenizer()
    outs = {}
    # 32 text prompts x 64 tokens; then 4 random-token prompts of 1,200 tokens x 16 tokens (one 4,800-token pass:
    # the path above the CUDA-graph sizes, and the large-M panel plan)
    rng = random.Random(77)
    reqs = [(f"p{i:02d}", tok.encode(p), 64) for i, p in enumerate(PROMPTS)]
    longs = [(f"q{i:02d}", rand_tokens(rng, 1200), 16) for i in range(4)]
    groups = ([[r] for r in reqs + longs]) if args.solo else [reqs, longs]
    for grp in groups:
        for rid, toks, nmax in grp:
            eng.add_request(rid, {"prompt_token_ids": toks}, SamplingParams(max_tokens=nmax, temperature=0.0, ignore_eos=True))
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.finished:
                    outs[o.request_id] = list(o.outputs[0].token_ids)
    runner.sample, model.compute_logits = orig_sample, orig_cl
    torch.save(dict(logits=rec["logits"], orders=rec["orders"], tokens=outs), args.out + ".pt")
    res = dict(tokens=outs, n_passes=len(rec["logits"]), logits_shapes=[list(x.shape) for x in rec["logits"][:3]],
               texts={k: tok.decode(v) for k, v in list(outs.items())[:4]})
    if args.postcheck and args.mode != "plain":
        res["postcheck"] = postcheck()
    return res


def postcheck():
    """Decode every encoded matrix (same panels as the op) and compare bit for bit with the checkpoint bytes."""
    import glob
    from safetensors import safe_open
    from placeholders import get as placeholder
    snap = glob.glob(f"{placeholder('POE_MODEL_CACHE')}/models--Qwen--Qwen3-32B/snapshots/{REV}")[0]
    index = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
    handles = {}

    def get(name):
        f = index[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(snap, f), framework="pt", device="cpu")
        return handles[f].get_tensor(name)
    parts = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}
    rows = []
    for prefix, layer, w in s2w_vllm.LAYERS:
        mid = layer._s2w_mid
        mt = s2w_vllm.MATS[mid]
        base, kind = prefix.rsplit(".", 1) if "." in prefix else ("", prefix)
        names = [f"{base}.{x}.weight" for x in parts[kind]] if kind in parts else [f"{prefix}.weight"]
        ref = torch.cat([get(n) for n in names], 0).to("cuda")
        out = torch.empty(mt["N"], mt["K"], dtype=torch.bfloat16, device="cuda")
        s2w_vllm.decode_full(mid, out)
        eq = torch.equal(out, ref)
        stored_eq = torch.equal(w, ref)
        rows.append(dict(prefix=prefix, names=names, equal=eq, stored_bytes_equal_plain=stored_eq))
        del ref, out
    torch.cuda.synchronize()
    return dict(matrices=len(rows), all_equal=all(r["equal"] for r in rows),
                stored_equal_plain=sum(r["stored_bytes_equal_plain"] for r in rows), rows=rows)


if __name__ == "__main__":
    main()
