"""How vLLM uses GPU memory while serving (Phase 1 of PLAN.md).

  python vllm_memory.py --config NAME --out DIR [--quant fp8] [--eager] [--mbt 8192] [--util 0.92] [--quick]
                        [--bare] [--v1-runner] [--async-scheduling off|auto|on] [--cudagraph-mode FULL] [--cap-tokens N]

One in-process vLLM engine (VLLM_ENABLE_V1_MULTIPROCESSING=0) on the one visible GPU. Writes DIR/startup.json (vLLM's
memory budget, KV tensor layout, torch segments by pool, non-torch memory) and DIR/steps_<workload>.jsonl (one row per
engine step), then DIR/summary.json. Workloads run one after another on the same engine, with the prefix cache reset
in between. --bare installs no hooks and writes no step rows: only each workload's time, engine.step() calls and tokens.
"""
import argparse
import json
import math
import os
import random
import sys
import time
import zlib

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import rowmeta  # noqa: E402
import pynvml  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

MODEL, REV = "Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"
GiB = 2 ** 30


def nvml_handle():
    pynvml.nvmlInit()
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    return pynvml.nvmlDeviceGetHandleByUUID(uuid)


def nvml_used(h):
    return pynvml.nvmlDeviceGetMemoryInfo(h).used


class Probe:
    """Hooks into the in-process engine: the scheduler's output and the model runner's execution of each step."""

    def __init__(self, llm, h, hooks=True):
        self.llm, self.h = llm, h
        core = llm.llm_engine.engine_core.engine_core
        self.sched = core.scheduler
        self.kvm = self.sched.kv_cache_manager
        self.pool = self.kvm.block_pool
        self.worker = core.model_executor.driver_worker.worker
        self.runner = self.worker.model_runner
        self.last_so = None
        self.exec_peak = 0
        self.exec_ms = 0.0
        orig_schedule = self.sched.schedule

        def schedule(*a, **k):
            so = orig_schedule(*a, **k)
            self.last_so = so
            self.sched_info = self.schedule_info(so)
            return so
        if hooks:
            self.sched.schedule = schedule
        self.sched_info = None
        self.fp_every = 0
        self.fp_prev = None
        self.touched_since = set()
        self.fp_rows = []
        self.req_codes = {}
        self.trace = None
        orig_exec = self.runner.execute_model

        def execute_model(*a, **k):
            torch.cuda.synchronize()
            self.alloc_before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            r = orig_exec(*a, **k)
            torch.cuda.synchronize()
            self.exec_ms = (time.perf_counter() - t0) * 1e3
            self.exec_peak = torch.cuda.max_memory_allocated()
            return r
        if hooks:
            self.runner.execute_model = execute_model
        self.ever = set()                      # blocks ever handed to a request

    def block_classes(self):
        act = cached = free_stale = free_never = 0
        for b in self.pool.blocks:
            if b.is_null:
                continue
            if b.ref_cnt > 0:
                act += 1
            elif b.block_hash is not None:
                cached += 1
            elif b.block_id in self.ever:
                free_stale += 1
            else:
                free_never += 1
        return dict(active=act, cached=cached, free_stale=free_stale, free_never=free_never)

    def schedule_info(self, so):
        """The step's scheduling: tokens by kind and the KV blocks it writes (positions c..c+n-1 of each request)."""
        bs = self.sched.block_size
        prefill_tok = decode_tok = prefix_hit_tok = new_blocks = 0
        touched = set()
        writes = []                                   # (request code, position, slot) per written token
        for nr in so.scheduled_new_reqs:
            ids = list(nr.block_ids[0]) if nr.block_ids else []
            new_blocks += len(ids)
            self.ever.update(ids)
            prefix_hit_tok += nr.num_computed_tokens
            n = so.num_scheduled_tokens.get(nr.req_id, 0)
            c = nr.num_computed_tokens
            plen = len(nr.prompt_token_ids or [])
            pf = max(0, min(c + n, plen) - c)
            prefill_tok += pf
            decode_tok += n - pf
            rc = self.req_codes.setdefault(nr.req_id, len(self.req_codes))
            for pos in range(c, c + n):
                touched.add(ids[pos // bs])
                writes.append((rc, pos, ids[pos // bs] * bs + pos % bs))
        cr = so.scheduled_cached_reqs
        for i, rid in enumerate(cr.req_ids):
            nb = cr.new_block_ids[i]
            if nb:
                new_blocks += len(nb[0])
                self.ever.update(nb[0])
            n = so.num_scheduled_tokens.get(rid, 0)
            c = cr.num_computed_tokens[i]
            req = self.sched.requests[rid]
            pf = max(0, min(c + n, req.num_prompt_tokens) - c)
            prefill_tok += pf
            decode_tok += n - pf
            ids = self.kvm.get_block_ids(rid)[0]
            rc = self.req_codes.setdefault(rid, len(self.req_codes))
            for pos in range(c, c + n):
                touched.add(ids[pos // bs])
                writes.append((rc, pos, ids[pos // bs] * bs + pos % bs))
        self.touched_since |= touched
        if self.trace is not None:
            self.trace.append(writes)
        return dict(tokens=so.total_num_scheduled_tokens, prefill_tokens=prefill_tok, decode_tokens=decode_tok,
                    n_new_reqs=len(so.scheduled_new_reqs), n_cached_reqs=len(cr.req_ids),
                    prefix_hit_tokens=prefix_hit_tok, new_blocks=new_blocks, blocks_touched=len(touched),
                    finished=len(so.finished_req_ids), preempted=len(so.preempted_req_ids or ()),
                    zeroed_blocks=len(so.new_block_ids_to_zero or ()))

    def fingerprint(self):
        """One int64 per (layer, block) over the raw KV bytes; chunked to keep the temporary small."""
        st = self.runner.kv_caches[0].untyped_storage()
        nb = len(self.pool.blocks)
        L = len(self.runner.kv_caches)
        raw = torch.empty(0, dtype=torch.int64, device="cuda").set_(st).view(L, nb, -1)
        if not hasattr(self, "fp_mult"):
            g = torch.Generator(device="cpu").manual_seed(5)
            self.fp_mult = (torch.randint(-2**62, 2**62, (raw.shape[2],), generator=g, dtype=torch.int64) | 1).cuda()
        out = torch.empty(L, nb, dtype=torch.int64, device="cuda")
        for l in range(L):
            for c in range(0, nb, 256):
                out[l, c:c + 256] = (raw[l, c:c + 256] * self.fp_mult).sum(1)
        return out

    def fingerprint_check(self, step):
        fp = self.fingerprint()
        if self.fp_prev is not None:
            changed = set((fp != self.fp_prev).any(0).nonzero().flatten().tolist())
            touched = self.touched_since
            self.fp_rows.append(dict(step=step, changed=len(changed), scheduled=len(touched),
                                     changed_not_scheduled=sorted(changed - touched)[:20],
                                     n_changed_not_scheduled=len(changed - touched),
                                     scheduled_unchanged=len(touched - changed)))
        self.fp_prev = fp
        self.touched_since = set()

    def step_row(self, step, wall, dt_ms):
        row = dict(step=step, t=round(wall, 4), step_ms=round(dt_ms, 3), exec_ms=round(self.exec_ms, 3))
        if self.sched_info is not None:
            row.update(self.sched_info)
            row["act_peak"] = self.exec_peak - self.alloc_before
        row.update(self.block_classes())
        row.update(running=len(self.sched.running), waiting=len(self.sched.waiting),
                   torch_alloc=torch.cuda.memory_allocated(), torch_reserved=torch.cuda.memory_reserved(),
                   exec_peak=self.exec_peak, nvml_used=nvml_used(self.h))
        self.last_so = None
        self.sched_info = None
        if self.fp_every and step % self.fp_every == 0:
            self.fingerprint_check(step)
        return row


def startup_report(llm, probe, h, args):
    w, r = probe.worker, probe.runner
    rep = dict(config=args.config, args=vars(args), model=MODEL, revision=REV, gpu=torch.cuda.get_device_name(0),
               total=torch.cuda.get_device_properties(0).total_memory, torch=torch.__version__)
    import vllm
    rep["vllm"] = vllm.__version__
    for k in ("total_consumed", "peak_activation_memory", "cudagraph_memory_estimate", "available_kv_cache_memory_bytes",
              "requested_memory"):
        v = getattr(w, k, None)
        rep[k] = int(v) if isinstance(v, (int, float)) else None
    rep["model_memory_usage"] = int(getattr(r, "model_memory_usage", 0))
    snap = getattr(w, "init_snapshot", None)
    if snap is not None:
        rep["init_snapshot"] = {k: (int(v) if isinstance(v, (int, float)) else str(v)) for k, v in vars(snap).items()
                                if not k.startswith("_")}
    kv = r.kv_caches
    ptrs = []
    for t in kv:
        ptrs.append(dict(shape=list(t.shape), dtype=str(t.dtype), stride=list(t.stride()), ptr=t.data_ptr(),
                         nbytes=t.numel() * t.element_size(), storage_ptr=t.untyped_storage().data_ptr(),
                         storage_nbytes=t.untyped_storage().nbytes()))
    storages = sorted({(p["storage_ptr"], p["storage_nbytes"]) for p in ptrs})
    rep["kv"] = dict(n_layers=len(kv), first=ptrs[0] if ptrs else None, last=ptrs[-1] if ptrs else None,
                     n_storages=len(storages), storage_bytes=sum(s[1] for s in storages),
                     contiguous_storages=all(storages[i][0] + storages[i][1] == storages[i + 1][0] for i in range(len(storages) - 1)),
                     num_blocks=len(probe.pool.blocks), block_size=probe.sched.block_size)
    kv_ranges = [(s[0], s[0] + s[1]) for s in storages]
    wranges = []
    for p in r.model.parameters():
        s = p.untyped_storage()
        wranges.append((s.data_ptr(), s.data_ptr() + s.nbytes()))
    for b in r.model.buffers():
        s = b.untyped_storage()
        wranges.append((s.data_ptr(), s.data_ptr() + s.nbytes()))
    wranges = sorted(set(wranges))
    rep["weights_bytes_params_buffers"] = sum(b - a for a, b in wranges)
    segs = torch.cuda.memory_snapshot()
    pools = {}
    cls = dict(kv=0, weights=0, other_allocated=0, reserved_free=0)
    for sgm in segs:
        pid = str(tuple(sgm.get("segment_pool_id", (0, 0))))
        d = pools.setdefault(pid, dict(segments=0, total=0, allocated=0))
        d["segments"] += 1
        d["total"] += sgm["total_size"]
        d["allocated"] += sgm["allocated_size"]
        for blk in sgm["blocks"]:
            a = blk["address"]
            if blk["state"] != "active_allocated":
                cls["reserved_free"] += blk["size"]
            elif any(lo <= a < hi for lo, hi in kv_ranges):
                cls["kv"] += blk["size"]
            elif any(lo <= a < hi for lo, hi in wranges):
                cls["weights"] += blk["size"]
            else:
                cls["other_allocated"] += blk["size"]
    rep["torch_pools"] = pools
    rep["torch_blocks_by_class"] = cls
    rep["torch_reserved"] = torch.cuda.memory_reserved()
    rep["torch_allocated"] = torch.cuda.memory_allocated()
    free, total = torch.cuda.mem_get_info()
    rep["cuda_free"], rep["nvml_used"] = free, nvml_used(h)
    rep["non_torch"] = rep["nvml_used"] - rep["torch_reserved"]
    cc = llm.llm_engine.vllm_config.compilation_config
    rep["cudagraph_mode"] = str(cc.cudagraph_mode)
    rep["cudagraph_capture_sizes"] = list(getattr(cc, "cudagraph_capture_sizes", []) or [])
    sc = llm.llm_engine.vllm_config.scheduler_config
    rep["max_num_batched_tokens"], rep["max_num_seqs"] = sc.max_num_batched_tokens, sc.max_num_seqs
    rep["async_scheduling"], rep["model_runner"] = sc.async_scheduling, f"{type(r).__module__}.{type(r).__name__}"
    rep["max_model_len"] = llm.llm_engine.vllm_config.model_config.max_model_len
    return rep


def rand_tokens(rng, n):
    return [rng.randrange(1000, 150000) for _ in range(n)]


def workloads(cap_tokens, quick):
    """(name, list of (arrival_s, prompt_len, gen_len, prefix_id)), scaled to the KV capacity in tokens."""
    rng = random.Random(14)
    s = 0.25 if quick else 1.0
    wl = []
    wl.append(("single_decode", [(0.0, 1024, int(512 * s), None)]))
    wl.append(("long_prefill", [(0.0, min(30000, cap_tokens // 2), 32, None)]))
    wl.append(("batch_decode", [(0.0, 512, int(256 * s), None) for _ in range(32)]))
    reqs, t = [], 0.0
    n = int(160 * s)
    for i in range(n):
        t += rng.expovariate(4.0)
        pl = int(min(6000, max(100, rng.lognormvariate(math.log(800), 0.8))))
        gl = int(min(1500, max(16, rng.lognormvariate(math.log(200), 0.8)) * s))
        pref = rng.randrange(4) if rng.random() < 0.4 else None
        reqs.append((t, pl, gl, pref))
    wl.append(("continuous", reqs))
    k = max(8, int(1.6 * cap_tokens / 3500))
    wl.append(("pressure", [(0.0, 2000, int(1500 * s), None) for _ in range(k)]))
    return wl


def run_workload(llm, probe, name, reqs, out, prefixes, bare=False):
    eng = llm.llm_engine
    rng = random.Random(zlib.crc32(name.encode()) & 0xffff)   # stable across processes (hash() of a str is not)
    pending = sorted(reqs, key=lambda r: r[0])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    step = 0
    nid = 0
    tok = dict(finished=0, prompt_tokens=0, generated_tokens=0)
    f = None if bare else open(os.path.join(out, f"steps_{name}.jsonl"), "w")
    while pending or eng.has_unfinished_requests():
        now = time.perf_counter() - t0
        if not eng.has_unfinished_requests() and pending and pending[0][0] > now:
            t0 -= pending[0][0] - now          # idle: jump to the next arrival
            now = time.perf_counter() - t0
        while pending and pending[0][0] <= now:
            arr, pl, gl, pref = pending.pop(0)
            if pref is None:
                toks = rand_tokens(rng, pl)
            else:
                pt = prefixes[pref]
                toks = pt + rand_tokens(rng, max(1, pl - len(pt)))
            sp = SamplingParams(max_tokens=gl, temperature=0.0, ignore_eos=True)
            eng.add_request(f"{name}-{nid}", {"prompt_token_ids": toks}, sp)
            nid += 1
        ts = time.perf_counter()
        outs = eng.step()
        dt = (time.perf_counter() - ts) * 1e3
        for o in outs:
            if o.finished:
                tok["finished"] += 1
                tok["prompt_tokens"] += len(o.prompt_token_ids)
                tok["generated_tokens"] += len(o.outputs[0].token_ids)
        if f is not None:
            row = probe.step_row(step, time.perf_counter() - t0, dt)
            f.write(json.dumps(row) + "\n")
        step += 1
    torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    if f is not None:
        f.close()
    return step, secs, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", default=None)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--mbt", type=int, default=8192)
    ap.add_argument("--util", type=float, default=0.92)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fingerprint", type=int, default=0, help="check every N steps that only scheduled blocks changed")
    ap.add_argument("--trace", action="store_true", help="save every step's writes (request, position, slot)")
    ap.add_argument("--bare", action="store_true", help="no hooks, no step rows: time, steps and tokens per workload")
    ap.add_argument("--v1-runner", action="store_true", help="VLLM_USE_V2_MODEL_RUNNER=0 (default: vLLM's choice)")
    ap.add_argument("--async-scheduling", choices=("off", "auto", "on"), default="off", help="auto: vLLM's default")
    ap.add_argument("--cudagraph-mode", default=None, help="e.g. FULL (default: vLLM's choice)")
    ap.add_argument("--cap-tokens", type=int, default=None, help="size the workloads for this KV capacity "
                    "(default: the measured one), so that every configuration runs the same requests")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.v1_runner:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    extra = dict(compilation_config=dict(cudagraph_mode=args.cudagraph_mode)) if args.cudagraph_mode else {}
    h = nvml_handle()
    base_used = nvml_used(h)
    t0 = time.time()
    llm = LLM(model=MODEL, revision=REV, tokenizer_revision=REV, dtype="bfloat16", quantization=args.quant,
              gpu_memory_utilization=args.util, max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
              max_num_batched_tokens=args.mbt, enable_prefix_caching=not args.no_prefix_caching,
              enforce_eager=args.eager, seed=0,
              async_scheduling=dict(off=False, auto=None, on=True)[args.async_scheduling], **extra)
    init_s = time.time() - t0
    probe = Probe(llm, h, hooks=not args.bare)
    probe.fp_every = args.fingerprint
    rep = startup_report(llm, probe, h, args)
    rep["nvml_used_before_engine"] = base_used
    rep["init_seconds"] = round(init_s, 1)
    rep["meta"] = rowmeta.meta(__file__)
    json.dump(rep, open(os.path.join(args.out, "startup.json"), "w"), indent=1)
    cap_tokens = (len(probe.pool.blocks) - 1) * probe.sched.block_size
    print(f"startup: {init_s:.0f} s, KV {rep['kv']['storage_bytes'] / GiB:.2f} GiB = {cap_tokens} tokens, "
          f"weights {rep['model_memory_usage'] / GiB:.2f} GiB, torch reserved {rep['torch_reserved'] / GiB:.2f} GiB, "
          f"NVML used {rep['nvml_used'] / GiB:.2f} GiB", flush=True)
    rng = random.Random(7)
    prefixes = [rand_tokens(rng, 1500) for _ in range(4)]
    summary = dict(config=args.config, startup_seconds=round(init_s, 1), capacity_tokens=cap_tokens, workloads={})
    for name, reqs in workloads(args.cap_tokens or cap_tokens, args.quick):
        llm.reset_prefix_cache()
        if probe.fp_every:
            probe.fp_prev, probe.fp_rows, probe.touched_since = probe.fingerprint(), [], set()
        probe.trace = [] if args.trace else None
        steps, secs, tok = run_workload(llm, probe, name, reqs, args.out, prefixes, args.bare)
        if args.trace:
            import numpy as np
            lens = np.array([len(w) for w in probe.trace], dtype=np.int64)
            flat = np.array([x for w in probe.trace for x in w], dtype=np.int64).reshape(-1, 3)
            np.savez_compressed(os.path.join(args.out, f"trace_{name}.npz"), lens=lens, writes=flat)
        if probe.fp_every:
            probe.fingerprint_check(steps)
            json.dump(probe.fp_rows, open(os.path.join(args.out, f"fingerprint_{name}.json"), "w"))
            bad = sum(r["n_changed_not_scheduled"] for r in probe.fp_rows)
            print(f"  fingerprint: {len(probe.fp_rows)} checks, blocks changed without a scheduled write: {bad}", flush=True)
        summary["workloads"][name] = dict(requests=len(reqs), steps=steps, seconds=round(secs, 2), **tok)
        print(f"{name}: {len(reqs)} requests, {steps} steps, {secs:.3f} s, {tok}; NVML used {nvml_used(h) / GiB:.2f} "
              f"GiB, torch reserved {torch.cuda.memory_reserved() / GiB:.2f} GiB", flush=True)
    end = startup_report(llm, probe, h, args)
    summary["end_torch_blocks_by_class"] = end["torch_blocks_by_class"]
    summary["end_torch_pools"] = end["torch_pools"]
    summary["end_nvml_used"] = nvml_used(h)
    summary["end_torch_reserved"] = torch.cuda.memory_reserved()
    summary["meta"] = rowmeta.meta(__file__)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
