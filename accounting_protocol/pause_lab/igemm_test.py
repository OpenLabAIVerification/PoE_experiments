"""Interruptible FP8 GEMM (pause_lab/igemm.cu): correctness, cost and pause latency at the prefill shapes.

    live/job.sh $GPU python pause_lab/igemm_test.py check OUT.json [--small]   outputs against vLLM's kernel, pauses
    live/job.sh $GPU python pause_lab/igemm_test.py bench OUT.json             kernel times, paired rounds; pauses
    live/job.sh $GPU python pause_lab/igemm_test.py dg OUT.json                DeepGEMM block-FP8 at the same shapes

A pause here is the live demo's gate protocol: the host sets the gate word (pinned host memory, also the GEMM's stop
flag), the running GEMM's clusters stop before their next tile, the gate kernel queued after the GEMM parks and
reports, the host releases, and the resume launch (mode 3) computes the tiles not yet done.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import b3k  # noqa: E402
import igemm  # noqa: E402
import layer as L  # noqa: E402
import rows  # noqa: E402

FP8 = torch.float8_e4m3fn
# name: (N, K, vLLM's config at 8,192 tokens: 0 = 128x128 pingpong, 1 = 256x128 cooperative)
SHAPES = {"qkv": (L.QKV, L.H, 0), "o": (L.H, L.NQ * L.D, 1), "gu": (2 * L.I, L.H, 0), "down": (L.H, L.I, 1)}


def files():
    return [os.path.join(HERE, f) for f in ("igemm.py", "igemm.cu", "pause_latch.cuh", "layer.py", "rows.py")] + \
        [os.path.join(HERE, "..", "src", "b3k.py")]


def meta0():
    m = rows.meta(__file__, files())
    m["cutlass_headers"] = "CUTLASS 4.2.1 as installed with vLLM (vllm/third_party/deep_gemm/include)"
    return m


class Setup:
    def __init__(self, M, gen):
        self.M = M
        self.ops = {}
        for nm, (N, K, cfg) in SHAPES.items():
            a = torch.empty(M, K, dtype=FP8, device="cuda")
            L.fill_fp8(a, gen)
            w = torch.empty(N, K, dtype=FP8, device="cuda")
            L.fill_fp8(w, gen)
            sa = (0.5 + torch.rand(M, 1, device="cuda", generator=gen)) * 0.01
            sb = torch.full((1, 1), 0.02, device="cuda")
            out = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
            self.ops[nm] = dict(a=a, w=w.t(), sa=sa, sb=sb, out=out, cfg=cfg, N=N, K=K)
        self.ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
        self.words = self.ctl.numpy()
        self.dflag = torch.zeros(4, dtype=torch.int32, device="cuda")     # a flag in device memory, never set
        self.progress = torch.zeros(256, dtype=torch.int32, device="cuda")
        self.gate = b3k.ext().gate

    def vllm(self, nm):
        o = self.ops[nm]
        torch.ops._C.cutlass_scaled_mm(o["out"], o["a"], o["w"], o["sa"], o["sb"], None)

    def plain(self, nm, cfg=None):
        o = self.ops[nm]
        igemm.gemm(o["out"], o["a"], o["w"], o["sa"], o["sb"], o["cfg"] if cfg is None else cfg, 0, 0, self.progress)

    def interruptible(self, nm, cfg=None, gid=1, sleep_ns=igemm.SLEEP_NS, relay=True, device_flag=False):
        """mode 1, the gate, mode 3: the sequence a forward would enqueue for one GEMM. relay=False: every deciding
        producer reads the request word itself (the first version); device_flag: that word in device memory, never set
        (overhead measurement only)."""
        o = self.ops[nm]
        c = o["cfg"] if cfg is None else cfg
        ptr = self.ctl.data_ptr()
        flag = self.dflag.data_ptr() if device_flag else ptr
        igemm.gemm(o["out"], o["a"], o["w"], o["sa"], o["sb"], c, 1, flag, self.progress, sleep_ns, relay)
        self.gate(ptr, gid)
        igemm.gemm(o["out"], o["a"], o["w"], o["sa"], o["sb"], c, 3, flag, self.progress, sleep_ns, relay)


def check(args):
    m0 = meta0()
    gen = torch.Generator(device="cuda").manual_seed(3)
    M = 512 if args.small else 8192
    s = Setup(M, gen)
    st = torch.cuda.Stream()
    results = {}
    rng = np.random.default_rng(5)
    rd = torch.cuda.Stream()
    host_prog = torch.zeros(132, dtype=torch.int32, pin_memory=True)
    with torch.cuda.stream(rd):                       # warm the reading stream
        host_prog.copy_(s.progress[:132], non_blocking=True)
    rd.synchronize()
    for nm, o in s.ops.items():
        r = {}
        for cfg in (0, 1):
            with torch.cuda.stream(st):
                s.vllm(nm)
                torch.cuda.synchronize()
                ref = o["out"].clone()
                o["out"].fill_(float("nan"))
                s.plain(nm, cfg)
                torch.cuda.synchronize()
                plain = o["out"].clone()
                o["out"].fill_(float("nan"))
                s.interruptible(nm, cfg)
                torch.cuda.synchronize()
                inter = o["out"].clone()
            d = (plain.float() - ref.float()).abs()
            r[f"cfg{cfg}"] = dict(plain_vs_vllm_identical=bool(torch.equal(plain, ref)),
                                  plain_vs_vllm_max_abs_diff=float(d.nan_to_num(1e9).max()),
                                  interruptible_no_pause_identical=bool(torch.equal(inter, plain)))
            # a pause before the GEMM starts (nothing computed), then at random times while it runs
            trials = []
            for k in range(3 if args.small else 12):
                o["out"].fill_(float("nan"))
                s.words[:] = 0
                torch.cuda.synchronize()
                early = k == 0
                if early:
                    s.words[0] = 1
                ev = torch.cuda.Event()
                with torch.cuda.stream(st):
                    s.interruptible(nm, cfg, gid=77)
                    ev.record()
                if not early:
                    time.sleep(float(rng.uniform(0, 0.004 if not args.small else 0.0002)))
                    s.words[0] = 1
                t0 = time.time()
                while s.words[1] == 0 and not ev.query():
                    if time.time() - t0 > 10:
                        raise RuntimeError("no park within 10 s")
                parked = int(s.words[1]) - 1
                prog = None
                if parked >= 0:                        # read the CTAs' saved progress on a non-blocking stream
                    with torch.cuda.stream(rd):
                        host_prog.copy_(s.progress[:132], non_blocking=True)
                    rd.synchronize()
                    prog = host_prog.numpy().copy()
                s.words[0] = 0
                ev.synchronize()
                trials.append(dict(parked=parked, identical=bool(torch.equal(o["out"], plain)),
                                   stopped_ctas=None if prog is None else int((prog != 0x7FFFFFFF).sum()),
                                   stop_iterations=None if prog is None else sorted(set(prog.tolist()))[:8]))
            r[f"cfg{cfg}"]["pauses"] = trials
            print(nm, cfg, r[f"cfg{cfg}"], flush=True)
        results[nm] = r
    out = dict(M=M, shapes={k: v[:2] for k, v in SHAPES.items()}, results=results)
    out["meta"] = rows.recheck(m0, __file__, files())
    json.dump(out, open(args.out, "w"))
    print("wrote", args.out)


def graph_of(fn, reps, st, pool):
    with torch.cuda.stream(st):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=st, pool=pool):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()
    return g


def bench(args):
    """Per shape: vLLM's kernel, CUTLASS's kernel built here (both configurations), the interruptible sequence
    (mode 1, gate, mode 3, no pause; also without the relay, and without it with the request word in device memory) and the
    unpatched kernel with a gate after it; `reps` GEMMs per CUDA graph, timed in paired rounds against vLLM's kernel
    after a warm-up. Then pause latency over a graph of interruptible sequences against one of unpatched GEMMs with a
    gate after each (requests at uniformly random times)."""
    m0 = meta0()
    gen = torch.Generator(device="cuda").manual_seed(3)
    s = Setup(8192, gen)
    st = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()
    reps = args.reps
    variants = {}
    for nm in SHAPES:
        variants[(nm, "vllm")] = lambda nm=nm: s.vllm(nm)
        variants[(nm, "gated")] = lambda nm=nm: (s.vllm(nm), s.gate(s.ctl.data_ptr(), 5))
        for c in (0, 1):
            variants[(nm, f"plain{c}")] = lambda nm=nm, c=c: s.plain(nm, c)
            variants[(nm, f"int{c}")] = lambda nm=nm, c=c: s.interruptible(nm, c)
            # without the relay: every cluster reads the host request word at every tile (the first version)
            variants[(nm, f"int{c}host")] = lambda nm=nm, c=c: s.interruptible(nm, c, relay=False)
            # without the relay, the request word in device memory: no read over PCIe at all
            variants[(nm, f"int{c}dev")] = lambda nm=nm, c=c: s.interruptible(nm, c, relay=False, device_flag=True)
    graphs = {k: graph_of(f, reps, st, pool) for k, f in variants.items()}

    def run(k):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(st):
            e0.record()
            graphs[k].replay()
            e1.record()
        e1.synchronize()
        return e0.elapsed_time(e1) / reps

    clocks = rows.Clocks()
    clocks.on = True
    t_end = time.time() + args.warm_s                 # to the board's steady state under this load
    while time.time() < t_end:
        for k in graphs:
            run(k)
    res = {}
    for nm in SHAPES:
        names = [k for k in graphs if k[0] == nm]
        times, ratios = rows.paired_rounds(run, (nm, "vllm"), names, args.rounds, seed=11)
        res[nm] = {}
        for k in names:
            t = np.array(times[k])
            entry = dict(ms=t.tolist(), median_ms=float(np.median(t)))
            if k in ratios:
                entry.update(vs_vllm=rows.spread(ratios[k]), ratios=ratios[k])
                r = entry["vs_vllm"]
                print(f"{nm:5s} {k[1]:9s} {np.median(t):8.3f} ms  x{r['median']:.4f} IQR [{r['q25_q75'][0]:.4f}, "
                      f"{r['q25_q75'][1]:.4f}] range [{r['min_max'][0]:.4f}, {r['min_max'][1]:.4f}]", flush=True)
            res[nm][k[1]] = entry
    # pause latency: random requests while a graph of `reps` GEMMs runs
    rng = np.random.default_rng(9)
    lat = {}
    for nm in SHAPES:
        for var in ("gated", f"int{SHAPES[nm][2]}", f"int{1 - SHAPES[nm][2]}"):
            g = graphs[(nm, var)]
            fwd = res[nm][var]["median_ms"] * reps
            out = []
            skipped = 0
            for _ in range(args.trials):
                s.words[:] = 0
                torch.cuda.synchronize()
                ev = torch.cuda.Event()
                tl = time.perf_counter()
                with torch.cuda.stream(st):
                    g.replay()
                    ev.record()
                tt = tl + float(rng.uniform(0.05, 0.95)) * fwd / 1e3
                while time.perf_counter() < tt:
                    pass
                t0 = time.perf_counter_ns()
                s.words[0] = 1
                while s.words[1] == 0 and not ev.query():
                    pass
                t1 = time.perf_counter_ns()
                ok = s.words[1] != 0
                s.words[0] = 0
                ev.synchronize()
                if ok:
                    out.append((t1 - t0) / 1e3)
                else:
                    skipped += 1
            q = [float(np.percentile(out, p)) for p in (50, 99, 100)]
            lat[f"{nm}:{var}"] = dict(pause_us=out, skipped=skipped, median_p99_max_us=q)
            print(f"pause {nm:5s} {var:6s} median/p99/max {q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f} µs  (n {len(out)}, "
                  f"skipped {skipped})", flush=True)
    clocks.on = False
    out = dict(M=8192, reps=reps, rounds=args.rounds, timing="paired rounds (rows.paired_rounds)", warm_s=args.warm_s,
               sleep_ns=igemm.SLEEP_NS, relay=True, trials=args.trials, times=res, pause=lat, clocks=clocks.summary(),
               shapes={k: v for k, v in SHAPES.items()})
    out["meta"] = rows.recheck(m0, __file__, files())
    json.dump(out, open(args.out, "w"))
    print("wrote", args.out)


def dg(args):
    """DeepGEMM (as vendored in this vLLM build) on synthetic block-FP8 operands (1x128 activation groups, 128x128
    weight blocks) at the same shapes, against vLLM's CUTLASS per-tensor kernel: kernel times in interleaved
    rounds and the kernel DeepGEMM picks (name, grid). Unpatched: this build's DeepGEMM is not the one the serving
    study's interruptible patch (r5) was written for."""
    os.environ.setdefault("DG_JIT_CACHE_DIR", os.path.join(os.environ["POE_SCRATCH"], "build", "deep_gemm"))
    import vllm.third_party.deep_gemm as deep_gemm
    m0 = meta0()
    m0["deep_gemm"] = deep_gemm.__version__
    gen = torch.Generator(device="cuda").manual_seed(3)
    s = Setup(8192, gen)
    st = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()
    dgops = {}
    for nm, (N, K, _) in SHAPES.items():
        a = torch.randn(8192, K, device="cuda", generator=gen, dtype=torch.bfloat16)
        w = torch.randn(N, K, device="cuda", generator=gen, dtype=torch.bfloat16) * 0.02
        a8, sa = deep_gemm.per_token_cast_to_fp8(a, use_ue8m0=False)
        w8, sw = deep_gemm.per_block_cast_to_fp8(w, use_ue8m0=False)
        d = torch.empty(8192, N, device="cuda", dtype=torch.bfloat16)
        dgops[nm] = (a8, sa, w8, sw, d)
        del a, w
    variants = {}
    for nm in SHAPES:
        variants[(nm, "vllm")] = lambda nm=nm: s.vllm(nm)
        variants[(nm, "deepgemm")] = lambda nm=nm: deep_gemm.fp8_gemm_nt(dgops[nm][:2], dgops[nm][2:4], dgops[nm][4])
    kernels = {}
    for k, f in variants.items():
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
            with torch.cuda.stream(st):
                f()
            torch.cuda.synchronize()
        kernels["/".join(k)] = [dict(name=e.name[:300], us=e.device_time) for e in p.events()
                                if e.device_type.name == "CUDA"]
    graphs = {k: graph_of(f, args.reps, st, pool) for k, f in variants.items()}

    def run(k):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(st):
            e0.record()
            graphs[k].replay()
            e1.record()
        e1.synchronize()
        return e0.elapsed_time(e1) / args.reps

    clocks = rows.Clocks()
    clocks.on = True
    t_end = time.time() + args.warm_s
    while time.time() < t_end:
        for k in graphs:
            run(k)
    res = {}
    for nm in SHAPES:
        times, ratios = rows.paired_rounds(run, (nm, "vllm"), [(nm, "vllm"), (nm, "deepgemm")], args.rounds, seed=21)
        b, t = np.array(times[(nm, "vllm")]), np.array(times[(nm, "deepgemm")])
        r = rows.spread(ratios[(nm, "deepgemm")])
        res[nm] = dict(vllm_ms=b.tolist(), deepgemm_ms=t.tolist(), deepgemm_vs_vllm=r)
        print(f"{nm:5s} vLLM CUTLASS {np.median(b):.3f} ms, DeepGEMM {np.median(t):.3f} ms, x{r['median']:.3f}",
              flush=True)
    clocks.on = False
    out = dict(M=8192, reps=args.reps, rounds=args.rounds, timing="paired rounds (rows.paired_rounds)", times=res,
               kernels=kernels, clocks=clocks.summary(),
               shapes={k: v for k, v in SHAPES.items()})
    out["meta"] = rows.recheck(m0, __file__, files())
    json.dump(out, open(args.out, "w"))
    print("wrote", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "bench", "dg"])
    ap.add_argument("out")
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--warm-s", dest="warm_s", type=float, default=10.0)
    ap.add_argument("--trials", type=int, default=200)
    args = ap.parse_args()
    with torch.inference_mode():
        dict(check=check, bench=bench, dg=dg)[args.cmd](args)
    os._exit(0)
