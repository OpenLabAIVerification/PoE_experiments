"""Pause lab microbenchmarks: what cutting a layer's kernels into gated pieces costs, and the pause latency it gives.

By default forwards are CUDA graphs of `layers` layers (pause_lab/layer.py) on one stream, replayed. Pause latency: a host
thread sets the pause word at a uniformly random time inside the forward and spins until a gate reports it is parked
(time from the request to the parked report, measured on the host, like the live demo's listener). Costs: forward
times in paired rounds (rows.paired_rounds: uncut, option, option, uncut, every option once per round in a new random
order) after a warm-up, against the uncut forward with its single unarmed attention gate. The "none2" control
repeats the reference (a second capture for CUDA graphs).

    live/job.sh $GPU python pause_lab/bench.py check   OUT.json --launch both --tokens 8184 --prefix 32768
    live/job.sh $GPU python pause_lab/bench.py sweep   OUT.json --launch eager --tokens 8192 --prefix 24576
    live/job.sh $GPU python pause_lab/bench.py check   OUT.json [--small]   correctness of every option, paused runs
    live/job.sh $GPU python pause_lab/bench.py sweep   OUT.json --unit prefill --prefix 24576 [--configs ...]
    live/job.sh $GPU python pause_lab/bench.py sweep   OUT.json --unit decode
    live/job.sh $GPU python pause_lab/bench.py sweep   OUT.json --unit decode --batch d28   (the live decode cut)
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "live"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import layer as L  # noqa: E402
import rows  # noqa: E402

FILES = [os.path.join(HERE, f) for f in ("layer.py", "igemm.py", "igemm.cu", "pause_latch.cuh", "rows.py")] + \
    [os.path.join(HERE, "..", "src", "b3k.py"), os.path.join(HERE, "..", "live", "cut.py")]
DECODE_CONTEXTS = np.linspace(12000, 26000, 26).astype(int).tolist()   # median 26 sequences, contexts 12k-26k

# Configurations: name -> (gemm pieces, attention option, gates)
G0 = {}
G_T = {                           # GEMM pieces for a target piece time (prefill, 8,192 tokens): ~0.36, ~0.18, ~0.09 ms
    "g4": {"qkv": 4, "o": 2, "gu": 16, "down": 8},
    "g8": {"qkv": 8, "o": 4, "gu": 32, "down": 16},
    "g16": {"qkv": 16, "o": 8, "gu": 64, "down": 32},
}
E8 = {"ew": 8}                    # the elementwise kernels in 8 row pieces (SiLU and quantization ~0.8 ms uncut)
I = {"qkv": "i", "o": "i", "gu": "i", "down": "i"}
I0 = {"qkv": "i0", "o": "i0", "gu": "i0", "down": "i0"}
PREFILL = {
    "none": (G0, ("q", 1), "none"),
    "layer": (G0, ("q", 1), "layer"),
    "kernel": (G0, ("q", 1), "kernel"),
    # GEMMs alone (attention uncut)
    "g4": (G_T["g4"], ("q", 1), "piece"),
    "g8": (G_T["g8"], ("q", 1), "piece"),
    "g16": (G_T["g16"], ("q", 1), "piece"),
    "e8": (E8, ("q", 1), "piece"),
    "i": (I, ("q", 1), "piece"),
    "i0": (I0, ("q", 1), "piece"),
    # attention alone
    "q8": (G0, ("q", 8), "piece"),
    "q16": (G0, ("q", 16), "piece"),
    "q32": (G0, ("q", 32), "piece"),
    "q64": (G0, ("q", 64), "piece"),
    "qh32": (G0, ("qh", 32), "piece"),
    "qh64": (G0, ("qh", 64), "piece"),
    "q8kv8": (G0, ("qkv", 8, 8), "piece"),
    "q16kv8": (G0, ("qkv", 16, 8), "piece"),
    "q8kv16": (G0, ("qkv", 8, 16), "piece"),
    "splits4": (G0, ("splits", 4), "none"),
    "splits8": (G0, ("splits", 8), "none"),
    # whole layers
    "g8+e8+q32": ({**G_T["g8"], **E8}, ("q", 32), "piece"),
    "g8+e8+q64": ({**G_T["g8"], **E8}, ("q", 64), "piece"),
    "g8+e8+q16kv8": ({**G_T["g8"], **E8}, ("qkv", 16, 8), "piece"),
    "g16+e8+q16kv8": ({**G_T["g16"], **E8}, ("qkv", 16, 8), "piece"),
    "i+e8+q32": ({**I, **E8}, ("q", 32), "piece"),
    "i0+e8+q32": ({**I0, **E8}, ("q", 32), "piece"),
    "i0+e8+q16kv8": ({**I0, **E8}, ("qkv", 16, 8), "piece"),
    # added after the first sweeps: 32 query chunks (one wave of tiles each) over 2-4 key ranges
    "i+e8+q32kv2": ({**I, **E8}, ("qkv", 32, 2), "piece"),
    "i+e8+q32kv3": ({**I, **E8}, ("qkv", 32, 3), "piece"),
    "i+e8+q32kv4": ({**I, **E8}, ("qkv", 32, 4), "piece"),
    "g8+e8+q32kv4": ({**G_T["g8"], **E8}, ("qkv", 32, 4), "piece"),
}
# Keep the original sweep defaults. New long-prefill runs select --launch and an explicit grid.
GRID = {
    "kernel+q32": (G0, ("q", 32), "all"),
    **{f"{name}+e8+q32{suffix}": ({**plan, **E8}, attn, "piece")
       for name, plan in (("g4", G_T["g4"]), ("g8", G_T["g8"]), ("i", I))
       for suffix, attn in (("", ("q", 32)), ("kv2", ("qkv", 32, 2)), ("kv4", ("qkv", 32, 4)))},
}
LONG_PREFILL = {**PREFILL, **GRID,
                "g4+e8": ({**G_T["g4"], **E8}, ("q", 1), "piece"),
                "i+e8": ({**I, **E8}, ("q", 1), "piece")}
DECODE = {
    "none": (G0, ("seq", 1), "none"),
    "layer": (G0, ("seq", 1), "layer"),
    "kernel": (G0, ("seq", 1), "kernel"),
    "seq2": (G0, ("seq", 2), "piece"),
    "seq4": (G0, ("seq", 4), "piece"),
    "seq8": (G0, ("seq", 8), "piece"),
    "seq4+n2": ({"gu": 2}, ("seq", 4), "piece"),
    "seq8+n2": ({"gu": 2, "down": 2}, ("seq", 8), "piece"),
}
# The live demo's decode cut (live/cut.py) on batches padded to the CUDA-graph size, as vLLM runs them (--batch).
# "seqk", 4096: one call over the whole padded batch, as vLLM's own (uncut) call.
ALL = ("seqk", 4096)
DECODE_CUT = {
    "none": (G0, ALL, "none"),
    "layer": (G0, ALL, "layer"),
    "gemm": (G0, ALL, "gemm"),
    "k4": (G0, ("seqk", 4), "groups"),
    "k4c": (G0, ("seqk", 4, True), "groups"),
    "k8c": (G0, ("seqk", 8, True), "groups"),
    "g8": (G0, ("seqg", 8), "groups"),
    "g8c": (G0, ("seqg", 8, True), "groups"),
    "g4c": (G0, ("seqg", 4, True), "groups"),
    "t8c": (G0, ("tok", 8, True), "groups"),
    "t4c": (G0, ("tok", 4, True), "groups"),
    "k4c+gemm": (G0, ("seqk", 4, True), "gemm"),
    "g8c+gemm": (G0, ("seqg", 8, True), "gemm"),
    "t8c+gemm": (G0, ("tok", 8, True), "gemm"),
}
# Decode batches: (contexts in the runner's order, padded size). The demo's decode pool holds 393,216 tokens
# (live/engine.py: 24,576 blocks of 16); its batches hold up to 28-30 requests with contexts 8,192-26,109 (bank prefixes
# and generated tokens). "l": contexts 32,768 to 40,959 (Qwen3-32B's 40,960 positions), a full pool (10 requests) or
# beyond one board's (28). Evenly spaced contexts in a fixed random order (the runner's order is not by length).


def _batch(lo, hi, n, pad):
    return np.random.default_rng(n).permutation(np.linspace(lo, hi, n).astype(int)).tolist(), pad


BATCHES = {
    "d28": _batch(8192, 19000, 28, 32),
    "d20": _batch(8192, 24576, 20, 24),
    "d12": _batch(8192, 24576, 12, 16),
    "d6": _batch(8192, 24576, 6, 8),
    "d3": _batch(8192, 24576, 3, 4),
    "l10": _batch(32768, 40959, 10, 16),
    "l28": _batch(32768, 40959, 28, 32),
}


def meta0():
    return rows.meta(__file__, FILES)


def make_lab(unit, prefix, small=False, batch=None, tokens=8192):
    gen = torch.Generator(device="cuda").manual_seed(1)
    if unit == "prefill":
        b = L.Batch("prefill", gen, prefix=prefix, n=tokens - (8192 - 1024) if small else tokens)
    elif batch:
        ctx, pad = BATCHES[batch]
        if small:                                   # memcheck size: the same grouping, contexts / 16
            ctx = [c // 16 for c in ctx]
        b = L.Batch("decode", gen, contexts=ctx, pad_to=pad)
    else:
        ctx = [c // 16 for c in DECODE_CONTEXTS[:6]] if small else DECODE_CONTEXTS
        b = L.Batch("decode", gen, contexts=ctx)
    return L.Lab(b, nw=2 if small else 8)


def decode_table(args):
    return DECODE_CUT if getattr(args, "batch", None) else DECODE


def capture(lab, layers, cfg, stream, pool):
    gemm, attn, gates = cfg
    lab.reset()
    lab.attn_plan(attn)
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):                 # warm (allocations, lazy init) outside the capture
        lab.forward(layers, gemm, attn, gates)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream, pool=pool):
        lab.forward(layers, gemm, attn, gates)
    torch.cuda.synchronize()
    return g


def timed(g, stream):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        e0.record()
        g.replay()
        e1.record()
    e1.synchronize()
    return e0.elapsed_time(e1)


def pause_trials(lab, g, stream, fwd_ms, n, rng):
    w = lab.words
    lat, gids, skipped = [], [], 0
    for _ in range(n):
        w[:] = 0
        torch.cuda.synchronize()
        ev = torch.cuda.Event()
        t_launch = time.perf_counter()
        with torch.cuda.stream(stream):
            g.replay()
            ev.record()
        t_trig = t_launch + float(rng.uniform(0.02, 0.98)) * fwd_ms / 1e3
        while time.perf_counter() < t_trig:
            pass
        t0 = time.perf_counter_ns()
        w[0] = 1
        while w[1] == 0 and not ev.query():
            pass
        t1 = time.perf_counter_ns()
        word = int(w[1])
        w[0] = 0
        if word == 0:
            skipped += 1
        else:
            lat.append((t1 - t0) / 1e3)
            gids.append(word - 1)
        ev.synchronize()
        torch.cuda.synchronize()
    return dict(pause_us=lat, gate_ids=gids, skipped=skipped)


def q(a, ps=(50, 99, 100)):
    return [float(np.percentile(a, p)) for p in ps] if len(a) else None


def sweep(args):
    m0 = meta0()
    table = PREFILL if args.unit == "prefill" else decode_table(args)
    names = args.configs.split(",") if args.configs else list(table)
    layers = args.layers or (4 if args.unit == "prefill" else 8)
    lab = make_lab(args.unit, args.prefix, batch=args.batch)
    stream = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()
    graphs = {}
    cfgs = {nm: table[nm] for nm in ["none"] + [x for x in names if x != "none"]}
    cfgs["none2"] = table["none"]                   # a second capture of the uncut forward: the A/A control
    for nm, cfg in cfgs.items():
        graphs[nm] = capture(lab, layers, cfg, stream, pool)
        print("captured", nm, flush=True)

    def run(nm):
        return timed(graphs[nm], stream)

    clocks = rows.Clocks()
    clocks.on = True
    t_end = time.time() + args.warm_s                # to the board's steady state under this load
    while time.time() < t_end:
        for nm in graphs:
            run(nm)
    times, ratios = rows.paired_rounds(run, "none", list(graphs), args.rounds, seed=100)
    rng = np.random.default_rng(7)
    pauses = {}
    for nm in graphs:
        if cfgs[nm][2] == "none":
            continue
        fwd = float(np.median(times[nm]))
        pauses[nm] = pause_trials(lab, graphs[nm], stream, fwd, args.trials, rng)
        p = pauses[nm]["pause_us"]
        print(f"{nm:12s} forward {fwd:9.3f} ms  pause median/p99/max {q(p)} µs  skipped {pauses[nm]['skipped']}",
              flush=True)
    # a second block of paired rounds after the pause trials (drift check), merged with the first
    t2, r2 = rows.paired_rounds(run, "none", list(graphs), args.rounds, seed=200)
    for nm in times:
        times[nm] += t2[nm]
    for nm in ratios:
        ratios[nm] += r2[nm]
    clocks.on = False
    out = dict(unit=args.unit, prefix=args.prefix if args.unit == "prefill" else None, batch=args.batch,
               padded_to=lab.b.nseq, tokens=lab.b.M, contexts=lab.b.ctx, layers_per_forward=layers,
               rounds=2 * args.rounds,
               timing="paired rounds (rows.paired_rounds), two blocks: before and after the pause trials",
               warm_s=args.warm_s, trials=args.trials, configs={}, clocks=clocks.summary())
    for nm in graphs:
        t = np.array(times[nm])
        gm, at, gt = cfgs[nm]
        entry = dict(gemm=gm, attn=list(at), gates=gt, fwd_ms=t.tolist(),
                     per_layer_ms_median=float(np.median(t)) / layers, **pauses.get(nm, {}))
        if nm in ratios:
            r = rows.spread(np.array(ratios[nm]) - 1)
            entry.update(overhead=r, ratios=ratios[nm], overhead_median=r["median"],
                         overhead_q25_q75=r["q25_q75"], overhead_min_max=r["min_max"])
            print(f"{nm:14s} per layer {np.median(t) / layers:8.3f} ms  overhead {100 * r['median']:+6.2f}% IQR "
                  f"[{100 * r['q25_q75'][0]:+.2f}, {100 * r['q25_q75'][1]:+.2f}] range [{100 * r['min_max'][0]:+.2f}, "
                  f"{100 * r['min_max'][1]:+.2f}]", flush=True)
        out["configs"][nm] = entry
    out["meta"] = rows.recheck(m0, __file__, FILES)
    json.dump(out, open(args.out, "w"))
    print("wrote", args.out)


def check(args):
    """Every option against the uncut forward from the same inputs: the first layer's attention output; after two
    layers the hidden output, residual and the new tokens' KV in both layers.
    Also the kernel list of one uncut layer (names, grids) for comparison with the engine's (profile_vllm.py)."""
    m0 = meta0()
    res = dict(units={})
    only = set(args.configs.split(",")) if args.configs else None
    units = (("prefill", 24576 if not args.small else 512), ("prefill", 0), ("decode", None))
    if args.batch:                                   # only the decode cut on that padded batch
        units = (("decode", None),)
    for unit, prefix in units:
        table = PREFILL if unit == "prefill" else decode_table(args)
        if only is not None:                         # a subset (with the uncut forward as the reference)
            table = {k: v for k, v in table.items() if k == "none" or k in only}
            if len(table) == 1:
                continue
        lab = make_lab(unit, prefix, small=args.small, batch=args.batch)
        layers = 2
        stream = torch.cuda.Stream()
        outs = {}
        sl = lab.b.slots[lab.b.slots >= 0]            # the real tokens' slots (padding rows have none)
        atts = {}
        paused = {}
        w = lab.words
        rng = np.random.default_rng(13)
        for nm, cfg in table.items():
            # reset, forward and copies on one stream, then a device-wide sync: the stream is non-blocking, so copies
            # taken on the default stream could overlap the next forward
            with torch.cuda.stream(stream):
                lab.reset()
                lab.forward(1, *cfg)
                atts[nm] = lab.att.clone()             # the first layer's attention output
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.cuda.stream(stream):
                lab.reset()
                lab.forward(layers, *cfg)
                new = torch.stack([lab.kv[i][sl // L.BS, :, sl % L.BS, :] for i in range(layers)])
                outs[nm] = (lab.x.clone(), lab.res.clone(), new)
            torch.cuda.synchronize()
            fwd_s = time.perf_counter() - t0
            # paused runs: a request at a random time, parked for 2 ms, released; the output against the unpaused run
            paused[nm] = []
            for _ in range(args.pauses if cfg[2] != "none" else 0):
                with torch.cuda.stream(stream):
                    lab.reset()
                torch.cuda.synchronize()
                w[:] = 0
                ev = torch.cuda.Event()
                with torch.cuda.stream(stream):
                    lab.forward(layers, *cfg)
                    ev.record()
                time.sleep(float(rng.uniform(0, fwd_s)))
                w[0] = 1
                while w[1] == 0 and not ev.query():
                    pass
                gid = int(w[1]) - 1
                time.sleep(0.002)
                w[0] = 0
                ev.synchronize()
                with torch.cuda.stream(stream):
                    new = torch.stack([lab.kv[i][sl // L.BS, :, sl % L.BS, :] for i in range(layers)])
                    same = (torch.equal(lab.x, outs[nm][0]) and torch.equal(lab.res, outs[nm][1])
                            and torch.equal(new, outs[nm][2]))
                torch.cuda.synchronize()
                paused[nm].append(dict(gate_id=gid, identical=bool(same)))
        opts = {}
        n = lab.b.nreal if unit == "decode" else lab.b.M     # compare the real rows (padding rows are garbage)
        outs = {k: (x[:n], r[:n], kv) for k, (x, r, kv) in outs.items()}
        atts = {k: a[:n] for k, a in atts.items()}
        ref = outs["none"]
        for nm, (x, r, kv) in outs.items():
            dx = (x.float() - ref[0].float()).abs()
            rel = float(dx.max() / ref[0].float().abs().max())
            opts[nm] = dict(x_identical=bool(torch.equal(x, ref[0])), x_max_abs_diff=float(dx.max()),
                            x_max_diff_rel_to_max=rel, x_mismatch_frac=float((x != ref[0]).float().mean()),
                            res_identical=bool(torch.equal(r, ref[1])), kv_identical=bool(torch.equal(kv, ref[2])),
                            finite=bool(torch.isfinite(x.float()).all()),
                            att_identical=bool(torch.equal(atts[nm], atts["none"])),
                            att_max_abs_diff=float((atts[nm].float() - atts["none"].float()).abs().max()),
                            att_max_abs=float(atts["none"].float().abs().max()),
                            att_mismatch_frac=float((atts[nm] != atts["none"]).float().mean()),
                            paused_runs=paused[nm])
            print(unit, prefix, nm, opts[nm], flush=True)
        # kernel list of one uncut layer
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
            with torch.cuda.stream(stream):
                lab.forward(1, *(PREFILL if unit == "prefill" else decode_table(args))["layer"])
            torch.cuda.synchronize()
        ks = [dict(name=e.name[:200], us=e.device_time) for e in p.events() if e.device_type.name == "CUDA"]
        res["units"][f"{unit}-{prefix}"] = dict(options=opts, kernels=ks, tokens=lab.b.M, contexts=lab.b.ctx)
        del lab
        torch.cuda.empty_cache()
    res["meta"] = rows.recheck(m0, __file__, FILES)
    json.dump(res, open(args.out, "w"))
    print("wrote", args.out)


def long_plans(args):
    names = ["layer", *GRID, "g4+e8", "i+e8"]
    if (args.launch, args.prefix, args.tokens) == ("graph", 24576, 8192):
        # The other cells are already in the original sweep and the key-range supplement.
        names = [k for k in names if k not in ("layer", "g8+e8+q32", "g8+e8+q32kv4", "i+e8+q32",
                                               "i+e8+q32kv2", "i+e8+q32kv4")]
    if args.configs == "controls":
        if (args.prefix, args.tokens) != (32768, 8184):
            raise ValueError("the supplemental controls are for the short last step")
        # At this shape i = i0. qh64 is an existing negative control (different split counts).
        names = [k for k in PREFILL if k not in {*names, "none", "i0", "i0+e8+q32", "qh64"}]
    elif args.configs:
        names = args.configs.split(",")
    return {k: LONG_PREFILL[k] for k in ["none", *names]}


def long_prefill(args):
    from pathlib import Path
    from pause_host import Park
    import prefill_runs

    if Path(args.out).exists():
        raise FileExistsError(args.out)
    if not os.environ.get("POE_JOB_ID") or torch.cuda.device_count() != 1:
        raise RuntimeError("run via live/job.sh on one GPU")
    if args.cmd == "sweep" and min(args.trials, args.rounds) < 1:
        raise ValueError("use positive rounds and trials")
    files = [*FILES, prefill_runs.__file__, *(Path(__file__).with_name(k) for k in ("pause_host.py", "park.cpp"))]
    m0 = rows.meta(__file__, files)
    cfgs = long_plans(args)
    lab = make_lab("prefill", args.prefix, small=args.small, tokens=args.tokens)
    stream = torch.cuda.Stream()
    park = Park(lab.words)
    torch.cuda.synchronize()
    measure = prefill_runs.check if args.cmd == "check" else prefill_runs.sweep
    result = measure(args, lab, cfgs, stream, park, capture)
    result.update(unit="prefill", launch=args.launch, prefix=args.prefix, tokens=lab.b.M,
                  contexts=lab.b.ctx, meta=rows.recheck(m0, __file__, files))
    with open(args.out, "x") as f:
        json.dump(result, f, allow_nan=False)
    print("wrote", args.out, flush=True)
    if result.get("failed"):
        raise ValueError(f"failed checks: {result['failed']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "sweep"])
    ap.add_argument("out")
    ap.add_argument("--unit", default="prefill")
    ap.add_argument("--prefix", type=int, default=24576)
    ap.add_argument("--configs", default="")
    ap.add_argument("--launch", choices=["graph", "eager", "both"],
                    help="long prefill: check both paths, or sweep one launch mode with native requests")
    ap.add_argument("--tokens", choices=[8184, 8192], type=int, default=8192)
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--warm-s", dest="warm_s", type=float, default=10.0)
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--pauses", type=int, default=3)
    ap.add_argument("--batch", choices=list(BATCHES), help="decode: the live cut on this padded batch")
    args = ap.parse_args()
    with torch.inference_mode():
        if args.launch:
            if args.unit != "prefill" or args.batch or (args.launch == "both") != (args.cmd == "check"):
                ap.error("use --launch both for prefill check and --launch graph or eager for prefill sweep")
            long_prefill(args)
        else:
            if args.tokens != 8192:
                ap.error("--tokens 8184 requires --launch")
            (check if args.cmd == "check" else sweep)(args)
    os._exit(0)
