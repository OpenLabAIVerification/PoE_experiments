"""Long-prefill extensions to bench.py. Same layer, on one stream in both launch modes."""
import time

import numpy as np
import torch

import layer
import rows


def identical(a, b):
    # torch.equal on BF16 would treat +0 and -0 as equal.
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def attention_reference(query, kv, table, heads, lengths):
    """CPU FP64 causal attention at selected queries. All three FA3 descales in this lab are one."""
    assert query.device.type == kv.device.type == table.device.type == "cpu"
    out = []
    for head in heads:
        group = head // (layer.NQ // layer.NKV)
        # Restore logical order from the permuted pool. Discard unused rows of the final block.
        vals = kv[:, group][table.long()].reshape(-1, 2 * layer.D)[:max(lengths)]
        k, v = vals.view(layer.FP8).double().chunk(2, dim=1)
        logits = query[:, head].view(layer.FP8).double() @ k.T * layer.SCALE
        mask = torch.arange(k.size(0)) >= torch.tensor(lengths)[:, None]
        out.append(logits.masked_fill(mask, -torch.inf).softmax(dim=-1) @ v)
    return torch.stack(out, dim=1)


def request(park, launch, stream, delay_us, hold_us):
    start = park.start(delay_us, hold_us)
    try:
        launch()
        enqueued = time.monotonic_ns()
        stream.synchronize()
    finally:
        r = park.finish()
    return dict(gate_id=r["gate_id"], enqueued_us=(enqueued - start) / 1e3,
                trigger_us=(r["request_ns"] - start) / 1e3 if r["request_ns"] else None,
                pause_us=(r["parked_ns"] - r["request_ns"]) / 1e3 if r["parked_ns"] else None,
                cpu_us=r["cpu_ns"] / 1e3,
                held_us=(r["release_ns"] - r["parked_ns"]) / 1e3 if r["parked_ns"] else None)


def check(args, lab, cfgs, stream, park, capture):
    """Check actual graph replay as well as eager. Always use eager uncut for the reference."""
    rng = np.random.default_rng(13)
    blocks, offsets = lab.b.slots // layer.BS, lab.b.slots % layer.BS
    out = {}
    ref = None
    failed = []
    by_attention = {}
    edges = layer.row_edges(lab.b.M, 32)
    sample_rows = sorted({0, edges[1] - 1, edges[1], edges[-2] - 1, edges[-2], lab.b.M - 1})
    heads = [g * (layer.NQ // layer.NKV) + g % (layer.NQ // layer.NKV) for g in range(layer.NKV)]
    lengths = [args.prefix + q + 1 for q in sample_rows]

    def reset():
        lab.reset()
        # A missed store must not inherit the reference bytes from the preceding trial.
        lab.att.fill_(float("nan"))
        for kv in lab.kv[:2]:
            kv[blocks, :, offsets, :] = 255  # FP8 e4m3fn NaN. Leave the prefix untouched.

    def snap():
        kv = torch.stack([x[blocks, :, offsets, :] for x in lab.kv[:2]])
        return (lab.x.clone(), lab.res.clone(), kv)

    for name, cfg in cfgs.items():
        lab.attn_plan(cfg[1])
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            reset()
            lab.forward(1, *cfg)
            att = lab.att.clone()
            if ref is None:
                q = lab.q8.view(torch.uint8).view(-1, layer.NQ, layer.D)[sample_rows].cpu()
                direct = attention_reference(q, lab.kv[0].cpu(), lab.b.block_table[0].cpu(), heads, lengths)
            delta = att[sample_rows].cpu()[:, heads].double() - direct
            reset()
            lab.forward(2, *cfg)
            eager = snap()
            if ref is None:
                ref = (att, *eager)
            att_diff = float((att.float() - ref[0].float()).abs().max())
            x_diff = float((eager[0].float() - ref[1].float()).abs().max())
            exact = {key: identical(got, want) for key, got, want in
                     zip(("attention", "hidden", "residual", "kv"), (att, *eager), ref, strict=True)}
            finite = (all(bool(torch.isfinite(v).all()) for v in (att, *eager[:2]))
                      and not bool(((eager[2] & 127) == 127).any()))
            # Key splits can change rounding, but changing only the GEMM plan must never change bits.
            same_plan = by_attention.setdefault(cfg[1], (att, *eager))
            plan_match = all(identical(a, b) for a, b in zip((att, *eager), same_plan, strict=True))
            stream.synchronize()
        # Include the capture itself in correctness testing. No capture is timed here.
        graph = capture(lab, 2, cfg, stream, None)
        v = dict(identical=exact, att_max_abs_diff=att_diff, hidden_max_abs_diff=x_diff,
                 sample_max_diff=delta.abs().max().item(), sample_rms_diff=delta.square().mean().sqrt().item(),
                 finite=finite, same_attention_plan=plan_match, pauses={})
        if not finite or not plan_match or (not all(exact.values()) and cfg[1][0] != "qkv"):
            failed.append(name)
        with torch.cuda.stream(stream):
            for mode in ("graph", "eager"):
                launch = graph.replay if mode == "graph" else lambda: lab.forward(2, *cfg)
                reset()
                stream.synchronize()
                start = time.monotonic_ns()
                launch()
                stream.synchronize()
                us = (time.monotonic_ns() - start) / 1e3
                same = all(identical(a, b) for a, b in zip(snap(), eager, strict=True))
                v[mode + "_same_as_eager"] = same
                if not same:
                    failed.append(name)
                trials = []
                # Every plan has the layer gate, even the FA3 split-count controls with no extra gates.
                for _ in range(args.pauses if name != "none" else 0):
                    reset()
                    stream.synchronize()
                    r = request(park, launch, stream, us * rng.uniform(.05, .85), 2000)
                    r["identical"] = all(identical(a, b) for a, b in zip(snap(), eager, strict=True))
                    if not r["identical"]:
                        failed.append(name)
                    trials.append(r)
                v["pauses"][mode] = trials
            stream.synchronize()
        del graph
        out[name] = v
        print(name, exact, "max attention diff", att_diff, "identical on replay", v["graph_same_as_eager"],
              "parks", {k: [r["gate_id"] for r in ps] for k, ps in v["pauses"].items()}, flush=True)
    return dict(options=out, failed=sorted(set(failed)), layers=2, hold_us=2000,
                cpu_reference=dict(rows=sample_rows, heads=heads, max_abs=direct.abs().max().item(),
                                   rms=direct.square().mean().sqrt().item()),
                att_max_abs=float(ref[0].abs().max()), hidden_max_abs=float(ref[1].abs().max()))


def sweep(args, lab, cfgs, stream, park, capture):
    """GPU event time includes any gaps. Record launch wall time separately, without a sync between layers."""
    layers = args.layers or 4
    cfgs["none2"] = cfgs["none"]
    pool = torch.cuda.graph_pool_handle()
    graphs = {}
    for name, cfg in cfgs.items():
        if args.launch == "graph":
            graphs[name] = capture(lab, layers, cfg, stream, pool)
        else:
            lab.attn_plan(cfg[1])
            torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                lab.reset()
                lab.forward(layers, *cfg)
                stream.synchronize()
        print("ready", name, flush=True)

    def launch(name):
        if graphs:
            graphs[name].replay()
            return None
        cfg = cfgs[name]
        lab.forward(1, *cfg)
        first = time.monotonic_ns()
        if layers > 1:
            lab.forward(layers - 1, *cfg, start=1)
        return first

    stalls = []

    def monitor(name, phase, start, end):
        if end - start > 500_000_000:
            r = dict(option=name, phase=phase, start_utc_ns=time.time_ns() - (end - start),
                     wall_ms=(end - start) / 1e6)
            stalls.append(r)
            print("slow forward", r, flush=True)

    host = {k: [] for k in cfgs}
    first_layer = {k: [] for k in cfgs}
    e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def timed(name, record=True):
        start = time.monotonic_ns()
        lab.reset()
        stream.synchronize()
        e0.record()
        t0 = time.monotonic_ns()
        first = launch(name)
        t1 = time.monotonic_ns()
        e1.record()
        e1.synchronize()
        monitor(name, "timed" if record else "warm", start, time.monotonic_ns())
        if record:
            host[name].append((t1 - t0) / 1e6)
            if first:
                first_layer[name].append((first - t0) / 1e6)
        return e0.elapsed_time(e1)

    clocks = rows.Clocks()
    clocks.on = True
    with torch.cuda.stream(stream):
        end = time.monotonic() + args.warm_s
        while time.monotonic() < end:
            for name in cfgs:
                timed(name, False)
        times, ratios = rows.paired_rounds(timed, "none", list(cfgs), args.rounds, seed=100)
        rng = np.random.default_rng(7)
        pauses = {}
        # Interleave the plans so clock drift does not favor one in the pause trials.
        # Also show how long the whole-attention controls wait without an attention stop check.
        trials = {n: [] for n in cfgs if n not in ("none", "none2")}
        order = list(trials)
        durations = {n: float(np.median(times[n])) * 1000 for n in trials}
        for i in range(args.trials):
            rng.shuffle(order)
            for name in order:
                utc = time.time_ns()
                t0 = time.monotonic_ns()
                lab.reset()
                stream.synchronize()
                r = request(park, lambda: launch(name), stream, durations[name] * rng.uniform(.02, .98), 2000)
                monitor(name, "pause", t0, time.monotonic_ns())
                r.update(start_utc_ns=utc, trial=i)
                trials[name].append(r)
            if (i + 1) % 32 == 0:
                print("pause rounds", i + 1, "of", args.trials, flush=True)
        for name, samples in trials.items():
            ps = [s for s in samples if s["gate_id"] >= 0]
            vals = [s["pause_us"] for s in ps]
            pauses[name] = dict(pause_us=vals, gate_ids=[s["gate_id"] for s in ps],
                                skipped=len(samples) - len(ps), trigger_us=[s["trigger_us"] for s in ps],
                                cpu_us=[s["cpu_us"] for s in ps],
                                long_parks=[s for s in ps if s["pause_us"] >= 1000 and "+e8+q32" in name],
                                held_us=[s["held_us"] for s in ps], parked_enqueue_us=[s["enqueued_us"] for s in ps])
            if not vals:
                raise RuntimeError(f"No parks observed for {name}")
            print(name, "forward", durations[name] / 1000, "ms, pause median/p99/max µs", np.percentile(vals, [50, 99, 100]),
                  "skipped", pauses[name]["skipped"], flush=True)
        t2, r2 = rows.paired_rounds(timed, "none", list(cfgs), args.rounds, seed=200)
    clocks.on = False
    configs = {}
    for name, (gm, at, gt) in cfgs.items():
        t = times[name] + t2[name]
        c = dict(gemm=gm, attn=list(at), gates=gt, fwd_ms=t, per_layer_ms_median=float(np.median(t)) / layers,
                 enqueue_ms=host[name], first_layer_enqueue_ms=first_layer[name], **pauses.get(name, {}))
        if name != "none":
            rs = ratios[name] + r2[name]
            c.update(ratios=rs, overhead=rows.spread(np.array(rs) - 1))
            print(name, "per layer ms", c["per_layer_ms_median"], "overhead", c["overhead"], flush=True)
        configs[name] = c
    return dict(configs=configs, layers_per_forward=layers, rounds=args.rounds * 2, trials=args.trials,
                warm_s=args.warm_s, hold_us=2000, clocks=clocks.summary(), slow_forwards=stalls, slow_ms=500)
