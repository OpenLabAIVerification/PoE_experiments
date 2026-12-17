"""One layer's attention only, all query chunks, one shared permuted FP8 cache.

One park can occur anywhere in the graph. Use the resident gate here so
every chunk can run or stop without knowing the requested chunk up front.
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import bench
import build
from op import HERE, Call, Inputs, fingerprint, require
import b3k
import layer
import one_wave
import p2
from prefill_runs import identical, request
import rows
import schedule


def files():
    return bench.files() + [HERE / "bench.py", HERE / "schedule.py", HERE / "one_wave.py"]


class Attention:
    def __init__(self, ext, probe, shape, seed):
        self.p = probe
        k, q, pieces = shape
        self.x = x = Inputs(k, q, seed)
        self.edges = edges = layer.row_edges(q, pieces)
        require(len(edges) == pieces + 1 and edges[0] == 0 and edges[-1] == q, "query edges")
        self.c = layer.Lab._fa_call(x, 0, q, None, 0, lambda: k, True, 1)
        self.out = torch.empty_like(x.q8, dtype=torch.bfloat16)
        self.ref = torch.full_like(self.out, float("nan"))
        self.ref_lse = layer.Lab._fa(x, self.c, x.k, x.v, self.ref, lse=True)[1]
        require(bool(torch.isfinite(self.ref).all()) and bool(torch.isfinite(self.ref_lse).all()), "bad reference")
        self.calls = []
        for a, b in zip(edges, edges[1:]):
            c = Call(ext, k - q + b, b - a, probe.flag, seed, shared=x)
            require(c.kv.data_ptr() == x.kv.data_ptr() and c.c["bt"].data_ptr() == x.b.block_table.data_ptr(),
                    "a chunk is using a different cache")
            require(identical(c.ref, self.ref[a:b]) and identical(c.ref_lse, self.ref_lse[:, a:b].contiguous()),
                    "stock chunk differs from uncut")
            self.calls.append(c)

    def inputs(self):
        return {key: fingerprint(t) for key, t in (("q", self.x.q8), ("kv", self.x.kv),
                                                     ("table", self.x.b.block_table))}

    def prepare(self, span):
        if span.name in ("uncut", "bare_uncut"):
            self.out.fill_(float("nan"))
            span.lses[0].fill_(float("nan"))
        else:
            for c, lse in zip(self.calls, span.lses, strict=True):
                c.poison(lse)
        self.p.lo.synchronize()

    def check(self, span, gate=None):
        out = self.out if span.name in ("uncut", "bare_uncut") else torch.cat([c.out for c in self.calls])
        require(identical(out, self.ref), "final output differs from uncut vLLM")
        require(identical(torch.cat(span.lses, dim=1), self.ref_lse), "final LSE differs from uncut vLLM")
        if not span.interval:
            return dict(exact=True)
        words = torch.stack([c.work for c in self.calls]).cpu().tolist()
        seen = []
        stopped = []
        for i, (c, w) in enumerate(zip(self.calls, words, strict=True)):
            r = c.read(span.interval, w)
            if r["relay"]:
                seen.append(i)
            if r["aborted"]:
                require(r["relay"] and i == gate, "interrupted outside the parked call")
                stopped.append(r)
        require(len(seen) <= 1 and (not seen or seen[0] == gate), "unexpected relay")
        return dict(exact=True, relay_at=seen[0] if seen else None, interrupted=stopped[0] if stopped else None)

    def capture(self, name, device, variants):
        p = self.p
        alternate = variants.get(name.removeprefix("plain_").removeprefix("bare_"))
        step = int(name[4:]) if bench.is_step(name) else int(name in variants)
        span = SimpleNamespace(unsafe=False, kv=False, name=name, interval=step)

        def gate(i):
            if name.startswith("bare_"):
                require(not device, "no ungated challenge")
                return
            if device:
                p.emit(p2.GATE, i)
            else:
                b3k.ext().gate(p.flag.data_ptr(), i)

        def launch():
            span.lses = []
            if device:
                p.emit(p2.BEGIN, 1000)
            if name in ("uncut", "bare_uncut"):
                span.lses.append(layer.Lab._fa(self.x, self.c, self.x.k, self.x.v, self.out, lse=True)[1])
                gate(0)
            else:
                for i, c in enumerate(self.calls):
                    if name == "vllm":
                        span.lses.append(c.stock())
                    else:
                        if alternate is None:
                            c.private(1, span.interval)
                        else:
                            alternate.launch(c.ptr, p.lo.cuda_stream, c.queries, c.keys, c.k.size(0),
                                             1 if span.interval else -1, 1, 0)
                        span.lses.append(c.lse)
                    gate(i)
                    if span.interval:
                        # The standalone schedule uses the base persistent resume.
                        # One-wave kernels have their own optimized resume.
                        if alternate is None:
                            c.private(2)
                        else:
                            alternate.launch(c.ptr, p.lo.cuda_stream, c.queries, c.keys, c.k.size(0), 2, 1, 0)
            if device:
                p.emit(p2.LAST, 2000)

        p.reset(p2.DRY)
        span.graph = p2.capture(p.lo, launch)
        self.prepare(span)
        span.graph.replay()
        self.check(span)
        return span


def measure(ext, variants, probe, park, shape, plan, rng, clocks):
    keys, queries, pieces = shape
    print("uncut vs all chunks", keys, queries, pieces, flush=True)
    layer_op = Attention(ext, probe, shape, plan["seed"] + keys)
    before = layer_op.inputs()
    record = dict(keys=keys, queries=queries, edges=layer_op.edges, input_sha256=before,
                  head_groups=[c.head_group for c in layer_op.calls], stock_chunks_exact=True,
                  steps=[sum(c.totals) for c in layer_op.calls],
                  ref_sha256=dict(o=fingerprint(layer_op.ref), lse=fingerprint(layer_op.ref_lse)))
    names = plan["variants"]
    # Give the modified schedules the same gate with no relay or replay
    # for direct attribution of the uninterrupted overhead.
    dry_names = ["uncut", *names, *["plain_" + n for n in variants]]
    if "direct" in plan:
        dry_names.extend(["bare_uncut", "bare_stagger"])
    host = {n: layer_op.capture(n, False, variants) for n in dry_names}
    device = {n: layer_op.capture(n, True, variants) for n in names}
    single = bench.clock_graph(probe.lo, 1)
    for span in host.values():
        single(span)
    bench.warm(single, host, plan["warm_s"])
    if clocks:
        clocks.on = True
    times, ratios = rows.paired_rounds(lambda n: single(host[n]), "vllm", list(host), plan["rounds"], plan["seed"])
    if "direct" in plan:
        # Time the short-listed choices against the fastest ungated control
        # directly as well as against chunked stock. No ratio of medians.
        direct = plan["direct"]
        t, r = rows.paired_rounds(lambda n: single(host[n]), direct[0], direct, plan["rounds"], plan["seed"])
        record["direct"] = dict(times_us=t, ratios=r)
        print("direct %", {n: round(float(np.median(v))*100-100, 2) for n, v in r.items()}, flush=True)
    if clocks:
        clocks.on = False
    record.update(times_us=times, ratios=ratios)
    print("dry ms", {n: round(float(np.median(v))*1e-3, 3) for n, v in times.items()}, flush=True)
    for span in host.values():
        layer_op.prepare(span)
        span.graph.replay()
        layer_op.check(span)

    dry = {n: [] for n in names}
    for _ in range(plan["calibration"]):
        for n in rng.permutation(names).tolist():
            dry[n].append(probe.run(p2.SHADOW, span=device[n]))
    record.update(shadow_ns=dry)
    lengths = {n: float(np.median(t)) for n, t in dry.items()}
    resident = []
    native = []
    lanes = probe.cfg["lanes"]
    if clocks:
        clocks.on = True
    # Sample the full span, including the first and last query chunks.
    # A late trigger is recorded even if it missed the final gate.
    offsets = (rng.permutation(plan["pauses"]) + .5) / plan["pauses"]
    for i, fraction in enumerate(offsets.tolist()):
        # Match the fraction of each variant's span. Hold the requested
        # delay fixed across p2 block sizes and the host trial.
        order = [(v, t) for t in plan["threads"] for v in ("idle", "park_only", *names)]
        order += [(v, None) for v in names]
        for idx in rng.permutation(len(order)):
            v, threads = order[idx]
            gpu = threads is not None
            r = dict(name=v, pair=i, fraction=fraction)
            if v == "idle":
                r.update(probe.run(p2.IDLE, lanes, threads=threads))
            elif v == "park_only":
                r.update(probe.idle_park(threads=threads))
            else:
                span = (device if gpu else host)[v]
                layer_op.prepare(span)
                delay_ns = int(fraction * lengths[v])
                if gpu:
                    r.update(probe.run(p2.WAIT, lanes, span=span, delay=delay_ns, threads=threads), delay_ns=delay_ns)
                    gate = r["gate"] if r["park_ns"] is not None else -1
                else:
                    # Clear any late request after a preceding high graph.
                    # Both streams synchronized before we enter this trial.
                    probe.flag.zero_()
                    r.update(request(park, span.graph.replay, probe.lo, delay_ns / 1000, plan["hold_us"]),
                             delay_us=delay_ns / 1000)
                    gate = r["gate_id"]
                require(-1 <= gate < pieces or (gpu and gate == 2000), "invalid park")
                r.update(layer_op.check(span, gate))
            (resident if gpu else native).append(r)
    if clocks:
        clocks.on = False
    require(before == layer_op.inputs(), "attention modified its inputs")
    record.update(inputs_exact=True, native=native, p2=resident)
    print("host parks", sum(t["gate_id"] >= 0 for t in native), "of", len(native),
          "full replies", len(resident), flush=True)
    return record


def configuration(small):
    shapes = [(2040, 760, 3)] if small else [(32768, 8192, 32), (40960, 8192, 32), (40952, 8184, 32)]
    return dict(small=small, shapes=shapes, seed=bench.SEED + 7, threads=[512, 256],
                variants=["vllm", "step1", "step4"],
                rounds=1 if small else 31, pauses=1 if small else 192, calibration=1 if small else 7,
                warm_s=0 if small else .75, hold_us=bench.HOLD_US)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--small", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--schedule", action="store_true", help="repeat with PV-first schedules")
    group.add_argument("--wave", action="store_true", help="validate independent and staggered single waves")
    args = parser.parse_args()
    require(bool(os.getenv("POE_JOB_ID")), "run through live/job.sh")
    require(not args.out.exists(), "use a fresh output")
    from vllm import _custom_ops  # noqa: F401
    meta = rows.meta(__file__, files())
    plan = configuration(args.small)
    if args.schedule:
        plan.update(threads=[256], modes=["pv_first", "both"], variants=["vllm", "step1", "pv_first", "both"])
    elif args.wave:
        plan.update(seed=bench.SEED + 29, threads=[256], modes=["both", "combined", "stagger"],
                    variants=["vllm", "step1", "both", "combined", "stagger"],
                    direct=["bare_stagger", "plain_stagger", "bare_uncut", "both", "combined", "stagger"],
                    pauses=1 if args.small else 384)
    result = dict(plan=plan, cases=[], complete=False)
    try:
        ext, p, park = bench.setup(meta, args.small)
        result.update(challenge=p.cfg, attributes=p.attrs)
        variants = {}
        if "modes" in plan:
            meta["schedules"] = {}
            for mode in plan["modes"]:
                if mode in one_wave.MODES:
                    variants[mode], meta["schedules"][mode] = one_wave.compile_one(mode)
                else:
                    custom, meta["schedules"][mode] = schedule.compile_one(mode)
                    variants[mode] = schedule.Variant(ext, custom)
        clocks = None if args.small else rows.Clocks(every=.05)
        rng = np.random.default_rng(plan["seed"])
        with torch.cuda.stream(p.lo):
            for shape in plan["shapes"]:
                result["cases"].append(measure(ext, variants, p, park, shape, plan, rng, clocks))
            p.lo.synchronize()
        path = build.tree()
        require(meta["build"] == build.info(build.sources(path)), "generated files changed")
        for mode in variants:
            module = one_wave if mode in one_wave.MODES else schedule
            require(meta["schedules"][mode] == build.info(module.sources(path, mode)), "schedule changed")
        require(meta["p2_sha256"] == p2.digest(), "p2 changed")
        result.update(complete=True, clocks=clocks.summary() if clocks else None)
    except Exception as e:
        result["exception_type"] = type(e).__name__
        raise
    finally:
        result["meta"] = rows.recheck(meta, __file__, files())
        with args.out.open("x") as f:
            json.dump(result, f, allow_nan=False)
        print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
