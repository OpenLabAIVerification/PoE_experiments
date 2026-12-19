"""Incremental GPU footprint of interruptible prefill graphs on warmed modules."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import torch

import bench
from bench import HERE, Problem, b3k, identical, layer, require, rows

FA = HERE.parent / "fa3_stop"
sys.path.insert(0, str(FA))
import build
import one_wave
from op import Inputs, progress, tile_ids, tile_steps


def files():
    return [HERE / "bench.py", *bench.files(),
            *[FA / f for f in ("one_wave.py", "schedule.py", "build.py", "op.py", "launch.cu", "stop.cuh")]]


def snapshot():
    torch.cuda.synchronize()
    stats = torch.cuda.memory_stats()
    free, total = torch.cuda.mem_get_info()
    return dict(allocated=stats["allocated_bytes.all.current"], requested=stats["requested_bytes.all.current"],
                reserved=stats["reserved_bytes.all.current"], used=total - free,
                peak_allocated=stats["allocated_bytes.all.peak"], peak_reserved=stats["reserved_bytes.all.peak"])


def payload(ts):
    return sum(t.numel() * t.element_size() for t in ts)


def profile(launch):
    # Keep only launch resources, excluding process/thread identifiers and full C++ symbols.
    torch.cuda.synchronize()
    with tempfile.TemporaryDirectory(dir=bench.scratch()) as root:
        path = str(Path(root) / "trace.json")
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            launch()
            torch.cuda.synchronize()
        prof.export_chrome_trace(path)
        events = json.loads(Path(path).read_text())["traceEvents"]
    kernels = []
    for e in sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"]):
        a = e["args"]
        kernels.append(dict(symbol_sha256=hashlib.sha256(e["name"].encode()).hexdigest(),
                            grid=a.get("grid"), block=a.get("block"), regs=a.get("registers per thread"),
                            smem=a.get("shared memory")))
    return dict(kernels=kernels, memsets=sum(e.get("cat") == "gpu_memset" for e in events))


class Gemm:
    names = ("vllm", "pp_tile", "co_tile", "pp_step", "co_step")

    def __init__(self, x, name):
        self.x, self.name = x, name
        require(x.progress is None, "leaked progress buffer")
        words = 0 if name == "vllm" else (512 if name.endswith("step") else 256)
        if words:
            x.progress = torch.zeros(words, dtype=torch.int32, device="cuda")
        self.sizes = dict(progress=words*4, lse=0, planner=0)

    def launch(self):
        self.x.launch(self.name)

    def poison(self):
        self.x.poison()

    def check(self):
        require(identical(self.x.out, self.x.ref), "bad GEMM output")

    def close(self):
        self.x.progress = None


class Attention:
    names = ("uncut", "stock_chunks", "stop", "reuse")

    def __init__(self, x, name):
        self.x, self.name = x, name
        self.private = name in ("stop", "reuse")
        self.stream = torch.cuda.current_stream().cuda_stream
        self.chunks, self.lses, self.work, self.ptrs = [], [], [], []
        pieces = 1 if name == "uncut" else x.pieces
        edges = layer.row_edges(x.queries, pieces)
        planner = []
        for i, (a, b) in enumerate(zip(edges, edges[1:])):
            keys = x.keys - x.queries + b
            c = layer.Lab._fa_call(x, a, b, None, 0, lambda: keys, True, 1)
            c["bt"] = c["bt"][:, :(keys + 15)//16]
            require(c["bt"].data_ptr() == x.b.block_table.data_ptr(), "different block table")
            planner.extend([c["cu"], c["seqused"], c["md"]])
            self.chunks.append((a, b, keys, c))
            if self.private:
                require(9 <= b-a <= 256 and c["md"].numel() == 9, "unsupported one-wave call")
                self.lses.append(torch.empty(layer.NQ, b-a, device="cuda", dtype=torch.float32))
                if i == 0 or name != "reuse":
                    self.work.append(torch.empty(x.ext.words, device="cuda", dtype=torch.int32))
                self.ptrs.append([t.data_ptr() for t in
                                  (x.q8[a:b], x.k, x.v, x.out[a:b], self.lses[-1], x.desc, c["cu"],
                                   c["seqused"], c["bt"], c["md"], x.ctl, self.work[-1])])
        require(len(self.chunks) == pieces, "unexpected chunk count")
        self.sizes = dict(progress=payload(self.work), lse=payload([x.ref_lse]), planner=payload(planner))

    def launch(self, force=0, plain=False):
        x = self.x
        if not self.private:
            self.lses.clear()
        for i, (a, b, keys, c) in enumerate(self.chunks):
            if self.private:
                x.ext.launch(self.ptrs[i], self.stream, b-a, keys, x.k.size(0), -1 if plain else 1, 1, force)
            else:
                self.lses.append(layer.Lab._fa(x, c, x.k, x.v, x.out[a:b], lse=True)[1])
            if self.name != "uncut" and not plain:
                b3k.ext().gate(x.ctl.data_ptr(), i)
            if self.private and not plain:
                x.ext.launch(self.ptrs[i], self.stream, b-a, keys, x.k.size(0), 2, 1, 0)

    def poison(self):
        self.x.out.fill_(float("nan"))
        for t in self.lses:
            t.fill_(float("nan"))
        for t in self.work:
            t.fill_(-(2**31))

    def check(self, force=False, plain=False):
        require(identical(self.x.out, self.x.ref), "attention differs from stock")
        require(identical(torch.cat(self.lses, dim=1), self.x.ref_lse), "LSE differs from stock")
        if self.private and not plain:
            for t, (a, b, k, c) in zip(self.work, self.chunks[-len(self.work):], strict=True):
                # When reusing a buffer, the ragged last chunk can leave older counters beyond its end.
                # Progress words are in launch order, causal costs are in head-major order.
                logical = tile_steps(k, b-a)
                totals = [logical[j] for j in tile_ids(b-a, c["md"][4].item())]
                words = t.cpu().tolist()
                if self.name == "reuse":
                    words[len(totals):128] = [-(2**31)] * (128-len(totals))
                p = progress(words, totals, 1)
                require(bool(p["aborted"]) == force and not p["relay"], "unexpected FA3 stop")

    def close(self):
        pass


def warm(cls, x, name):
    op = cls(x, name)
    op.poison()
    op.launch()
    op.check()
    if cls is Attention and op.private:
        op.poison()
        op.launch(force=1)
        op.check(force=True)
    op.close()


def resources(cls, x, name):
    op = cls(x, name)
    op.poison()
    result = {name: profile(op.launch)}
    op.check()
    if cls is Attention and name == "stop":
        op.poison()
        op.launch(plain=True)
        op.check(plain=True)
        op.poison()
        result["plain"] = profile(lambda: op.launch(plain=True))
        op.check(plain=True)
    if cls is Gemm and name.endswith("_step"):
        label = name[:2] + "_plain"
        op.poison()
        x.launch(label)
        op.check()
        op.poison()
        result[label] = profile(lambda: x.launch(label))
        op.check()
    op.close()
    return result


def memory(cls, x, name, copies):
    # All reusable inputs, the fixed output and validation reference are already live.
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = snapshot()
    op = cls(x, name)
    prepared = snapshot()
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    for _ in range(copies):
        op.launch()
    graph.capture_end()
    op.poison()
    graph.replay()
    captured = snapshot()
    op.check()
    op.poison()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    resident = snapshot()
    graph.replay()
    replay = snapshot()
    op.check()
    graph.reset()
    op.close()
    return dict(name=name, copies=copies, payload=op.sizes, base=base, prepared=prepared, captured=captured,
                resident=resident, replay=replay, exact=True)


def attention_input(ctl, ext, shape, seed):
    k, q, pieces = shape
    x = Inputs(k, q, seed)
    x.keys, x.queries, x.pieces = shape
    x.ctl, x.ext = ctl, ext
    x.out = torch.empty_like(x.q8, dtype=torch.bfloat16)
    x.ref = torch.full_like(x.out, float("nan"))
    c = layer.Lab._fa_call(x, 0, q, None, 0, lambda: k, True, 1)
    x.ref_lse = layer.Lab._fa(x, c, x.k, x.v, x.ref, lse=True)[1]
    require(bool(torch.isfinite(x.ref).all()) and bool(torch.isfinite(x.ref_lse).all()), "bad reference")
    return x


def measure(cls, x, plan):
    def inputs():
        if cls is Gemm:
            return x.inputs()
        return {key: bench.digest(t) for key, t in (("q", x.q8), ("kv", x.kv), ("table", x.b.block_table))}

    before = inputs()
    for name in cls.names:
        warm(cls, x, name)
    cases = []
    for copies in plan["copies"]:
        print(cls.__name__, "copies", copies, flush=True)
        for r in range(plan["rounds"]):
            for name in (cls.names if r % 2 == 0 else cls.names[::-1]):
                cases.append(memory(cls, x, name, copies))
    traces = {}
    if not plan["small"]:
        for name in cls.names:
            traces.update(resources(cls, x, name))
    require(inputs() == before, "inputs changed")
    return dict(ref_sha256=bench.digest(x.ref), input_sha256=before, inputs_exact=True, records=cases,
                resources=traces, forced_exact=["stop", "reuse"] if cls is Attention else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    require(bool(os.getenv("POE_JOB_ID")) and not args.out.exists(), "use live/job.sh and a fresh output")
    from vllm import _custom_ops  # noqa: F401
    meta = rows.meta(__file__, files())
    plan = dict(small=args.small, seed=bench.SEED, copies=[1] if args.small else [1, 64],
                rounds=1 if args.small else 2, attention=(2040, 760, 3) if args.small else (40960, 8192, 32),
                gemm=[bench.shapes(True)[1]] if args.small else bench.shapes(False)[2:4])
    result = dict(plan=plan, cases={}, complete=False)
    try:
        # Use the same FA3 extension cache as the latency study. Keep the GEMM builds separate.
        ext, meta["attention"] = one_wave.compile_one("combined")
        with patch.dict(os.environ, POE_SCRATCH=str(bench.scratch())):
            bench.setup(meta)
        meta["allocator"] = torch.cuda.memory.get_allocator_backend()
        ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
        plan.update(host_control_bytes=payload([ctl]), attention_words=ext.words)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for i, shape in enumerate(plan["gemm"]):
                print("GEMM", *shape, flush=True)
                seed = plan["seed"] + (i if args.small else i+2)
                result["cases"][shape[0]] = measure(Gemm, Problem(shape, ctl, stream, seed), plan)
            print("FA3", *plan["attention"], flush=True)
            result["cases"]["attention"] = measure(Attention, attention_input(ctl, ext, plan["attention"],
                                                                             plan["seed"]), plan)
        stream.synchronize()
        require(meta["generated_sha256"] == bench.sources(), "generated GEMM sources changed")
        require(meta["attention"] == build.info(one_wave.sources(build.tree(), "combined")), "FA3 sources changed")
        result["complete"] = True
    except Exception as e:
        result["exception_type"] = type(e).__name__
        raise
    finally:
        result["meta"] = rows.recheck(meta, __file__, files())
        with args.out.open("x") as f:
            json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
