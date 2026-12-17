"""One fresh CUDA process per graph, including device allocations outside PyTorch."""
import argparse
import gc
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch

import bench
from bench import HERE, Problem, identical, require, rows
import memory
from memory import Attention, one_wave


def files():
    return [HERE / "memory.py", *memory.files()]


class Four:
    names = ("stock4", "co4")

    def __init__(self, x, name):
        self.x, self.name = x, name
        self.mode = "vllm" if name == "stock4" else "co_step"
        work = None if name == "stock4" else torch.zeros(512, device="cuda", dtype=torch.int32)
        for g in x:
            require(g.progress is None, "previous buffer held")
            g.progress = work
        self.sizes = dict(progress=0 if work is None else memory.payload([work]), planner=0, lse=0)

    def launch(self):
        for g in self.x:
            g.launch(self.mode)

    def poison(self):
        for g in self.x:
            g.poison()

    def check(self):
        for g in self.x:
            require(identical(g.out, g.ref), "GEMM output differs from stock")

    def close(self):
        for g in self.x:
            g.progress = None


def run(plan, meta, result):
    small, name = plan["small"], plan["name"]
    ext, meta["attention"] = one_wave.compile_one("combined")
    with patch.dict(os.environ, POE_SCRATCH=str(bench.scratch())):
        bench.setup(meta)
    meta["allocator"] = torch.cuda.memory.get_allocator_backend()
    stream = torch.cuda.Stream()
    ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
    with torch.cuda.stream(stream):
        if name in Four.names:
            cls = Four
            x = [Problem(shape, ctl, stream, plan["seed"]+i) for i, shape in enumerate(plan["shapes"])]
            result["ref_sha256"] = [bench.digest(g.ref) for g in x]
        else:
            cls = Attention
            x = memory.attention_input(ctl, ext, plan["shapes"][0], plan["seed"])
            result["ref_sha256"] = [bench.digest(x.ref), bench.digest(x.ref_lse)]
        # Load the same modules eagerly in each condition. No earlier CUDA graph.
        for variant in cls.names:
            memory.warm(cls, x, variant)
        for r in range(plan["rounds"]):
            trial = memory.memory(cls, x, name, plan["copies"])
            gc.collect()
            torch.cuda.empty_cache()
            trial["released"] = memory.snapshot()
            result["records"].append(trial)
            change = lambda k: (trial["replay"][k] - trial["base"][k]) / (2**20)
            print(name, r, "device MiB", change("used"), "reserved MiB", change("reserved"), flush=True)
        if not small:
            # One profiler per process, after the footprint runs. Both sentinel gates
            # are excluded from the measured graphs and delimit the resource trace.
            op = cls(x, name)
            def marked():
                bench.b3k.ext().gate(ctl.data_ptr(), 999)
                op.launch()
                bench.b3k.ext().gate(ctl.data_ptr(), 999)
            op.poison()
            result["profile"] = memory.profile(marked)
            op.check()
            op.close()
    stream.synchronize()
    require(meta["generated_sha256"] == bench.sources(), "generated GEMM sources changed")
    require(meta["attention"] == memory.build.info(one_wave.sources(memory.build.tree(), "combined")),
            "generated attention sources changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--name", choices=Four.names+Attention.names, required=True)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    require(bool(os.getenv("POE_JOB_ID")) and not args.out.exists(), "use live/job.sh and a fresh output")
    from vllm import _custom_ops  # noqa: F401
    meta = rows.meta(__file__, files())
    if args.name in Four.names:
        shapes = bench.shapes(True) * 2 if args.small else bench.shapes(False)[:4]
    else:
        shapes = [(2040, 760, 3) if args.small else (40960, 8192, 32)]
    plan = dict(small=args.small, name=args.name, copies=2 if args.small else 64,
                rounds=1 if args.small else 2, seed=bench.SEED, shapes=shapes)
    result = dict(plan=plan, records=[], complete=False)
    try:
        run(plan, meta, result)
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
