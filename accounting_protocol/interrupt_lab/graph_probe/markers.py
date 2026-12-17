"""Pair CUDA graph replays using only kernel nodes and two GPU time stamps per replay."""
import argparse
import contextlib
import ctypes as C
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch

import bench
from bench import BASE, REF, SEED, collect, rowmeta, sizes, trace_rows

SOURCE = Path(__file__).with_name("marker.cu")


def build(path):
    so = path / "marker.so"
    subprocess.run(["nvcc", "-arch=sm_90", "-O3", "-lineinfo", "-shared", "-Xcompiler", "-fPIC",
                    str(SOURCE), "-o", str(so)], check=True)
    return so


def worker(path, traced, index, repeats, mib, check=False):
    lib = collect.build() if traced else None
    gpu = C.CDLL(str(path.parent / "marker.so"))
    gpu.mark.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
    gpu.mark.restype = C.c_int
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    order = [33] if check else sorted(sizes()) * repeats
    random.Random(SEED+index).shuffle(order)
    capacity = 2*len(order)
    ticks = torch.zeros(1+capacity, dtype=torch.int64, device="cuda")
    args = ticks.data_ptr(), capacity, stream.cuda_stream

    def mark():
        rc = gpu.mark(*args)
        if rc:
            raise RuntimeError(f"GPU timer launch error {rc}")

    large = torch.zeros(mib * 2**18, dtype=torch.int32, device="cuda")
    small = torch.zeros(1, dtype=torch.int32, device="cuda")
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    mark()
    large.add_(1)
    small.add_(1)
    stop.record(stream)
    stop.synchronize()
    assert ticks[0].item() == 1 and ticks[1].item() > 0
    graphs = {}
    heavy = 8 if check else 256
    for nodes in sorted(set(order)):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            mark()
            for i in range(1, nodes):
                (large if (i+1)*heavy//nodes != i*heavy//nodes else small).add_(1)
        ticks.zero_()
        mark()
        graph.replay()
        stream.synchronize()
        assert ticks[0].item() == 2 and ticks[2].item() > ticks[1].item()
        graphs[nodes] = graph
    ticks.zero_()
    small.zero_()
    large.zero_()
    stream.synchronize()
    samples = []
    with collect.observe(lib, path) if traced else contextlib.nullcontext():
        for nodes in order:
            graph = graphs[nodes]
            start.record(stream)
            mark()
            t = time.perf_counter_ns()
            graph.replay()
            host_ns = time.perf_counter_ns() - t
            stop.record(stream)
            stop.synchronize()
            samples.append(dict(nodes=nodes, host_ns=host_ns, run_ns=round(start.elapsed_time(stop)*1e6)))
    raw = ticks.cpu().numpy()
    assert raw[0] == capacity and (np.diff(raw[1:]) > 0).all()
    assert small.item() == sum(order) - len(order)*(1+heavy)
    assert (large == len(order)*heavy).all().item()
    for r, entry in zip(samples, raw[2::2] - raw[1::2], strict=True):
        r["entry_ns"] = int(entry)
        assert 0 < r["entry_ns"] < r["run_ns"]
    stats = trace_rows(path, samples) if traced else None
    with (path / "result.json").open("x") as f:
        json.dump(dict(stats=stats, traced=traced, samples=samples), f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--pairs", type=int, default=5)
    p.add_argument("--repeats", type=int, default=16)
    p.add_argument("--mib", type=int, default=128)
    args = p.parse_args()
    if not __debug__ or not os.getenv("POE_JOB_ID") or args.out.exists():
        raise RuntimeError("run inside live/job.sh, with assertions enabled and a fresh output")
    assert min(args.pairs, args.repeats, args.mib) >= 1
    root = Path(os.environ["POE_SCRATCH"]) / ("graph-probe-" + os.environ["POE_JOB_ID"])
    root.mkdir(mode=0o700)
    files = [SOURCE, Path(bench.__file__), collect.CPP, Path(collect.__file__), Path(rowmeta.__file__),
             REF, BASE / "live/job.sh"]
    meta = rowmeta.meta(__file__, argv=["<OUT>", *sys.argv[2:]], extra_files=files)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if args.check else ""
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command=prefix+"python -u "+meta["command"], cupti=version("nvidia-cuda-cupti-cu12"),
                nvcc=subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1])
    build(root)
    rounds = []
    for i in range(1 if args.check else args.pairs):
        pair = []
        flags = [False] if args.check else ([True, False] if i%2 else [False, True])
        for traced in flags:
            path = root / f"{i}-{int(traced)}"
            path.mkdir()
            if args.check:
                worker(path, False, i, 1, 1, True)
            else:
                subprocess.run([sys.executable, "-u", __file__, "--arm", str(path), str(int(traced)),
                                str(i), str(args.repeats), str(args.mib)], check=True)
            result = json.loads((path / "result.json").read_bytes())
            print("pair", i+1, "tracing", traced, "median entry by size (us)",
                  [round(float(np.median([s["entry_ns"] for s in result["samples"]
                                          if s["nodes"] == n]))/1000, 1)
                   for n in sorted({s["nodes"] for s in result["samples"]})], flush=True)
            pair.append(result)
        rounds.append(pair)
    data = dict(meta=rowmeta.recheck(meta, __file__, files), seed=SEED, repeats=1 if args.check else args.repeats,
                mib=1 if args.check else args.mib, counts=sizes(), rounds=rounds, check=args.check, timer="globaltimer")
    with args.out.open("x") as f:
        print(json.dumps(data, separators=(",", ":"), allow_nan=False), file=f)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:2] == ["--arm"]:
        worker(Path(sys.argv[2]), bool(int(sys.argv[3])), *map(int, sys.argv[4:]))
    else:
        main()
