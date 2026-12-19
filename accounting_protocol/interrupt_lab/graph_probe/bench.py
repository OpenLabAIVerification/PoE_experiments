"""Does CUPTI change CUDA graph entry time? Paired synthetic microbenchmark."""
import argparse
from collections import Counter
import contextlib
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
import rowmeta

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "commit_time"))
import collect

REF = BASE / "results/commit_time/dq2.json"
SEED = 93317


def sizes():
    # One embedding and 64 layers of 14 fixed launches and three per attention group.
    a = json.loads(REF.read_bytes())["activity"]
    return Counter(1 + 64 * 14 + 3 * n for n in a["attention_calls"])


def capture(nodes, large, small, stream):
    entry = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        small.add_(1)
        entry.record(stream)
        # Exactly four bandwidth-intensive operations per layer. The rest are
        # single-element kernels, reproducing the node counts only.
        for i in range(1, nodes):
            (large if (i+1)*256//nodes != i*256//nodes else small).add_(1)
    return graph, entry


def trace_rows(out, samples):
    stats = json.loads((out / "activity.json").read_bytes())
    assert not any(stats[x] for x in ("invalid", "dropped", "status"))
    a = np.fromfile(out / "activity.bin", dtype=collect.DTYPE)
    assert not a["kind"].any() and len(np.unique(a["stream"])) == 1
    a = a[np.argsort(a["start"], kind="stable")]
    # CUPTI sometimes reports overlapping adjacent nodes. Measure uncovered
    # time against all previous work, with signed subtraction.
    gaps = np.maximum(0, a["start"][1:].astype(np.int64)
                      - np.maximum.accumulate(a["end"][:-1].astype(np.int64)))
    i = 0
    for r in samples:
        j = i + r["nodes"] + 1
        assert not a["graph"][i] and a["graph"][i+1:j].all()
        r["trace_entry_ns"] = int(gaps[i])
        r["trace_inside_max_ns"] = int(gaps[i+1:j-1].max())
        i = j
    assert i == len(a) == stats["entries"]
    return stats


def worker(out, traced, index, repeats, mib):
    # Each arm runs in a fresh process. Only the traced arm loads the collector.
    lib = collect.build() if traced else None
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    large = torch.zeros(mib * 2**18, dtype=torch.int32, device="cuda")
    small = torch.zeros(1, dtype=torch.int32, device="cuda")
    marker = torch.zeros_like(small)
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    large.add_(1)
    small.add_(1)
    start.record(stream)
    stop.record(stream)
    stream.synchronize()
    graphs = {n: capture(n, large, small, stream) for n in sorted(sizes())}
    for graph, entry in graphs.values():
        graph.replay()
        stop.record(stream)
        stop.synchronize()
        assert entry.elapsed_time(stop) > 0
    small.zero_()
    large.zero_()
    stream.synchronize()
    order = list(graphs) * repeats
    random.Random(SEED+index).shuffle(order)
    samples = []
    with collect.observe(lib, out) if traced else contextlib.nullcontext():
        for nodes in order:
            graph, entry = graphs[nodes]
            marker.add_(1)
            start.record(stream)
            t = time.perf_counter_ns()
            graph.replay()
            launch = time.perf_counter_ns() - t
            stop.record(stream)
            stop.synchronize()
            samples.append(dict(nodes=nodes, host_ns=launch, entry_ns=round(start.elapsed_time(entry)*1e6),
                                run_ns=round(entry.elapsed_time(stop)*1e6)))
    assert marker.item() == len(order) and small.item() == sum(order) - len(order)*256
    assert (large == len(order)*256).all().item()
    stats = trace_rows(out, samples) if traced else None
    with (out / "result.json").open("x") as f:
        json.dump(dict(stats=stats, traced=traced, samples=samples), f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--mib", type=int, default=128)
    args = parser.parse_args()
    if not __debug__ or not os.getenv("POE_JOB_ID") or args.out.exists():
        raise RuntimeError("run inside live/job.sh, with assertions enabled and a fresh output")
    assert min(args.pairs, args.repeats, args.mib) >= 1
    root = Path(os.environ["POE_SCRATCH"]) / ("graph-probe-" + os.environ["POE_JOB_ID"])
    root.mkdir(mode=0o700)
    files = [collect.CPP, Path(collect.__file__), Path(rowmeta.__file__), REF, BASE / "live/job.sh"]
    meta = rowmeta.meta(__file__, argv=["<OUT>", *sys.argv[2:]], extra_files=files)
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command="python -u "+meta["command"], cupti=version("nvidia-cuda-cupti-cu12"))
    rounds = []
    for index in range(args.pairs):
        pair = []
        for traced in ([True, False] if index % 2 else [False, True]):
            path = root / f"{index}-{int(traced)}"
            path.mkdir()
            subprocess.run([sys.executable, "-u", __file__, "--arm", str(path), str(int(traced)),
                            str(index), str(args.repeats), str(args.mib)], check=True)
            result = json.loads((path / "result.json").read_bytes())
            print("pair", index+1, "tracing", traced, "median entry by size (us)",
                  [round(float(np.median([s["entry_ns"] for s in result["samples"]
                                          if s["nodes"] == n]))/1000, 1) for n in sorted(sizes())], flush=True)
            pair.append(result)
        rounds.append(pair)
    data = dict(meta=rowmeta.recheck(meta, __file__, files), seed=SEED, repeats=args.repeats,
                mib=args.mib, counts=sizes(), rounds=rounds)
    with args.out.open("x") as f:
        print(json.dumps(data, separators=(",", ":"), allow_nan=False), file=f)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:2] == ["--arm"]:
        worker(Path(sys.argv[2]), bool(int(sys.argv[3])), *map(int, sys.argv[4:]))
    else:
        main()
