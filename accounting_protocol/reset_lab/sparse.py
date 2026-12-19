"""Sparse extraction on recorded occupancy masks. Timed unit is one CUDA batch."""
import argparse
import hashlib
import random
import statistics
import subprocess
import zlib

import numpy as np
import torch

from filler import HERE, METHODS, SLOTS, Reset
from patterns import PATTERNS, cases
from record import Sampler, begin
from traces import STUDY

SAMPLE = 16 << 20
EVICT = 128 << 20


def compress(pool):
    """Fixed sample, once per setup. Check both physical and slot-major orders."""
    physical = pool.reshape(-1)[:SAMPLE].cpu().numpy().tobytes()
    logical = pool[:, :SAMPLE//(64*2048)].transpose(0, 1).contiguous().cpu().numpy().tobytes()
    results = {}
    for fmt, data in [("physical", physical), ("slot", logical)]:
        lines = np.frombuffer(data, dtype="V128")
        zstd = subprocess.check_output(["zstd", "-q", "-3", "-c"], input=data)
        results[fmt] = dict(sample=len(data), sha256=hashlib.sha256(data).hexdigest(),
                            zlib6=len(zlib.compress(data, 6)), zstd3=len(zstd),
                            duplicates=len(lines)-len(np.unique(lines)))
    return results


def batches(method, key, pool, jobs, evict, order, verify, reps):
    r = Reset(pool, method, key)
    saved = r.checkpoints()
    r.setup(saved)
    torch.cuda.synchronize()
    stats = compress(pool) if verify else None
    operations = {"resident": (3, pool), "seed": (1, None)}
    if saved is not None:
        operations["saved"] = (2, saved)
    names = list(operations)
    output = pool.new_empty((max(ids.numel() for _, ids in jobs), 128))
    if verify:
        for info, ids in jobs:
            # Independent PyTorch gather at full physical addresses, on every line.
            want = pool.view(-1, 128).index_select(0, ids)
            for name in names:
                op, ref = operations[name]
                output.zero_()
                r.launch(op, ids, output, ref)
                if not torch.equal(output[:len(ids)], want):
                    raise ValueError(f"{name} mismatch in {method} {info}")
    for op, ref in operations.values():
        r.launch(op, max((ids for _, ids in jobs), key=len), output, ref)
    torch.cuda.synchronize()
    measurements = []
    # Precreate both timestamps so CUDA can queue them behind the cache sweep.
    pair = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for event in pair:
        event.record()
    torch.cuda.synchronize()
    for pos in order:
        info, ids = jobs[pos]
        observations = {name: [] for name in names}
        for rep in range(reps):
            for i in range(len(names)):
                name = names[(i + rep + pos) % len(names)]
                op, ref = operations[name]
                # Touch a working set larger than L2 before each random lookup.
                # Time only the kernel, with identical device indices and output.
                evict.add_(1)
                pair[0].record()
                r.launch(op, ids, output, ref)
                pair[1].record()
                pair[1].synchronize()
                observations[name].append(pair[0].elapsed_time(pair[1])*1000)
        measurements.append(dict(case=pos, us=observations))
    return stats, measurements


def main(rounds, reps):
    key, finish = begin(__file__, [HERE / "patterns.py", PATTERNS, STUDY / "src/chal.py"])
    geometry, inputs = cases()
    jobs = [(info, torch.from_numpy(ids).cuda()) for info, ids in inputs]
    pool = torch.empty((64, SLOTS, 2048), dtype=torch.uint8, device="cuda")
    evict = pool.new_zeros(EVICT)
    randomizer = random.Random(227)
    samples, raw = {}, []
    methods = list(METHODS)
    sampler = Sampler()
    for i in range(rounds):
        names = methods[i % len(methods):] + methods[:i % len(methods)]
        order = list(range(len(jobs)))
        randomizer.shuffle(order)
        for k in (names if i % 2 == 0 else names[::-1]):
            with sampler:
                stats, rows = batches(k, key[k], pool, jobs, evict, order, i == 0, reps)
            if stats:
                samples[k] = stats
            raw.append(dict(round=i, method=k, rows=rows, clocks=sampler.summary()))
            for role in ["prefill", "decode"]:
                group = [r["us"] for r in rows if jobs[r["case"]][0]["role"] == role
                         and jobs[r["case"]][0]["pct"] == 100]
                print(i, k, role, {name: round(statistics.median(x for g in group for x in g[name]), 2)
                                   for name in group[0]}, flush=True)
    finish(pool_bytes=pool.numel(), geometry=geometry, cases=[info for info, _ in jobs],
           zstd=subprocess.check_output(["zstd", "--version"], text=True).strip(),
           zlib=zlib.ZLIB_RUNTIME_VERSION, compression=samples, evict_bytes=EVICT,
           rounds=rounds, reps=reps, measurements=raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    if min(args.rounds, args.reps) < 1:
        parser.error("need positive counts")
    main(args.rounds, args.reps)
