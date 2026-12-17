"""Timed full-volume replay of only the KV reset writes in the live worker."""
import argparse
import time
from types import SimpleNamespace

import numpy as np
import torch

import engine
from image import Image
from filler import METHODS, SLOTS, SLOT_BYTES, Reset
from record import Sampler, begin
from traces import OUT, ROLES, STUDY, read, summary

ORDER = ["pcie", "bf128", "xof", "bf512", "sbf32", "s2bf32", "bf32", "sbf512"]


def measure(write, steps):
    """Match the stream boundary between steps. Exclude steps without writes."""
    stream = torch.cuda.current_stream()
    stream.synchronize()
    start = time.perf_counter_ns()
    for rs in steps:
        write(rs)
        stream.synchronize()
    return (time.perf_counter_ns() - start) / 1e9


def main(rounds, first, methods):
    extra = [OUT / f"{r}.npz" for r in ROLES] + [STUDY / "live/image.py"]
    keys, finish = begin(__file__, extra)
    steps = {r: [rs for rs in read(r) if len(rs)] for r in ROLES}
    workloads = {}
    for r, lists in steps.items():
        row = summary(r)
        workloads[r] = dict(source_job=row["meta"]["job_id"], all_steps=row["work"]["steps"],
                            live_seconds=row["work"]["seconds"], reset_steps=len(lists),
                            runs=sum(1 for rs in lists for _ in engine.runs(rs)),
                            slots=sum(map(len, lists)), slot_bytes=SLOT_BYTES,
                            bytes=sum(map(len, lists)) * SLOT_BYTES)
    pool = torch.empty((64, SLOTS, 2048), dtype=torch.uint8, device="cuda")
    assert pool.numel() == summary("prefill")["protocol"]["setup_memory"]["kv"]
    gpu = {k: Reset(pool, k, keys[k]) for k in METHODS if k in methods}
    writes = {k: r.reset for k, r in gpu.items()}
    if "pcie" in methods:
        print("preparing host copy", flush=True)
        # Generate the same physical page format as the SPEC host path, with
        # disposable benchmark bytes. Do not time this one-off setup.
        Reset(pool, "xof", keys["xof"]).setup()
        host = torch.empty_like(pool, device="cpu", pin_memory=True)
        host.copy_(pool)
        image = SimpleNamespace(kv=pool, filler=host)
        writes["pcie"] = lambda rs: Image.reset(image, rs)
    order = [k for k in ORDER if k in methods]
    # Warm each implementation before its first timed pass. Check scattered
    # host writes independently, including the last slot of the last layer.
    for k in order:
        writes[k](steps["prefill"][0])
    if "pcie" in methods:
        probe = np.array([0, 3, 4, SLOTS-1], dtype="<i4")
        writes["pcie"](probe)
        np.testing.assert_array_equal(pool[:, probe].cpu().numpy(), host[:, probe].numpy())
    sampler = Sampler()
    results = []
    for i in range(first, first + rounds):
        names = order[i % len(order):] + order[:i % len(order)]
        for k in (names if i % 2 == 0 else names[::-1]):
            for role in (ROLES if i % 2 == 0 else ROLES[::-1]):
                lists = steps[role]
                measure(writes[k], lists[:3])
                with sampler:
                    seconds = measure(writes[k], lists)
                gbps = workloads[role]["bytes"] / seconds / 1e9
                results.append(dict(round=i, role=role, method=k, seconds=seconds, GBps=gbps,
                                    clocks=sampler.summary()))
                print(i, role, k, f"{seconds:.4f} s {gbps:.2f} GB/s", sampler.summary(), flush=True)
    finish(pool_bytes=pool.numel(), workloads=workloads, rounds=rounds, first_round=first, methods=order,
           measurements=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--first", type=int, default=0, help="index of the first round (rotation of the order)")
    parser.add_argument("--methods", default=",".join(ORDER))
    args = parser.parse_args()
    methods = args.methods.split(",")
    if args.rounds < 1 or args.first < 0 or not set(methods) <= set(ORDER):
        parser.error("need at least one pass, a round index >= 0 and known methods")
    main(args.rounds, args.first, methods)
