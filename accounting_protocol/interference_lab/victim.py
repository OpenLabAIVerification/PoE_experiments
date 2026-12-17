"""Continuously time torch calls, preserving every slow iteration."""
from contextlib import nullcontext
import gc
import json
import os
import time

from protocol import directory, job, save, stamp

LIMIT_NS = 1_000_000
COPY_BYTES = 4096
WORK_BYTES = 32 << 20
WARMUP = 1000


def main():
    meta = job("board a", 'live/job.sh "$GPU_A" python interference_lab/victim.py')
    os.sched_setaffinity(0, {int(os.environ["VICTIM_CPU"])})
    import torch

    out = directory()
    config = json.loads((out / "plan.json").read_text())
    query_every = 64 if config["commit_calls"] else 0
    probe_every = 21 if config["allocations"] else 0
    if query_every and probe_every:
        raise ValueError("use separate victims for queries and allocation probes")
    ready, stop, tick = (out / name for name in ("ready", "stop", "heartbeat"))
    pinned = torch.zeros(COPY_BYTES, dtype=torch.uint8, pin_memory=True)
    pageable = torch.zeros(COPY_BYTES, dtype=torch.uint8, pin_memory=False)
    assert pinned.is_pinned() and not pageable.is_pinned()
    dst = torch.empty_like(pinned, device="cuda")
    work = torch.zeros(WORK_BYTES, device="cuda", dtype=torch.uint8)
    if query_every:
        reply = torch.empty(COPY_BYTES, dtype=torch.uint8, pin_memory=True)
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    probe_names = ("is_pinned", "allocate", "delete")
    probes = dict.fromkeys(probe_names, 0)
    cache_flags = []
    cache = torch.cuda.memory.caching_allocator_disabled() if probe_every else nullcontext()
    with torch.cuda.stream(stream), cache:
        if probe_every:
            cache_flags.append(torch._C._cuda_cudaCachingAllocator_is_enabled())
            if cache_flags[-1]:
                raise RuntimeError("CUDA caching allocator still enabled")
        for _ in range(WARMUP):
            if probe_every:
                if not pinned.is_pinned():
                    raise RuntimeError("pinned buffer unavailable")
                scratch = torch.empty(COPY_BYTES, dtype=torch.uint8, device="cuda")
                del scratch
            dst.copy_(pinned, non_blocking=True)
            dst.copy_(pageable, non_blocking=True)
            work.add_(1)
            if query_every:
                reply.copy_(dst, non_blocking=True)
            stream.synchronize()
            if query_every:
                torch.cuda.mem_get_info()
        gc.disable()
        ready.touch()
        tick.touch()
        slow = []
        n = 0
        clock, cpu = time.monotonic_ns, time.thread_time_ns
        begin = stamp()
        first = begin["start_ns"]
        previous_cpu, previous = cpu(), first
        heartbeat = previous
        while True:
            # Charge bookkeeping or preemption between iterations to host, never to a CUDA call.
            probe, elapsed = None, 0
            if probe_every and n % probe_every == 0:
                # A completed stream and a single probe per turn. Rotate to avoid
                # making the first probe in a burst absorb every shared wait.
                probe = probe_names[(n // probe_every) % len(probe_names)]
                probes[probe] += 1
                before = clock()
                if probe == "is_pinned":
                    if not pinned.is_pinned():
                        raise RuntimeError("lost pinned buffer")
                elif probe == "allocate":
                    scratch = torch.empty(COPY_BYTES, dtype=torch.uint8, device="cuda")
                else:
                    del scratch
                t0 = clock()
                elapsed = t0 - before
            else:
                t0 = clock()
            dst.copy_(pinned, non_blocking=True)
            t1 = clock()
            dst.copy_(pageable, non_blocking=True)
            t2 = clock()
            work.add_(1)
            t3 = clock()
            if query_every:
                reply.copy_(dst, non_blocking=True)
                t_copy = clock()
            else:
                t_copy = t3
            stream.synchronize()
            t_sync = clock()
            # Approximate the end-of-commit query from live/online.py, outside the sync.
            if query_every and n % query_every == 0:
                torch.cuda.mem_get_info()
                t4 = clock()
            else:
                t4 = t_sync
            now_cpu = cpu()
            n += 1
            if t4 - previous > LIMIT_NS:
                extra = {probe: elapsed} if probe else {}
                slow.append(dict(i=n, start_ns=previous, wall_ns=time.time_ns() - (t4 - previous),
                                 cpu_ns=now_cpu - previous_cpu, host=t0 - previous - elapsed, pinned=t1 - t0,
                                 pageable=t2 - t1, launch=t3 - t2, d2h=t_copy - t3,
                                 sync=t_sync - t_copy, info=t4 - t_sync, **extra))
            previous_cpu, previous = now_cpu, t4
            if previous - heartbeat >= 250_000_000:
                tick.touch()
                if stop.exists():
                    break
                heartbeat = previous
        if probe_every:
            if probes["allocate"] != probes["delete"]:
                del scratch
            cache_flags.append(torch._C._cuda_cudaCachingAllocator_is_enabled())
            if cache_flags[-1]:
                raise RuntimeError("CUDA caching allocator re-enabled unexpectedly")
    save(out / "victim.json", dict(meta=meta, threshold_ns=LIMIT_NS, copy_bytes=COPY_BYTES,
                                   work_bytes=WORK_BYTES, warmup=WARMUP, iterations=n, slow=slow,
                                   query_every=query_every, probe_every=probe_every,
                                   probes=probes, caching_allocator_enabled=cache_flags,
                                   **begin, end_ns=previous, end_wall_ns=time.time_ns()))


if __name__ == "__main__":
    main()
