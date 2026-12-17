"""Can eager launches behind a parked prefill prevent Python or another CUDA stream from running?

Queue a QKV projection, its gate and either a controlled number of extra gates, or the rest of the lab's
prefill with GEMM gates. Only the existing layer kernels run. The native Park thread has no dependency on
Python or CUDA for release. Probe threads are observers, never part of that path.

    live/job.sh "$GPU" python pause_lab/queue_probe.py results/pause_lab/queue_probe.json
    live/job.sh "$GPU" python pause_lab/queue_probe.py results/pause_lab/queue_probe_offsets.json --offsets
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import ctypes as C
import datetime
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import sysconfig
import tempfile
import time
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
FILES = [HERE / x for x in ("layer.py", "rows.py", "pause_host.py", "park.cpp", "../src/b3k.py")]
COPY_BYTES, SPACING_US = 4096, 100
HOLDS_US = (2000, 20000, 100000)  # challenge-scale hold, then enough time to fill even a slow launch queue
NOW = time.monotonic_ns
CPU = time.thread_time_ns

# ctypes.CDLL drops the GIL for this entire function. One worker times reacquiring it. Another uses
# the already loaded runtime directly, so a delayed Python thread cannot hide a delayed CUDA call.
# Each warms up before signalling readiness. Sample zero is that warm-up.
WATCH = r"""
#include <Python.h>
#include <cstdint>
#include <ctime>
#include <unistd.h>
using ns = int64_t;
using Copy = int(*)(void*, const void*, size_t, int, void*);
using Sync = int(*)(void*);
static ns now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return ns(t.tv_sec) * 1000000000 + t.tv_nsec;
}
extern "C" void cancel(int* ready) { __atomic_store_n(ready, -1, __ATOMIC_RELEASE); }
extern "C" int watch(int* ctl, int* ready, ns* times, int n, int us,
                     Copy copy, Sync sync, void* dst, void* src, size_t bytes, void* stream) {
    for (int i = 0; i < n; ++i, times += 3) {
        if (i == 1) {
            __atomic_store_n(ready, 1, __ATOMIC_RELEASE);
            while (!__atomic_load_n(ctl + 1, __ATOMIC_ACQUIRE)) {
                if (__atomic_load_n(ready, __ATOMIC_ACQUIRE) < 0) return 0;
            }
        }
        if (i && !__atomic_load_n(ctl + 1, __ATOMIC_ACQUIRE)) break;
        times[0] = now();
        if (copy) {
            int rc = copy(dst, src, bytes, 1, stream);  // cudaMemcpyHostToDevice
            times[1] = now();
            if (rc) return rc;
            rc = sync(stream);
            if (rc) return rc;
        } else {
            PyGILState_STATE state = PyGILState_Ensure();
            times[1] = now();
            PyGILState_Release(state);
        }
        times[2] = now();
        if (i) usleep(us);
    }
    return 0;
}
"""


def host_library():
    scratch = Path(os.environ["POE_SCRATCH"]) / "lab-prefill-pause" / "queue"
    scratch.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        dst = Path(tmp) / "watch.so"
        subprocess.run(["c++", "-std=c++17", "-O2", "-fPIC", "-shared", "-I", sysconfig.get_path("include"),
                        "-x", "c++", "-", "-o", str(dst)], input=WATCH, text=True, check=True)
        lib = C.CDLL(str(dst))
    ptr = C.c_void_p
    lib.watch.argtypes = [ptr, ptr, ptr, C.c_int, C.c_int, ptr, ptr, ptr, ptr, C.c_size_t, ptr]
    lib.watch.restype = C.c_int
    lib.cancel.argtypes = [ptr]
    lib.cancel.restype = None
    return lib


@contextmanager
def observers(lib, pool, words, copy_args):
    states = []
    data = {}
    try:
        for name, args in [("gil", (None,) * 4 + (0, None)), ("copy", copy_args)]:
            times = np.zeros((2 + max(HOLDS_US) // SPACING_US, 3), dtype=np.int64)
            ready = C.c_int()
            task = pool.submit(lib.watch, words.ctypes.data, C.byref(ready), times.ctypes.data, len(times),
                               SPACING_US, *args)
            states.append((ready, task))
            data[name] = times
            while not ready.value:
                if task.done():
                    raise RuntimeError(f"{name} warm-up failed: {task.result()}")
                time.sleep(0.0001)
        yield data
    finally:
        for ready, task in states:
            lib.cancel(C.byref(ready))
            rc = task.result()
            if rc:
                raise RuntimeError(f"observer CUDA error {rc}")


def timed_call(log, label, fn):
    def call(*args, **kw):
        cpu = CPU()
        t0 = NOW()
        value = fn(*args, **kw)
        t1 = NOW()
        log.append((label, t0, t1, CPU() - cpu))
        return value
    return call


@contextmanager
def time_ops(log, lab, ops, kernels):
    # Wrap the Python call boundaries only. No CUDA events, allocator calls or synchronizes between launches.
    with ExitStack() as stack:
        for obj, names in ((lab.ext, ["gate"]), (lab, ["_fa"]), (ops, ["fused_qk_norm_rope", "reshape_and_cache_flash"]),
                           (kernels, ["cutlass_scaled_mm", "rms_norm_dynamic_per_token_quant",
                                      "static_scaled_fp8_quant", "dynamic_per_token_scaled_fp8_quant", "silu_and_mul"])):
            for name in names:
                stack.enter_context(patch.object(obj, name, timed_call(log, name, getattr(obj, name))))
        yield


def us(ns):
    return round(int(ns) / 1000, 3)


def summarize(log, probes, start, enqueued, synced, result):
    park, release = result["parked_ns"], result["release_ns"]

    def overlap(a, b):
        return max(0, min(release, b) - max(park, a)) if park else 0

    def item(i):
        name, a, b, busy = log[i]
        return dict(call=i + 1, op=name, start_us=us(a - start), wall_us=us(b - a), cpu_us=us(busy),
                    overlap_us=us(overlap(a, b)))

    longest = max(range(len(log)), key=lambda i: log[i][2] - log[i][1])
    during = max(range(len(log)), key=lambda i: overlap(*log[i][1:3]))
    row = dict(gate_id=result["gate_id"], enqueued_us=us(enqueued - start), sync_us=us(synced - enqueued),
               calls=len(log), longest=item(longest))
    if not park:
        return row
    row.update(request_us=us(result["request_ns"] - start), parked_us=us(park - start),
               held_us=us(release - park), returned_by_release=sum(t[2] <= release for t in log),
               during=item(during) if item(during)["overlap_us"] else None,
               sync_overlap_us=us(overlap(enqueued, synced)))
    for name, times in probes.items():
        # Include a call starting before release even if it returned afterwards. Exclude warm-up.
        t = times[1:][(times[1:, 0] > 0) & (times[1:, 0] < release) & (times[1:, 2] > park)]
        row[name] = dict(samples=len(t), completed=int((t[:, 2] <= release).sum()),
                         max_us=us(max(t[:, 1] - t[:, 0], default=0)),
                         max_sync_us=us(max(t[:, 2] - t[:, 1], default=0)) if name == "copy" else None,
                         max_overlap_us=us(max((overlap(a, b) for a, _, b in t), default=0)))
    return row


def main(args):
    import torch
    import layer as L
    import rows
    from pause_host import Park

    if not os.environ.get("POE_JOB_ID") or torch.cuda.device_count() != 1:
        raise SystemExit("use live/job.sh on one GPU")
    if Path(args.out).exists():
        raise FileExistsError(args.out)
    m0 = rows.meta(__file__, FILES)
    lib = host_library()
    rt = C.CDLL("libcudart.so." + torch.version.cuda.split(".")[0])
    src = torch.ones(COPY_BYTES, dtype=torch.uint8, pin_memory=True)
    dst = torch.empty_like(src, device="cuda")
    side = torch.cuda.Stream(priority=-1)
    copy_args = (rt.cudaMemcpyAsync, rt.cudaStreamSynchronize, dst.data_ptr(), src.data_ptr(), COPY_BYTES,
                 side.cuda_stream)
    stream = torch.cuda.Stream()
    gen = torch.Generator(device="cuda").manual_seed(1)
    lab = L.Lab(L.Batch("prefill", gen, prefix=0))
    park = Park(lab.words)
    ops = L._ops()
    torch.cuda.synchronize()

    def mixed():
        lab.forward(args.layers, gates="gemm")

    lab.reset()
    mixed()
    ref = [x.clone() for x in (lab.x, lab.res, *lab.kv)]
    # Fixed quantized activation and scales for identical QKV work in all queue-depth controls.
    a, sa = lab.h8.clone(), lab.sa["post"].clone()
    ptr = lab.ctl.data_ptr()

    def tail(n):
        def run():
            lab.gemm("qkv", a, sa, lab.qkv, 0, 1, None, 0)
            gate = lab.ext.gate
            gate(ptr, 2)  # same first gate id as mixed
            for _ in range(n):
                gate(ptr, 3)
        return run

    tail(0)()
    qref = lab.qkv.clone()
    torch.cuda.synchronize()
    runs = {"mixed": mixed, **{f"tail{n}": tail(n) for n in (256, 1100, 4096)}}
    if args.offsets:
        # Move the call that encounters queue pressure, keeping the first parked gate and all math fixed.
        # Each extra gate repeats the gate after the first layer's down projection.
        def shifted(offset):
            def run():
                lab.forward(1, gates="gemm")
                for _ in range(offset):
                    lab.ext.gate(ptr, 1206)
                lab.forward(args.layers - 1, gates="gemm", start=1)
            return run

        runs = {f"mixed{n}": shifted(n) for n in range(5)}
    graphs = {}
    for kind in (() if args.offsets else ("mixed", "tail1100")):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            lab.reset()
            runs[kind]()
        stream.synchronize()
        with torch.cuda.graph(g, stream=stream):
            runs[kind]()
        graphs[kind] = g
        with torch.cuda.stream(stream):
            lab.reset()
            g.replay()
        stream.synchronize()

    rng = random.Random(47)
    if args.offsets:
        cases = [(kind, False, hold, True) for kind in runs for hold in (min(HOLDS_US), max(HOLDS_US))]
    else:
        cases = [(kind, graph, hold, hold != 0) for graph, items in [(False, runs), (True, graphs)]
                 for kind in items for hold in (0, *HOLDS_US)]
        # Does the observation itself cause a launch to wait?
        cases += [(kind, False, max(HOLDS_US), False) for kind in ("mixed", "tail1100")]
    trials = []
    with ThreadPoolExecutor(2) as pool, torch.cuda.stream(stream):
        for r in range(args.rounds):
            rng.shuffle(cases)
            for kind, graph, hold, watch in cases:
                lab.reset()
                stream.synchronize()
                log, probes = [], {}
                with ExitStack() as stack:
                    if watch:
                        probes = stack.enter_context(observers(lib, pool, lab.words, copy_args))
                    if graph:
                        launch = timed_call(log, "replay", graphs[kind].replay)
                    else:
                        stack.enter_context(time_ops(log, lab, ops, torch.ops._C))
                        launch = runs[kind]
                    utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    start = park.start(hold_us=hold) if hold else NOW()
                    try:
                        launch()
                        enqueued = NOW()
                        stream.synchronize()
                        synced = NOW()
                    finally:
                        result = park.finish() if hold else dict(gate_id=-1, parked_ns=0, release_ns=0)
                if hold and result["gate_id"] != 2:
                    raise RuntimeError(f"missed the QKV gate: {result}")
                outputs, expected = (([lab.x, lab.res, *lab.kv], ref) if kind.startswith("mixed")
                                     else ([lab.qkv], [qref]))
                if not all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(outputs, expected)):
                    raise RuntimeError("changed forward output")
                row = summarize(log, probes, start, enqueued, synced, result)
                trials.append(dict(round=r, time_utc=utc, kind=kind, graph=graph, hold_us=hold, watch=watch, **row))
            print(f"round {r + 1}: {len(trials)} trials", flush=True)
    if not torch.equal(dst.cpu(), src):
        raise RuntimeError("side copy mismatch")
    out = dict(tokens=lab.b.M, prefix=0, layers=args.layers, weights=len(lab.W), rounds=args.rounds,
               verified=len(trials), copy_bytes=COPY_BYTES, spacing_us=SPACING_US,
               switch_us=round(sys.getswitchinterval() * 1e6), trials=trials, meta=rows.recheck(m0, __file__, FILES))
    with open(args.out, "x") as f:
        json.dump(out, f)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--offsets", action="store_true", help="move queue pressure across the mixed operator sequence")
    args = ap.parse_args()
    import torch
    with torch.inference_mode():
        main(args)
