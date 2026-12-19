"""Synthetic live GEMM hook microbench. One serial worker without a model.

Run via live/job.sh. Use --small under compute-sanitizer memcheck first.
"""
import argparse
import ctypes as C
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import b3k
import gemm_gates as gates
import gemm_stop as stop
import repeat_gemm
import rowmeta

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
SENTINELS = [37, 0x1234]
REDUCED = [(257, 804), (512, 1801), (4096, 804)]
FULL = REDUCED + [(m, gid) for m in (4831, 8192) for gid in (804, 1801, 1802, 1803)]


def require(cond, msg):
    if not cond:
        raise AssertionError(msg)


def native():
    with tempfile.TemporaryDirectory(dir=os.environ["POE_SCRATCH"]) as tmp:
        dst = Path(tmp) / "probe.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-pthread", "-fPIC",
                        str(HERE / "probe.cpp"), "-o", str(dst)], check=True)
        lib = C.CDLL(str(dst))
    p = C.c_void_p
    lib.begin_probe.argtypes = [p, p, C.c_int, C.c_int64, C.c_int64]
    lib.begin_probe.restype = p
    lib.arm_probe.argtypes = lib.finish_probe.argtypes = [p]
    lib.arm_probe.restype = lib.finish_probe.restype = None
    return lib


def exact(out, ref):
    require(torch.equal(out.view(torch.uint8), ref.view(torch.uint8)), "output differs from stock vLLM bytes")


class Inputs:
    def __init__(self, m, gid, gen, scale):
        from vllm import _custom_ops as ops
        k, n = stop.SHAPES[gid % 1000]
        self.gid = gid
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        sb = torch.full((1,), scale, device="cuda")
        b = ops.scaled_fp8_quant(w, scale=sb)[0].t()
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        a, sa = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        self.args = (a, b, sa, sb)
        self.ref = ops.cutlass_scaled_mm(*self.args, torch.bfloat16)
        self.out = torch.empty_like(self.ref)

    def stock(self):
        torch.ops._C.cutlass_scaled_mm(self.out, *self.args, None)

    def repeat(self):
        torch.ops.poe_live.cooperative_mm(self.out, *self.args, self.gid)

    def post_load(self):
        # Enter through the actual vLLM per-layer hook, with transposed
        # quantized weights as received by process_weights_after_loading.
        from vllm.model_executor.kernels.linear.scaled_mm.cutlass import CutlassFP8ScaledMMLinearKernel
        a, b, sa, sb = self.args
        kernel = object.__new__(CutlassFP8ScaledMMLinearKernel)
        kernel.layer_param_names = ("weight", "weight_scale", "input_scale", "input_scale_ub")
        prefix = next(key for key, value in gates._IDS.items() if value == self.gid)
        kernel.process_weights_after_loading(SimpleNamespace(prefix=prefix, weight=b))
        out = kernel.apply_scaled_mm(A=a, B=b, out_dtype=torch.bfloat16, As=sa, Bs=sb, bias=None,
                                     output_shape=self.ref.shape)
        exact(out, self.ref)


def check(p, runtime, ctl):
    exact(p.out, p.ref)
    require(ctl.tolist() == [0, 0, *SENTINELS], "control words changed")
    words = runtime.progress.cpu().tolist()
    require(words[253] == 255 and words[255] == 0, "unfinished work or uncleared relay")
    return words[254]


def capture(p, runtime, stream, force):
    # Exercise both incoming and outgoing dependencies, and a forced
    # continuation on every replay. Capture records no eager graph launch.
    graph = torch.cuda.CUDAGraph()
    saved = torch.empty_like(p.out)
    repeat = runtime.repeat
    forced = partial(repeat.project, force_after=force)
    with patch.object(repeat, "project", forced), torch.cuda.graph(graph, stream=stream):
        p.out.fill_(float("nan"))
        p.repeat()
        saved.copy_(p.out)
    return graph, saved


def timed(slots, stream, rounds):
    # Change every input, output, scale, and gate on successive dispatches.
    # A lead GEMM keeps work queued while the host submits both arms.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]

    def block(order):
        slots[1].stock()
        events[0].record()
        submit = []
        for i, arm in enumerate(order):
            call = slots[i % 2].stock if arm == "A" else slots[i % 2].repeat
            begin = time.perf_counter_ns()
            call()
            submit.append(time.perf_counter_ns() - begin)
            events[i+1].record()
        stream.synchronize()
        return dict(order=order, submit_ns=submit,
                    ns=[round(events[i].elapsed_time(events[i+1]) * 1e6) for i in range(4)])

    deadline = time.monotonic() + 0.4
    while time.monotonic() < deadline:
        block("ABBA")
    rows = []
    for i in range(rounds):
        order = "BAAB" if i % 2 else "ABBA"
        rows.append(block(order))
    return rows


def burst(lib, p, stream, ctl, runtime, plan):
    p.out.fill_(float("nan"))
    stream.synchronize()
    events = np.full((plan["requests"], 6), -1, dtype=np.int64)
    probe = lib.begin_probe(ctl.data_ptr(), events.ctypes.data, len(events), plan["gap_ns"], plan["hold_ns"])
    try:
        # Start the gap after enqueue return, and subsequently when the
        # host sees the previous acknowledgement clear. No forced cuts.
        p.repeat()
        lib.arm_probe(probe)
        stream.synchronize()
    finally:
        lib.finish_probe(probe)
    passes = check(p, runtime, ctl)
    parked = [e for e in events.tolist() if e[1] >= 0]
    require(all(e[2:5] == [p.gid, *SENTINELS] for e in parked), "wrong gate or damaged adjacent words")
    # A final park may happen at the boundary with no work left.
    require(passes in (len(parked), len(parked)+1), "unexpected number of resume passes")
    return dict(events=events.tolist(), passes=passes, gid=p.gid, exact=True)


def measure(m, gid, seed, live, offline, lib, ctl, plan):
    print("GEMM", m, gid, flush=True)
    stream = torch.cuda.current_stream()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    slots = [Inputs(m, gid + i*1000, gen, 1/(64 + 16*i)) for i in range(2)]
    a, b = slots
    kind = repeat_gemm.schedule(m, gid)
    a.post_load()
    require(live.progress[254].item() == 1, "unexpected unrequested stop")
    offline.project(a.out, *a.args, a.gid)
    exact(a.out, a.ref)
    require(not offline.control.any(), "offline control must stay clear")
    # Cooperative mode discards the partial tile after a single 128-wide
    # K step. Even a one-wave grid repeats four times without advancing.
    force = 2 if kind == "pp" else 1
    graph, saved = capture(a, live, stream, force)
    for _ in range(2):
        # Eager updates overwrite both sets of kernel parameters, including
        # the changing weight address, the gate id, and the nested resume.
        for p in slots:
            p.out.fill_(float("nan"))
            with patch.object(live.repeat, "project", partial(live.repeat.project, force_after=force)):
                p.repeat()
        for p in slots:
            require(check(p, live, ctl) == 5, "expected four forced cuts")
        graph.replay()
        exact(saved, a.ref)
        require(check(a, live, ctl) == 5, "capture did not replay all passes")
    del graph
    measure_time = not plan["small"] and m in (4831, 8192)
    timing = timed(slots, stream, plan["rounds"]) if measure_time else []
    trials = []
    if m >= 4096:
        for i in range(plan["trials"]):
            trials.append(burst(lib, slots[i % 2], stream, ctl, live, plan))
        print("passes", [t["passes"] for t in trials], flush=True)
        require(max(t["passes"] for t in trials) >= 3, "no series stopped twice with work remaining")
    for p in slots:
        exact(p.out, p.ref)
    k, n = stop.SHAPES[gid % 1000]
    return dict(m=m, gid=gid, k=k, n=n, schedule=kind, exact=True, forced_passes=5, capture_exact=True,
                offline_exact=True, timings=timing, trials=trials)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    require(not args.out.exists() and os.environ.get("POE_JOB_ID"), "use live/job.sh with a fresh row path")
    from vllm import _custom_ops  # noqa: F401
    files = [*repeat_gemm.sources(), HERE / "probe.cpp",
             *(BASE / f for f in ("src/b3k.py", "src/rowmeta.py", "live/gemm_gates.py", "live/engine.py", "live/job.sh"))]
    meta = rowmeta.meta(__file__, argv=["<OUT>"] + (["--small"] if args.small else []), extra_files=files)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if args.small else ""
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command=prefix + "python -u " + meta["command"])
    plan = dict(small=args.small, shapes=REDUCED if args.small else FULL, seed=1217, sentinels=SENTINELS,
                event_fields=["since_enqueue_ns", "wait_ns", "gid", "passed_steps", "reserved", "held_ns"],
                requests=5, trials=2 if args.small else 12, gap_ns=50_000, hold_ns=2_000_000,
                rounds=0 if args.small else 31, synthetic=True)
    result = dict(plan=plan, cases=[], complete=False)
    try:
        lib = native()
        ctl = torch.tensor([0, 0, *SENTINELS], dtype=torch.int32, pin_memory=True)
        gates.install(b3k.ext().gate, ctl.data_ptr(), interrupt=True, repeat=True)
        live = gates._state["stop"]
        offline = stop.Projections(None, None, repeat=True)
        meta.update(live.repeat.info)
        # Default stream before switching to a nonblocking capture stream.
        first = Inputs(257, 804, torch.Generator(device="cuda").manual_seed(7), 1 / 64)
        first.repeat()
        require(check(first, live, ctl) == 1, "default stream launch")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i, (m, gid) in enumerate(plan["shapes"]):
                result["cases"].append(measure(m, gid, plan["seed"] + i, live, offline, lib, ctl, plan))
        stream.synchronize()
        result.update(live=gates.report(), offline=offline.report(), complete=True)
        gates.uninstall()
    except Exception as e:
        result["exception_type"] = type(e).__name__
        raise
    finally:
        result["meta"] = rowmeta.recheck(meta, __file__, files)
        with args.out.open("x") as f:
            print(json.dumps(result, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
