"""Wave-aligned, interruptible SiLU × up + E4M3 conversion on synthetic Qwen3 prefill rows."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

import b3k
import rowmeta
import stock

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
LAB = BASE / "pause_lab"
sys.path.insert(0, str(LAB))
from pause_host import Park

SEED = 4062
GROUPS = (1, 2, 3, 4, 8)
HOLD_US = 2000


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def digest(t):
    return hashlib.sha256(memoryview(t.view(torch.uint8).cpu().numpy())).hexdigest()


def case(plan, n, kernel, gate, ptr, park, stream):
    width = stock.WIDTH
    rng = random.Random(SEED+n)
    gen = torch.Generator(device="cuda").manual_seed(SEED+n)
    x = torch.randn((n, 2*width), dtype=torch.bfloat16, device="cuda", generator=gen)
    # Minimum scale, repeated maxima, and both extremes of the sigmoid.
    x[0].zero_()
    x[1].fill_(1)
    x[2, :width].fill_(-100)
    x[-1, :width].fill_(100)
    y = torch.empty((n, width), device="cuda", dtype=torch.float8_e4m3fn)
    scale = torch.empty((n, 1), device="cuda", dtype=torch.float32)
    result = dict(rows=n, input_sha256=digest(x))
    tensors = (x, y, scale)
    jobs = {}
    cuts = {}
    for g in GROUPS:
        bounds = stock.partition(n, g, plan["alignment"])
        jobs[g] = [kernel.bind(tensors, lo, hi, stream.cuda_stream) for lo,hi in bounds]
        cuts[g] = [b for _,b in bounds]
    result["ends"] = cuts
    jobs[1][0]()
    ref = y.view(torch.uint8).clone()
    scales = scale.view(torch.uint8).clone()
    require(bool(torch.isfinite(scale).all()) and float(scale.min()) > 0, "bad reference scales")
    require(bool((ref & 127).ne(127).all()), "nonfinite reference")
    result.update(fp8_sha256=digest(ref), scale_sha256=digest(scales))

    def poison():
        y.view(torch.uint8).fill_(127)
        scale.view(torch.uint8).fill_(255)

    def verify(k=n):
        for t, expected, empty in ((y, ref, 127), (scale, scales, 255)):
            b = t.view(torch.uint8)
            require(torch.equal(b[:k], expected[:k]), "output mismatch")
            if k < n:
                require(bool(b[k:].eq(empty).all()), "modified suffix")

    # The kth group entirely owns its rows. Check the prefix and unwritten
    # suffix at every possible stop before issuing the next group.
    for g in GROUPS:
        poison()
        for i, issue in enumerate(jobs[g]):
            issue()
            verify(cuts[g][i])
    result["prefixes_exact"] = True

    def launch(g, terminal, markers=None):
        for i, issue in enumerate(jobs[g], 1):
            issue()
            if i < g or terminal:
                gate(ptr, i)
            if markers is not None:
                markers[i].record(stream)

    variants = [(g, terminal) for g in GROUPS for terminal in (False, True) if g>1 or terminal]
    for v in variants:
        poison()
        launch(*v)
        verify()

    # Each timing includes all intermediate gates. A control also includes
    # a terminal gate. Markers for individual pieces run outside timed pairs.
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(max(GROUPS)+1)]
    for mark in marks:
        mark.record(stream)
    stream.synchronize()
    reps = plan["reps"]

    def timed(g=1, terminal=False):
        marks[0].record(stream)
        for _ in range(reps):
            launch(g, terminal)
        marks[1].record(stream)
        marks[1].synchronize()
        return round(marks[0].elapsed_time(marks[1]) * 1e6 / reps)

    rounds, probes = [], []
    if not plan["check"]:
        until = time.monotonic() + plan["warm_s"]
        while time.monotonic() < until:
            for v in variants:
                timed(*v)
        for _ in range(plan["rounds"]):
            batch = []
            rng.shuffle(variants)
            for g, terminal in variants:
                series = [timed(), timed(g,terminal), timed(g,terminal), timed()]
                batch.append(dict(groups=g, terminal=terminal, ns=series))
            rounds.append(batch)
        for _ in range(plan["probe_rounds"]):
            for g in rng.sample(GROUPS, len(GROUPS)):
                marks[0].record(stream)
                launch(g, True, marks)
                marks[g].synchronize()
                ns = [round(a.elapsed_time(b)*1e6) for a,b in zip(marks[:g], marks[1:g+1])]
                probes.append(dict(groups=g, ns=ns))
    result.update(rounds=rounds, intervals=probes)

    # A native listener sets and clears real mapped gate words even if the
    # Python launcher blocks. Terminal gates catch requests in the last part.
    trials = []
    fractions = [(j + 0.5)/plan["requests"] for j in range(plan["requests"])]
    rng.shuffle(fractions)
    target = {g: 0 if not probes else float(np.median([sum(x["ns"]) for x in probes if x["groups"]==g]))
              for g in GROUPS}
    for fraction in [0.0, *fractions]:
        for g in rng.sample(GROUPS, len(GROUPS)):
            poison()
            stream.synchronize()
            delay = round(target[g]*fraction)
            armed = park.start(delay / 1000, HOLD_US)
            try:
                launch(g, True)
                stream.synchronize()
            finally:
                outcome = park.finish()
            gid = outcome["gate_id"]
            require(gid == -1 or 1 <= gid <= g, "invalid park")
            require(not np.any(park.words), "uncleared pause words")
            verify()
            trials.append(dict(groups=g, delay_ns=delay, gate=gid,
                               request_offset_ns=outcome["request_ns"]-armed if outcome["request_ns"] else None,
                               wait_ns=outcome["parked_ns"]-outcome["request_ns"] if gid>=0 else None,
                               held_ns=outcome["release_ns"]-outcome["parked_ns"] if gid>=0 else None))
    for g in GROUPS:
        require(any(t["groups"]==g and t["gate"]>0 for t in trials), "missed every park")
    require(digest(x)==result["input_sha256"], "modified input")
    result.update(trials=trials, input_exact=True, fp8_exact=True, scale_exact=True)
    print("checked rows", n, "parks", sum(t["gate"]>0 for t in trials), "of",len(trials), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    require(os.getenv("POE_JOB_ID") and not args.out.exists(), "use live/job.sh and a fresh output")
    files = [HERE/"stock.py", BASE/"live/job.sh", LAB/"pause_host.py", LAB/"park.cpp",
             BASE/"src/b3k.py", BASE/"src/paths.py", BASE/"src/rowmeta.py"]
    argv = (["--check"] if args.check else []) + ["<OUT>"]
    meta = rowmeta.meta(__file__, argv, files)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if args.check else ""
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command=prefix+"python -u "+meta["command"], vllm=version("vllm"))
    binary, info = stock.selected()
    meta["selected"] = info
    require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0), "need one SM90 device")
    stream = torch.cuda.Stream()
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    require(sm==132, "unexpected SM count")
    ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
    park = Park(ctl.numpy())
    gate = b3k.ext().gate
    plan = dict(seed=SEED, simulated_inputs=True, check=args.check, groups=GROUPS, hold_us=HOLD_US,
                width=stock.WIDTH, sms=sm, alignment=4 if args.check else sm, warm_s=1,
                reps=4, rounds=0 if args.check else 31, probe_rounds=0 if args.check else 64,
                requests=0 if args.check else 48)
    with torch.cuda.stream(stream):
        kernel = stock.Activation(binary)
        cases = [case(plan, n, kernel, gate, ctl.data_ptr(), park, stream)
                 for n in ((41,) if args.check else (8192,4831))]
    require(stock.selected()[1]==info, "Triton selection changed")
    result = dict(meta=rowmeta.recheck(meta, __file__, files), plan=plan, cases=cases)
    with args.out.open("x") as f:
        print(json.dumps(result, separators=(",",":"), allow_nan=False), file=f)


if __name__ == "__main__":
    main()
