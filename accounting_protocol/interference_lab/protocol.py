"""Common event plan, timing and job provenance. No CUDA imports in the driver."""
from importlib import metadata
import json
import os
from pathlib import Path
import platform
from random import Random
import time

GIB = 1 << 30
SIZES = (0, 1, 8, 48)
HOST = ("alloc", "register")
RELEASE = ("explicit", "held")
SCRIPT = "interference_lab"
SOURCES = [f"{SCRIPT}/{name}.py" for name in ("run", "protocol", "aggressor", "victim")]
SOURCES += ["live/job.sh", "scripts/gpu_free.sh", "src/rowmeta.py", "src/paths.py", "live/engine.py"]


def plan(seed, rounds, commit_calls=False, repeat_tail=False, remaining=False, allocations=False):
    """Shuffle complete blocks. Keep the final engine trial last if present."""
    tests = [(kind, size, mode) for kind in HOST for size in SIZES for mode in RELEASE]
    tests += [("device", 48, mode) for mode in RELEASE]
    tests += [(kind, 0, "") for kind in ("context", "smi", "engine")]
    if commit_calls:
        focused = [(kind, 48, mode) for kind in HOST for mode in RELEASE]
        focused += [("alloc", size, "held") for size in (0, 1, 8)]
        focused += [("device", 48, "held"), ("smi", 0, "")]
        tests = [t for t in tests if t not in focused] if remaining else focused
    elif allocations:
        tests = [("alloc", size, mode) for size in (0, 48) for mode in RELEASE]
    elif repeat_tail:
        # The grid's final trials may have overlapped a new job on the node.
        tests = [("register", 48, "held"), ("alloc", 1, "explicit"),
                 ("register", 1, "explicit"), ("engine", 0, "")]
    rng = Random(seed)
    blocks = []
    for r in range(rounds):
        block = tests.copy()
        engine_last = r == rounds - 1 and block[-1][0] == "engine"
        if engine_last:
            block.pop()
        rng.shuffle(block)
        if engine_last:
            block.append(tests[-1])
        blocks.append([dict(kind=kind, gib=size, mode=mode) for kind, size, mode in block])
    return blocks


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def directory():
    return Path(os.environ["INTERFERENCE_RUN"])


def guard():
    """Catch another live/job.sh user, including a job that started after preflight."""
    here = Path(os.environ["POE_SCRATCH"])
    ours = {f"live-lock-{os.environ[k]}" for k in ("GPU_A", "GPU_C")}
    locks = set()
    for path in here.glob("live-lock-*"):
        if path.name not in ours:
            info = path.stat()
            locks.add((os.major(info.st_dev), os.minor(info.st_dev), info.st_ino))
    for line in Path("/proc/locks").read_text().splitlines():
        # A waiting lock (with "->") has a holder listed separately.
        fields = line.split()
        if fields[1] == "FLOCK":
            major, minor, inode = fields[5].split(":")
            if (int(major, 16), int(minor, 16), int(inode)) in locks:
                raise RuntimeError("another live job is running")
    if (directory() / "stop").exists():
        raise RuntimeError("driver requested stop")


def job(board, command):
    import rowmeta

    job_id = os.environ["POE_JOB_ID"]
    info = rowmeta.gpu()
    if not info.get("gpu"):
        raise RuntimeError("missing board metadata")
    return dict(job_id=job_id, board=board, command=command,
                script_sha256=rowmeta.hashes(SOURCES[0], SOURCES[1:]),
                python=platform.python_version(), torch=metadata.version("torch"),
                vllm=metadata.version("vllm"), cuda_runtime=metadata.version("nvidia-cuda-runtime-cu12"),
                **info)


def stamp():
    return {"wall_ns": time.time_ns(), "start_ns": time.monotonic_ns()}


def finish(event):
    return dict(event, end_ns=time.monotonic_ns())
