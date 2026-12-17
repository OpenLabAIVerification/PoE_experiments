"""Public metadata and fresh setup coin for each isolated benchmark."""
import json
import os
from pathlib import Path
import secrets
import subprocess

import blake3

import rowmeta
from filler import HERE, METHODS, S2W, SLOTS, commit, derive
from traces import OUT, ROLES, STUDY, source


class Sampler:
    """SM clock (MHz) and board power (W) of the job's GPU, polled by NVML every `period` seconds while active.
    Use: with sampler: <timed work>; then sampler.summary() gives the medians and ranges of that window."""

    def __init__(self, period=0.01):
        import pynvml
        pynvml.nvmlInit()
        dev = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        self.nvml = pynvml
        self.handle = (pynvml.nvmlDeviceGetHandleByUUID(dev) if dev.startswith("GPU-")
                       else pynvml.nvmlDeviceGetHandleByIndex(0))
        self.period = period
        self.samples = []

    def _poll(self):
        while not self.stop.wait(self.period):
            self.samples.append((self.nvml.nvmlDeviceGetClockInfo(self.handle, self.nvml.NVML_CLOCK_SM),
                                 self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000))

    def __enter__(self):
        import threading
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def summary(self):
        import statistics
        if not self.samples:
            return dict(samples=0)
        clk, pw = zip(*self.samples)
        return dict(samples=len(clk), sm_mhz_median=statistics.median(clk), sm_mhz_min=min(clk),
                    sm_mhz_max=max(clk), power_w_median=statistics.median(pw), power_w_max=max(pw))


def begin(script, extra=()):
    job = os.environ.get("POE_JOB_ID")
    if not job or Path(job).name != job:
        raise ValueError("use live/job.sh")
    files = [HERE / name for name in ("record.py", "traces.py", "filler.py", "fill.cu")]
    files += [STUDY / name for name in ("src/b3k.py", "src/rowmeta.py", "src/paths.py",
                                         "live/engine.py", "live/job.sh", "scripts/gpu_free.sh")]
    files += [S2W]
    files += [source(role) for role in ROLES] + list(extra)
    meta = rowmeta.meta(script, extra_files=files)
    meta.update(job_id=job, nvcc=subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1])
    # The board's public label (README, "Reading the rows"), never its index or UUID; set by the caller.
    board = os.environ.get("POE_BOARD_LABEL")
    if board:
        meta["board"] = board
    if not meta.get("gpu"):
        raise ValueError("GPU metadata unavailable")
    # In this simulation there is one process. A real authority would bind the
    # descriptor to the session before independently issuing the public coin.
    desc = json.dumps(meta["script_sha256"], separators=(",", ":"), sort_keys=True).encode()
    digest = blake3.blake3(desc).digest()
    bindings = {k: commit(k, SLOTS, digest) for k in METHODS}
    coin = secrets.token_bytes(32)
    setup = dict(descriptor=digest.hex(), commitments={k: v.hex() for k, v in bindings.items()},
                 public_coin=coin.hex())
    keys = {k: derive(v, coin) for k, v in bindings.items()}

    def finish(**kw):
        final = rowmeta.recheck(meta, script, files)
        path = OUT / f"{Path(script).stem}-{job}.json"
        with path.open("x") as f:
            json.dump(dict(meta=final, setup=setup, **kw), f, indent=2, allow_nan=False)
            f.write("\n")
        print("wrote", path.name, flush=True)

    return keys, finish
