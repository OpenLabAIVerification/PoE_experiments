"""Passive board telemetry for diagnostic jobs. The child never submits CUDA work."""
from contextlib import contextmanager
import os
from pathlib import Path
import select
import subprocess
import sys
import time

import numpy as np


@contextmanager
def observe(directory):
    dest = directory / "board.npy"
    assert not dest.exists()
    with subprocess.Popen([sys.executable, "-u", str(Path(__file__)), str(dest)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as process:
        try:
            if process.stdout.readline() != b"ready\n":
                raise RuntimeError("no board observer")
            yield
        finally:
            process.stdin.close()
            if process.wait(timeout=20):
                raise RuntimeError("NVML observation failed")


def main():
    import pynvml as nv
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"])
    interval = 2_000_000
    rows = []
    deadline = time.monotonic_ns()
    while True:
        t = time.monotonic_ns()
        sm = nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_SM)
        reasons = nv.nvmlDeviceGetCurrentClocksEventReasons(device)
        mem = nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_MEM)
        watts = nv.nvmlDeviceGetPowerUsage(device)
        temp = nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU)
        end = time.monotonic_ns()
        rows.append((t, end, sm, mem, reasons, watts, temp))
        if len(rows) == 1:
            print("ready", flush=True)
        deadline = max(deadline + interval, end)
        if select.select([sys.stdin], [], [], (deadline-end)/1e9)[0]:
            break
    nv.nvmlShutdown()
    with open(sys.argv[1], "xb") as f:
        np.save(f, np.asarray(rows, dtype=np.int64))


if __name__ == "__main__":
    main()
