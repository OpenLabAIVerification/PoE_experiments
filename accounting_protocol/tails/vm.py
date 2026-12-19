"""CPU observer for host-wide NUMA PTE update counters. Keep unfiltered observations private."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import time

COUNTER = re.compile(rb"\bnuma_pte_updates (\d+)")


def collect(directory, pid):
    log = directory / "witness.log"
    proc = Path("/proc") / pid
    while not log.exists():
        if not proc.exists():
            raise SystemExit("worker exited before serving")
        time.sleep(.01)
    samples, prev, changes = 0, None, []
    done = directory / "listener.npy"
    with open("/proc/vmstat", "rb", buffering=0) as vm:
        while proc.exists() and not done.exists():
            t = time.monotonic_ns()
            v = int(COUNTER.search(os.pread(vm.fileno(), 8192, 0))[1])
            end = time.monotonic_ns()
            if samples and v != prev:
                changes.append([v - prev, start, end])
            prev, start = v, t
            samples += 1
            time.sleep(.0009)
    with (directory / "vm.json").open("x") as f:
        json.dump(dict(script=sha256(Path(__file__).read_bytes()).hexdigest(), samples=samples,
                       command="python -S tails/vm.py <OUT> <PID>", changes=changes), f)


if __name__ == "__main__":
    os.umask(0o077)
    collect(Path(sys.argv[1]), sys.argv[2])
