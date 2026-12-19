"""Bracket changes to the worker's process-wide NUMA scan sequence from a CPU-only child."""
import json
import os
from pathlib import Path
import re
import select
import sys
import time

SCAN = re.compile(rb"mm->numa_scan_seq\s*:\s*(\d+)")


def watch(pid, dest):
    poll = select.poll()
    poll.register(0, select.POLLIN | select.POLLHUP)
    brackets, samples = [], 0
    with open(f"/proc/{pid}/sched", "rb", buffering=0) as sched:
        while not poll.poll(0):
            before = time.monotonic_ns()
            data = os.pread(sched.fileno(), 8192, 0)
            after = time.monotonic_ns()
            seq = int(SCAN.search(data)[1])
            if not samples:
                print("ready", flush=True)
            elif seq != prev:
                brackets.append([seq - prev, previous, after])
            prev, previous = seq, before
            samples += 1
            time.sleep(.0001)
    with dest.open("x") as f:
        json.dump(dict(brackets=brackets, samples=samples), f)


if __name__ == "__main__":
    watch(int(sys.argv[1]), Path(sys.argv[2]))
