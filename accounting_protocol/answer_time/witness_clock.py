"""Passive witness diagnostics for a dedicated local run.

The normal child still owns the socket, nonce generation, arrival schedule,
clock, reply reading, witness log and receipt. Preserve its monotonic origin
separately. Sample scheduler accounting just outside each timed exchange.
"""
import json
import os
from pathlib import Path
import resource
import runpy
import sys
import time
from unittest.mock import patch

import witness_proc


def install(online):
    class ObservedLink(online.Link):
        def __init__(self, *args, **kwargs):
            # Link passes its module's __file__ to a new Python process.
            with patch.object(witness_proc, "__file__", str(Path(__file__).resolve())):
                super().__init__(*args, **kwargs)
    online.Link = ObservedLink


def main():
    path = Path(sys.argv[2]).with_name("witness_clock.json")
    rows = []
    origins = []
    fd = os.open("/proc/thread-self/schedstat", os.O_RDONLY)

    def sample():
        a = time.monotonic_ns()
        run, delay, slices = (int(x) for x in os.pread(fd, 192, 0).split())
        usage = resource.getrusage(resource.RUSAGE_THREAD)
        return [a, run, delay, slices, usage.ru_nivcsw, usage.ru_nvcsw, usage.ru_minflt, time.monotonic_ns()]

    class Observed(witness_proc.W.Witness):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            origins.append(self.origin)

        def issue(self, scheduled_ns=None):
            self.before_issue = sample()
            return super().issue(scheduled_ns)

        def receive_reply(self, cid, rb, now=None):
            assert now is not None
            rows.append([cid, self.before_issue, sample()])
            return super().receive_reply(cid, rb, now)

    try:
        # Run the unmodified command-line entry point in this process.
        with patch.object(witness_proc.W, "Witness", Observed):
            runpy.run_path(witness_proc.__file__, run_name="__main__")
    finally:
        os.close(fd)
        origin, = origins
        with path.open("x") as f:
            json.dump(dict(origin=origin, rows=rows), f)


if __name__ == "__main__":
    main()
