"""First-gate exposure with the worker's prevalidated transfer list."""
from argparse import ArgumentParser
import os
from pathlib import Path
import time

import numpy as np
import torch

from checks import BASE, Row
from incoming import Case, WIDTH, bench, combined, e, ingress


class Prepared(Case):
    def launch(self, width, probe=None):
        assert width == WIDTH

        def gate(k):
            self.gates._gate(self.gates._ptr, combined.pull_gate(k))
            if probe is not None:
                probe(k)
            if k % 64 == 0:
                self.gates.checkpoint()

        self.pull.receive(self.kv, self.prepared, width, gate)


def main():
    p = ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=3)
    p.set_defaults(check=False)
    a = p.parse_args()
    assert a.rounds >= 1
    row = Row(__file__, a, [*ingress.SOURCES, BASE / "pause_lab/park.cpp"])
    roles = {role: bench.load(Path(os.environ["CT"])/tag, role, False) for role, tag in bench.SOURCES.items()}
    n = max(len(s) for cases, _, _ in roles.values() for _, _, s in cases)
    slab = torch.empty((n, e.LAYERS, e.SLOT), dtype=torch.uint8, pin_memory=True)
    rng = np.random.default_rng(bench.SEED)
    for sub in slab.split(128):
        sub.numpy()[:] = rng.integers(0, 256, size=tuple(sub.shape), dtype=np.uint8)
    g = bench.GateBank()
    kv = torch.empty((e.LAYERS, e.BLOCKS*e.BS, e.SLOT), device="cuda", dtype=torch.uint8)
    data = dict(seed=bench.SEED, width=WIDTH, rounds=a.rounds, hold_us=bench.HOLD_US, roles={})
    for role, (cases, window, receipt) in roles.items():
        g.limit_submissions(window)
        rows = []
        for case in cases:
            c = Prepared(case, kv, slab, g)
            c.prepared = c.pull.prepare(c.parts)
            checks = c.validate([WIDTH])
            trials = []
            for i in range(a.rounds):
                for delay in ([0, 25000] if i % 2 == 0 else [25000, 0]):
                    start = time.perf_counter_ns()
                    c.prepared = c.pull.prepare(c.parts)
                    ns = time.perf_counter_ns()-start
                    trials.append(dict(prepare_ns=ns, **c.native(WIDTH, delay)))
            rows.append(dict(step=c.step, rows=c.n, checks=checks, trials=trials))
        data["roles"][role] = dict(window=window, receipt=receipt, cases=rows)
        print(role, len(rows), flush=True)
    row.save(data)


if __name__ == "__main__":
    main()
