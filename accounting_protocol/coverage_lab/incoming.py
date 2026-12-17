"""Scheduled transfer tests over archived placements, plus a small real connector exercise."""
from argparse import ArgumentParser
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch

from checks import BASE, Row
import combined
import dispatch
import engine as e
import ingress
import transfer

sys.path.insert(0, str(BASE / "interrupt_lab/ingress"))
import bench

WIDTH = combined.PULL_ROWS


class Case(bench.Case):
    def __init__(self, case, kv, slab, gates):
        super().__init__(case, kv, slab, gates)
        self.pull = ingress.Pull(self.host, kv)

    def launch(self, width, probe=None):
        if width != WIDTH:
            return super().launch(width, probe)

        def gate(k):
            gid = combined.pull_gate(k)
            assert gid == bench.id_at(k)
            self.gates._gate(self.gates._ptr, gid)
            if probe is not None:
                probe(k)
            if k % 64 == 0:
                self.gates.checkpoint()

        self.pull.receive(self.kv, self.pull.prepare(self.parts), width, gate)


def connector(slab, gates):
    """Cross two independent source pairs mid-gate, end in a partial group, verify every visible byte."""
    kv = torch.full((e.LAYERS, 256, e.SLOT), 207, dtype=torch.uint8, device="cuda")
    lengths = [16, 32, 48, 16, 32]
    blocks = [8, 2, 5, 6, 9, 3, 10, 7, 1]
    slots = (np.array(blocks)[:, None]*e.BS + np.arange(e.BS)).reshape(-1)
    c = Case((1, lengths, slots), kv, slab, gates)
    c.pull.warm()
    md = SimpleNamespace(sources={i: i for i in c.host}, reqs_to_fill={
        i: (((s[::e.BS]//e.BS).tolist(),), len(s)) for i, s in c.parts})
    fake = SimpleNamespace(kv=kv, _connector_metadata=md)
    ref = torch.full_like(kv, 207)
    source = torch.cat([x.cuda() for x in c.host.values()], dim=1)
    dst = torch.tensor(slots, device="cuda")
    issued, log = [], []
    d = dispatch.Dispatch()
    d.arm(True, lambda: issued.append("announcement"))

    def gate(k):
        assert issued[0] == "announcement" and k == len(issued)
        gid = combined.pull_gate(k)
        gates._gate(gates._ptr, gid)
        done = combined.before_layer(gid, 0, len(slots), WIDTH)
        assert done == (0, min(len(slots), k*WIDTH))
        ref.index_copy_(1, dst[:done[1]], source[:, :done[1]])
        assert torch.equal(kv, ref)
        issued.append(k)

    transfer.step = dict(t=1, parts=c.parts, gate=gate, dispatch=d, pull=c.pull, prepared=c.pull.prepare(c.parts),
                         chunk=WIDTH, log=log)
    transfer.HostKVConnector.start_load_kv(fake, None)
    d.model()
    d.finish()
    assert transfer.step is None and issued == ["announcement", 1, 2, 3, 4, 5]
    assert log[0][:3] == (1, len(slots), 5)
    return dict(sources=len(lengths), rows=len(slots), prefixes=len(issued)-1, full_pool_match=True)


def main():
    p = ArgumentParser()
    p.add_argument("out", type=Path)
    size = p.add_mutually_exclusive_group()
    size.add_argument("--check", action="store_true")
    size.add_argument("--pilot", action="store_true")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--warm-s", type=float, default=1.)
    a = p.parse_args()
    assert min(a.rounds, a.trials) > 0 and a.warm_s >= 0
    a.widths = [WIDTH]
    row = Row(__file__, a, [*ingress.SOURCES, BASE / "pause_lab/park.cpp"])
    torch.manual_seed(bench.SEED)
    g = bench.GateBank()
    rng = np.random.default_rng(bench.SEED)
    roles = {} if a.check else {role: bench.load(Path(os.environ["CT"])/tag, role, a.pilot)
                                for role, tag in bench.SOURCES.items()}
    n = max([144] + [len(s) for cases, _, _ in roles.values() for _, _, s in cases])
    slab = torch.empty((n, e.LAYERS, e.SLOT), dtype=torch.uint8, pin_memory=True)
    for sub in slab.split(128):
        sub.numpy()[:] = rng.integers(0, 256, size=tuple(sub.shape), dtype=np.uint8)
    data = dict(seed=bench.SEED, check=a.check, pilot=a.pilot, connector=connector(slab, g),
                width=WIDTH, stock=bench.STOCK, rounds=a.rounds, trials=a.trials, warm_s=a.warm_s,
                hold_us=bench.HOLD_US, roles={})
    if not a.check:
        # Reuse the immutable validation, event and native timing harness.
        bench.Case = Case
        kv = torch.empty((e.LAYERS, e.BLOCKS*e.BS, e.SLOT), device="cuda", dtype=torch.uint8)
        for i, (role, (cases, window, receipt)) in enumerate(roles.items()):
            g.limit_submissions(window)
            rows = bench.measure(cases, kv, slab, g, a, [0, bench.STOCK, WIDTH], random.Random(bench.SEED+i))
            data["roles"][role] = dict(window=window, receipt=receipt, cases=rows)
    row.save(data)


if __name__ == "__main__":
    main()
