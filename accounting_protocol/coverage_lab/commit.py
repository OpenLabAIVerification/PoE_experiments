"""Isolated test of the worker's publication code with the real p2 responder."""
from argparse import ArgumentParser
import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import blake3
import torch

from checks import BASE, Row
import b3k
import publication
import responder
import responder_p2
import seedfill

sys.path.insert(0, str(BASE / "interrupt_lab/commit_gate"))
import bench


class Fixture(bench.Fixture):
    def outputs(self, step):
        # All published bytes and row records. The private KV digest array
        # now holds hidden digests instead. It is never a challenge input.
        return self.led, self.hid, self.rec[:len(step.rows)]

    def stage(self, step, probe=None):
        rsp = self.rsp
        if probe:
            probe("entry")

            def last(t):
                probe("final")
                self.rsp.commit_gate(t)

            rsp = SimpleNamespace(commit_gate=last)
        return self.pub.commit(step, self.hidden, self.prev, rsp, self.ctl.data_ptr())


def tails(x, check):
    """Every possible half-block tail plus both sides of the reduction and transfer boundaries."""
    sizes = [*range(33, 65), 65, 95, 96, 97, 257, 8191, 8192, 8193, 32767, 32768, 32769, 65537]
    if not check:
        sizes += [65536, 393215, 393216]
    n = max(sizes)
    test = copy.copy(x.pub)
    test.x = buf = copy.copy(x)
    buf.rec = torch.randint(0, 1 << 30, (n, 8), dtype=torch.int32, device="cuda")
    buf.rec_host = torch.empty_like(buf.rec, device="cpu", pin_memory=True)
    buf.ld_scratch = b3k.root_scratch(((n+31)//32)*1024)
    rows = buf.rec.cpu().numpy()
    for k in sizes:
        test._export(k, x.ctl.data_ptr())
        torch.cuda.current_stream().synchronize()
        assert (buf.rec_host.numpy()[:k] == rows[:k]).all()
        assert test.digest.numpy().tobytes() == blake3.blake3(rows[:k].tobytes(), key=x.keys["dstep"]).digest()
    return sizes


def main():
    p = ArgumentParser()
    p.add_argument("out", type=Path)
    size = p.add_mutually_exclusive_group()
    size.add_argument("--check", action="store_true")
    size.add_argument("--pilot", action="store_true")
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--trials", type=int, default=6)
    a = p.parse_args()
    assert min(a.rounds, a.trials) > 0 and not os.getenv("B3K_DB")
    row = Row(__file__, a, [bench.SOURCE, responder_p2.CHAIN, Path(seedfill.lab.__file__), *seedfill.SOURCES,
                            *publication.SOURCES])
    row.meta["responder_sha256"] = responder.digest(p2=True)
    cases = bench.placements(Path(os.environ["CT"]), a.check)
    if a.pilot:
        cases = [(role, i, s) for role, i, s in cases if i in {"prefill": (4, 6, 60), "decode": (5, 28, 2721)}[role]]
    x = Fixture(a.check, max(max(len(s.rows), len(s.rs)) for _, _, s in cases))
    x.pub = publication.Publication(x)
    x.pub.warm(x.ctl.data_ptr())
    with torch.cuda.stream(torch.cuda.Stream()):
        sizes = tails(x, a.check)
        print("matched record digests", len(sizes), flush=True)
        data = bench.reduced(x, cases) if a.check else bench.measure(x, cases, a)
    if not a.check:
        for c in data["cases"]:
            c["device_digest"] = c["imports"] + c["new"] > 32
    data.update(seed=bench.SEED, slots=x.slot_count, chunk=x.pub.chunk, sizes=sizes, extra_device_bytes=x.pub.dk.nbytes,
                extra_host_bytes=x.pub.digest.nbytes+x.pub.seen.nbytes, check=a.check, pilot=a.pilot,
                pages=len(x.ch.pt), lanes=x.ch.nlanes, rounds_per_lane=x.ch.S)
    row.save(data)


if __name__ == "__main__":
    main()
