"""Recreate chosen published prefill replies, vary prior work and time the same response again.

All private openings stay with the verifier. Each trial uses the original
logical memory, nonce and gate. The GPU allocation, schedule and clocks
cannot be recovered from historical evidence.
"""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import cycles
import monitor
import responder
import responder_test
import rowmeta

sys.path.insert(0, str(cycles.BASE / "coverage_lab"))
import full_replay as replay
import replay_prefill

REFERENCE = cycles.BASE / "results/coverage_demo"
# All four >3 ms witness replies in the published pair. Compare to four
# shorter replies in the same gate families, including another gate 51800.
CASES = {"pl2": (21, 184), "pl3": (6, 11, 66, 130, 171, 174)}
ARMS = ("copy", "gemm", "recover", "idle", "stall")


class Prelude:
    """Disjoint tensors only. Nothing here can write the reconstructed image."""
    def __init__(self):
        g = torch.Generator(device="cuda").manual_seed(17)
        self.a, self.b = [torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16,
                                       generator=g) for _ in range(2)]
        self.c = torch.empty_like(self.a)
        self.start, self.end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for _ in range(4):
            torch.mm(self.a, self.b, out=self.c)
            self.c.copy_(self.a)
        self.start.record()
        self.end.record()
        torch.cuda.synchronize()

    def before(self, arm):
        self.start.record()
        if arm in ("gemm", "recover"):
            for _ in range(128):
                torch.mm(self.a, self.b, out=self.c)
            if arm == "recover":
                torch.cuda.current_stream().synchronize()
                time.sleep(0.010)
        elif arm in ("copy", "stall"):
            for _ in range(1536):
                self.c.copy_(self.a)
        else:
            assert arm == "idle"
            torch.cuda.current_stream().synchronize()
            time.sleep(0.040)
        # Common final 64 MiB of copies. Drain all prior work before submission.
        self.c.copy_(self.b)
        self.c.copy_(self.a)
        self.end.record()
        self.end.synchronize()
        return time.monotonic_ns()

    def elapsed_ns(self):
        return round(self.start.elapsed_time(self.end) * 1e6)


def trials(args):
    targets = CASES[args.selection]
    stage = np.load(args.run / "reply_stages.npy")
    public = json.loads((REFERENCE / "rounds" / (args.selection + ".detail.json")).read_bytes())
    assert np.array_equal(stage[:, 9], public["replies"]["gpu"])
    assert np.array_equal(stage[:, 2], public["replies"]["gate"])
    arms = ARMS if args.sampled else ARMS[:-1]
    assert len(arms)*args.blocks*len(targets) <= cycles.CAPACITY
    rng = random.Random(args.seed)
    rows = []
    seen = []

    class Replay(replay.Replies):
        worker = None

        def __call__(self, c, *args0, **kwargs):
            super().__call__(c, *args0, **kwargs)
            cid = c["cid"]
            if cid not in targets:
                return
            assert c["gate"] == stage[cid, 2] and c["T"] == public["replies"]["t"][cid]
            seen.append(cid)
            im = self.image
            expected = im.ch.ck.cpu()
            assert expected.nbytes == 20_275_200
            if self.worker is None:
                self.ctl = responder_test.pause_words()
                self.worker = responder.Responder(self.ctl.data_ptr(), im.ch, im.kt["resp"],
                                                  im.ch_scratch, im.response, p2=True)
                self.prelude = Prelude()
            print("Recreated", cid, "gate", c["gate"], "historical GPU ns", stage[cid, 9], flush=True)
            for block in range(args.blocks):
                order = list(arms)
                rng.shuffle(order)
                for arm in order:
                    im.ch.ck.fill_(-1)
                    im.response.zero_()
                    torch.cuda.synchronize()
                    if args.sampled:
                        self.worker.x.answer_stall(4000 if arm == "stall" else 0)
                    ready = self.prelude.before(arm)
                    cpu0 = time.thread_time_ns()
                    wall0 = time.monotonic_ns()
                    result, device_ns = self.worker.run(c["nonce"], c["gate"])
                    wall1 = time.monotonic_ns()
                    cpu1 = time.thread_time_ns()
                    assert result == c["response"] and device_ns > 0
                    assert torch.equal(expected, im.ch.ck.cpu())
                    rows.append(dict(cid=cid, block=block, arm=arm, prior=self.prelude.elapsed_ns(),
                                     ready=ready, submit=wall0, complete=wall1,
                                     cpu=cpu1-cpu0, gpu=device_ns))
            if cid == targets[-1]:
                self.worker.stop()
                if args.sampled:
                    records, ids, attrs = cycles.read(264)
                    assert not len(ids) and len(records) == len(rows)
                    cycles.intervals(records)
                    with (args.directory / "clocks.npz").open("xb") as f:
                        np.savez(f, clocks=records, attrs=attrs)
                self.prelude = None

    return Replay, rows, seen


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--selection", choices=CASES, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=36)
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--sampled", action="store_true")
    args = parser.parse_args()
    if args.directory.exists() or not os.getenv("POE_JOB_ID") or args.blocks < 1:
        parser.error("use a new path and a scheduled job")
    os.umask(0o077)
    args.directory.mkdir(mode=0o700)
    end = json.loads((REFERENCE / "endpoints" / (args.selection + ".json")).read_bytes())
    summary = json.loads((args.run / "summary.json").read_bytes())
    assert summary["meta"]["job_id"] == end["job_id"]
    assert summary["meta"]["responder_sha256"] == responder.digest(True)
    if args.sampled:
        cycles.install()
    cls, rows, seen = trials(args)
    old_open, old_meta, files = replay.e.open_engine, rowmeta.meta, rowmeta.src_files
    stats = {}

    def init(*, connector):
        assert not connector and not stats
        llm = old_open(connector=False)
        stats["release"] = replay_prefill.release(llm)
        return llm

    def meta(*a, **kwargs):
        m = old_meta(*a, **kwargs)
        cmd = ["answer_time/condition.py", "<RUN>", "<DIR>", "--selection", args.selection,
               "--bank", "<BANK>", "--blocks", str(args.blocks), "--seed", str(args.seed)]
        if args.sampled:
            cmd.append("--sampled")
        m.update(prefill_cache=stats["release"], command=" ".join(cmd), responder_sha256=responder.digest(True))
        return m

    extra = [__file__, cycles.BASE / "side_by_side/chain.cu", cycles.BASE / "live/responder_p2.py"]
    if args.sampled:
        extra.append(cycles.instrument.HEADER)
    job = SimpleNamespace(run=args.run, bank=args.bank, unit="prefill", receipt=end["receipt"],
                          out=args.directory / "verified.json", calibration=REFERENCE / "reference/pc02.json")
    with (patch.object(replay.e, "open_engine", init), patch.object(replay, "Replies", cls),
          patch.object(rowmeta, "meta", meta), patch.object(rowmeta, "src_files", lambda: files()+extra),
          monitor.observe(args.directory)):
        replay.run(job)
    assert tuple(seen) == CASES[args.selection]
    with (args.directory / "trials.json").open("x") as f:
        json.dump(dict(selection=args.selection, blocks=args.blocks, sampled=args.sampled, seed=args.seed,
                       checkpoints=len(rows), responses=len(rows), rows=rows), f)
    print("Matched all checkpoints and responses", len(rows), flush=True)


if __name__ == "__main__":
    main()
