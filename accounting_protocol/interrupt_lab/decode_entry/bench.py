"""Synthetic decode preparation. Local socketpair, real responder, gate and page write. No model or witness."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import random
import socket
import struct
import subprocess
import sys
from time import monotonic_ns as now

import torch

import b3k
import chal
import decode_entry
from fixture import clean, Runner
import responder
import responder_p2
import responder_test
import rowmeta

BASE = Path(__file__).resolve().parents[2]
KIND = b"lane128".ljust(16, b"\0")
SEED = 2401
HOLDS = {"prepare": 1_500_000, "queued": 125_000, "race": 0}


class Bench:
    def __init__(self, check):
        self.worker = torch.cuda.current_stream()
        self.ctl = responder_test.pause_words()
        self.words = self.ctl.numpy()
        self.img = responder_test.Static(32, 256, 24) if check else responder_test.Static(4096, 4224, 600)
        self.page = self.img.buf[:chal.PAGE]
        self.page.fill_(1)
        self.worker.synchronize()
        self.rsp = self.img.responder(self.ctl, p2=True)
        self.entry = decode_entry.Entry(self.rsp)
        self.runner = Runner(self.submit)
        self.gate = b3k.ext().gate
        self.body()
        self.rsp.commit_gate(0)
        self.worker.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.worker):
            self.body()
        self.graph.replay()
        self.worker.synchronize()
        self.server, self.peer = socket.socketpair()
        self.peer.settimeout(30)
        self.step, self.so = clean(0)
        self.cid = 0
        self.rng = random.Random(SEED)
        self.sched, self.chain = bytes(32), bytes(range(32))
        self.post = None

    def body(self):
        self.gate(self.ctl.data_ptr(), 804)
        self.page.fill_(2)

    def submit(self):
        self.submit_ns = now()
        if self.post is not None:
            # Deterministic test of a nonce just after close. Wait for the ordinary
            # GPU pause request before replay. Never used under memcheck.
            self.peer.sendall(self.post)
            deadline = now() + 2_000_000_000
            while not self.words[0]:
                if now() >= deadline:
                    self.rsp.check()
                    raise TimeoutError("GPU gates never armed")
            self.post = None
        self.graph.replay()

    def recv(self, n):
        out = bytearray()
        while len(out) < n:
            data = self.peer.recv(n-len(out))
            if not data:
                raise RuntimeError("local socket closed")
            out.extend(data)
        return bytes(out)

    def reply(self):
        cid, t, gate, kind, digest = struct.unpack("<QQq16s32s", self.recv(72))
        assert kind == KIND and cid == self.cid
        self.cid += 1
        return cid, t, gate, digest

    def run(self, case):
        enabled = self.entry.active
        self.step.t += 1
        t = self.step.t
        count = 0 if case == "silent" else 2 if case in ("queued", "twice") else 1
        nonces = [self.rng.randbytes(32) for _ in range(count)]
        packets = [struct.pack("<cQ32s16s", b"N", self.cid+i, n, KIND) for i, n in enumerate(nonces)]
        self.page.fill_(1)
        self.worker.synchronize()
        waits = self.entry.waits
        start = now()
        if enabled:
            self.entry.announce(self.step, self.sched, self.so)
        else:
            self.rsp.announce(t, self.sched)
        announced = now()
        assert self.recv(45) == struct.pack("<cQI32s", b"S", t, 0, self.sched)
        frames = []
        if case in HOLDS:
            self.peer.sendall(b"".join(packets))
            end = now() + HOLDS[case]
            while now() < end:
                pass
        elif case == "twice":
            # Start-before-launch only, including under memcheck.
            for packet in packets:
                self.peer.sendall(packet)
                assert self.recv(1) == b"R"
                frames.append(self.reply())
        elif case == "closed":
            self.post = packets[0]
        else:
            assert case == "silent"
        ready = now()
        self.runner._model_forward()
        self.rsp.commit_gate(t)
        self.worker.synchronize()
        self.rsp.commit(t, self.chain)
        done = now()
        before_commit = None
        while before_commit is None or len(frames) < count:
            tag = self.recv(1)
            if tag == b"R":
                frames.append(self.reply())
            else:
                assert tag == b"C" and before_commit is None
                assert self.recv(40) == struct.pack("<Q32s", t, self.chain)
                before_commit = len(frames)
        self.rsp.check()
        assert self.words.tolist() == [0, 0, t, 0] and self.entry.t is None
        sample = dict(case=case, entry=enabled, waited=self.entry.waits > waits, t=t,
                      announce_ns=announced-start, prep_ns=ready-announced,
                      dispatch_ns=self.submit_ns-ready, step_ns=done-start, replies=[])
        if not frames:
            return sample
        # Recompute each answer via the ordinary Python challenge on both sides
        # of the graph's page write, including races won by -1 or the commit.
        for i, ((cid, step, g, digest), nonce) in enumerate(zip(frames, nonces, strict=True)):
            gate = None if g == responder.NO_GATE else g
            if i < before_commit:
                assert step == t-1 and gate in (804, -1)
            else:
                assert step == t and gate is None
            self.page.fill_(2)
            self.worker.synchronize()
            after = self.img.answer(nonce, gate)
            self.page.fill_(1)
            self.worker.synchronize()
            before = self.img.answer(nonce, gate)
            assert before != after and digest == (before if gate == 804 else after)
            sample["replies"].append(dict(cid=cid, gate=gate, commit=step, submit_ns=self.submit_ns))
        return sample

    def attach(self, samples):
        stages = self.rsp.stages().tolist()
        assert len(stages) == self.cid == self.rsp.stats()["replies"]
        for row in samples:
            for r in row["replies"]:
                cid, pending, gate, a, b, c, d, e, f, gpu, start, park = stages[r["cid"]]
                assert cid == r["cid"] and gate == (-2 if r["gate"] is None else r["gate"])
                early = gate == 804 and park == -1
                submit = r.pop("submit_ns")
                if early:
                    assert row["entry"] and pending and e <= submit
                r.update(early=early, pending=pending, lock_ns=b-a, handoff_ns=c-b, gate_ns=d-c,
                         answer_ns=e-d, send_ns=f-e, gpu_ns=gpu, start_ns=start, park_ns=park,
                         submit_after_done_ns=submit-e)
            if row["case"] == "twice":
                assert all(r["early"] for r in row["replies"])
            if row["case"] == "closed":
                assert row["replies"][0]["gate"] == 804 and not row["replies"][0]["early"]
            if row["waited"]:
                assert any(r["early"] for r in row["replies"])


def measure(x, args):
    silent, samples = [], []
    x.rsp.start(x.server.fileno())
    try:
        # A real graph replay and commit gate on every silent step. Include the
        # Python eligibility check and wrapper in the host cost of opting in.
        for i in range(args.rounds):
            order = (False, True, True, False) if i % 2 == 0 else (True, False, False, True)
            for j, entry in enumerate(order):
                with x.entry.installed(x.runner) if entry else contextlib.nullcontext():
                    x.run("silent")  # warm up both paths
                    batch = [x.run("silent") for _ in range(args.silent)]
                    silent.append(dict(round=i, entry=entry, n=len(batch),
                                       host_ns=sum(r["announce_ns"]+r["dispatch_ns"] for r in batch),
                                       step_ns=sum(r["step_ns"] for r in batch)))
                    cases = [] if args.check else ["prepare"] * args.trials
                    if entry and j == order.index(True):
                        cases.extend(["twice"] if args.check else ["twice", "closed", "queued", "race"])
                    for case in cases:
                        samples.append(dict(round=i, **x.run(case)))
    except BaseException:
        x.rsp.abort()
        raise
    finally:
        x.rsp.stop()
        x.server.close()
        x.peer.close()
    x.rsp.check()
    x.attach(samples)
    return dict(samples=samples, silent=silent, stats=x.rsp.stats(), entry_steps=x.entry.steps,
                entry_waits=x.entry.waits, pre_and_post_roots_distinguished=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--silent", type=int, default=128)
    a = p.parse_args()
    if a.check:
        a.rounds, a.trials, a.silent = 1, 0, 1
    assert __debug__ and a.rounds > 0 and a.silent > 0 and (a.check or a.trials > 0)
    assert not a.out.exists() and os.environ.get("POE_JOB_ID") and not os.getenv("B3K_DB")
    files = rowmeta.src_files() + [BASE/"live/job.sh", responder_p2.CHAIN]
    meta = rowmeta.meta(__file__, argv=["<OUT>", *sys.argv[2:]], extra_files=files)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if a.check else ""
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command=prefix+"python -u "+meta["command"], responder_sha256=responder.digest(p2=True),
                nvcc=subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1])
    with torch.cuda.stream(torch.cuda.Stream()):
        x = Bench(a.check)
        data = measure(x, a)
    data.update(seed=SEED, check=a.check, rounds=a.rounds, trials=a.trials, holds_ns=HOLDS,
                lanes=x.img.ch.nlanes, rounds_per_lane=x.img.ch.S, slices=x.img.ch.G,
                pages=x.img.ch.pt.numel(), page_bytes=chal.PAGE, meta=rowmeta.recheck(meta, __file__, files))
    with a.out.open("x") as f:
        print(json.dumps(data, allow_nan=False, separators=(",", ":")), file=f)
    print("ok", len(data["samples"]), "samples", data["entry_waits"], "busy closes", flush=True)


if __name__ == "__main__":
    main()
