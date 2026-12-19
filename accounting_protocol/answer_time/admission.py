"""Synthetic microbenchmark of a real prefill GEMM at an armed pause.

One serial worker stream. Compare an already raised host flag with a
real waiting response graph plus flag. A fourth arm submits the nonce
after the GEMM. No model or protocol receipt, and no new CUDA code here.
Use live/job.sh. --small is for compute-sanitizer, which can serialize
launches so it omits graphs that need a later go on another stream.
"""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import random
import select
import socket
import struct
import sys
import time

import numpy as np
import torch

import b3k
import gemm_gates as gates
import relay
import repeat_gemm
import responder
import responder_test
import rowmeta
import witness

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "interrupt_lab/live_gemm"))
import bench
sys.path.pop(0)
from time import monotonic_ns as now
from bench import require


def read(sock, typ):
    unpack = witness.FRAMES[typ]
    data = b""
    while len(data) < unpack.size + 1:
        part = sock.recv(unpack.size + 1 - len(data))
        require(part, "early EOF")
        data += part
    require(data[:1] == typ, "unexpected frame")
    return unpack.unpack(data[1:])


def wait_set(words):
    deadline = now() + 1_000_000_000
    while words[0] != 1:
        require(now() < deadline, "flag timeout")


def gap(ns):
    end = now() + ns
    while now() < end:
        pass


class Trial:
    def __init__(self, ctl, runtime, args):
        self.lib = bench.native()
        self.runtime, self.ctl, self.words = runtime, ctl, ctl.numpy()
        self.stream = torch.cuda.current_stream()
        self.image = responder_test.Static(32, 256, 24, fragmented=True)
        self.rsp = self.image.responder(ctl, p2=True)
        self.peer, self.server = socket.socketpair()
        self.peer.settimeout(8)
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for event in self.events:
            event.record()
        self.stream.synchronize()
        self.cid = 0
        self.small = args.small
        self.trace = args.relay if args.trace else None

    def start(self):
        if not self.small:
            self.rsp.start(self.server.fileno())
            self.rsp.announce(1, bytes(32))
            require(read(self.peer, b"S") == (1, 0, bytes(32)), "announcement")

    def finish(self, success):
        if not self.small:
            try:
                if success:
                    self.rsp.commit_gate(1)
                    self.stream.synchronize()
                    self.rsp.commit(1, bytes(32))
                    require(read(self.peer, b"C") == (1, bytes(32)), "commit")
            finally:
                if not success:
                    self.rsp.abort()
                self.rsp.stop()
        self.peer.close()
        self.server.close()
        self.rsp.check()
        return self.rsp.stages(), self.rsp.stats()

    def run(self, p, arm, rnd):
        p.out.fill_(float("nan"))
        if self.trace:
            self.runtime.progress[512:].zero_()
        self.stream.synchronize()
        probe = None
        row = dict(gid=p.gid, arm=arm, block=rnd)
        native = arm in ("before", "after")
        if native:
            nonce = os.urandom(32)
            msg = b"N" + witness.NONCE.pack(self.cid, nonce, b"lane128")
            row["cid"] = self.cid
            self.cid += 1
        if arm == "flag":
            evt = np.full(6, -1, dtype=np.int64)
            probe = self.lib.begin_probe(self.ctl.data_ptr(), evt.ctypes.data, 1, 0, 0)
        try:
            if arm in ("flag", "before"):
                t0 = now()
                if probe:
                    self.lib.arm_probe(probe)
                else:
                    self.peer.sendall(msg)
                wait_set(self.words)
                t1 = now()
                gap(20_000)
            self.events[0].record()
            launch = now()
            p.repeat()
            submitted = now()
            self.events[1].record()
            if arm == "after":
                gap(50_000)
                self.peer.sendall(msg)
                # The synthetic worker stops submitting after one GEMM.
                # A fallback enqueued before arming could also miss the
                # request. Wait for either arming or a completed reply.
                deadline = now() + 1_000_000_000
                while not self.words[0] and not select.select([self.peer], [], [], 0)[0]:
                    require(now() < deadline, "neither armed nor answered")
                if self.words[0]:
                    b3k.ext().gate(self.ctl.data_ptr(), 999)
            if native:
                cid, data = read(self.peer, b"R")
                step, gate, kind, root = struct.unpack("<Qq16s32s", data)
                require(cid == row["cid"] and step == 0 and kind.rstrip(b"\0") == b"lane128", "reply header")
                require(gate == p.gid or (arm == "after" and gate == 999), "wrong gate")
                row["gate"] = gate
            self.stream.synchronize()
        finally:
            if probe:
                self.lib.finish_probe(probe)
        row.update(submit=submitted-launch, elapsed=round(self.events[0].elapsed_time(self.events[1])*1e6))
        if arm in ("flag", "before"):
            row.update(lead=launch-t1, arm_width=t1-t0)
        if probe:
            require(evt[2:5].tolist() == [p.gid, 0, 0], "no park or bad adjacent words")
            row["wait"] = int(evt[1])
        if native:
            require(self.image.answer(nonce, gate) == root, "response root mismatch")
        bench.exact(p.out, p.ref)
        require(not self.words.any(), "control words not clear")
        raw = self.runtime.progress.cpu().numpy()
        require(raw[253] == 255 and raw[255] == 0, "unfinished work or uncleared relay")
        row["passes"] = int(raw[254])
        if self.trace:
            row["trace"] = relay.observe(raw, self.trace, row["elapsed"])
        require(row["passes"] in (1, 2) and (arm != "none" or row["passes"] == 1), "pass count")
        return row


def join(rows, stages):
    require(len(stages) == sum("cid" in r for r in rows), "stage count")
    for row in rows:
        if "cid" in row:
            cid, pending, gate, start, _, _, ready, _, _, gpu, started, parked = stages[row["cid"]].tolist()
            require((cid, pending, gate) == (row["cid"], 1, row["gate"]), "missing listener stages")
            require(min(started, parked) >= 0 and ready > start and gpu > 0, "missing timing")
            row.update(ready=ready-start, gpu=gpu, started=started, wait=parked)


@torch.inference_mode()
def measure(meta, args):
    from vllm import _custom_ops  # noqa: F401
    rng = random.Random(args.seed)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    ctl = responder_test.pause_words()
    relay.install(args.relay, args.trace)
    gates.install(b3k.ext().gate, ctl.data_ptr(), interrupt=True, repeat=True)
    live = gates._state["stop"]
    if args.trace:
        live.progress = torch.zeros(1536, dtype=torch.int32, device="cuda")
    meta.update(live.repeat.info)
    m = 4096 if args.small else 8192
    arms = ["none", "flag"] if args.small else ["none", "flag", "before", "after"]
    slots = [bench.Inputs(m, gid, gen, 1/64) for gid in (804, 26802)]
    for p in slots:
        require(repeat_gemm.schedule(m, p.gid) == "pp", "wrong schedule")
        p.repeat()
        bench.exact(p.out, p.ref)
    costs = {}
    if not (args.small or args.trace):
        for p in slots:
            other = bench.Inputs(m, p.gid+1000, gen, 1/80)
            costs[p.gid] = bench.timed([p, other], torch.cuda.current_stream(), 31)
            for slot in (p, other):
                bench.exact(slot.out, slot.ref)
    trial = Trial(ctl, live, args)
    rows, success = [], False
    trial.start()
    try:
        for i in range(-1, args.rounds):
            order = [(p, arm) for p in slots for arm in arms]
            rng.shuffle(order)
            for p, arm in order:
                try:
                    rows.append(trial.run(p, arm, i))
                except Exception:
                    print("Incomplete block", i, p.gid, arm, "after", len(rows), "successful trials")
                    raise
        success = True
    finally:
        stages, stats = trial.finish(success)
        gates.uninstall()
    join(rows, stages)
    for p in slots:
        for arm in arms:
            rr = [r for r in rows if r["gid"] == p.gid and r["arm"] == arm and r["block"] >= 0]
            print(p.gid, arm, "us", np.percentile([r.get("wait", r["elapsed"]) for r in rr],
                  [0, 50, 95, 100]).round()/1000, "second passes", sum(r["passes"] == 2 for r in rr))
    return dict(rows=rows, synthetic=True, exact=True, stats=stats, seed=args.seed, rounds=args.rounds, m=m,
                relay=args.relay, trace=args.trace, costs=costs,
                shape={p.gid: bench.stop.SHAPES[p.gid % 1000] for p in slots},
                static=dict(pages=32, lanes=256, steps=24, fragmented=True))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--relay", choices=["first", "last"], default="last")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--seed", type=int, default=943)
    parser.add_argument("--rounds", type=int, default=41)
    args = parser.parse_args()
    require(not args.out.exists() and os.environ.get("POE_JOB_ID") and args.rounds > 0, "scheduled job, new path")
    files = [*rowmeta.src_files(), *repeat_gemm.sources(), bench.HERE / "probe.cpp",
             BASE / "live/job.sh", BASE / "live/responder_p2.py", BASE / "side_by_side/chain.cu"]
    meta = rowmeta.meta(__file__, argv=["<OUT>", *sys.argv[2:]], extra_files=files)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 86 " if args.small else ""
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command=prefix + "python -u " + meta["command"], responder_sha256=responder.digest(True))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        result = measure(meta, args)
    result["meta"] = rowmeta.recheck(meta, __file__, files)
    with args.out.open("x") as f:
        print(json.dumps(result, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
