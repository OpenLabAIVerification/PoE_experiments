"""Synthetic pressure on the prefill entry. Use after the reduced responder check.

A small immutable image and the real native responder exercise the two
boundaries, including a close concurrent with receipt. Each step uses one
new challenge. The peer only drives the responder. No protocol receipts.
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
from time import monotonic_ns as now

import numpy as np
import torch

from admission import gap, read, require, wait_set
import b3k
import entry
import responder
import responder_test
import rowmeta
import witness

ARMS = ("ordinary", "armed", "inside", "race", "closed")
PREPARATION_NS = 1_000_000


def serve(peer, img, rsp, ctl, stream, rounds, rng):
    words, ptr = ctl.numpy(), ctl.data_ptr()
    gate = b3k.ext().gate
    rows = []
    for block in range(rounds):
        for arm in rng.sample(ARMS, len(ARMS)):
            cid = len(rows)
            t = cid+1
            nonce = os.urandom(32)
            msg = b"N"+witness.NONCE.pack(cid, nonce, b"lane128")
            img.ch.ck.fill_(-1)
            img.response.zero_()
            stream.synchronize()
            rsp.announce(t, bytes(32))
            require(read(peer, b"S") == (t, 0, bytes(32)), "announcement")
            bridge = busy = False
            if arm in ("inside", "race", "closed"):
                require(not entry.open_entry(rsp, ptr, t), "unexpected armed nonce")
                if arm == "closed":
                    require(not rsp.close_entry(t), "unexpected busy close")
            peer.sendall(msg)
            if arm in ("ordinary", "armed", "closed"):
                wait_set(words)
                if arm == "armed":
                    bridge = entry.open_entry(rsp, ptr, t)
                    require(bridge, "lost an already raised flag")
            if arm in ("ordinary", "armed", "inside"):
                gap(PREPARATION_NS)
            if arm == "race":
                gap([0, 5_000, 20_000][block % 3])
            closing = now()
            if arm in ("armed", "inside", "race"):
                busy = rsp.close_entry(t)
            closed = now()
            if arm in ("ordinary", "closed"):
                gate(ptr, 804)
            elif arm != "armed":
                # Close may win. The fallback GPU gate is then necessary.
                deadline = now()+1_000_000_000
                while not words[0] and not select.select([peer], [], [], 0)[0]:
                    require(now() < deadline, "neither claimed nor armed")
                if words[0]:
                    gate(ptr, 804)
            actual, data = read(peer, b"R")
            step, gid, kind, root = struct.unpack("<Qq16s32s", data)
            require(actual == cid and step == cid and gid == 804 and kind.rstrip(b"\0") == b"lane128", "reply")
            stream.synchronize()
            ck = img.ch.ck.cpu()
            require(img.answer(nonce, gid) == root and torch.equal(img.ch.ck.cpu(), ck), "root or checkpoints")
            require(not words[:2].any(), "pause still active")
            rsp.commit_gate(t)
            stream.synchronize()
            rsp.commit(t, bytes(32))
            require(read(peer, b"C") == (t, bytes(32)), "commit")
            rows.append(dict(block=block, cid=cid, arm=arm, bridge=bridge, busy=busy,
                             closing=closing, closed=closed))
    return rows


@torch.inference_mode()
def measure(rounds, seed):
    stream = torch.cuda.current_stream()
    img = responder_test.Static(32, 256, 24, fragmented=True)
    ctl = responder_test.pause_words()
    rsp = img.responder(ctl, p2=True)
    b3k.ext().gate(ctl.data_ptr(), 804)
    rsp.commit_gate(0)
    stream.synchronize()
    peer, server = socket.socketpair()
    with peer, server:
        peer.settimeout(8)
        rsp.start(server.fileno())
        try:
            rows = serve(peer, img, rsp, ctl, stream, rounds, random.Random(seed))
        except BaseException:
            rsp.abort()
            raise
        finally:
            rsp.stop()
    rsp.check()
    stats = rsp.stats()
    require(stats["retries"] == 0 and stats["replies"] == len(rows), "retry or lost nonce")
    for row, stamp in zip(rows, rsp.stages().tolist(), strict=True):
        cid, pending, gate, start, _, _, ready, done, _, gpu, _, park = stamp
        require((cid, pending, gate) == (row["cid"], 1, 804), "stage mismatch")
        if row["arm"] in ("closed", "armed", "ordinary"):
            require(park >= 0, "missing GPU park")
        if row["busy"]:
            require(park == -1 and done <= row["closed"], "close did not drain claim")
        closing, closed = row.pop("closing"), row.pop("closed")
        row.update(ready=ready-start, gpu=gpu, parked=park >= 0, close=closed-closing, done_to_close=closed-done)
    for arm in ARMS:
        a = [r for r in rows if r["arm"] == arm]
        print(arm, "count, parked, busy", len(a), sum(r["parked"] for r in a), sum(r["busy"] for r in a),
              "ready us", np.percentile([r["ready"] for r in a], [0, 50, 99, 100])/1000)
    return dict(rows=rows, synthetic=True, roots_and_checkpoints=True, seed=seed, rounds=rounds, stats=stats,
                static=dict(pages=32, lanes=256, steps=24, fragmented=True), preparation=PREPARATION_NS)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=101)
    parser.add_argument("--seed", type=int, default=112)
    args = parser.parse_args()
    require(not args.out.exists() and os.environ.get("POE_JOB_ID") and args.rounds > 0, "scheduled job, new path")
    with entry.host_method():
        entry.balance.apply()
        files = rowmeta.src_files()+[entry.cycles.BASE/"live/job.sh", entry.balance.responder_p2.CHAIN]
        meta = rowmeta.meta(__file__, ["<OUT>", *sys.argv[2:]], files)
        meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                    command="numactl --membind=<NODE> python -u "+meta["command"], responder_sha256=responder.digest(True))
        with torch.cuda.stream(torch.cuda.Stream()):
            result = measure(args.rounds, args.seed)
        result["meta"] = rowmeta.recheck(meta, __file__, files)
        with args.out.open("x") as f:
            print(json.dumps(result, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
