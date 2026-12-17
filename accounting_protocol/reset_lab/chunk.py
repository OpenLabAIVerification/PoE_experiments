"""Chunk latency of each generator, and the reply's GPU time when a challenge is queued behind one chunk.

The layout has the live demo's page count (masks.npz: 45,040 pages of 2 MiB, the KV pool's 24,576 pages after the
first 16,330), as one KV pool in the live worker's order plus one tensor for the other regions (random bytes); the
page table lists them in the live order. The challenge is the live one (lane128: G = 16, C = 1, contiguous slices)
plus the response root, on a high-priority stream, as in live/image.py (Image.answer).

Per (method, chunk of n consecutive slots), interleaved:
  alone   one chunk on the generation stream, timed by CUDA events on that stream;
  behind  one chunk on the generation stream, then the challenge on the high-priority stream made to wait for the
          chunk's completion (a gate at the chunk boundary: until the chunk is done its slots hold neither version).
          Timed from an event recorded on the idle high-priority stream just after the chunk is enqueued.
  idle    the challenge alone (the reference), just before each cell's pair (paired with it in the row).
Once per round and generator, the whole pool is filled (setup), timed by CUDA events: the rate of a cheater that
regenerates whole dropped slots after the nonce.
"""
import argparse
import hashlib
import random
import statistics
import struct

import numpy as np
import torch

import b3k
import chal
import engine
from filler import METHODS, SLOTS, Reset
from patterns import PATTERNS
from record import Sampler, begin
from traces import STUDY

SIZES = (1, 4, 16, 32, 64, 128, 256, 1024)


def layout(g):
    """The KV pool and the other regions; page table in the live order (weights, kv, led, hid, pad)."""
    pool = torch.empty((64, SLOTS, 2048), dtype=torch.uint8, device="cuda")
    kv_pages = pool.numel() // chal.PAGE
    assert kv_pages == g["pages"]
    rest = torch.empty((g["npages"] - kv_pages) * chal.PAGE, dtype=torch.uint8, device="cuda")
    rest.view(torch.int32).random_()
    first, base, kvb = g["first"], rest.data_ptr(), pool.data_ptr()
    pages = ([base + i * chal.PAGE for i in range(first)] + [kvb + i * chal.PAGE for i in range(kv_pages)]
             + [base + i * chal.PAGE for i in range(first, g["npages"] - kv_pages)])
    return pool, rest, torch.tensor(pages, dtype=torch.int64, device="cuda")


def main(rounds, reps, methods, sizes):
    keys, finish = begin(__file__, [STUDY / "src/chal.py", PATTERNS])
    with np.load(PATTERNS, allow_pickle=False) as data:
        g = {k: int(data[k]) for k in ("G", "S", "nlanes", "npages", "first", "pages")}
    pool, rest, pt = layout(g)
    gens = {k: Reset(pool, k, keys[k]) for k in methods if k != "pcie"}
    Reset(pool, "xof", keys["xof"]).setup()
    if "pcie" in methods:
        host = torch.empty_like(pool, device="cpu", pin_memory=True)
        host.copy_(pool)
    ids = torch.arange(SLOTS, dtype=torch.int32, device="cuda")
    ch = chal.Challenge(pt, G=g["G"], C=1, S=g["S"], nlanes=g["nlanes"], contig=1)
    ext = b3k.ext()
    rkey = b3k.key_tensor(hashlib.sha256(b"reset_lab/chunk response key").digest())
    scratch = b3k.root_scratch(ch.ck.nbytes)
    response = torch.empty(8, dtype=torch.int32, device="cuda")
    hi = torch.cuda.Stream(priority=-1)
    lo = torch.cuda.Stream()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    counter = [0]

    def answer():
        counter[0] += 1
        ch.run(hashlib.sha256(struct.pack("<Q", counter[0])).digest())
        ext.root(ch.ck.data_ptr(), ch.ck.nbytes, rkey, scratch, response)

    def chunk(method, n, start):
        if method == "pcie":
            engine.copy_slots(pool, start, host, start, n)
        else:
            gens[method].launch(0, ids, pool, n=n, offset=start)

    def idle():
        with torch.cuda.stream(hi):
            ev[0].record(hi)
            answer()
            ev[1].record(hi)
        ev[1].synchronize()
        return ev[0].elapsed_time(ev[1]) * 1e3

    def alone(method, n, start):
        with torch.cuda.stream(lo):
            ev[0].record(lo)
            chunk(method, n, start)
            ev[1].record(lo)
        ev[1].synchronize()
        return ev[0].elapsed_time(ev[1]) * 1e3

    def setup(method):
        with torch.cuda.stream(lo):
            ev[0].record(lo)
            gens[method].setup()
            ev[1].record(lo)
        ev[1].synchronize()
        return ev[0].elapsed_time(ev[1]) * 1e3

    def behind(method, n, start):
        with torch.cuda.stream(lo):
            chunk(method, n, start)
            ev[2].record(lo)
        with torch.cuda.stream(hi):
            ev[0].record(hi)
            hi.wait_event(ev[2])
            answer()
            ev[1].record(hi)
        ev[1].synchronize()
        return ev[0].elapsed_time(ev[1]) * 1e3

    # Warm every path (kernel load, extension build, first-touch of the host copy).
    for _ in range(3):
        idle()
    for k in methods:
        for n in sizes:
            alone(k, n, 0)
            behind(k, n, 0)
    torch.cuda.synchronize()
    rng = random.Random(4711)
    cells = [(k, n) for k in methods for n in sizes]
    sampler = Sampler()
    rows = []
    for i in range(rounds):
        obs = {f"{k}/{n}": dict(idle=[], alone=[], behind=[]) for k, n in cells}
        ref = []
        whole = {}
        for k in (gens if i % 2 == 0 else list(gens)[::-1]):
            whole[k] = setup(k)
        with sampler:
            for _ in range(reps):
                order = cells[:]
                rng.shuffle(order)
                for k, n in order:
                    start = rng.randrange(SLOTS - n + 1)
                    ref.append(idle())
                    obs[f"{k}/{n}"]["idle"].append(ref[-1])
                    obs[f"{k}/{n}"]["alone"].append(alone(k, n, start))
                    obs[f"{k}/{n}"]["behind"].append(behind(k, n, rng.randrange(SLOTS - n + 1)))
        rows.append(dict(round=i, idle_us=ref, setup_us=whole, cells=obs, clocks=sampler.summary()))
        med = statistics.median(ref)
        print(i, "idle", round(med, 1), sampler.summary(), flush=True)
        print(i, "setup GB/s", {k: round(pool.numel() / v / 1e3, 1) for k, v in whole.items()}, flush=True)
        for k, n in cells:
            o = obs[f"{k}/{n}"]
            print(i, k, n, "alone", round(statistics.median(o["alone"]), 1),
                  "behind-idle", round(statistics.median(o["behind"]) - med, 1), flush=True)
    finish(layout=dict(g, challenged_bytes=g["npages"] * chal.PAGE, slot_bytes=64 * 2048), rounds=rounds,
           reps=reps, methods=methods, sizes=list(sizes), measurements=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--methods", default="pcie," + ",".join(METHODS))
    parser.add_argument("--sizes", default=",".join(map(str, SIZES)))
    args = parser.parse_args()
    methods = args.methods.split(",")
    sizes = [int(x) for x in args.sizes.split(",")]
    if (min(args.rounds, args.reps) < 1 or not set(methods) <= set(METHODS) | {"pcie"}
            or not sizes or min(sizes) < 1 or max(sizes) > SLOTS):
        parser.error("need positive counts, known methods and chunk sizes within the pool")
    main(args.rounds, args.reps, methods, sizes)
