"""The lane128 challenge on a fixed part of the board while prefill kernels run on the rest.

One board, synthetic weights, KV and challenge image, no engine. The board is split into two disjoint SM
partitions (green contexts). The challenge runs on one; the forward (whole attention of a 40k prefill chunk,
the gate-up GEMM, or a whole layer) runs back to back on the other. Every challenge run's checkpoints are
compared with chal.py's. Run --small under compute-sanitizer first.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pause_lab"))
sys.path.insert(0, str(HERE.parent / "src"))
import chal  # noqa: E402
import layer as L  # noqa: E402
import rows  # noqa: E402
import side_ext  # noqa: E402

SEED = 20261217
STOCK = "chal"                     # chal.py's own kernel, timed from outside


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def files():
    return ([HERE / n for n in ("chain.cu", "side_ext.py")]
            + [HERE.parent / "pause_lab" / n for n in ("layer.py", "rows.py")]
            + [HERE.parent / "src" / n for n in ("chal.py", "b3k.py", "rowmeta.py", "paths.py")])


def config(small):
    return dict(small=small, seed=SEED, lanes=256 if small else 4224, rounds_per_lane=24 if small else 600,
                slices=16, image_mib=64 if small else 80 * 1024, page_bytes=chal.PAGE,
                shape=dict(prefix=512, n=512) if small else dict(prefix=32768, n=8192),
                parts=[16] if small else [32, 64, 96], loads=["none", "attn", "gemm", "layer"],
                rounds=1 if small else 24, cover_ms=8.0)


class Board:
    def __init__(self, cfg):
        self.cfg = cfg
        self.x = side_ext.build()
        self.names = list(self.x.names())
        self.attrs = {n: dict(zip(("threads", "blocks_per_sm", "registers", "shared_bytes", "local_bytes"), a))
                      for n, a in zip(self.names, self.x.attributes(), strict=True)}
        gen = torch.Generator(device="cuda").manual_seed(cfg["seed"])
        self.image = torch.empty(cfg["image_mib"] << 20, device="cuda", dtype=torch.uint8)
        for part in self.image.split(1 << 28):
            part.random_(0, 256, generator=gen)
        pages = self.image.numel() // chal.PAGE
        check(pages % cfg["slices"] == 0, "unequal slices")
        self.pt = torch.randperm(pages, device="cuda", generator=gen) * chal.PAGE + self.image.data_ptr()
        nonce = hashlib.sha256(b"side-by-side trial").digest()   # a fixed public test vector
        n, S = cfg["lanes"], cfg["rounds_per_lane"]
        self.ref = chal.Challenge(self.pt, G=cfg["slices"], nlanes=n, S=S, C=1, contig=1)
        self.nonce = nonce
        self.ref.run(nonce)
        torch.cuda.synchronize()
        self.canonical = self.ref.ck.clone()
        n0, n1 = chal.nonce_words(nonce)
        self.qcnt = torch.zeros(64, dtype=torch.int32, device="cuda")
        self.ck = torch.empty(n * S, dtype=torch.int64, device="cuda")
        self.args = [self.pt.data_ptr(), pages, cfg["slices"], n, S, n0, n1, self.qcnt.data_ptr(), self.ck.data_ptr()]
        self.stamp = torch.zeros(16, dtype=torch.int64, device="cuda")
        self.stamp0 = self.stamp.clone()
        self.stamp0[0] = -1                                    # all ones: atomicMin start
        self.marks = torch.zeros(4, dtype=torch.int64, device="cuda")
        self.fwd = torch.zeros(64, dtype=torch.int64, device="cuda")

    def launch(self, variant):
        if variant == STOCK:
            self.ref.run(self.nonce)
        else:
            self.qcnt.zero_()
            self.x.run(variant, self.args, self.stamp.data_ptr())

    def sm_set(self, where, blocks=1024, spin=200000):
        ids = torch.full((blocks,), -1, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
        with where:
            self.x.ids(ids.data_ptr(), blocks, spin)
            self.x.sync(torch.cuda.current_stream().cuda_stream)
        return sorted(set(ids.tolist()))


def forward_loads(cfg):
    gen = torch.Generator(device="cuda").manual_seed(cfg["seed"])
    lab = L.Lab(L.Batch("prefill", gen, **cfg["shape"]), nw=2, seed=cfg["seed"])
    whole = lab.attn_plan(("q", 1))
    w = lab.W[0]
    lab.reset()
    lab.forward(1, None, ("q", 1), "none")                     # real activations for the GEMM inputs
    torch.cuda.synchronize()

    def layer():
        lab.reset()
        lab.forward(1, None, ("q", 1), "none")
    loads = {"attn": (lambda: lab.attention(0, whole, lambda gid: None, 100), lambda: lab.att),
             "gemm": (lambda: torch.ops._C.cutlass_scaled_mm(lab.gu, lab.h8, w.gu, lab.sa["post"], w.s["gu"], None),
                      lambda: lab.gu),
             "layer": (layer, lambda: lab.x)}
    return lab, whole, loads


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and bool((a.view(torch.uint8) == b.view(torch.uint8)).all())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    check(os.environ.get("POE_JOB_ID") and os.environ.get("POE_BOARD_LABEL"), "use the job launcher")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = config(args.small)
    meta = rows.meta(__file__, files())
    meta["chain_sha256"] = side_ext.digest()
    torch.cuda.init()
    b = Board(cfg)
    lab, whole_plan, loads = forward_loads(cfg)
    rng = random.Random(cfg["seed"])
    whole = torch.cuda.Stream()
    ctx = {}

    @contextlib.contextmanager
    def on(stream):
        # Enqueue on `stream` with its green context current; the whole board's stream needs nothing.
        c = ctx.get(stream.cuda_stream)
        if c:
            b.x.push(c)
        try:
            with torch.cuda.stream(stream):
                yield
        finally:
            if c:
                b.x.pop()
    everything = b.sm_set(on(whole))
    parts = {}
    for r in cfg["parts"]:
        cs, cn, cc, fs, fn, fc = b.x.split(r)
        c, f = torch.cuda.ExternalStream(cs), torch.cuda.ExternalStream(fs)
        ctx[c.cuda_stream], ctx[f.cuda_stream] = cc, fc
        sc, sf = b.sm_set(on(c)), b.sm_set(on(f))
        check(not set(sc) & set(sf) and len(sc) == cn and len(sf) == fn, f"partition {r} not disjoint")
        parts[r] = dict(c=c, f=f, sms=cn, rest=fn, c_ids=sc, f_ids=sf)
    check(len(everything) == 132, "unexpected board")
    streams = [whole] + [s for p in parts.values() for s in (p["c"], p["f"])]

    def sync():                    # a device-wide sync need not wait for streams of other (green) contexts
        for s in streams:
            b.x.sync(s.cuda_stream)
        torch.cuda.synchronize()
    print("board SMs", len(everything), "parts", {r: (p["sms"], p["rest"]) for r, p in parts.items()}, flush=True)

    # Each load gives the same bytes on every partition as on the whole board.
    load_checks = {}
    for name, (fn, result) in loads.items():
        with on(whole):
            fn()
        sync()
        expect = result().clone()
        for r, p in parts.items():
            result().fill_(0)
            sync()
            with on(p["f"]):
                fn()
            sync()
            load_checks[f"{name}@{p['rest']}"] = same(result(), expect)
    print("load checks", load_checks, flush=True)

    variants = [STOCK] + b.names

    def trial(r, variant, load, delay_ns=0, iters=0):
        p = parts.get(r)
        cs = p["c"] if p else whole
        fs = p["f"] if p else whole
        b.fwd.zero_()
        b.marks.zero_()
        b.stamp.copy_(b.stamp0)
        b.ck.fill_(-1)
        b.ref.ck.fill_(-1)
        sync()
        if load != "none":
            with on(fs):
                b.x.tick(b.fwd.data_ptr(), 0)
                for i in range(iters):
                    loads[load][0]()
                    b.x.tick(b.fwd.data_ptr(), i + 1)
        if variant is not None:
            with on(cs):
                if load != "none":
                    b.x.await_forward(b.fwd.data_ptr(), 2, delay_ns, b.marks.data_ptr() + 16)
                b.x.mark(b.marks.data_ptr())
                b.launch(variant)
                b.x.mark(b.marks.data_ptr() + 8)
        sync()
        row = dict(part=r, sms=p["sms"] if p else len(everything), rest=p["rest"] if p else 0,
                   variant=variant, load=load, delay_ns=delay_ns, iters=iters)
        if load != "none":
            row["ticks"] = b.fwd[1:iters + 2].tolist()
            check(b.fwd[0].item() == iters + 1, "missing forward ticks")
        if variant is not None:
            m, s = b.marks.tolist(), b.stamp.tolist()
            row.update(before=m[0], after=m[1], request=m[2])
            if load != "none":
                check(m[2] > 0, "challenge never started")
            if variant == STOCK:
                row["exact"] = bool(torch.equal(b.ref.ck, b.canonical))
            else:
                row["exact"] = bool(torch.equal(b.ck, b.canonical))
                bits = s[2] & (2**64 - 1), s[3] & (2**64 - 1), s[4] & (2**64 - 1)
                ids = [i for i in range(192) if bits[i // 64] >> (i % 64) & 1]
                allowed = set(p["c_ids"]) if p else set(everything)
                row.update(first=s[0], last=s[1], sm_count=len(ids), sm_outside=len(set(ids) - allowed),
                           clock_mhz=(s[7] - s[5]) / max(1, s[8] - s[6]) * 1e3)
                check(row["sm_outside"] == 0, f"challenge left its partition {r}")
            check(row["exact"], f"{variant} checkpoints differ from chal on part {r} load {load}")
        return row

    # Warm every combination once; forward iteration times set how long each forward runs.
    period = {}
    for r in [None, *parts]:
        for load in cfg["loads"][1:]:
            ts = []
            for _ in range(2):
                row = trial(r, None, load, iters=2)
                ts.append(row["ticks"][2] - row["ticks"][1])
            period[r, load] = min(ts)
    for r in parts:
        for v in variants:
            for load in cfg["loads"]:
                it = 2 + math.ceil(cfg["cover_ms"] * 1e6 / period[r, load]) if load != "none" else 0
                trial(r, v, load, delay_ns=0, iters=it)
    for v in variants:
        trial(None, v, "none")
    print("warm; forward iteration ms", {f"{k[0]}/{k[1]}": round(v / 1e6, 3) for k, v in period.items()}, flush=True)

    t0 = time.time()
    rows_out = []
    for rnd in range(cfg["rounds"]):
        todo = [(r, v, ld) for r in parts for v in variants for ld in cfg["loads"]]
        todo += [(r, None, ld) for r in [None, *parts] for ld in cfg["loads"][1:]]
        todo += [(None, v, "none") for v in variants]
        rng.shuffle(todo)
        for r, v, ld in todo:
            if ld == "none":
                row = trial(r, v, ld)
            else:
                it = 2 + math.ceil(cfg["cover_ms"] * 1e6 / period[r, ld])
                row = trial(r, v, ld, delay_ns=rng.randrange(int(period[r, ld])) if v else 0, iters=it)
            row["round"] = rnd
            rows_out.append(row)
        print(f"round {rnd + 1}/{cfg['rounds']} {time.time() - t0:.0f} s", flush=True)

    payload = dict(meta=rows.recheck(meta, __file__, files()), config=cfg, variants=b.attrs,
                   partitions={str(r): dict(sms=p["sms"], rest=p["rest"]) for r, p in parts.items()},
                   board_sms=len(everything), load_checks=load_checks,
                   forward_period_ns={f"{k[0]}/{k[1]}": v for k, v in period.items()},
                   attention=dict(queries=lab.b.M, contexts=lab.b.ctx,
                                  calls=len(whole_plan["calls"])), trials=rows_out)
    name = "small" if args.small else "board"
    with (out / f"{name}.json").open("x") as f:
        json.dump(payload, f, separators=(",", ":"), allow_nan=False)
    print("wrote", out / f"{name}.json", len(rows_out), "trials", flush=True)


if __name__ == "__main__":
    main()
