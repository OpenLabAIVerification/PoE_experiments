"""One causal, single-split FA3 call on the final part of a q32 prefill."""
import hashlib
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "pause_lab"
sys.path[:0] = [str(LAB), str(HERE.parent / "src")]
import layer
from prefill_runs import identical

MAX_TILES = 128
EMPTY = -(2**31)
KEYS_PER_STEP = 192
ROWS_PER_TILE = 16


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def tile_steps(keys, queries):
    # The causal bottom-right edge clips both the last Q and the last K tile.
    return [(keys - queries + min(q + ROWS_PER_TILE, queries) + KEYS_PER_STEP - 1) // KEYS_PER_STEP
            for q in range(0, queries, ROWS_PER_TILE)] * layer.NKV


def tile_ids(queries, group):
    # For one prepared causal sequence FA3 groups the KV heads for L2
    # and visits the latest query strip first in each group (LPT).
    blocks = (queries + ROWS_PER_TILE - 1) // ROWS_PER_TILE
    ids = []
    for bid in range(blocks * layer.NKV):
        section, rem = divmod(bid, group * blocks)
        rev, h = divmod(rem, group)
        ids.append(blocks - 1 - rev + (section * group + h) * blocks)
    return ids


def progress(words, totals, interval):
    n = len(totals)
    done, relay, timeout = words[MAX_TILES:]
    require(timeout == 0 and done == n and relay in (0, 1), f"bad relay {done}/{relay}/{timeout}")
    require(all(v == EMPTY for v in words[n:MAX_TILES]), "progress written out of range")
    counts = words[:n]
    require(all((v == t) or (v < 0 and 0 < ~v < t and ~v % interval == 0)
                for v, t in zip(counts, totals, strict=True)), f"invalid step counts {counts}")
    # Recompute the whole interrupted tile. Only its discarded prefix
    # duplicates work, the rest would have been needed in any case.
    return dict(aborted=sum(x < 0 for x in counts), duplicated=sum(~x for x in counts if x < 0),
                resume_steps=sum(t for t, x in zip(totals, counts, strict=True) if x < 0),
                relay=relay, counts=counts)


def fingerprint(tensor):
    return hashlib.sha256(memoryview(tensor.view(torch.uint8).cpu().numpy())).hexdigest()


class Inputs:
    """One sequence with a common pool of randomly permuted physical KV pages."""
    def __init__(self, keys, queries, seed):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.b = layer.Batch("prefill", gen, prefix=keys - queries, n=queries)
        self.q8 = torch.empty(queries, layer.NQ, layer.D, dtype=layer.FP8, device="cuda")
        self.kv = torch.empty(self.b.nblocks, layer.NKV, layer.BS, 2 * layer.D, dtype=layer.FP8, device="cuda")
        for t in (self.q8, self.kv):
            layer.fill_fp8(t, gen)
        self.k, self.v = self.kv.transpose(1, 2).chunk(2, dim=-1)
        self.desc = torch.ones(1, dtype=torch.float32, device="cuda")


class Call:
    """Use exactly pause_lab's prefill planner, KV layout and installed FA3 binding."""
    def __init__(self, ext, keys, queries, flag, seed, shared=None):
        self.ext, self.keys, self.queries, self.flag = ext, keys, queries, flag
        self.totals = tile_steps(keys, queries)
        x = shared or Inputs(keys, queries, seed)
        q1 = x.b.M - (x.b.ctx[0] - keys)
        require(queries <= q1 <= x.b.M, "query window outside shared attention batch")
        self.b, self.q8 = x.b, x.q8[q1-queries:q1]
        self.kv, self.k, self.v, self.desc = x.kv, x.k, x.v, x.desc
        self.c = c = layer.Lab._fa_call(self, 0, queries, None, 0, lambda: keys, True, 1)
        c["bt"] = c["bt"][:, :(keys + 15)//16]
        self.out = torch.empty_like(self.q8, dtype=torch.bfloat16)
        self.lse = torch.empty(layer.NQ, queries, dtype=torch.float32, device="cuda")
        self.work = torch.empty(ext.words, dtype=torch.int32, device="cuda")
        require(9 <= queries <= 256 and queries <= keys <= 40960, "unsupported shape")
        require(self.q8.stride() == self.out.stride() == (8192, 128, 1), "Q/O layout")
        require(self.k.stride() == self.v.stride() == (32768, 256, 4096, 1), "KV layout")
        require(c["bt"].shape == (1, (keys + 15)//16) and self.k.size(0) == self.b.nblocks and self.b.nblocks >= c["bt"].size(1), "block table")
        require(all(c[x].is_cuda and c[x].is_contiguous() and c[x].dtype == torch.int32
                    for x in ("cu", "seqused", "bt", "md")), "scheduler type")
        md = c["md"].cpu().tolist()
        require(len(md) == 9 and md[0] == 8 * queries and md[4] in (1, 2, 4, 8)
                and md[8] == 0, "scheduler metadata")
        self.head_group = md[4]
        self.ids = tile_ids(queries, self.head_group)
        require(sorted(self.ids) == list(range(len(self.totals))), "unexpected scheduler permutation")
        require(ext.words == MAX_TILES + 3 and flag.is_pinned() and flag.dtype == torch.int32, "control words")
        self.ptr = [t.data_ptr() for t in (self.q8, self.k, self.v, self.out, self.lse, self.desc, c["cu"],
                                           c["seqused"], c["bt"], c["md"], flag, self.work)]
        self.poison()
        self.ref = self.out.clone()
        self.ref_lse = self.stock(self.ref)
        require(self.ref_lse.shape == self.lse.shape and self.ref_lse.is_contiguous(), "LSE layout")
        require(bool(torch.isfinite(self.ref).all()) and bool(torch.isfinite(self.ref_lse).all()), "bad vLLM reference")

    def inputs(self):
        return {k: fingerprint(t) for k, t in (("q", self.q8), ("kv", self.kv), ("table", self.c["bt"]))}

    def stock(self, out=None):
        return layer.Lab._fa(self, self.c, self.k, self.v, self.out if out is None else out, lse=True)[1]

    def private(self, kind, interval=1, force=0):
        self.ext.launch(self.ptr, torch.cuda.current_stream().cuda_stream, self.queries, self.keys,
                        self.k.size(0), kind, interval, force)

    def poison(self, lse=None):
        self.out.fill_(float("nan"))
        (self.lse if lse is None else lse).fill_(float("nan"))
        self.work.fill_(EMPTY)

    def compare(self, lse=None):
        for name, actual, expect in (("O", self.out, self.ref),
                                     ("LSE", self.lse if lse is None else lse, self.ref_lse)):
            if not identical(actual, expect):
                n = (actual.view(torch.uint8) != expect.view(torch.uint8)).sum().item()
                maximum = (actual.float() - expect.float()).abs().max().item()
                raise RuntimeError(f"{name} differs from installed vLLM by {n} bytes, max abs {maximum}")

    def read(self, interval, words=None):
        # Both passes use hardware block order. The rows and canary
        # checks use logical, head-major order independent of the scheduler.
        if words is None:
            words = self.work.cpu().tolist()
        ordered = words.copy()
        for bid, tile in enumerate(self.ids):
            ordered[tile] = words[bid]
        return progress(ordered, self.totals, interval)

    def partial(self, counts):
        # Head-major order in work[], then 16-token strips. A single
        # poisoned element cannot certify that a whole tile was skipped.
        done = torch.tensor([v > 0 for v in counts], device="cuda").reshape(8, -1).T
        mask = done.repeat_interleave(16, 0).repeat_interleave(8, 1)[:self.queries]
        for got, ref, sel in ((self.out, self.ref, mask[:, :, None]), (self.lse, self.ref_lse, mask.T)):
            poison = torch.full_like(ref, float("nan"))
            require(identical(got, torch.where(sel, ref, poison).contiguous()), "wrong partial store or progress map")

    def forced(self, interval, force):
        self.poison()
        self.private(1, interval, force)
        stats = self.read(interval)
        cut = ((force + interval - 1) // interval) * interval if force else 0
        expected = [~cut if 0 < cut < t else t for t in self.totals]
        require(stats["counts"] == expected and not stats["relay"], "incorrect forced cutoff")
        self.partial(stats["counts"])
        self.private(2)
        self.compare()
        require(self.read(interval) == stats, "resume changed the progress map")
        if 0 < stats["aborted"] < len(expected):
            # Leave canaries on completed tiles and require the second
            # resume to preserve them while recreating every aborted tile.
            self.out.fill_(float("nan"))
            self.lse.fill_(float("nan"))
            self.private(2)
            self.partial([1 if x < 0 else -1 for x in expected])
        return dict(interval=interval, force=force, partial_exact=True, resumed_exact=True,
                    skip_canaries=0 < stats["aborted"] < len(expected), **stats)

    def validate(self, intervals):
        print(f"checking {self.keys} keys, {self.queries} queries", flush=True)
        for policy in (-1, 0):
            self.poison()
            self.private(policy)
            self.compare()
        top = max(self.totals)
        tests = [(1, n) for n in sorted({0, 1, 2, max(1, top // 2), top - 1, top})]
        tests += [(k, n) for k in intervals if k > 1 for n in (0, 1)]
        return dict(controls_exact=True, forced=[self.forced(k, n) for k, n in tests],
                    ref_sha256=dict(o=fingerprint(self.ref), lse=fingerprint(self.ref_lse)))
