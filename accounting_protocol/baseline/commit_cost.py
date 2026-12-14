"""The absolute GPU cost of one commit, by the number of tokens it covers.

One commit's GPU work is what prover.Image._commit_and_chain times (final code, 14 Dec 2026): the records kernel
(src/b3k.py records: per token a keyed BLAKE3 record over its 64 layers' KV rows (4 KiB each), its output row
(10 KiB) and its header, scattered into the slot ledger) and the ledger root (b3k root over the whole ledger,
88,432 slots x 32 bytes = 2.83 MB). Here on the same buffers as the harness's image, without weights: a KV pool of
vLLM's size and layout (5,527 blocks x 16 slots, layer-major, 4 KiB per (layer, slot); 23.2 GB, verifier filler),
the ledger, the output-digest array, output rows. Slots are vLLM-like: whole 16-slot blocks at random places.
Also timed: the read-back the harness does after the kernels (an index_select of the step's output digests and
copies of the records, digests and root to pinned host memory), and the staging copy a batched decode step makes
instead of a commit (its output rows into the staging buffer).

Conditions, per token count n:
  alone          three commits back to back after --rest seconds idle (median of the three)
  after_forward  right after a stand-in forward of the same n tokens (common.Proxy: real-shaped GEMMs, KV writes,
                 lm_head; CUDA graph) in the same stream, as the commit would run in line after vLLM's forward: the
                 GPU is then at its power-capped clock
Rounds (--rounds) visit the token counts in a new random order, the two conditions in random order. Medians over
rounds and spread. Fit: fixed cost per commit + cost per token.

    python baseline/commit_cost.py [--rounds 7] [--out baseline/results/commit_cost.json]
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import model as M  # noqa: E402

C.register(M.__file__)
L, SLOT, HID, BS = 64, 4096, 5120, 16          # as src/prover.py


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--tokens", default="1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192")
    ap.add_argument("--trace", default=M.default_trace(), help="for vLLM's KV pool size (startup.json)")
    ap.add_argument("--sets", type=int, default=8)
    ap.add_argument("--decode-max", type=int, default=256)
    ap.add_argument("--rest", type=float, default=0.3, help="idle seconds before the 'alone' commits")
    ap.add_argument("--slots", default="blocks", choices=["blocks", "random"],
                    help="blocks: whole 16-slot blocks at random places (vLLM-like); random: n distinct slots anywhere "
                         "(as the harness's micro-benchmark)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(C.BASE, "results", "commit_cost.json"))
    a = ap.parse_args()
    C.assert_gpu_free()
    random.seed(5)
    ns = [int(x) for x in a.tokens.split(",")]
    if a.quick:
        ns, a.rounds = [1, 128, 2048], 2
    st = json.load(open(os.path.join(a.trace, "startup.json")))
    nblocks = st["kv"]["num_blocks"]
    nslots = nblocks * BS
    nled = -(-nslots // 32) * 32
    layer_bytes = nslots * SLOT
    mod, ext = C.b3k()
    T = max(ns)
    key = lambda tag: mod.key_tensor(hashlib.blake2b(tag.encode(), digest_size=32).digest())
    k_rec, k_led, k_fill = key("rec (baseline commit cost)"), key("led (baseline commit cost)"), key("kv filler (baseline)")
    kv = torch.empty(L * layer_bytes, dtype=torch.uint8, device="cuda")
    ext.fill(kv.data_ptr(), kv.numel(), 0, k_fill, mod.TAG_KV)
    ledger = torch.zeros(nled, 8, dtype=torch.int32, device="cuda")
    hiddig = torch.zeros(nslots, 8, dtype=torch.int32, device="cuda")
    hidden = torch.randn(T, HID, dtype=torch.bfloat16, device="cuda")
    stage = torch.empty(2048, HID, dtype=torch.bfloat16, device="cuda")
    rec = torch.empty(T, 8, dtype=torch.int32, device="cuda")
    kvd = torch.empty(T, 8, dtype=torch.int32, device="cuda")
    phid = torch.empty(T, 8, dtype=torch.int32, device="cuda")
    root_out = torch.empty(8, dtype=torch.int32, device="cuda")
    root_scr = mod.root_scratch(nled * 32)
    h_rec = torch.empty(T, 8, dtype=torch.int32, pin_memory=True)
    h_kvd = torch.empty(T, 8, dtype=torch.int32, pin_memory=True)
    h_hid = torch.empty(T, 8, dtype=torch.int32, pin_memory=True)
    h_root = torch.empty(8, dtype=torch.int32, pin_memory=True)
    rng = np.random.default_rng(9)
    px = C.Proxy(T, sets=a.sets)
    s = torch.cuda.Stream()
    smp = C.Sampler()
    case = {}
    for n in ns:
        nb = -(-n // BS)
        blocks = rng.choice(nblocks, nb, replace=False)
        slots = (blocks[:, None] * BS + np.arange(BS)[None, :]).reshape(-1)[:n]
        if a.slots == "random":
            slots = rng.choice(nslots, n, replace=False)
        req = np.repeat(np.arange(nb), BS)[:n]
        pos = np.tile(np.arange(BS), nb)[:n] + 1000
        case[n] = dict(slots=torch.from_numpy(slots.astype(np.int64)).cuda(), req=torch.from_numpy(req.astype(np.int32)).cuda(),
                       pos=torch.from_numpy(pos.astype(np.int64)).cuda(),
                       ids=torch.from_numpy(((req * 1000003 + pos) % 151936).astype(np.int32)).cuda(),
                       graph=px.capture(n, n if n <= a.decode_max else 1, "base", None, s)[0])
        print(f"prepared n={n}", flush=True)

    def commit(n, c):
        """records + ledger root (timed as _commit_and_chain does), then the read-back; returns ms per part."""
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        ev[0].record()
        ext.records(kv.data_ptr(), layer_bytes, L, SLOT, hidden[:n], c["ids"], c["pos"], c["slots"], c["req"], k_rec,
                    rec, ledger, hiddig, kvd)
        ev[1].record()
        ext.root(ledger.data_ptr(), nled * 32, k_led, root_scr, root_out)
        ev[2].record()
        torch.index_select(hiddig, 0, c["slots"], out=phid[:n])
        h_rec[:n].copy_(rec[:n], non_blocking=True)
        h_kvd[:n].copy_(kvd[:n], non_blocking=True)
        h_hid[:n].copy_(phid[:n], non_blocking=True)
        h_root.copy_(root_out, non_blocking=True)
        ev[3].record()
        return ev

    def parts(ev):
        torch.cuda.synchronize()
        r, l, b = ev[0].elapsed_time(ev[1]), ev[1].elapsed_time(ev[2]), ev[2].elapsed_time(ev[3])
        return dict(records=r, root=l, total=r + l, readback=b, total_with_readback=r + l + b)

    res = {n: dict(alone=[], after_forward=[], stage_copy=[], fwd_ms=[], sm_after=[], sm_alone=[]) for n in ns}
    for r in range(a.rounds):
        order = list(ns)
        random.shuffle(order)
        for n in order:
            c = case[n]
            conds = ["alone", "after_forward"]
            random.shuffle(conds)
            for cond in conds:
                if cond == "alone":
                    torch.cuda.synchronize()
                    time.sleep(a.rest)                       # the clock recovers from any earlier forward
                    h0 = time.perf_counter()
                    xs = []
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            xs.append(parts(commit(n, c)))
                    res[n]["sm_alone"].append(smp.window(h0, time.perf_counter()).get("sm_mhz_median"))
                    res[n]["alone"].append({k: float(np.median([x[k] for x in xs])) for k in xs[0]})
                else:
                    torch.cuda.synchronize()
                    ef0, ef1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    h0 = time.perf_counter()
                    with torch.cuda.stream(s):
                        ef0.record()
                        c["graph"].replay()
                        ef1.record()
                        ev = commit(n, c)
                    p = parts(ev)
                    res[n]["sm_after"].append(smp.window(h0, time.perf_counter()).get("sm_mhz_median"))
                    res[n]["fwd_ms"].append(ef0.elapsed_time(ef1))
                    res[n]["after_forward"].append(p)
            if n <= 2048:                                    # median of 5 back to back, after one untimed copy
                xs = []
                with torch.cuda.stream(s):
                    stage[:n].copy_(hidden[:n])
                    for _ in range(5):
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                        stage[:n].copy_(hidden[:n])
                        e1.record()
                        e1.synchronize()
                        xs.append(e0.elapsed_time(e1))
                res[n]["stage_copy"].append(float(np.median(xs)))
        print(f"round {r}: done", flush=True)
    smp.stop()
    by = {}
    for n in ns:
        x = res[n]
        by[str(n)] = dict(
            alone={k: C.stats([d[k] for d in x["alone"]]) for k in x["alone"][0]},
            after_forward={k: C.stats([d[k] for d in x["after_forward"]]) for k in x["after_forward"][0]},
            stage_copy_ms=C.stats(x["stage_copy"]) if x["stage_copy"] else None,
            forward_ms=C.stats(x["fwd_ms"]),
            sm_mhz_alone=float(np.median([v for v in x["sm_alone"] if v is not None])) if any(v is not None for v in x["sm_alone"]) else None,
            sm_mhz_forward_and_commit=float(np.median([v for v in x["sm_after"] if v is not None])) if any(v is not None for v in x["sm_after"]) else None)
        b = by[str(n)]
        print(f"n {n:5d}: alone {b['alone']['total']['median']:.4f} ms (records {b['alone']['records']['median']:.4f} + root "
              f"{b['alone']['root']['median']:.4f}; read-back {b['alone']['readback']['median']:.4f}); after forward "
              f"{b['after_forward']['total']['median']:.4f} ms (min {b['after_forward']['total']['min']:.4f}, max "
              f"{b['after_forward']['total']['max']:.4f}; records {b['after_forward']['records']['median']:.4f} + root "
              f"{b['after_forward']['root']['median']:.4f}); forward {b['forward_ms']['median']:.2f} ms"
              + (f"; staging copy {b['stage_copy_ms']['median'] * 1e3:.1f} µs" if b["stage_copy_ms"] else ""), flush=True)
    fits = {}
    for cond in ("alone", "after_forward"):
        for part in ("total", "records", "root", "total_with_readback"):
            nn = np.array(ns, float)
            tt = np.array([by[str(n)][cond][part]["median"] for n in ns])
            big = nn >= 512
            slope = float(np.polyfit(nn[big], tt[big], 1)[0]) if big.sum() >= 2 else None
            b_all, a_all = np.polyfit(nn, tt, 1)
            fits[f"{cond}.{part}"] = dict(fixed_ms_one_token=float(tt[0]), per_token_us_from_512=1e3 * slope if slope else None,
                                          intercept_ms_from_512=float(np.polyfit(nn[big], tt[big], 1)[1]) if big.sum() >= 2 else None,
                                          lsq_all=dict(fixed_ms=float(a_all), per_token_us=1e3 * float(b_all)),
                                          floor_ms_up_to_128=float(np.median(tt[nn <= 128])))
    f = fits["after_forward.total"]
    if f["per_token_us_from_512"] is not None:
        print(f"fit (after forward, records + root): one token {f['fixed_ms_one_token']:.4f} ms, flat floor up to 128 tokens "
          f"{f['floor_ms_up_to_128']:.4f} ms; from 512 tokens {f['intercept_ms_from_512']:.4f} ms + {f['per_token_us_from_512']:.3f} µs "
              f"per token", flush=True)
    row = dict(kind="commit_cost", **C.meta(__file__, extra_files=[mod.__file__],
                                            notes=f"b3k source tag {C.B3K_TAG} (records, root, fill kernels)"),
               method=dict(rounds=a.rounds, tokens=ns, rest_s=a.rest, slots=a.slots, nblocks=nblocks, nslots=nslots, ledger_bytes=nled * 32,
                           kv_pool_bytes=L * layer_bytes, weight_sets=a.sets, decode_max=a.decode_max,
                           timing="CUDA events: records | root | read-back; alone = median of 3 back to back per round; "
                                  "after_forward = one per round right after the stand-in forward's graph"),
               by_tokens=by, fits=fits)
    json.dump(row, open(a.out, "w"), indent=1)
    print(f"wrote {C.rel(a.out)}", flush=True)


if __name__ == "__main__":
    main()
