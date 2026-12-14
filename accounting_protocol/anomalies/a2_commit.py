"""Anomaly 2: the harness's commit times sit above the baseline's curve (harness micro-benchmark: 0.126 ms per commit
for 1 token, 0.081-0.083 ms for the ledger root alone; baseline/commit_cost.py: ~0.106 ms records + root after a
forward, ~0.046 ms root alone; unbatched single_decode: 75.1 ms for 512 commits).

The harness's image (scripts/run_harness.py as in the final run: Qwen3-32B's weights, vLLM's KV pool, workspace 1.45
GiB, ws_chain, meta_chain, prealloc, staging buffer, the allocation history of --watch), then:
  micro     the harness's micro-benchmark, its exact code (img.step 20 times per token count, median; the ledger root
            alone with ledger_root_now()), --micro-reps times
  parts     interleaved rounds. Before each trial the GPU is put in one state: 'fwd' (the step's stand-in forward of
            n tokens, as img.step does with ws_chain), 'fill' (simulate_forward: two fill kernels, as without
            ws_chain), 'rest' (0.2 s idle). Then one timing variant:
              harness   img._commit_and_chain (the harness's own events and code)
              idle      the same work with events after the records kernel too (the harness's window, split)
              busy      the same, but a GPU spin kernel (torch.cuda._sleep) is queued right before the first event, so
                        every launch is queued before the GPU gets there: the window holds GPU time only
              root_harness / root_idle / root_busy / root_plain_busy   the ledger root alone: as the micro-benchmark
                        (e0; ledger_root_now() with its read-back; e1), the bare root launch on an idle GPU, the bare
                        root behind a spin kernel, and the same on a plain torch ledger copy (not the meta allocation)
            plus host timestamps around each launch.
  replay    the single_decode trace replayed with img.step (unbatched and batched by 8, witness attached), per-commit
            times kept (median, mean, sum).

    python anomalies/a2_commit.py [--rounds 30] [--micro-reps 5] [--replays 2] [--out a2_commit.json]
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acommon as A  # noqa: E402
import b3k  # noqa: E402
import devmem  # noqa: E402
import paths  # noqa: E402
import prover  # noqa: E402
import witness  # noqa: E402
import run_harness as RH  # noqa: E402  (scripts/run_harness.py: load_trace; its main() is not run)

C = A.C
GiB = 2 ** 30
EV = lambda: torch.cuda.Event(enable_timing=True)


def build_image(a):
    st = json.load(open(f"{paths.trace_dir()}/startup.json"))
    keys = prover.Keys(b"prover secret (harness)", b"verifier secret (harness)")
    hook = None
    if a.weights == "synthetic":                       # one pair of stand-in MLP weights for all 64 layers
        def hook(img):
            g = torch.Generator(device="cuda").manual_seed(7)
            Wg = (torch.randn(25600, 5120, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
            Wd = (torch.randn(5120, 25600, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
            for l_ in range(prover.L):
                img.wmap[f"model.layers.{l_}.mlp.gate_proj.weight"] = Wg
                img.wmap[f"model.layers.{l_}.mlp.down_proj.weight"] = Wd
    img = prover.Image(st["kv"]["num_blocks"], keys, int(1.45 * GiB), margin_bytes=a.margin_mib << 20,
                       load_weights=a.weights == "real", C=1, ws_chain=True, meta_chain=True, prealloc=True,
                       stage_rows=2048, pre_pad_hook=hook)
    return img


def writes_for(img, n, seed=None):
    slots = np.random.default_rng(n if seed is None else seed).choice(img.nslots, n, replace=False)
    return np.stack([np.zeros(n, np.int64), np.arange(n), slots], 1)


def harness_micro(img, smp):
    """scripts/run_harness.py's micro block, verbatim apart from keeping every sample."""
    micro = {}
    for n in (1, 8, 32, 128, 512, 2048, 8192):
        slots = np.random.default_rng(n).choice(img.nslots, n, replace=False)
        w = np.stack([np.zeros(n, np.int64), np.arange(n), slots], 1)
        h0 = time.perf_counter()
        ts = [img.step(w) for _ in range(20)]
        micro[str(n)] = dict(median=sorted(ts)[10], all=ts, nvml=smp.window(h0, time.perf_counter()))
    e0, e1 = EV(), EV()
    ts = []
    h0 = time.perf_counter()
    for _ in range(20):
        e0.record(); img.ledger_root_now(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    micro["ledger_root_only"] = dict(median=sorted(ts)[10], all=ts, nvml=smp.window(h0, time.perf_counter()))
    return micro


def prep(img, writes):
    """The prealloc branch of _commit_and_chain before its first event (pageable host-to-device copies: each one
    waits for the stream)."""
    n = writes.shape[0]
    wa = np.ascontiguousarray(writes, dtype=np.int64)
    w = img.pw[:n]
    w.copy_(torch.from_numpy(wa))
    req_t, pos_t, slots_t, ids_t = img.preq[:n], img.ppos[:n], img.pslot[:n], img.pids[:n]
    req_t.copy_(w[:, 0])
    pos_t.copy_(w[:, 1])
    slots_t.copy_(w[:, 2])
    ids = ((wa[:, 0] * 1000003 + wa[:, 1]) % 151936).astype(np.int32)
    ids_t.copy_(torch.from_numpy(ids))
    return req_t, pos_t, slots_t, ids_t


def commit_split(img, writes, hid, spin):
    """records | root with events; spin > 0: a spin kernel of that many cycles is queued first."""
    n = writes.shape[0]
    req_t, pos_t, slots_t, ids_t = prep(img, writes)
    ev = [EV() for _ in range(4)]
    if spin:
        ev[3].record()
        torch.cuda._sleep(spin)
    h = [time.perf_counter()]
    ev[0].record()
    h.append(time.perf_counter())
    img.commit(req_t, pos_t, ids_t, slots_t, n, hid)
    h.append(time.perf_counter())
    ev[1].record()
    b3k.ext().root(img.ledger.data_ptr(), img.nled * 32, img.kt["led"], img.root_scr, img.root_out)
    h.append(time.perf_counter())
    ev[2].record()
    h.append(time.perf_counter())
    torch.cuda.synchronize()
    x = dict(total=ev[0].elapsed_time(ev[2]), records=ev[0].elapsed_time(ev[1]), root=ev[1].elapsed_time(ev[2]),
             host_records_call_us=1e6 * (h[2] - h[1]), host_enqueue_us=1e6 * (h[4] - h[0]))
    if spin:                                   # valid: everything was queued before the spin kernel ended
        x["spin_us"] = 1e3 * ev[3].elapsed_time(ev[0])
        x["valid"] = bool(x["host_enqueue_us"] < 0.9 * x["spin_us"])
    return x


def root_variant(img, kind, spin, plain):
    e0, e1 = EV(), EV()
    if kind == "root_harness":
        e0.record(); img.ledger_root_now(); e1.record(); torch.cuda.synchronize()
        return dict(total=e0.elapsed_time(e1))
    es = EV()
    if spin:
        es.record()
        torch.cuda._sleep(spin)
    h0 = time.perf_counter()
    e0.record()
    if plain is not None:
        b3k.ext().root(plain["ledger"].data_ptr(), img.nled * 32, img.kt["led"], plain["scr"], plain["out"])
    else:
        b3k.ext().root(img.ledger.data_ptr(), img.nled * 32, img.kt["led"], img.root_scr, img.root_out)
    e1.record()
    h1 = time.perf_counter()
    torch.cuda.synchronize()
    x = dict(total=e0.elapsed_time(e1), host_enqueue_us=1e6 * (h1 - h0))
    if spin:
        x["spin_us"] = 1e3 * es.elapsed_time(e0)
        x["valid"] = bool(x["host_enqueue_us"] < 0.9 * x["spin_us"])
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="real", choices=["real", "synthetic"])
    ap.add_argument("--margin-mib", type=int, default=512)
    ap.add_argument("--no-watch", action="store_true")
    ap.add_argument("--micro-reps", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--tokens", default="1,8,128,2048")
    ap.add_argument("--spin", type=int, default=1000000, help="cycles of the spin kernel (busy variants)")
    ap.add_argument("--rest", type=float, default=0.2)
    ap.add_argument("--replays", type=int, default=2)
    ap.add_argument("--only", default="micro,parts,replay")
    ap.add_argument("--nvtx", action="store_true")
    ap.add_argument("--out", default="a2_commit.json")
    a = ap.parse_args()
    C.assert_gpu_free()
    random.seed(29)
    t0 = time.time()
    img = build_image(a)
    print(f"image ready in {time.time() - t0:.0f} s (setup {img.t_setup:.0f} s); ledger {img.nled} entries, meta_chain "
          f"{img.meta_chain}, prealloc {img.prealloc}, ws_chain {img.ws_chain}", flush=True)
    W = None
    if not a.no_watch:                                  # as the harness's --watch (allocation history recorded)
        W = devmem.Watch(history=True)
        W.start("setup end")
    smp = A.Sampler(period=0.005)
    only = set(a.only.split(","))
    res = dict(image=dict(nled=img.nled, nslots=img.nslots, weights=a.weights, watch=not a.no_watch,
                          ledger_in_meta_allocation=bool(img.meta_chain),
                          ledger_ptr_mod_2MiB=int(img.ledger.data_ptr() % (2 << 20)),
                          root_scratch_in_arena=bool(img.prealloc)))
    # ---------------- micro (the harness's code)
    nv = (lambda t: torch.cuda.nvtx.range_push(t)) if a.nvtx else (lambda t: None)
    nvp = (lambda: torch.cuda.nvtx.range_pop()) if a.nvtx else (lambda: None)
    if "micro" in only:
        nv("micro")
        res["micro"] = []
        for k in range(a.micro_reps):
            m = harness_micro(img, smp)
            res["micro"].append(m)
            print(f"micro rep {k}: " + ", ".join(f"{n} {v['median']:.4f}" for n, v in m.items()), flush=True)
            img.reset_online()
        nvp()
    # ---------------- parts (interleaved)
    if "parts" in only:
        ns = [int(x) for x in a.tokens.split(",")]
        plain = dict(ledger=img.ledger.clone(), scr=b3k.root_scratch(img.nled * 32), out=torch.empty(8, dtype=torch.int32, device="cuda"))
        wr = {n: writes_for(img, n) for n in ns}
        trials = []
        for n in ns:
            for cond in ("fwd", "fill", "rest"):
                for var in ("harness", "idle", "busy"):
                    trials.append((n, cond, var))
        for cond in ("fwd1", "fwd2048", "fill", "rest"):
            for var in ("root_harness", "root_idle", "root_busy", "root_plain_busy"):
                trials.append((None, cond, var))
        rows = []

        def condition(cond, n):
            if cond == "rest":
                torch.cuda.synchronize()
                time.sleep(a.rest)
                return
            nn = n if (cond in ("fwd", "fill") and n is not None) else (int(cond[3:]) if cond.startswith("fwd") else 1)
            w = wr.get(nn)
            if w is None:
                w = wr[nn] = writes_for(img, nn)
            slots_t = img._slots_dev(w)
            if cond == "fill":
                img.simulate_forward(slots_t, nn)
            else:
                img.forward_proxy(slots_t, nn, pieces=prover.act_pieces(nn), seed_t=1234567)
        for r in range(a.rounds):
            order = list(trials)
            random.shuffle(order)
            for n, cond, var in order:
                h0 = time.perf_counter()
                condition(cond, n)
                h1 = time.perf_counter()
                if var == "harness":
                    img.cur_fwds = []
                    x = dict(total=img._commit_and_chain(wr[n], img.hidden[:n]))
                elif var in ("idle", "busy"):
                    x = commit_split(img, wr[n], img.hidden[:n], a.spin if var == "busy" else 0)
                else:
                    x = root_variant(img, "root_harness" if var == "root_harness" else "x",
                                     a.spin if var.endswith("busy") else 0, plain if var == "root_plain_busy" else None)
                h2 = time.perf_counter()
                wc = smp.window(h0, h1)                      # the condition (forward) window
                wt = smp.window(max(h0, h2 - 0.02), h2)     # around the commit (last 20 ms)
                x.update(round=r, n=n, cond=cond, var=var, sm_cond=wc.get("sm_mhz_median"),
                         sm_commit=wt.get("sm_mhz_median"), power_cond=wc.get("power_inst_w_median"),
                         pcap_cond=wc.get("sw_power_cap_frac"))
                rows.append(x)
            if r % 5 == 0:
                print(f"parts round {r} done", flush=True)
            if img.t > 5000:                                   # keep the host logs small
                img.reset_online()
        summ = {}
        for key in sorted({(x["n"], x["cond"], x["var"]) for x in rows}, key=str):
            xs = [x for x in rows if (x["n"], x["cond"], x["var"]) == key]
            nall = len(xs)
            xs = [x for x in xs if x.get("valid", True)]
            s = {k: A.summ([x[k] for x in xs if x.get(k) is not None]) for k in
                 ("total", "records", "root", "host_records_call_us", "host_enqueue_us", "sm_cond", "sm_commit",
                  "power_cond", "pcap_cond") if any(x.get(k) is not None for x in xs)}
            s["valid_fraction"] = len(xs) / nall
            summ[f"{key[0]}|{key[1]}|{key[2]}"] = s
            print(f"  n {str(key[0]):>5} {key[1]:>8} {key[2]:>16}: total {s['total']['median']:.4f} ms "
                  f"(p25 {s['total']['p25']:.4f}, p75 {s['total']['p75']:.4f})"
                  + (f", records {s['records']['median']:.4f}, root {s['root']['median']:.4f}" if "records" in s else "")
                  + (f", host enqueue {s['host_enqueue_us']['median']:.1f} us" if "host_enqueue_us" in s else "")
                  + (f", SM {s['sm_cond']['median']:.0f}/{s['sm_commit']['median']:.0f} MHz" if "sm_cond" in s and s['sm_cond'] and s.get('sm_commit') else ""),
                  flush=True)
        # paired per round: harness - busy (the launch gap inside the harness's window), per (n, cond)
        paired = {}
        for n in ns:
            for cond in ("fwd", "fill", "rest"):
                d = []
                for r in range(a.rounds):
                    h = [x["total"] for x in rows if x["round"] == r and (x["n"], x["cond"], x["var"]) == (n, cond, "harness")]
                    b = [x["total"] for x in rows if x["round"] == r and (x["n"], x["cond"], x["var"]) == (n, cond, "busy")
                         and x.get("valid", True)]
                    if h and b:
                        d.append(1e3 * (h[0] - b[0]))
                paired[f"{n}|{cond}|harness_minus_busy_us"] = A.summ(d)
        res["parts"] = dict(summary=summ, paired=paired, rows=rows, spin_cycles=a.spin, rest_s=a.rest, rounds=a.rounds)
        img.reset_online()
    # ---------------- replay of single_decode
    if "replay" in only:
        tr = RH.load_trace(paths.trace_dir(), "single_decode")
        res["replay"] = []
        for k in range(a.replays):
            for batch in (0, 8):
                img.reset_online()
                img.set_batching(batch)
                wit = witness.Witness(b"witness secret (harness)", img.chainlog[0], m=128, kind="lane128", mt=0)
                img.every_commit = True
                img.link = wit
                cm, nn, dec = [], [], []
                nv(f"replay_b{batch}")
                h0 = time.perf_counter()
                for writes, exec_ms, step_ms, d in tr:
                    cm.append(img.step(writes, d))
                    nn.append(int(writes.shape[0]))
                    dec.append(bool(d))
                h1 = time.perf_counter()
                nvp()
                img.link = None
                cma = np.array(cm)
                decm = cma[np.array(dec)]
                r_ = dict(batch=batch, steps=len(tr), commit_ms_sum=float(cma.sum()), per_step=cm, tokens=nn,
                          decode_steps=int(len(decm)), decode_median_ms=float(np.median(decm)),
                          decode_mean_ms=float(np.mean(decm)), decode_p90_ms=float(np.percentile(decm, 90)),
                          decode_max_ms=float(decm.max()), nvml=smp.window(h0, h1), replay_s=h1 - h0)
                res["replay"].append(r_)
                print(f"replay {k} batch {batch}: sum {r_['commit_ms_sum']:.2f} ms over {len(tr)} steps; decode steps "
                      f"median {r_['decode_median_ms']:.4f} mean {r_['decode_mean_ms']:.4f} p90 {r_['decode_p90_ms']:.4f} "
                      f"max {r_['decode_max_ms']:.4f} ms; SM {r_['nvml'].get('sm_mhz_median')} MHz", flush=True)
        img.set_batching(0)
    smp.stop()
    row = dict(kind="anomaly2_commit", **A.meta(__file__, extra=[prover.__file__, b3k.__file__, RH.__file__,
                                                                 os.path.join(A.HERE, "acommon.py")]),
               method=dict(weights=a.weights, margin_mib=a.margin_mib, watch=not a.no_watch, micro_reps=a.micro_reps,
                           rounds=a.rounds, tokens=a.tokens, spin_cycles=a.spin, rest_s=a.rest, replays=a.replays,
                           image="prover.Image(5,527 blocks, workspace 1.45 GiB, ws_chain, meta_chain, prealloc, "
                                 "stage_rows 2,048) as run_harness.py's final run"),
               **res)
    A.write_row(a.out, row)


if __name__ == "__main__":
    main()
