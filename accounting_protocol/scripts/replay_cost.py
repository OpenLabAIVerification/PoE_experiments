"""What the replay of SPEC 8.2 would cost on the real model, estimated on a CPU from the recorded unit traces (no GPU):
at a challenge once a second, the replay set and the tokens it would recompute, against the KV that is live then.

  python scripts/replay_cost.py --out results/age_limit/replay_cost_units.json

Per unit trace and workload (scripts/vllm_trace_v1.py --unit; a decode unit's injected prompt KV counts as written in
its step, before the forward's rows), the age-limit rule of src/agelimit.py with the unit's kv_age (prefill 0, decode
256; also decode 64) runs over every step. Challenges: one per second of the tracing run's own clock (the steps'
step_us), each between steps, after the first step that settled at or after that second.

At each challenge: the replay set R (agelimit.AgePolicy.replay_set: the requests whose writes the memory holds, the
requests that hold slots, closed under prefix-cache hit sources), its first step u0 and the window T - u0 + 1; the
tokens a replay recomputes: every position each request in R wrote up to then (prompt, injected or not, and the
tokens generated), as a teacher-forced prefill of each request; with prefix reuse, only the rows each request wrote
itself, each once (a shared prefix computed once by its writer and reused by the requests that hit it, as vLLM's
prefix cache did; a position recomputed after a preemption once); the same without the hit-source closure;
the live KV (slots a request holds) and the slots that hold content (the KV the image holds). Estimated replay time:
the tokens over the prefill unit's own measured rate (its rows: tokens written over the steps' engine time less the
tracer's own time, results/age_limit/age_limit_units.json), as one GPU of the same model would prefill them; an
estimate (attention over longer contexts costs more per token than the trace's average; batching of the replay as
the trace's).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import agelimit  # noqa: E402
import rowmeta  # noqa: E402

UNITS = {"results/vllm_trace_v1_w30_prefill": [0], "results/vllm_trace_v1_w30_decode": [256, 64]}
SLOT_BYTES = 64 * 4096


def split(z, a, lens):
    off = np.concatenate([[0], np.cumsum(z[lens])])
    A = z[a]
    return [A[off[i]:off[i + 1]] for i in range(len(z[lens]))]


def q(v):
    v = np.asarray(v, dtype=float)
    return dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), max=float(v.max()), mean=float(v.mean()))


def one(study, trace, w, kv_age, rate):
    d = os.path.join(study, trace)
    z = np.load(os.path.join(d, f"trace_{w}.npz"))
    nb = json.load(open(os.path.join(d, "startup.json")))["kv"]["num_blocks"]
    rel, bind, fill, wr = (split(z, "release", "release_lens"), split(z, "bind", "bind_lens"),
                           split(z, "fill", "fill_lens"), split(z, "writes", "lens"))
    us = z["step_us"]
    pol = agelimit.AgePolicy(nb, kv_age)
    ntok = {}                                   # request code -> positions written so far (max position + 1)
    nown = {}                                   # request code -> positions it wrote itself (no prefix hits; a position
    #                                             recomputed after a preemption counts once)
    due, nxt, out = [], 0, []
    t0 = time.time()
    for k in range(len(wr)):
        t = k + 1
        inj = agelimit.injected_rows(fill[k], bind[k], pol.tables())
        rows = np.concatenate([inj, wr[k]]) if len(inj) else wr[k]
        pol.step(t, rel[k], bind[k], rows)
        if len(rows):
            o_ = np.argsort(rows[:, 0], kind="stable")
            r_, p_ = rows[o_, 0], rows[o_, 1]
            cut = np.flatnonzero(np.r_[True, r_[1:] != r_[:-1], True])
            for a_, b_ in zip(cut[:-1].tolist(), cut[1:].tolist()):
                nown.setdefault(int(r_[a_]), set()).update(p_[a_:b_].tolist())
            order = np.lexsort((rows[:, 1], rows[:, 0]))
            r_, p_ = rows[order, 0], rows[order, 1]
            last = np.r_[r_[1:] != r_[:-1], True]
            for qq, p in zip(r_[last].tolist(), p_[last].tolist()):
                ntok[qq] = max(ntok.get(qq, 0), p + 1)
        if us[k] < nxt * 1e6:
            continue
        nxt = int(us[k] // 1e6) + 1                   # the next challenge: the first step settled after that second
        R, u0 = pol.replay_set()
        R0 = pol.content_writers() | pol.live()     # without the hit-source closure
        tok = sum(ntok.get(x, 0) for x in R)
        out.append(dict(T=t, requests=len(R), requests_no_closure=len(R0), u0=int(u0), window=int(t - u0 + 1),
                        tokens=int(tok), tokens_no_closure=int(sum(ntok.get(x, 0) for x in R0)),
                        tokens_reuse=int(sum(len(nown.get(x, ())) for x in R)),
                        live_slots=int(pol.rp.active.sum()), content_slots=int((pol.content_u >= 0).sum())))
    tok = np.array([o["tokens"] for o in out])
    tre = np.array([o["tokens_reuse"] for o in out])
    live = np.array([o["live_slots"] for o in out])
    cont = np.array([o["content_slots"] for o in out])
    return dict(unit=trace.split("_")[-1], workload=w, kv_age=kv_age, steps=len(wr), challenges=len(out),
                tracing_run_seconds=float(us[-1] / 1e6), seconds_cpu=round(time.time() - t0, 1),
                prefill_rate_tokens_per_s=rate,
                **{k: q([o[k] for o in out]) for k in ("requests", "requests_no_closure", "window", "tokens",
                                                       "tokens_no_closure", "tokens_reuse", "live_slots",
                                                       "content_slots")},
                tokens_over_live=q(tok / np.maximum(live, 1)), tokens_over_content=q(tok / np.maximum(cont, 1)),
                reuse_over_live=q(tre / np.maximum(live, 1)), reuse_over_content=q(tre / np.maximum(cont, 1)),
                replay_seconds_est=q(tok / rate), replay_reuse_seconds_est=q(tre / rate), live_kv_gb=q(live * SLOT_BYTES / 1e9),
                content_kv_gb=q(cont * SLOT_BYTES / 1e9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default=os.path.join(HERE, ".."))
    ap.add_argument("--out", default="results/age_limit/replay_cost_units.json")
    a = ap.parse_args()
    FILES = rowmeta.src_files()
    M0 = rowmeta.meta(__file__, extra_files=FILES)
    rows = json.load(open(os.path.join(a.study, "results/age_limit/age_limit_units.json")))
    pw = rows["traces"]["results/vllm_trace_v1_w30_prefill"]["workloads"]
    rate = {w: pw[w]["steps"]["forward_written_slots"] / pw[w]["steps"]["seconds_less_tracer"] for w in pw}
    res = []
    for trace, ages in UNITS.items():
        for w in ("mixed", "saturating"):
            for N in ages:
                r = one(a.study, trace, w, N, rate[w])
                res.append(r)
                print(f"{r['unit']} {w} kv_age {N}: {r['challenges']} challenges; replay set {r['requests']['median']:.0f} "
                      f"requests (median), {r['tokens']['median']:.0f} tokens = {r['replay_seconds_est']['median']:.1f} s "
                      f"(max {r['replay_seconds_est']['max']:.1f} s), with prefix reuse {r['tokens_reuse']['median']:.0f} = "
                      f"{r['replay_reuse_seconds_est']['median']:.1f} s; content KV {r['content_kv_gb']['median']:.1f} GB, "
                      f"tokens over content slots {r['tokens_over_content']['median']:.2f} (reuse "
                      f"{r['reuse_over_content']['median']:.2f}); window {r['window']['median']:.0f} steps "
                      f"({r['seconds_cpu']} s)", flush=True)
    out = dict(rows=res, prefill_rate_source="results/age_limit/age_limit_units.json (prefill unit: forward_written_slots "
               "/ seconds_less_tracer, per workload)", meta=rowmeta.recheck(M0, __file__, FILES))
    os.makedirs(os.path.dirname(os.path.join(a.study, a.out)), exist_ok=True)
    json.dump(out, open(os.path.join(a.study, a.out), "w"), indent=1)


if __name__ == "__main__":
    main()
