"""Requirement M: the verifier's sampled labels against coverage.py's labels from the scheduler's events, at the same
steps of the same trace (results/vllm_trace_v1). CPU only, from rows:

  python scripts/coverage_check.py [--results results] [--out results/coverage_check/coverage_check.json]

Inputs: every harness row and stall row that replayed results/vllm_trace_v1 (their 'trace' field): per challenge the
verifier's label counts over its sampled KV reads (verify.verify_element: label_headroom, label_active,
label_inactive) and the prover's own count over all slots (prover_label_counts: headroom, active, inactive;
prover.Image.labels). The scheduler's side: coverage.trace_intervals on the trace's events (the replay of
src/vllm_obs/replay.py), per step (active, inactive, headroom) slots.

The prover's count is of the state at its last commit T; the verifier also labels active every slot that an announced
step (one since T) is writing. The comparison moves those slots, taken from the trace (the writes of the challenge's
announced steps), to active: the ones never written before them from headroom (exact: headroom is "never written by a
committed step"), the others from inactive. The latter is exact unless a request that wrote in commit T finished and
its block was bound again in the announced steps (the prover then counted that slot active); the count is checked
not to go negative.

The step a challenge is compared at: a challenge during step k (its forward parked, in its launch, or done but not
committed) at the state after step k's events (its binds and writes; the scheduler's releases before it); a challenge
between steps, before step k, at the state after step k - 1; a harness row's end-of-workload challenge after its last
replayed step. Cheat challenges are left out (their memory is not the honest one).

Label definitions, side by side:
  headroom: verifier: the slot's ledger entry is zero (never written by a committed step; KV filler, no credit).
            coverage: never written ('initial', no credit). The same definition.
  active:   verifier: the record's request wrote in commit T (the last commit; with decode steps committed 8 at a time,
            any of its steps), or the slot is being written by an announced step. coverage: a written slot in a block
            that a live request holds. They differ where a live request did not write in commit T, where a live request
            holds another request's block (a prefix-cache hit: the record names its writer), and where the announced
            steps' slots were headroom or another request's at T.
  inactive: the other written slots, on both sides.
  The verifier's credit: KV reads with a record (active or inactive) and workspace reads attributed to a forward;
  coverage.py's: KV active and inactive and the declared activation (coverage.declared_activation). Neither credits
  filler (KV headroom, the pad, workspace filler). Only the KV pool's classes are compared here: the activation
  credit is not (the replay is given zero activation bytes), and the pad has no counterpart in vLLM.

Tests: a sampled share's Wilson 95% interval (z = 1.96) against the other computation's share at the same step, per
challenge; pooled per workload and class: z = (sum k - sum n p) / sqrt(sum n p (1 - p)). Reads of one challenge are
treated as independent draws over the KV pool's bytes (each slot one 256 KiB row)."""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(STUDY, "src"))
from vllm_obs.coverage import trace_intervals  # noqa: E402

TRACE = "results/vllm_trace_v1"
WORKLOADS = ["single_decode", "long_prefill", "batch_decode", "continuous", "pressure"]
CLASSES = ("headroom", "active", "inactive")
Z = 1.96


def split(z, name, lens_name):
    lens = z[lens_name]
    off = np.concatenate([[0], np.cumsum(lens)])
    a = z[name]
    return [a[off[i]:off[i + 1]] for i in range(len(lens))]


def events_of(z):
    """The replay's events (request ids shifted by one: the replay wants positive ids)."""
    rel, bind, wr = split(z, "release", "release_lens"), split(z, "bind", "bind_lens"), split(z, "wrange", "wrange_lens")
    us = z["step_us"]
    return [dict(step=i + 1, us=int(us[i]), release=[int(r) + 1 for r in rel[i]],
                 bind=[[int(b[0]) + 1, int(b[1]), int(b[2])] for b in bind[i]], clear=[], restore=[],
                 write=[[int(w[0]) + 1, int(w[1]), int(w[2])] for w in wr[i]]) for i in range(len(z["lens"]))]


def trace_steps(R, K=None):
    """The workloads in sequence as the harness replays them (the first K steps of each): the replay's events with a
    boundary event after each workload, where each workload starts in that sequence, and the trace's header."""
    """{workload: per step (active, inactive, headroom) slots after the step's events}, the workloads replayed one
    after another into one pool as the harness replays them (the first K steps of each; all with K None; request
    codes are distinct across workloads), the requests still holding blocks released where a workload stops (the
    tracing run reset vLLM's prefix cache between workloads: earlier workloads' slots stay written, held by none)."""
    T = os.path.join(R, os.path.relpath(TRACE, "results"))
    st = json.load(open(os.path.join(T, "startup.json")))
    header = dict(format="kvtrace1", blocks=st["kv"]["num_blocks"], block_size=16, layers=64, kv_heads=8, head_dim=128,
                  element_bytes=2)
    seq, where, us, slots = [], {}, 0, []
    for w in WORKLOADS:
        z = np.load(os.path.join(T, f"trace_{w}.npz"))
        ev = events_of(z)[:K]
        ws = split(dict(writes=z["writes"][:, 2], lens=z["lens"]), "writes", "lens")[:K]
        live = set()
        where[w] = len(seq)
        for e, x in zip(ev, ws):
            live -= set(e["release"])
            live |= {b[0] for b in e["bind"]}
            seq.append(dict(e, step=len(seq) + 1, us=us + e["us"]))
            slots.append(x)
        us = seq[-1]["us"]
        seq.append(dict(step=len(seq) + 1, us=us, release=sorted(live), bind=[], clear=[], restore=[], write=[]))
        slots.append(np.zeros(0, dtype=np.int64))
    return seq, where, slots, header


def scheduler_counts(R, K=None):
    """{workload: per step (active, inactive, headroom) slots after the step's events}, the workloads replayed one
    after another into one pool as the harness replays them (the first K steps of each; all with K None; request
    codes are distinct across workloads), the requests still holding blocks released where a workload stops (the
    tracing run reset vLLM's prefix cache between workloads: earlier workloads' slots stay written, held by none).
    Also {workload: per step the slots it writes} and per slot the first step (in the sequence) that writes it."""
    seq, where, slots, header = trace_steps(R, K)
    _, counts, _ = trace_intervals(seq, [0] * len(seq), [1] * len(seq), dict(header))
    n = header["blocks"] * 16
    first = np.full(n, len(seq), dtype=np.int64)
    for i in range(len(slots) - 1, -1, -1):
        first[slots[i]] = i
    cut = lambda a, w: a[where[w]:where[w] + (K or len(counts))]          # noqa: E731
    return ({w: cut(counts, w) for w in WORKLOADS}, n, {w: (cut(slots, w), where[w]) for w in WORKLOADS}, first)


def wilson(k, n):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return c - h, c + h


def challenges(R):
    """(source, name, workload, state step, verifier counts, prover counts or None) for every honest challenge on the
    trace."""
    out = []
    for f in sorted(glob.glob(os.path.join(R, "harness", "*", "results.json"))):
        d = json.load(open(f))
        if d.get("trace") != TRACE:
            continue
        src = "harness/" + os.path.basename(os.path.dirname(f))
        K = 200 if "--quick" in d["meta"]["command"] else None
        for name, c in d["challenges"].items():
            if "cheat" in name or name.endswith("_window") or "reads" not in c:
                continue
            w = name.split("_step")[0]
            if w not in WORKLOADS:
                continue
            k = int(name.split("_step")[1]) if "_step" in name else d["workloads"][w]["steps"] - 1
            out.append((src, name, w, k, c["reads"], c.get("prover_label_counts"), K, c.get("announced", 0)))
    for f in sorted(glob.glob(os.path.join(R, "challenge_stall", "*", "stall.json"))):
        d = json.load(open(f))
        if d.get("trace") != TRACE:
            continue
        src = "challenge_stall/" + os.path.basename(os.path.dirname(f))
        ver = {v["cid"]: v for v in d["verification"]}
        K = d["steps_per_workload"]
        for c in d["challenges"]:
            v = ver.get(c["cid"], {})
            if c["arrived_during"] == "round end" or "reads" not in v or v.get("rejected") or c["workload"] not in WORKLOADS:
                continue
            if c["round"] > 0:       # later rounds replay the trace again with the same request codes: no scheduler did
                continue
            k = c["step"] - 1 if c["kind"] == "between steps" else c["step"]
            if k < 0:
                continue
            out.append((src, f"cid {c['cid']}", c["workload"], k, v["reads"], c.get("prover_label_counts"), K,
                        c.get("announced", 0)))
    return out


def compare(R):
    sched, rows = {}, []
    for src, name, w, k, reads, plc, K, ann in challenges(R):
        if K not in sched:
            sched[K] = scheduler_counts(R, K)
        counts, nslots, steps, first = sched[K]
        a, i, h = counts[w][k]
        cov = dict(headroom=h / nslots, active=a / nslots, inactive=i / nslots)
        smp = {c: int(reads.get("label_" + c, 0)) for c in CLASSES}
        n = sum(smp.values())
        prv = inf = None
        if plc:
            sl, base = steps[w]
            lo_ = max(0, k - ann + 1)
            fl = np.unique(np.concatenate([sl[j] for j in range(lo_, k + 1)] + [np.zeros(0, dtype=np.int64)])) \
                if ann else np.zeros(0, dtype=np.int64)
            hf = int((first[fl] >= base + lo_).sum())
            inf = dict(slots=int(len(fl)), were_headroom=hf, steps=ann)
            prv = dict(headroom=plc[0] - hf, active=plc[1] + len(fl), inactive=plc[2] - (len(fl) - hf))
            assert min(prv.values()) >= 0, (src, name, plc, inf)
        r = dict(source=src, challenge=name, workload=w, step=k, kv_reads=n, sampled=smp,
                 scheduler={c: int(x) for c, x in zip(("active", "inactive", "headroom"), (a, i, h))},
                 prover=prv, prover_at_T=dict(zip(("headroom", "active", "inactive"), plc)) if plc else None,
                 announced_slots=inf)
        r["inside"] = {}
        for c in CLASSES:
            lo, hi = wilson(smp[c], n)
            r["inside"][c] = dict(scheduler=bool(lo <= cov[c] <= hi),
                                  prover=None if prv is None else bool(lo <= prv[c] / nslots <= hi))
        rows.append(r)
    pooled = {}
    for w in WORKLOADS + ["all"]:
        rw = [r for r in rows if w == "all" or r["workload"] == w]
        if not rw:
            continue
        pw = {}
        for c in CLASSES:
            for side in ("scheduler", "prover"):
                rs = [r for r in rw if r[side] is not None and r["kv_reads"]]
                if not rs:
                    continue
                k_ = sum(r["sampled"][c] for r in rs)
                ps = [r[side][c] / nslots for r in rs]
                e = sum(r["kv_reads"] * p for r, p in zip(rs, ps))
                var = sum(r["kv_reads"] * p * (1 - p) for r, p in zip(rs, ps))
                pw[f"{c}_{side}"] = dict(challenges=len(rs), sampled=k_, expected=round(e, 1),
                                         z=round((k_ - e) / math.sqrt(var), 2) if var > 0 else None,
                                         inside=sum(r["inside"][c][side] for r in rs))
        pw["exact_headroom_equal"] = sum(1 for r in rw if r["prover"] is not None and
                                         r["prover"]["headroom"] == r["scheduler"]["headroom"])
        pw["headroom_diff_max"] = max((abs(r["prover"]["headroom"] - r["scheduler"]["headroom"]) for r in rw
                                       if r["prover"] is not None), default=None)
        pw["exact_with_prover"] = sum(1 for r in rw if r["prover"] is not None)
        pooled[w] = pw
    return dict(trace=TRACE, nslots=nslots if rows else None, z=Z, sources=sorted({r["source"] for r in rows}),
                challenges=rows, pooled=pooled)


def report(res):
    print(f"Sources: {', '.join(res['sources'])}; {len(res['challenges'])} honest challenges; KV pool "
          f"{res['nslots']:,} slots. Per class: challenges whose sampled share's Wilson 95% interval holds the "
          f"other computation's share, and the pooled z.\n")
    print("| Workload | Challenges | KV reads | Class | Sampled | Scheduler (coverage.py): inside, pooled z | "
          "Prover's full count, announced steps' slots moved to active (the verifier's definitions): inside, pooled z |")
    print("|---|---|---|---|---|---|---|")
    for w, pw in res["pooled"].items():
        rw = [r for r in res["challenges"] if w == "all" or r["workload"] == w]
        for c in CLASSES:
            s, p = pw.get(f"{c}_scheduler"), pw.get(f"{c}_prover")
            print(f"| {w} | {len(rw)} | {sum(r['kv_reads'] for r in rw):,} | {c} | {s['sampled'] if s else '–':,} | "
                  + (f"{s['inside']}/{s['challenges']}, z {s['z']}" if s else "–") + " | "
                  + (f"{p['inside']}/{p['challenges']}, z {p['z']}" if p else "–") + " |")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(STUDY, "results"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = compare(a.results)
    report(res)
    if a.out:
        sys.path.insert(0, os.path.join(STUDY, "src"))
        import rowmeta
        res["meta"] = rowmeta.meta(__file__, extra_files=[os.path.join(STUDY, "src", "vllm_obs", f)
                                                          for f in ("coverage.py", "replay.py")])
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
