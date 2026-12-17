"""Stale tails under the KV age limit (SPEC 3.2), computed from the busy units' traces (section 20). CPU only.

The age rule (src/agelimit.py, as the replay runs of section 21 apply it) is run over each unit's trace, and every
slot it resets is classed by where it lies after the step's events:
  - tail: in a block that a live request holds (the slots past the positions it has written: a stale tail);
  - free: in a block that no live request holds.
Also counted, as an alternative rule: padding when a block is bound. For every block bound without a prefix hit,
the slots that hold content (KV of an earlier holder, not filler) and that the step does not write; padding them at
the bind leaves no stale tail, so the age rule would only reset free blocks.

The traces' trace_{w}.npz are not committed (README: release assets). --traces names the directory that holds
vllm_trace_v1_w30_{prefill,decode}/; each file's SHA-256 is checked against results/age_limit/age_limit_units.json.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import agelimit  # noqa: E402
import rowmeta  # noqa: E402

BS = agelimit.BS
UNITS = (("prefill", 0), ("decode", 256))          # kv_age of the examples (SPEC 3.2) and of section 21's runs
WORKLOADS = ("mixed", "saturating")


def split(z, a, lens):
    off = np.concatenate([[0], np.cumsum(z[lens])])
    A = z[a]
    return [A[off[i]:off[i + 1]] for i in range(len(z[lens]))]


def runs(slots):
    """Maximal runs of consecutive slots in a sorted array: each is one contiguous write per layer."""
    return 0 if len(slots) == 0 else int(1 + np.count_nonzero(np.diff(slots) != 1))


def stats(a):
    a = np.asarray(a, dtype=float)
    return dict(n=int(len(a)), median=float(np.median(a)) if len(a) else 0.0,
                p99=float(np.percentile(a, 99)) if len(a) else 0.0, max=float(a.max()) if len(a) else 0.0)


def one(path, nblocks, kv_age):
    z = np.load(path)
    writes = split(z, "writes", "lens")
    release = split(z, "release", "release_lens")
    bind = split(z, "bind", "bind_lens")
    fill = split(z, "fill", "fill_lens")
    pol = agelimit.AgePolicy(nblocks, kv_age)
    tot = dict(tail_slots=0, free_slots=0, tail_runs=0, free_runs=0, pad_slots=0, pad_runs=0, steps=len(writes))
    per = dict(tail_slots=[], tail_runs=[], pad_slots=[], pad_runs=[])
    written = np.zeros(nblocks * BS, dtype=bool)
    for k in range(len(writes)):
        t = pol.t + 1
        b = np.asarray(bind[k], dtype=np.int64).reshape(-1, 4)
        inj = agelimit.injected_rows(fill[k], bind[k], pol.tables())
        rows = np.concatenate([inj, writes[k]]) if len(inj) else np.ascontiguousarray(writes[k], dtype=np.int64)
        sl = rows[:, 2]
        sl = sl[sl >= 0]
        written[sl] = True
        fresh = np.unique(b[b[:, 3] == 0, 2])
        if len(fresh):                                 # padding at the bind: stale content the step does not write
            cand = (fresh[:, None] * BS + np.arange(BS)).ravel()
            pad = np.sort(cand[(pol.content_u[cand] >= 0) & ~written[cand]])
            if len(pad):
                tot["pad_slots"] += len(pad)
                tot["pad_runs"] += runs(pad)
                per["pad_slots"].append(len(pad))
                per["pad_runs"].append(runs(pad))
        written[sl] = False
        rs, _ = pol.step(t, release[k], bind[k], rows)
        if len(rs):
            held = np.zeros(nblocks, dtype=bool)
            for blocks in pol.rp._maps.values():
                held[blocks] = True
            tail = held[rs // BS]
            ts, fs = rs[tail], rs[~tail]
            tot["tail_slots"] += len(ts)
            tot["free_slots"] += len(fs)
            tot["tail_runs"] += runs(ts)
            tot["free_runs"] += runs(fs)
            if len(ts):
                per["tail_slots"].append(len(ts))
                per["tail_runs"].append(runs(ts))
    tot["policy_reset_slots"] = int(pol.stats["reset_slots"])
    assert tot["tail_slots"] + tot["free_slots"] == tot["policy_reset_slots"]
    return tot, {k: stats(v) for k, v in per.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", required=True, help="directory holding vllm_trace_v1_w30_{prefill,decode}/")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tail_resets", "tail_resets.json"))
    a = ap.parse_args()
    meta = rowmeta.meta(__file__, extra_files=[os.path.join(ROOT, "src", n) for n in
                                               ("agelimit.py", "vllm_obs/replay.py", "rowmeta.py")])
    meta["command"] = meta["command"].replace(os.path.abspath(a.traces), "<TRACES>").replace(a.traces, "<TRACES>")
    ages = json.load(open(os.path.join(ROOT, "results", "age_limit", "age_limit_units.json")))
    out = dict(units=[], meta=meta)
    t0 = time.time()
    for unit, kv_age in UNITS:
        key = f"results/vllm_trace_v1_w30_{unit}"
        T = ages["traces"][key]
        for w in WORKLOADS:
            path = os.path.join(a.traces, f"vllm_trace_v1_w30_{unit}", f"trace_{w}.npz")
            sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
            recorded = T["inputs"].get(f"{key}/trace_{w}.npz")
            assert sha == recorded, f"{path}: SHA-256 not the one the age-limit rows recorded"
            t1 = time.time()
            tot, per = one(path, T["header"]["blocks"], kv_age)
            replay = json.load(open(os.path.join(ROOT, "results", "replay_v1", f"{unit}_{w}", "prove.json")))
            out["units"].append(dict(unit=unit, workload=w, kv_age=kv_age, trace_sha256=sha,
                                     slot_bytes=T["kv_bytes_per_slot"], blocks=T["header"]["blocks"],
                                     seconds_less_tracer=T["workloads"][w]["steps"]["seconds_less_tracer"],
                                     replay_v1_reset_slots=replay["policy"]["reset_slots"],
                                     totals=tot, per_step=per, seconds_cpu=time.time() - t1))
            print(unit, w, tot, f"{time.time() - t1:.0f} s", flush=True)
    out["seconds_cpu"] = time.time() - t0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "x") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.relpath(a.out, ROOT))


if __name__ == "__main__":
    main()
