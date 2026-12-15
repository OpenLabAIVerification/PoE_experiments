"""Tables of the tracing run on real vLLM (results/vllm_trace_v1), from its rows, on a CPU.

  python vllm_trace_v1_tables.py [--rows results/vllm_trace_v1]

  python vllm_trace_v1_tables.py --rows results/vllm_trace_v1_30min [--bare results/vllm_config]

Sections: 0 how the rows were made; 1 the checks; 2 the replay of the scheduler's events (exact labels) and its
agreement with vLLM's block pool; 3 coverage (SPEC section 11), per workload, two weightings, two denominators: 3a with
the measured act_peak credited (as first reported), 3b with the declared activation computed from each step's token and
sampled-row counts, 3c that formula against the measured eager footprint; 4 the HBM classes of vLLM at each startup
stage and at the end, against the earlier measurement (README, Results 1); 5 the trace files, and the harness's loader
on them; 6 storage per step and per GPU-day (at the bare default configuration's rate where its rows exist); 7 the
weight commitment over vLLM's tensors, where the run digested them. The tracing run's timing is not a result: it is
used only as the time base of the coverage average (and of the storage estimate where no bare rows exist), and both
say so.
"""
import argparse
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(STUDY, "src"))
from vllm_obs.coverage import ROW, declared_activation, integrate, trace_intervals  # noqa: E402

WORKLOADS = ["single_decode", "long_prefill", "batch_decode", "continuous", "pressure"]
GiB, MiB = 1 << 30, 1 << 20
DAY = 86400


def load(*p):
    with open(os.path.join(*p)) as f:
        return json.load(f)


def steps_of(R, w):
    """The step rows of workload w: steps_<w>.jsonl, or steps_<w>.jsonl.gz (the 30-minute rows ship compressed)."""
    p = os.path.join(R, f"steps_{w}.jsonl")
    f = open(p) if os.path.exists(p) else gzip.open(p + ".gz", "rt")
    with f:
        return [json.loads(x) for x in f]


def split(z, name, lens_name):
    lens = z[lens_name]
    off = np.concatenate([[0], np.cumsum(lens)])
    a = z[name]
    return [a[off[i]:off[i + 1]] for i in range(len(lens))]


def events_of(z):
    """The replay's events (request ids shifted by one: the replay wants positive ids)."""
    rel, bind, wr = split(z, "release", "release_lens"), split(z, "bind", "bind_lens"), split(z, "wrange", "wrange_lens")
    us = z["step_us"]
    out = []
    for i in range(len(z["lens"])):
        out.append(dict(step=i + 1, us=int(us[i]), release=[int(r) + 1 for r in rel[i]],
                        bind=[[int(b[0]) + 1, int(b[1]), int(b[2])] for b in bind[i]], clear=[], restore=[],
                        write=[[int(w[0]) + 1, int(w[1]), int(w[2])] for w in wr[i]]))
    return out


def same_step_hits(z):
    """Prefix-cache hits on a block that another request binds fresh or writes in the same step."""
    bind, wr = split(z, "bind", "bind_lens"), split(z, "writes", "lens")
    n = 0
    for b, w in zip(bind, wr):
        fresh = set(b[b[:, 3] == 0, 2].tolist()) | set((w[:, 2] // 16).tolist())
        n += sum(1 for x in b[b[:, 3] == 1] if int(x[2]) in fresh)
    return n


def provenance(R):
    st, sm = load(R, "startup.json"), load(R, "summary.json")
    m = sm["meta"]
    print("## 0. How the rows were made\n")
    print(f"{m.get('gpu')} ({m.get('memory_total_mib', 0):,.0f} MiB, power cap {m.get('power_cap_w', 0):.0f} W), driver "
          f"{m.get('driver')}; vLLM {st['vllm']}, torch {st['torch']}, Python {m.get('python')}; model {st['model']} "
          f"revision {st['revision'][:8]}; job id {m.get('job_id') or 'none (no scheduler)'}.")
    print(f"Runner {st['model_runner']}, async scheduling {st['async_scheduling']}, CUDA graphs {st['cudagraph_mode']}, "
          f"compilation {st.get('compilation_mode')}, attention {st.get('attention_backend')}, max batched tokens "
          f"{st['max_num_batched_tokens']:,}, max sequences {st['max_num_seqs']}, max model length "
          f"{st['max_model_len']:,}, memory budget {100 * st['profile']['util']:.0f}%, prefix caching "
          f"{'on' if st['profile']['prefix'] else 'off'}; environment {st.get('env')}.")
    print(f"Command: {m['command']}")
    for k, v in sorted(m["script_sha256"].items()):
        print(f"  {k}  {v[:16]}")
    print()


def identical_rewrites(R, w, fp_steps, bs=16):
    """Per fingerprint interval (the steps after the previous fingerprint up to this one), the blocks written in it
    whose every written slot ends the interval holding the same (request, position, token) as before it. Returns
    (count over all intervals, {fingerprint step: count})."""
    z = np.load(os.path.join(R, f"trace_{w}.npz"))
    wr, tok, lens = z["writes"], z["tok"], z["lens"]
    fs = np.array(fp_steps)
    iv = np.searchsorted(fs, np.repeat(np.arange(len(lens)), lens), side="left")
    o = np.lexsort((np.arange(len(wr)), iv, wr[:, 2]))           # by slot, interval, order of writing
    sl, ivo = wr[o, 2], iv[o]
    last = np.r_[(sl[1:] != sl[:-1]) | (ivo[1:] != ivo[:-1]), True]
    g = o[last]                                                    # last write of each (slot, interval)
    prev = np.r_[-1, g[:-1]]
    has = np.r_[False, wr[g[1:], 2] == wr[g[:-1], 2]]             # the slot was written in an earlier interval
    same = has & (wr[g, 0] == wr[prev, 0]) & (wr[g, 1] == wr[prev, 1]) & (tok[g] == tok[prev])
    nb = int(wr[:, 2].max()) // bs + 1
    key = iv[g] * nb + wr[g, 2] // bs
    uk, inv = np.unique(key, return_inverse=True)
    allsame = np.ones(len(uk), bool)
    np.logical_and.at(allsame, inv, same)
    cnt = {}
    for k in (uk[allsame] // nb).tolist():
        if k < len(fs):
            cnt[int(fs[k])] = cnt.get(int(fs[k]), 0) + 1
    return int(allsame.sum()), cnt


def checks(R):
    sm = load(R, "summary.json")
    print("## 1. Checks per workload (counts; a failure count is the number of steps or items that failed)\n")
    print("| Workload | Requests | Steps | Writes | Records | Spot records (CPU) | Failures | Fingerprints | Blocks changed "
          "| Changed, not scheduled | Scheduled, unchanged | Preemptions | Resumes |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    tot = {}
    for w in WORKLOADS:
        d = sm["workloads"][w]
        c, fp = d["checks"], d["fingerprint"]
        fails = {k[5:]: v for k, v in c.items() if k.startswith("fail_")}
        for k in ("steps", "writes", "records", "spot_records"):
            tot[k] = tot.get(k, 0) + c.get(k, 0)
        print(f"| {w} | {d['requests']} | {d['steps']:,} | {c.get('writes', 0):,} | {c.get('records', 0):,} | "
              f"{c.get('spot_records', 0)} | {sum(fails.values())} {fails if fails else ''} | {fp.get('checks')} | "
              f"{fp.get('changed', 0):,} | {fp.get('changed_not_scheduled')} | {fp.get('scheduled_unchanged')} | "
              f"{d['preemptions']} | {d['resumes']} |")
    print(f"\nIn all: {tot['steps']:,} steps, {tot['writes']:,} writes, {tot['records']:,} records, "
          f"{tot['spot_records']} records recomputed on the CPU from the KV bytes. In no step did the scheduler ask "
          "for blocks to be zeroed or copied, a KV connector, speculative tokens or encoder inputs (the recorder "
          "raises on any).")
    expl = []
    for w in WORKLOADS:
        fpr = load(R, f"fingerprint_{w}.json") if os.path.exists(os.path.join(R, f"fingerprint_{w}.json")) else []
        su = [r for r in fpr if r["scheduled_unchanged"]]
        if not su:
            continue
        rep, nrep = identical_rewrites(R, w, [r["step"] for r in fpr])
        bad = [r["step"] for r in fpr if r["scheduled_unchanged"] > nrep.get(r["step"], 0)]
        expl.append(f"{w}: {sum(r['scheduled_unchanged'] for r in su)} in {len(su)} interval(s); written blocks whose every "
                    f"written slot ends the interval with the (request, position, token) it held before: "
                    f"{sum(nrep.get(r['step'], 0) for r in su)} in those intervals ({rep} in all intervals); intervals with "
                    f"more unchanged blocks than these: {len(bad)}" + (f" (steps {bad[:5]})" if bad else ""))
    if expl:
        print("Scheduled, unchanged: blocks the scheduler wrote whose bytes did not change between two fingerprints. A "
              "preempted request whose block was evicted recomputes its positions with the same tokens; when the pool is "
              "full it can get the same block back (after another request wrote into it and released it), and the block "
              "then ends the interval with its earlier contents. "
              + "; ".join(expl) + ".")
    print("Checked per step: slots inside the pool (before any KV read); positions equal the scheduler's; slot % 16 == "
          "position % 16; (request, position, slot) equal what the scheduler's block tables give; no position or slot "
          "twice; the token equals the request's token at that position; one record per write. Per workload: the "
          "ledger equals the last record of every written slot, zero elsewhere.\n")


def replay(R):
    st = load(R, "startup.json")
    nb = st["kv"]["num_blocks"]
    header = dict(format="kvtrace1", blocks=nb, block_size=16, layers=64, kv_heads=8, head_dim=128, element_bytes=2)
    print("## 2. The scheduler's events replayed (src/vllm_obs/replay.py)\n")
    print("| Workload | Events | Binds | Prefix-cache hits | Hits on a block filled in the same step | Releases | "
          "Held blocks equal vLLM's (steps) |")
    print("|---|---|---|---|---|---|---|")
    out = {}
    for w in WORKLOADS:
        z = np.load(os.path.join(R, f"trace_{w}.npz"))
        rows = steps_of(R, w)
        ev = events_of(z)
        held_ok = 0
        from vllm_obs.replay import Replay
        rp = Replay(dict(header))
        for i, e in enumerate(ev):
            rp.apply(e)
            held_ok += int(len(rp._refs) == rows[i]["held_at_schedule"])
        out[w] = ev
        print(f"| {w} | {len(ev):,} | {len(z['bind']):,} | {int(z['bind'][:, 3].sum()):,} | {same_step_hits(z)} | "
              f"{len(z['release']):,} | {held_ok:,} of {len(ev):,} |")
    print("\nEvery event applied without a TraceError. Held blocks: the replay's blocks with a holder after step t's "
          "event against vLLM's blocks with ref_cnt > 0 right after step t's schedule.\n")
    for w in WORKLOADS:
        p = prefix_computations(R, w)
        if p:
            n, comp = p
            print(f"Shared prefixes in {w}: {n:,} requests start with one of the four prefixes; a prefix's first block was "
                  f"computed (not a prefix-cache hit) {len(comp)} times (step, prefix: "
                  + ", ".join(f"{s} {q}" for s, q, _ in comp) + "); in "
                  f"{sum(1 for *_, o in comp if o)} of these steps the scheduler first scheduled another request with the "
                  "same prefix, the only way a hit on a block filled in the same step can arise.\n")
    return header, out


def prefix_computations(R, w, npre=4, plen=1500, probe=16):
    """The steps in which a shared prefix's first block was computed rather than hit, and whether another request with
    that prefix was first scheduled in the same step. The prefixes are scripts/vllm_memory.py's
    [rand_tokens(random.Random(7), 1500) for _ in range(4)], rand_tokens = randrange(1000, 150000) per token (repeated
    here: that script imports vLLM). A request's prefix is read from the tokens of its first `probe` positions when it
    computed them, or from the physical block its logical block 0 hit."""
    import random
    rng = random.Random(7)
    P = [tuple(rng.randrange(1000, 150000) for _ in range(plen))[:probe] for _ in range(npre)]
    z = np.load(os.path.join(R, f"trace_{w}.npz"))
    wr, tok = z["writes"], z["tok"]
    m = wr[:, 1] < probe
    first = {}
    for (q, p, _), t in zip(wr[m].tolist(), tok[m].tolist()):
        first.setdefault(q, {})[p] = t
    pid = {q: P.index(tuple(d[k] for k in range(probe))) for q, d in first.items()
           if len(d) == probe and tuple(d[k] for k in range(probe)) in P}
    b, bs = z["bind"], np.repeat(np.arange(len(z["bind_lens"])), z["bind_lens"])
    src, comp, of = {}, [], {}
    for (q, lb, pb, h), s in zip(b[b[:, 1] == 0].tolist(), bs[b[:, 1] == 0].tolist()):
        if h == 0:
            src[pb] = pid.get(q)
            if src[pb] is not None:
                comp.append((s, q, src[pb]))
        of[q] = src.get(pb)
    if not comp:
        return None
    nr, ns = z["new_reqs"], np.repeat(np.arange(len(z["new_lens"])), z["new_lens"])
    first_sched = {}
    for (q, _, _), s in zip(nr.tolist(), ns.tolist()):
        first_sched.setdefault(q, s)
    out = [(s, p, any(ss == s and r != q and of.get(r) == p for r, ss in first_sched.items())) for s, q, p in comp]
    return sum(1 for v in of.values() if v is not None), out


def sampled_of(R, w):
    """Rows the forward computed logits for, per step: recorded (npz `sampled`), or, for rows recorded before that
    field, the step's write ranges less one in steps that used the whole token budget (the one prefill chunk the
    budget cut samples nothing; exact unless that chunk ended exactly at its prompt's end)."""
    z = np.load(os.path.join(R, f"trace_{w}.npz"))
    if "sampled" in z.files:
        return z["sampled"].astype(np.int64), True
    budget = load(R, "startup.json")["max_num_batched_tokens"]
    return z["wrange_lens"] - (z["lens"] >= budget).astype(np.int64), False


def coverage(R, header, events, kind="measured"):
    st, mem = load(R, "startup.json"), load(R, "memory.json")
    W = st["geometry"]["sizes"]["weight"]
    cuda = st["total"]
    served = next(s for s in mem["series"] if s["label"] == "served")
    board = served["nvml_total"]
    ws = st["peak_activation_memory"]
    slots = header["blocks"] * 16
    image = dict(slots=slots, weights=W)
    if kind == "measured":
        print("## 3a. Coverage with the measured act_peak credited (as reported before)\n")
    else:
        exact = all(sampled_of(R, w)[1] for w in WORKLOADS)
        print("## 3b. Coverage (SPEC section 11) with the declared activation credited, computed from each step's "
              "token and sampled-row counts (src/vllm_obs/coverage.declared_activation); the measured act_peak beside "
              "it, not credited\n")
        print("Declared = 2 B x max(81,920 n, 157,056 r) for n tokens and r sampled rows (see section 3c). Sampled rows: "
              + ("recorded per step (the logits' rows)." if exact else "the step's write ranges, less one in steps that "
                 "used the whole 8,192-token budget (rows recorded before the per-step count existed)."))
        print()
    print(f"Weights {W:,} B (the model's parameters); non-weight bytes: CUDA-visible {cuda - W:,} B "
          f"({(cuda - W) / GiB:.2f} GiB), board {board - W:,} B ({(board - W) / GiB:.2f} GiB). KV pool "
          f"{slots * ROW / GiB:.2f} GiB ({slots:,} slots of {ROW // 1024} KiB). The state of a step is the one after its "
          "events. KV active: written slots in blocks a live request holds, each physical slot once; inactive: written "
          "slots in blocks no live request holds (prefix cache); headroom: never written. Activation: "
          + ("the step's act_peak (the bytes its forward allocated, outside the CUDA graph pool), credited as declared "
             "by inference. " if kind == "measured" else "the declared activation (computed), credited. ") +
          f"Workspace unused by the step: vLLM's profiled peak activation ({ws / GiB:.2f} GiB, the "
          "workspace vLLM budgets) minus the step's bytes; not credited. Weighting: per step (each step counts once), "
          "and by the step's execute time in this tracing run (a time base only; the run's timing is not a result).\n")
    res = {}
    cols = ("active", "stale", "activation", "credited", "workspace_unused", "initial", "other")
    head = ("| Workload | KV active | KV inactive | Activation, declared | Credited (sum) | Workspace unused by the step "
            "| KV headroom | Remainder |") if kind == "measured" else (
            "| Workload | KV active | KV inactive | Activation, declared (computed) | Credited (sum) | act_peak, measured "
            "(not credited) | Workspace unused by the step | KV headroom | Remainder |")
    for weighting in ("step", "exec"):
        for denom in ("cuda", "board"):
            print(f"### Weighted per {'step' if weighting == 'step' else 'execute time'}, denominator: "
                  f"{'CUDA-visible' if denom == 'cuda' else 'board (NVML)'} non-weight bytes\n")
            print(head)
            print("|---" * (head.count("|") - 1) + "|")
            acc, dur = dict.fromkeys(cols + ("measured",), 0.0), 0
            for w in WORKLOADS:
                rows = steps_of(R, w)
                meas = [r["act_peak"] for r in rows]
                if kind == "measured":
                    act = meas
                else:
                    smp, _ = sampled_of(R, w)
                    act = [declared_activation(int(r["tokens"]), int(k)) for r, k in zip(rows, smp, strict=True)]
                wt = [1] * len(rows) if weighting == "step" else [max(1, round(r["exec_ms"] * 1000)) for r in rows]
                iv, counts, _ = trace_intervals(events[w], act, wt, dict(header))
                g = integrate(iv, sum(wt), image, cuda, board=board, workspace=ws)
                f = dict(g["fraction_of_nonweight"] if denom == "cuda" else g["fraction_of_board_nonweight"])
                f["measured"] = sum(a * b for a, b in zip(meas, wt)) / sum(wt) / ((cuda if denom == "cuda" else board) - W)
                res[(weighting, denom, w)] = f
                for k in cols + ("measured",):
                    acc[k] += f[k] * sum(wt)
                dur += sum(wt)
                show = cols if kind == "measured" else cols[:4] + ("measured",) + cols[4:]
                print(f"| {w} | " + " | ".join(f"{100 * f[k]:.2f}%" for k in show) + " |")
            if len(WORKLOADS) > 1:
                print(f"| all {len(WORKLOADS)}, in sequence | " + " | ".join(f"{100 * acc[k] / dur:.2f}%" for k in show) + " |")
            print()
    if kind == "measured":
        return res
    c = served["classes"]["classes"]
    parts = [("CUDA graph pool (FULL decode graphs keep their activations here)", c["graph_pool"]),
             ("Other PyTorch allocations (vLLM's buffers)", c["other_torch"]),
             ("The tracer's buffers (this run only)", c["tracer"]),
             ("PyTorch reserved, free, beyond the workspace", c["reserved_free"] - ws),
             ("Outside PyTorch (CUDA context, libraries)", c["outside_torch"]),
             ("Free (outside vLLM's 92% budget, and KV not taken by the pinned pool)", c["free"])]
    print("Composition of the remainder at the end of serving (memory classes, src/vllm_obs/memmap.py; the workspace "
          "is subtracted from PyTorch's reserved free memory, which holds it at the end of serving):\n")
    print("| Part | GiB | Share of CUDA-visible non-weight | Share of board non-weight |")
    print("|---|---|---|---|")
    for name, b in parts + [("NVML's reserve (board total only)", board - cuda)]:
        print(f"| {name} | {b / GiB:.2f} | {'' if 'board total' in name else f'{100 * b / (cuda - W):.2f}%'} | "
              f"{100 * b / (board - W):.2f}% |")
    pool = slots * ROW
    print(f"\nThe KV pool is {100 * pool / (cuda - W):.2f}% of the CUDA-visible non-weight bytes: the ceiling of the KV "
          "rows. KV active as a share of the KV pool (the same averages, over the pool instead):\n")
    print("| Workload | Per step | Per execute time |")
    print("|---|---|---|")
    for w in WORKLOADS:
        print(f"| {w} | " + " | ".join(f"{100 * res[(wt, 'cuda', w)]['active'] * (cuda - W) / pool:.2f}%"
                                        for wt in ("step", "exec")) + " |")
    print()
    return res


def classes_row(c, extra=None):
    keys = ("weights", "kv", "graph_pool", "other_torch", "tracer", "reserved_free", "outside_torch", "free")
    return " | ".join(f"{c[k] / GiB:.2f}" for k in keys)


def memory(R):
    mem, st, sm = load(R, "memory.json"), load(R, "startup.json"), load(R, "summary.json")
    print("## 4. HBM classes of vLLM in the tracing configuration (GiB of the CUDA-visible total)\n")
    print("| Stage | Weights | KV pool | CUDA graph pool | Other PyTorch | Tracer | Reserved free | Outside PyTorch | Free | "
          "PyTorch reserved | Peak allocated in stage |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    ser = mem["series"]
    prev_alloc = None
    for s in ser:
        if "classes" not in s:
            prev_alloc = s["allocated"]
            continue
        c = s["classes"]["classes"]
        peak = s["peak_allocated"] - (prev_alloc or 0) if s["label"].endswith("_exit") else None
        label = s["label"]
        if label == "initialize_kv_cache_exit" and c["kv"] < st["kv"]["storage_bytes"]:
            label += f" (vLLM's minimal KV for CUDA graph profiling, {c['kv'] // (64 * 65536):,} blocks)"
        print(f"| {label} | {classes_row(c)} | {s['reserved'] / GiB:.2f} | "
              f"{'' if peak is None else f'{peak / GiB:.2f}'} |")
        prev_alloc = s["allocated"]
    for s in ser:
        if s["label"].endswith("_enter"):
            pass
    act = {w: max(r["act_peak"] for r in steps_of(R, w)) for w in WORKLOADS}
    res = {w: (min(r["torch_reserved"] for r in steps_of(R, w)), max(r["torch_reserved"] for r in steps_of(R, w)))
           for w in WORKLOADS}
    ready = next(s for s in ser if s["label"] == "ready")
    tr = next(s for s in ser if s["label"] == "tracer_ready")
    print(f"\nvLLM's profile: peak activation {st['peak_activation_memory'] / GiB:.2f} GiB, CUDA graph estimate "
          f"{st['cudagraph_memory_estimate'] / GiB:.2f} GiB. Serving: largest act_peak per workload (GiB) "
          + ", ".join(f"{w} {a / GiB:.3f}" for w, a in act.items()) + ".")
    print(f"PyTorch reserved: {ready['reserved'] / GiB:.3f} GiB when vLLM was ready, {tr['reserved'] / GiB:.3f} GiB after "
          f"the tracer's buffers ({st['tracer']['bytes'] / MiB:.1f} MiB), per workload (min, max over its steps) "
          + ", ".join(f"{w} {a / GiB:.3f}-{b / GiB:.3f}" for w, (a, b) in res.items())
          + f"; at the end {sm['end_torch_reserved'] / GiB:.3f} GiB.")
    board = ser[-1]["classes"].get("board_reserve")
    print(f"NVML's reserve (board total minus CUDA-visible total): {board / MiB:.1f} MiB.\n")
    # the earlier measurement (README Results 1, CUDA graphs row: V2 runner)
    sp = os.path.join(STUDY, "results", "vllm_survey", "graphs")
    if os.path.exists(os.path.join(sp, "startup.json")):
        o, os_ = load(sp, "startup.json"), load(sp, "summary.json")
        b = o["torch_blocks_by_class"]
        e = os_["end_torch_blocks_by_class"]
        c0 = next(s for s in ser if s["label"] == "ready")["classes"]
        c1 = ser[-1]["classes"]
        cr = c0["classes"]
        ce = c1["classes"]
        print("Against README Results 1, CUDA graphs row (results/vllm_survey/graphs, V2 runner). The earlier rows sort "
              "the graph pool's blocks into 'other' and 'reserved free' and count NVML's reserve as outside PyTorch; "
              "the V1 columns below are regrouped the same way.\n")
        print("| | Weights | KV pool | KV blocks | Activation peak (vLLM profile) | CUDA graph estimate | Other PyTorch | "
              "Reserved free | Outside PyTorch (with NVML reserve) |")
        print("|---|---|---|---|---|---|---|---|---|")
        print(f"| V2, startup (README) | {b['weights'] / GiB:.2f} | {b['kv'] / GiB:.2f} | {o['kv']['num_blocks']:,} | "
              f"{o['peak_activation_memory'] / GiB:.2f} | {o['cudagraph_memory_estimate'] / GiB:.2f} | "
              f"{b['other_allocated'] / GiB:.2f} | {b['reserved_free'] / GiB:.2f} | {o['non_torch'] / GiB:.2f} |")

        def v1(c, cc):
            oth = c["other_torch"] + c["graph_pool_allocated"] + c["tracer"]
            rf = c["reserved_free"] + c["graph_pool"] - c["graph_pool_allocated"]
            return f"{c['weights'] / GiB:.2f} | {c['kv'] / GiB:.2f} | {st['kv']['num_blocks']:,} | " \
                   f"{st['peak_activation_memory'] / GiB:.2f} | {st['cudagraph_memory_estimate'] / GiB:.2f} | " \
                   f"{oth / GiB:.2f} | {rf / GiB:.2f} | {(c['outside_torch'] + cc['board_reserve']) / GiB:.2f}"
        print(f"| V1 (this run), ready | {v1(cr, c0)} |")
        print(f"| V2, end of serving | {e['weights'] / GiB:.2f} | {e['kv'] / GiB:.2f} | {o['kv']['num_blocks']:,} | | | "
              f"{e['other_allocated'] / GiB:.2f} | {e['reserved_free'] / GiB:.2f} | "
              f"{(os_['end_nvml_used'] - os_['end_torch_reserved']) / GiB:.2f} |")
        print(f"| V1 (this run), end of serving | {v1(ce, c1)} |")
        print()


def trace_files(R):
    st = load(R, "startup.json")
    print("## 5. The trace (trace_<workload>.npz)\n")
    for k, v in st["trace_fields"].items():
        print(f"- `{k}`: {v}")
    print("\n| Workload | Steps | Writes | File (bytes) | Bytes per step | Largest arrays (bytes, uncompressed) |")
    print("|---|---|---|---|---|---|")
    sm = load(R, "summary.json")
    for w in WORKLOADS:
        d = sm["workloads"][w]
        a = sorted(d["npz_array_bytes"].items(), key=lambda x: -x[1])[:4]
        print(f"| {w} | {d['steps']:,} | {d['checks'].get('writes', 0):,} | {d['npz_file_bytes']:,} | "
              f"{d['npz_file_bytes'] / d['steps']:,.0f} | {', '.join(f'{k} {v:,}' for k, v in a)} |")
    # the harness's loader, unchanged; it reads steps_<w>.jsonl, so compressed step rows are expanded into a temporary
    # folder first (beside links to the trace files), as a replay with the harness would need them
    try:
        import tempfile
        from run_harness import load_trace
        n, gz = [], []
        with tempfile.TemporaryDirectory() as tmp:
            for w in WORKLOADS:
                src = R
                if not os.path.exists(os.path.join(R, f"steps_{w}.jsonl")):
                    src = tmp
                    gz.append(w)
                    os.symlink(os.path.abspath(os.path.join(R, f"trace_{w}.npz")), os.path.join(tmp, f"trace_{w}.npz"))
                    with gzip.open(os.path.join(R, f"steps_{w}.jsonl.gz"), "rb") as fi, \
                            open(os.path.join(tmp, f"steps_{w}.jsonl"), "wb") as fo:
                        fo.write(fi.read())
                tr = load_trace(src, w)
                z = np.load(os.path.join(R, f"trace_{w}.npz"))
                assert len(tr) == len(z["lens"]) and sum(x[0].shape[0] for x in tr) == int(z["lens"].sum())
                assert all(x[0].shape[1] == 3 for x in tr)
                n.append(f"{w} {len(tr):,} steps")
        print(f"\nscripts/run_harness.py load_trace loads every workload: {', '.join(n)}"
              + (f" (step rows of {', '.join(gz)} expanded from steps_<w>.jsonl.gz first; the harness reads "
                 f"steps_<w>.jsonl)" if gz else "") + ".\n")
    except Exception as e:   # reported, not hidden
        print(f"\nscripts/run_harness.py load_trace FAILED: {type(e).__name__}: {e}\n")


def bare_rates(bare):
    """{workload: (rounds, median seconds, median engine steps)} of the bare runs in vLLM's default configuration."""
    import glob
    runs = sorted(glob.glob(os.path.join(bare, "w30_default_r*", "summary.json")))
    by = {}
    for f in runs:
        for w, d in load(f)["workloads"].items():
            by.setdefault(w, []).append((d["seconds"], d["steps"]))
    return {w: (len(v), float(np.median([x[0] for x in v])), float(np.median([x[1] for x in v]))) for w, v in by.items()}


def storage(R, bare=None):
    sm = load(R, "summary.json")
    br = bare_rates(bare) if bare else {}
    use_bare = bool(br) and all(w in br for w in WORKLOADS)
    print("## 6. Storage from the real trace (bytes per step, and per GPU-day)\n")
    print("Per write: its record (32 B, the ledger entry) and the record's contents (KV digest 32 B, output-row digest "
          "32 B, header of request, position, token and slot 16 B: 80 B), which the commit-update openings need for "
          "every write since the previous challenge. Per step to the witness: the slot-list commitment S (32 B) and the "
          "chain value R (32 B; one per commit, so less with batched decode steps): 64 B unbatched, payload only. "
          "Events for exact labels, binary: bind 13 B (request, logical block, block u32, hit u8), release 4 B, write "
          "range 12 B.")
    if use_bare:
        print("Per GPU-day: the trace's totals over the time the same workload took bare in vLLM's default "
              "configuration (V2 runner, async scheduling; median of the rounds in "
              f"{os.path.relpath(bare, STUDY)}/w30_default_r*), and the witness's 64 B per step at the bare run's step "
              "rate (the bare run takes its own number of steps). The tracing run's own rate is not used. Events: binds, "
              "releases and write ranges. A workload with arrivals in wall time runs at its offered load, not at the "
              "engine's largest throughput.\n")
        print("| Workload | Trace steps | Writes per step | Records B/step | Record contents B/step | Events B/step | Bare "
              "rounds | Bare seconds | Bare steps per s | Records per day (M) | Events per day (M) | Records GB/day | "
              "Record contents GB/day | Events GB/day | Witness MB/day |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    else:
        print("The step rate is this tracing run's (step_ms: the engine step's wall time with the tracer's work included; "
              "exec_ms: the forward alone); it is not a measured serving rate.\n")
        print("| Workload | Steps | Writes per step | Records B/step | Record contents B/step | Witness B/step | Events "
              "B/step | Steps per s (step_ms / exec_ms) | Records GB/day | Record contents GB/day | Events GB/day | "
              "Witness MB/day |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    T = dict(steps=0, writes=0, ev=0, nev=0, step_s=0.0, exec_s=0.0, bare_s=0.0, bare_steps=0.0)

    def line(name, S, wr, ev, ss, es, bs=None, bsteps=None, rounds=None, nev=0):
        if bs is not None:
            g = DAY / bs
            print(f"| {name} | {S:,} | {wr / S:,.1f} | {32 * wr / S:,.0f} | {80 * wr / S:,.0f} | {ev / S:,.1f} | "
                  f"{rounds} | {bs:,.1f} | {bsteps / bs:.1f} | {wr * g / 1e6:,.1f} | {nev * g / 1e6:,.2f} | "
                  f"{32 * wr * g / 1e9:.2f} | {80 * wr * g / 1e9:.2f} | {ev * g / 1e9:.3f} | {64 * bsteps * g / 1e6:.0f} |")
            return
        rate = S / ss
        print(f"| {name} | {S:,} | {wr / S:,.1f} | {32 * wr / S:,.0f} | {80 * wr / S:,.0f} | 64 | {ev / S:,.1f} | "
              f"{rate:.1f} / {S / es:.1f} | {32 * wr / S * rate * DAY / 1e9:.2f} | {80 * wr / S * rate * DAY / 1e9:.2f} | "
              f"{ev / S * rate * DAY / 1e9:.3f} | {64 * rate * DAY / 1e6:.0f} |")
    for w in WORKLOADS:
        rows = steps_of(R, w)
        z = np.load(os.path.join(R, f"trace_{w}.npz"))
        S, wr = len(rows), int(z["lens"].sum())
        ev = 13 * len(z["bind"]) + 4 * len(z["release"]) + 12 * len(z["wrange"])
        nev = len(z["bind"]) + len(z["release"]) + len(z["wrange"])
        ss, es = sum(r["step_ms"] for r in rows) / 1e3, sum(r["exec_ms"] for r in rows) / 1e3
        for k, v in (("steps", S), ("writes", wr), ("ev", ev), ("nev", nev), ("step_s", ss), ("exec_s", es)):
            T[k] += v
        if use_bare:
            k, bs, bsteps = br[w]
            T["bare_s"] += bs
            T["bare_steps"] += bsteps
            line(w, S, wr, ev, ss, es, bs, bsteps, k, nev)
        else:
            line(w, S, wr, ev, ss, es)
    if len(WORKLOADS) > 1:
        line(f"all {len(WORKLOADS)}", T["steps"], T["writes"], T["ev"], T["step_s"], T["exec_s"],
             *((T["bare_s"], T["bare_steps"], "", T["nev"]) if use_bare else ()))
    st = load(R, "startup.json")
    ns = st["tracer"]["nslots"]
    print(f"\nRetained prover state after pruning (SPEC 10, first row) for this pool: {ns:,} slots x (80 B record "
          f"contents + 32 B ledger entry) = {ns * 112 / 1e6:.2f} MB, constant.\n")


def activation_check(R):
    """Section 3c: the declared activation's formula against vLLM's measured eager footprint."""
    print("## 3c. The declared activation, and the measured eager footprint\n")
    print("Qwen3-32B in vLLM's fused layout (BF16): residual stream and normed input [n, 5,120]; qkv_proj output "
          "[n, 10,240] (64 query heads and 2 x 8 KV heads of 128); attention output [n, 8,192]; gate_up_proj output "
          "[n, 51,200]; SiLU-and-mul output [n, 25,600]; down_proj and o_proj outputs [n, 5,120]; logits [r, 151,936] "
          "for the r sampled rows. Declared (minimum live set at the step's peak, no recomputation, every operator over "
          "the whole batch): 2 B x max(n x (5,120 + 3 x 25,600), n x (5,120 + 10,240 + 8,192), r x (5,120 + 151,936)) "
          "= max(163,840 n, 47,104 n, 314,112 r) bytes.\n")
    X, Y, D = [], [], []
    rows_small = []
    for w in WORKLOADS:
        rows = steps_of(R, w)
        smp, _ = sampled_of(R, w)
        for r, k in zip(rows, smp):
            d = declared_activation(int(r["tokens"]), int(k))
            if r["tokens"] > 512:
                X.append(r["tokens"])
                Y.append(r["act_peak"])
                D.append(d)
            else:
                rows_small.append((r["act_peak"], d, int(r["tokens"]), int(k)))
    if X:
        X, Y, D = np.array(X), np.array(Y), np.array(D)
        a, b = np.polyfit(X, Y, 1)
        big = X == X.max()
        print(f"Steps of more than 512 tokens (they run without CUDA graphs: everything they hold is in act_peak): "
              f"{len(X):,}. Measured act_peak = {a:,.1f} B per token x n + {b:,.0f} B (least squares); at "
              f"{int(X.max()):,} tokens {int(Y[big].max()):,} B = {Y[big].max() / X.max():,.1f} B per token, against "
              f"the declared {int(D[big].max()):,} B ({163840:,} B per token): declared / measured = "
              f"{D[big].max() / Y[big].max():.3f}. Over these steps declared / measured ranges "
              f"{(D / Y).min():.3f}-{(D / Y).max():.3f}.")
        print("The measured footprint is 2 B x (2 x 5,120 + 3 x 25,600 + 8,192) = 190,464 B per token: vLLM keeps one "
              "more [n, 5,120] tensor and one [n, 8,192] tensor alive through the MLP (consistent with the inputs of "
              "its compiled graph pieces staying alive while the piece runs). The declared minimum does not count them.")
    sv = os.path.join(STUDY, "results", "vllm_survey", "eager", "startup.json")
    if os.path.exists(sv):
        e = load(sv)
        n, rq = e["max_num_batched_tokens"], e["max_num_seqs"]
        d = declared_activation(n, rq)
        print(f"vLLM's profiled peak in eager mode (results/vllm_survey/eager, the survey's D): "
              f"{e['peak_activation_memory']:,} B for its {n:,}-token profile step = "
              f"{e['peak_activation_memory'] / n:,.1f} B per token; declared for n = {n:,}, r = {rq}: {d:,} B "
              f"(declared / profiled = {d / e['peak_activation_memory']:.3f}).")
    allr = [(a, d) for a, d in zip(Y, D)] + [(x[0], x[1]) for x in rows_small] if len(X) else \
        [(x[0], x[1]) for x in rows_small]
    below = [(a, d) for a, d in allr if a < d]
    print(f"Over all {len(allr):,} steps, the measured act_peak is below the declared value in {len(below):,}"
          + (f" (largest shortfall {max(d - a for a, d in below):,.0f} B)" if below else "") + ".")
    if rows_small:
        m = np.array(rows_small, dtype=float)          # act_peak, declared, n, r
        dec, mix = m[m[:, 2] == m[:, 3]], m[m[:, 2] != m[:, 3]]
        if len(dec):
            q = dec[:, 0] / dec[:, 3]
            print(f"Decode-only steps (one token per request, every row sampled; FULL CUDA graphs): {len(dec):,}. Their "
                  f"declared value is the logits term, "
                  f"314,112 B per sampled row; act_peak per sampled row: median {np.median(q):,.0f} B (range "
                  f"{q.min():,.0f}-{q.max():,.0f}). vLLM computes the logits after the graph, so act_peak sees them; the "
                  "layers' activations stay in the CUDA graph pool, which act_peak does not count.")
        if len(mix):
            q = mix[:, 0] / mix[:, 2]
            print(f"Other steps of up to 512 tokens (prefill chunks, or a preempted request recomputing its tokens; "
                  f"PIECEWISE CUDA graphs): {len(mix):,}. act_peak per token: "
                  f"median {np.median(q):,.0f} B (range {q.min():,.0f}-{q.max():,.0f}), declared / act_peak median "
                  f"{np.median(mix[:, 1] / mix[:, 0]):.3f}. That is about 64 x 16.5 KB per token: per layer, about one "
                  "attention output ([n, 8,192] BF16, 16,384 B per token) allocated outside the graph pool and held for "
                  "the whole forward (which buffer it is was not identified). The layer activations of the graph "
                  "pieces themselves stay in the pool.")
    print()


def weights(R):
    p = os.path.join(R, "weights.json")
    if not os.path.exists(p):
        return
    w = load(p)["summary"]
    print("## 7. The weight commitment over the tensors vLLM holds (REQUIREMENTS R1, weights row)\n")
    print(f"Keyed BLAKE3 digest (K_w) per tensor of vLLM's fused layout: on the CPU from the safetensors shards "
          f"(scripts/vllm_weights_cpu.py; every shard checked against its LFS hash; q, k, v concatenated into "
          f"qkv_proj, gate and up into gate_up_proj), and on the GPU from vLLM's live tensors right after load_model "
          f"and again at the end of serving.\n")
    print("| Quantity | Value |")
    print("|---|---|")
    for k, v in (("tensors (CPU / vLLM)", f"{w['cpu_tensors']} / {w['vllm_tensors']}"),
                 ("digests equal on the CPU, after load_model and at the end", f"{w['matching']} of {w['tensors']}"),
                 ("mismatches", ", ".join(w["mismatches"]) or "none"),
                 ("bytes digested", f"{w['bytes']:,}"),
                 ("weights root (CPU = after load_model = at the end)", f"{w['roots']['cpu']} ({'equal' if w['roots_equal'] else 'NOT equal'})"),
                 ("bytes in whole 2 MiB pages (challenged by the layout)", f"{w['challenged_bytes']:,}"),
                 ("tensors under one page (no region; digest only)",
                  f"{w['under_one_page']['tensors']} tensors, {w['under_one_page']['bytes']:,} B ({', '.join(w['under_one_page']['kinds'])})"),
                 ("tails past the last whole page (digest only)", f"{w['tails']['tensors']} tensors, {w['tails']['bytes']:,} B"),
                 ("GPU time for all digests (s), after load / at end", f"{w['gpu_seconds']['load']} / {w['gpu_seconds']['end']}")):
        print(f"| {k} | {v} |")
    print()


def main():
    global WORKLOADS
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=os.path.join(STUDY, "results", "vllm_trace_v1"))
    ap.add_argument("--bare", default=None, help="folder of bare runs in vLLM's default configuration (w30_default_r*): "
                    "storage per GPU-day at their rate (default for the 30-minute rows: results/vllm_config)")
    a = ap.parse_args()
    R = a.rows
    WORKLOADS = list(load(R, "summary.json")["workloads"])
    bare = a.bare or (os.path.join(STUDY, "results", "vllm_config") if "mixed" in WORKLOADS else None)
    provenance(R)
    checks(R)
    header, ev = replay(R)
    coverage(R, header, ev, "measured")
    coverage(R, header, ev, "declared")
    activation_check(R)
    memory(R)
    trace_files(R)
    storage(R, bare)
    weights(R)


if __name__ == "__main__":
    main()
