"""Tables of the tracing run on real vLLM (results/vllm_trace_v1), from its rows, on a CPU.

  python vllm_trace_v1_tables.py [--rows results/vllm_trace_v1]

Sections: 0 how the rows were made; 1 the checks; 2 the replay of the scheduler's events (exact labels) and its
agreement with vLLM's block pool; 3 coverage (SPEC section 11), per workload, two weightings, two denominators; 4 the
HBM classes of vLLM at each startup stage and at the end, against the earlier measurement (README, Results 1);
5 the trace files, and the harness's loader on them; 6 storage per step and per GPU-day. The run's timing is not a
result: it is used only as the time base of the coverage average and the step rate of the storage estimate, and both
say so.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(STUDY, "src"))
from vllm_obs.coverage import ROW, integrate, trace_intervals  # noqa: E402

WORKLOADS = ["single_decode", "long_prefill", "batch_decode", "continuous", "pressure"]
GiB, MiB = 1 << 30, 1 << 20
DAY = 86400


def load(*p):
    with open(os.path.join(*p)) as f:
        return json.load(f)


def steps_of(R, w):
    return [json.loads(x) for x in open(os.path.join(R, f"steps_{w}.jsonl"))]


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
    return header, out


def coverage(R, header, events):
    st, mem = load(R, "startup.json"), load(R, "memory.json")
    W = st["geometry"]["sizes"]["weight"]
    cuda = st["total"]
    served = next(s for s in mem["series"] if s["label"] == "served")
    board = served["nvml_total"]
    ws = st["peak_activation_memory"]
    slots = header["blocks"] * 16
    image = dict(slots=slots, weights=W)
    print("## 3. Coverage (SPEC section 11): time-averaged share of non-weight bytes\n")
    print(f"Weights {W:,} B (the model's parameters); non-weight bytes: CUDA-visible {cuda - W:,} B "
          f"({(cuda - W) / GiB:.2f} GiB), board {board - W:,} B ({(board - W) / GiB:.2f} GiB). KV pool "
          f"{slots * ROW / GiB:.2f} GiB ({slots:,} slots of {ROW // 1024} KiB). The state of a step is the one after its "
          "events. KV active: written slots in blocks a live request holds, each physical slot once; inactive: written "
          "slots in blocks no live request holds (prefix cache); headroom: never written. Activation, declared: the "
          "step's act_peak (the bytes its forward allocated, outside the CUDA graph pool), credited as declared by "
          f"inference. Workspace unused by the step: vLLM's profiled peak activation ({ws / GiB:.2f} GiB, the "
          "workspace vLLM budgets) minus the step's bytes; not credited. Weighting: per step (each step counts once), "
          "and by the step's execute time in this tracing run (a time base only; the run's timing is not a result).\n")
    res = {}
    cols = ("active", "stale", "activation", "credited", "workspace_unused", "initial", "other")
    for weighting in ("step", "exec"):
        for denom in ("cuda", "board"):
            print(f"### Weighted per {'step' if weighting == 'step' else 'execute time'}, denominator: "
                  f"{'CUDA-visible' if denom == 'cuda' else 'board (NVML)'} non-weight bytes\n")
            print("| Workload | KV active | KV inactive | Activation, declared | Credited (sum) | Workspace unused by "
                  "the step | KV headroom | Remainder |")
            print("|---|---|---|---|---|---|---|---|")
            acc, dur = dict.fromkeys(cols, 0.0), 0
            for w in WORKLOADS:
                rows = steps_of(R, w)
                act = [r["act_peak"] for r in rows]
                wt = [1] * len(rows) if weighting == "step" else [max(1, round(r["exec_ms"] * 1000)) for r in rows]
                iv, counts, _ = trace_intervals(events[w], act, wt, dict(header))
                g = integrate(iv, sum(wt), image, cuda, board=board, workspace=ws)
                f = g["fraction_of_nonweight"] if denom == "cuda" else g["fraction_of_board_nonweight"]
                res[(weighting, denom, w)] = f
                for k in cols:
                    acc[k] += f[k] * sum(wt)
                dur += sum(wt)
                print(f"| {w} | " + " | ".join(f"{100 * f[k]:.2f}%" for k in cols) + " |")
            print("| all five, in sequence | " + " | ".join(f"{100 * acc[k] / dur:.2f}%" for k in cols) + " |")
            print()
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
    print("\nThe codex branch's figure (79.17% active KV) is the KV-active column alone, over the CUDA-visible "
          "non-weight bytes, time-weighted between the witness's cuts, on its own long-context workload and arena; "
          "see the comparison in the report.\n")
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
    # the harness's loader, unchanged
    try:
        from run_harness import load_trace
        n = []
        for w in WORKLOADS:
            tr = load_trace(R, w)
            z = np.load(os.path.join(R, f"trace_{w}.npz"))
            assert len(tr) == len(z["lens"]) and sum(x[0].shape[0] for x in tr) == int(z["lens"].sum())
            assert all(x[0].shape[1] == 3 for x in tr)
            n.append(f"{w} {len(tr):,} steps")
        print(f"\nscripts/run_harness.py load_trace loads every workload: {', '.join(n)}.\n")
    except Exception as e:   # reported, not hidden
        print(f"\nscripts/run_harness.py load_trace FAILED: {type(e).__name__}: {e}\n")


def storage(R):
    sm = load(R, "summary.json")
    print("## 6. Storage from the real trace (bytes per step, and per GPU-day at this run's step rate)\n")
    print("Per write: its record (32 B, the ledger entry) and the record's contents (KV digest 32 B, output-row digest "
          "32 B, header of request, position, token and slot 16 B: 80 B), which the commit-update openings need for "
          "every write since the previous challenge. Per step to the witness: the slot-list commitment S (32 B) and the "
          "chain value R (32 B; one per commit, so less with batched decode steps): 64 B unbatched, payload only. "
          "Events for exact labels, binary: bind 13 B (request, logical block, block u32, hit u8), release 4 B, write "
          "range 12 B. The step rate is this tracing run's (step_ms: the engine step's wall time with the tracer's "
          "work included; exec_ms: the forward alone); it is not a measured serving rate.\n")
    print("| Workload | Steps | Writes per step | Records B/step | Record contents B/step | Witness B/step | Events "
          "B/step | Steps per s (step_ms / exec_ms) | Records GB/day | Record contents GB/day | Events GB/day | "
          "Witness MB/day |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    T = dict(steps=0, writes=0, ev=0, step_s=0.0, exec_s=0.0)

    def line(name, S, wr, ev, ss, es):
        rate = S / ss
        print(f"| {name} | {S:,} | {wr / S:,.1f} | {32 * wr / S:,.0f} | {80 * wr / S:,.0f} | 64 | {ev / S:,.1f} | "
              f"{rate:.1f} / {S / es:.1f} | {32 * wr / S * rate * DAY / 1e9:.2f} | {80 * wr / S * rate * DAY / 1e9:.2f} | "
              f"{ev / S * rate * DAY / 1e9:.3f} | {64 * rate * DAY / 1e6:.0f} |")
    for w in WORKLOADS:
        rows = steps_of(R, w)
        z = np.load(os.path.join(R, f"trace_{w}.npz"))
        S, wr = len(rows), int(z["lens"].sum())
        ev = 13 * len(z["bind"]) + 4 * len(z["release"]) + 12 * len(z["wrange"])
        ss, es = sum(r["step_ms"] for r in rows) / 1e3, sum(r["exec_ms"] for r in rows) / 1e3
        for k, v in (("steps", S), ("writes", wr), ("ev", ev), ("step_s", ss), ("exec_s", es)):
            T[k] += v
        line(w, S, wr, ev, ss, es)
    line("all five", T["steps"], T["writes"], T["ev"], T["step_s"], T["exec_s"])
    st = load(R, "startup.json")
    ns = st["tracer"]["nslots"]
    print(f"\nRetained prover state after pruning (SPEC 10, first row) for this pool: {ns:,} slots x (80 B record "
          f"contents + 32 B ledger entry) = {ns * 112 / 1e6:.2f} MB, constant.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=os.path.join(STUDY, "results", "vllm_trace_v1"))
    a = ap.parse_args()
    R = a.rows
    provenance(R)
    checks(R)
    header, ev = replay(R)
    coverage(R, header, ev)
    memory(R)
    trace_files(R)
    storage(R)


if __name__ == "__main__":
    main()
