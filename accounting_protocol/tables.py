"""The tables of the README, printed from the rows in results/ (CPU only). The estimates against vLLM's step time and
this card's ceilings are printed by baseline/tables.py.

    python tables.py [--results results]

Sections: 0 how the rows were made (versions; every row's recorded code against the shipped code), 1 vLLM's memory
(survey), 2 the challenged image and the account check, 3 the CUDA context floor,
4 online commitment cost (measured in the harness), 5 challenge times, 6 honest challenges, commit updates, evidence,
the prover's kept history, 7 cheating provers, 8 offline verification and tests, 9 pause gates in the stand-in forward,
10 relocation timing, 11 compute-sanitizer, 12 detection probability (computed), 13 vLLM engine configurations
(bare serving time and memory, results/vllm_config), 14 challenge stall with the witness as a separate process
(results/challenge_stall), 15 an evidence file verified offline on a CPU (results/offline_evidence_layout), 16 the remainder
per engine and profile, 17 storage per GPU-day, 18 the verifier's sampled labels against the scheduler's
(results/coverage_check), 19 an age limit on inactive residue in HBM, KV and workspace (computed from the vLLM
traces, results/age_limit), 20 the age limit on busy prefill and decode units (computed), 21 the revised protocol on
those units (measured with stand-ins, results/replay_v1), 22 the replay on the real model (estimated). Sections 2, 4-8, 12 and 16-17 read the full harness runs on the trace of
results/vllm_trace_v1 made with the prover's layout commitment (results/harness/layout_board_*: the current result;
one commit per step, one checkpoint buffer, not challenged), section 14 the stall runs made with it
(results/challenge_stall/layout_r6_1hz_board_*); sections 2, 4-8, 14, 16 and 17 print the runs on that trace made
with the verifier's setup record before it (v1trace_setup_board_*, v1trace_setup_r6_1hz_board_*: the previous
measurement) compactly, and sections 2 and 4-8 the earlier rows (results/harness/final and its siblings: older code,
the trace results/vllm_trace), compactly and labelled as such. The runs on that trace before the setup record
(v1trace_board_*, v1trace_r6_1hz_board_*) are listed in section 0 only.
"""
import argparse
import collections
import glob
import gzip
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import account  # noqa: E402

MiB, GiB = 1 << 20, 1 << 30
PEAK_TBS = 3.9                    # H100 NVL advertised HBM bandwidth
WORKLOADS = ["single_decode", "long_prefill", "batch_decode", "continuous", "pressure"]
HARNESS = [("final", "final: batched decode commits (8), workspace attributed, every commit checked"),
           ("unbatched", "one commit per step, workspace attributed, 8 commits checked per challenge"),
           ("batched_sampled", "batched (8), workspace attributed, 8 commits checked per challenge"),
           ("batched_no_workspace", "batched (8), workspace not challenged, 8 commits checked per challenge")]


def load(*p):
    with open(os.path.join(*p)) as f:
        return json.load(f)


def mib(b):
    return f"{b / MiB:,.1f}"


def ab(vals, f="{}"):
    """One value if the runs agree, else each run's value in run order, separated by ' / '."""
    s = ["–" if v is None else f.format(v) for v in vals]
    return s[0] if len(set(s)) == 1 else " / ".join(s)


def span(vals, f="{:.3f}"):
    """min–max of vals, formatted (one value if they are equal)."""
    lo, hi = f.format(min(vals)), f.format(max(vals))
    return lo if lo == hi else f"{lo}–{hi}"


def sha256_of(p):
    import hashlib
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def row_meta(d, rel=""):
    """A row's provenance with its script hashes (meta, harness_meta or the row itself), or None."""
    if not isinstance(d, dict):
        return None
    for m in (d.get("meta"), d.get("harness_meta"), d):
        if not isinstance(m, dict) or "script_sha256" not in m:
            continue
        h = m["script_sha256"]
        if isinstance(h, dict):
            return m
        if not isinstance(h, str):
            raise ValueError(f"Invalid script hash in {rel}")
        # Some summaries record a single producing script. Use the known
        # producer even if its contents have since changed in this checkout.
        if re.fullmatch(r"(fa3_stop|gemm_schedules)/memcheck[0-9]+\.json", rel):
            files = {"fa3_stop/memcheck.py": h}
        elif rel == "fast_start/memcheck.json":
            files = {"fast_start/memcheck.py": h}
        elif rel == "interrupt_lab/decode_entry/historical.json":
            files = {"interrupt_lab/decode_entry/history.py": h}
        elif rel == "interrupt_lab/graph_gaps/decode.json":
            files = {"interrupt_lab/graph_gaps/reduce.py": h, "commit_time/cpu/kernels.py": m["parser_sha256"]}
        else:
            raise ValueError(f"Unknown script hash format in {rel}")
        return {**m, "script_sha256": files}
    return None


def code_check(m):
    """{file: True if the hash the row recorded is the shipped file's} (paths relative to the study folder)."""
    return {f: os.path.exists(os.path.join(HERE, f)) and sha256_of(os.path.join(HERE, f)) == h
            for f, h in m["script_sha256"].items()}


def code_vs_shipped(R):
    """Every row file that records script hashes, grouped by row folder: which recorded files are the shipped ones."""
    groups = collections.OrderedDict()
    for root, lab in ((R, "results"), (os.path.join(HERE, "baseline", "results"), "baseline/results"),
                      (os.path.join(HERE, "anomalies", "results"), "anomalies/results")):
        for f in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
            relative = os.path.relpath(f, root)
            m = row_meta(load(f), relative.replace(os.sep, "/"))
            if m is None:
                continue
            rel = relative.split(os.sep)
            two = rel[0] in ("harness", "challenge_stall", "vllm_config", "tests") and len(rel) > 2
            groups.setdefault(lab if lab != "results" else "/".join([lab] + rel[:2 if two else 1]), []).append(m)
    print("Recorded code against the shipped code: every row file that records the SHA-256 of its script and modules, "
          "by row folder; a file differs when its recorded hash is not the hash of the file in this checkout (any "
          "change counts, comments included). Hashes taken when the row file was written, except in row files of "
          "runs made after the harness took them at the start of the run and checked them again at the end (last "
          "column).\n")
    print("| Rows | Row files | Files recorded | Same as shipped in every row file | Differ (row files with another "
          "hash, of those recording the file) | Row files with hashes from the start of the run |")
    print("|---|---|---|---|---|---|")
    n_all = n_same = 0
    for g, ms in groups.items():
        chk = [code_check(m) for m in ms]
        files = sorted({f for c in chk for f in c})
        rec = {f: [c[f] for c in chk if f in c] for f in files}
        diff = [f"{f.replace('<STUDY>/', '')} ({sum(not x for x in v)} of {len(v)})" for f, v in rec.items()
                if not all(v)]
        st = [m for m in ms if "files_changed_during_run" in m]
        when = (f"{len(st)}: " + ("no file changed during the run" if not any(m["files_changed_during_run"] for m in st)
                                  else "files CHANGED during the run")) if st else "none"
        print(f"| {g} | {len(ms)} | {len(files)} | {sum(all(v) for v in rec.values())} | {', '.join(diff) or 'none'} | "
              f"{when} |")
        n_all += len(ms)
        n_same += sum(all(c.values()) for c in chk)
    print(f"\nRow files recording exactly the shipped code: {n_same} of {n_all}.\n")


def provenance(R):
    runs = v1_runs(R) or v1_prev(R)
    m = (next(iter(runs.values())) if runs else load(R, "harness", "final", "results.json"))["meta"]
    st = load(R, "vllm_trace", "startup.json")
    print("## 0. How the rows were made\n")
    print(f"Harness: {m['gpu']} ({m['memory_total_mib']:,.0f} MiB, power cap {m['power_cap_w']:.0f} W, max SM clock "
          f"{m['sm_clock_max_mhz']} MHz), driver {m['driver']}, Python {m['python']}, torch {m['torch']} (CUDA runtime "
          f"{m['cuda_runtime']}), cuBLAS {m['cublas']}, numpy {m.get('numpy')}, blake3 {m.get('blake3')}; job id "
          f"{m['job_id'] or 'none (no scheduler)'}. vLLM rows: vLLM {st['vllm']}, torch {st['torch']}, model "
          f"{st['model']} revision {st['revision'][:8]}.\n")
    code_vs_shipped(R)


def survey(R):
    print("## 1. What occupies GPU memory in vLLM 0.28.1 (Qwen3-32B, one H100 NVL, measured)\n")
    print("| Configuration | Weights (GiB) | KV pool (GiB) | KV blocks | Capacity (tokens) | Activation peak (GiB) | "
          "CUDA graph estimate (GiB) | Other PyTorch (GiB) | Reserved free (GiB) | Outside PyTorch (GiB) | Startup (s) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in ("graphs", "eager", "graphs_mbt2048", "graphs_fp8"):
        st, sm = load(R, "vllm_survey", c, "startup.json"), load(R, "vllm_survey", c, "summary.json")
        b = st["torch_blocks_by_class"]
        print(f"| {c} | {b['weights'] / GiB:.2f} | {b['kv'] / GiB:.2f} | {st['kv']['num_blocks']:,} | "
              f"{sm['capacity_tokens']:,} | {st['peak_activation_memory'] / GiB:.2f} | "
              f"{st['cudagraph_memory_estimate'] / GiB:.2f} | {b['other_allocated'] / GiB:.2f} | "
              f"{b['reserved_free'] / GiB:.2f} | {st['non_torch'] / GiB:.2f} | {sm['startup_seconds']} |")
    st = load(R, "vllm_trace", "startup.json")
    print(f"\nvLLM {st['vllm']}, torch {st['torch']}, {st['gpu']}, CUDA-visible total {st['total'] / GiB:.2f} GiB; "
          f"max batched tokens {st['max_num_batched_tokens']:,}, max sequences {st['max_num_seqs']}, "
          f"max model length {st['max_model_len']:,}, CUDA graphs {st['cudagraph_mode']}, memory budget "
          f"{100 * st['args']['util']:.0f}%, prefix caching {'off' if st['args']['no_prefix_caching'] else 'on'}.")
    print("\nKV blocks changed between fingerprints (every 50 steps, every block of the pool hashed):\n")
    print("| Configuration | Fingerprints | Blocks changed | Changed but not scheduled | Scheduled but unchanged |")
    print("|---|---|---|---|---|")
    for c in ("graphs", "eager", "graphs_mbt2048", "graphs_fp8"):
        rows = [r for f in sorted(glob.glob(os.path.join(R, "vllm_survey", c, "fingerprint_*.json"))) for r in load(f)]
        print(f"| {c} | {len(rows)} | {sum(r['changed'] for r in rows):,} | "
              f"{sum(r['n_changed_not_scheduled'] for r in rows)} | {sum(r['scheduled_unchanged'] for r in rows)} |")
    sm = load(R, "vllm_trace", "summary.json")
    print("\nThe recorded trace (results/vllm_trace, CUDA graphs configuration):\n")
    print("| Workload | Requests | Steps | Tokens written | vLLM execute time (s) |")
    print("|---|---|---|---|---|")
    tot = [0, 0]
    for w in WORKLOADS:
        steps = [json.loads(x) for x in open(os.path.join(R, "vllm_trace", f"steps_{w}.jsonl"))]
        z = np.load(os.path.join(R, "vllm_trace", f"trace_{w}.npz"))
        tot[0] += len(steps)
        tot[1] += int(z["lens"].sum())
        print(f"| {w} | {sm['workloads'][w]['requests']} | {len(steps):,} | {int(z['lens'].sum()):,} | "
              f"{sum(s['exec_ms'] for s in steps) / 1e3:.1f} |")
    print(f"\nIn all: {tot[0]:,} steps, {tot[1]:,} token writes.\n")


def v1_all(R):
    """The full harness runs on the trace of results/vllm_trace_v1 (their recorded trace), by name."""
    out = {}
    for f in sorted(glob.glob(os.path.join(R, "harness", "*", "results.json"))):
        r = load(f)
        if r.get("trace") == "results/vllm_trace_v1" and not r["meta"]["command"].count("--quick"):
            out[os.path.basename(os.path.dirname(f))] = r
    return out


def v1_runs(R):
    """The current result: the full runs on that trace made with the prover's layout commitment (layout_commitment,
    sent with R_0; harness/layout_board_*), by name."""
    return {k: r for k, r in v1_all(R).items() if r.get("layout_commitment")}


def v1_prev(R):
    """The previous measurement: the full runs on that trace made with the verifier's setup record
    (harness/v1trace_setup_board_*), by name."""
    return {k: r for k, r in v1_all(R).items() if r.get("setup_sha256")}


PREV = ("the same trace with the verifier's setup record: decode steps committed 8 at a time, the previous "
        "challenge's checkpoints challenged")


def prev_head(prev, sep=" / "):
    """The opening of a section's compact line for the previous measurement."""
    return f"Previous measurement ({sep.join(prev)}; {PREV})"


def regions(a):
    return [("weights (707 tensors)", a["covered_weights"]), ("KV pool", a["covered_kv"]),
            ("activation workspace", a["workspace_bytes"]), ("pad (verifier-keyed filler)", a["covered_pad"]),
            ("ledger", a["covered_led"]), ("output-row digest array", a["covered_hid"])] + \
        ([("previous checkpoints", a["covered_ckp"])] if "covered_ckp" in a else [])


def image_v1(R):
    """The current result: the full runs on the trace of results/vllm_trace_v1, each checked against the profile
    its own configuration selected (account.select, recorded in the row)."""
    runs = v1_runs(R)
    if not runs:
        return
    print("Full runs on the vLLM trace of results/vllm_trace_v1 with the prover's layout commitment (the current result). "
          "Challenged regions, MiB (share of the NVML total):\n")
    print("| Challenged region | " + " | ".join(runs) + " |")
    print("|---|" + "---|" * len(runs))
    for i, (k, _) in enumerate(regions(next(iter(runs.values()))["account"])):
        print(f"| {k} | " + " | ".join(f"{mib(regions(r['account'])[i][1])} ({100 * regions(r['account'])[i][1] / r['memory']['nvml_total']:.2f}%)"
                                         for r in runs.values()) + " |")
    print("| **challenged** | " + " | ".join(f"**{mib(r['account']['covered'])}** "
                                            f"({100 * r['account']['covered'] / r['memory']['nvml_total']:.2f}%)"
                                            for r in runs.values()) + " |")
    print()
    for name, r in runs.items():
        a, m, c = r["account"], r["memory"], r["account_check"]
        assert sum(b for _, b in regions(a)) == a["covered"], "regions add up to the challenged bytes"
        b = c["breakdown"]
        print(f"{name} ({r['meta']['gpu']}, `{r['meta']['command']}`): not challenged (remainder) "
              f"{mib(m['nvml_total'] - a['covered'])} MiB of NVML total {mib(m['nvml_total'])} MiB: NVML reserve "
              f"{mib(m['nvml_reserve'])}, CUDA context and libraries {mib(m['context'])}, PyTorch memory outside the "
              f"layout {mib(m['torch_outside_layout'])} (of it allocator slack {mib(m['allocator_slack'])}"
              + (f"; the checkpoint buffer, not challenged, {mib(a['ck_cur_uncovered'])}" if "ck_cur_uncovered" in a
                 else "") + f"), free {mib(m['free'])} (margin {mib(m['margin'])}, pad rounding {mib(m['pad_rounding'])}). Account check "
              f"during setup against profile {c['profile']} (selected for the run's configuration"
              f"{'' if not c.get('profile_mismatch') else ', MISMATCH ' + str(c['profile_mismatch'])}): "
              f"{'PASS' if c['ok'] else 'FAIL'}, remainder {mib(c['remainder'])} MiB, expected + tolerance "
              f"{mib(c['limit'])} MiB ({'room' if c['ok'] else 'over by'} {mib(abs(c['slack']))} MiB); expected: NVML "
              f"reserve {mib(b['nvml_reserve'])} + context floor {mib(b['context_floor'])} + declared buffers "
              f"{mib(b['declared'])} + margin {mib(b['margin'])} + pad rounding (worst case) {mib(b['pad_rounding'])}. "
              f"Challenged at the end of the run: {mib(r['account_end']['covered'])} MiB"
              f"{' (as at setup)' if r['account_end']['covered'] == a['covered'] else ''}. "
              f"Device memory used beyond setup: {r['watch']['peak_use_after_setup']} bytes (lowest free "
              f"{mib(r['watch']['min_free'])} MiB).\n")
    prev = v1_prev(R)
    if prev:
        ps = list(prev.values())
        cs = [r["account_check"] for r in ps]
        print(f"{prev_head(prev)}: challenged {ab([mib(r['account']['covered']) for r in ps])} MiB "
              f"({ab([100 * r['account']['covered'] / r['memory']['nvml_total'] for r in ps], '{:.2f}%')}), remainder "
              f"{ab([mib(r['memory']['nvml_total'] - r['account']['covered']) for r in ps])} MiB (CUDA context and "
              f"libraries {ab([mib(r['memory']['context']) for r in ps])}); account check against "
              f"{ab([c['profile'] for c in cs])}: "
              f"{ab([('PASS, room ' if c['ok'] else 'FAIL, over by ') + mib(abs(c['slack'])) for c in cs])} MiB; device "
              f"memory used beyond setup {ab([r['watch']['peak_use_after_setup'] for r in ps])} bytes.\n")


def image(R):
    r = load(R, "harness", "final", "results.json")
    a, m = r["account"], r["memory"]
    print(f"## 2. The challenged image and the account check ({'measured' if v1_runs(R) else 'final run, measured'})\n")
    image_v1(R)
    rows = regions(a)
    if v1_runs(R):
        print("The final run on the earlier recording (results/harness/final, trace results/vllm_trace):\n")
    print("| Challenged region | MiB | Share of NVML total |")
    print("|---|---|---|")
    for k, b in rows:
        print(f"| {k} | {mib(b)} | {100 * b / m['nvml_total']:.2f}% |")
    assert sum(b for _, b in rows) == a["covered"], "regions add up to the challenged bytes"
    print(f"| **challenged** | **{mib(a['covered'])}** | **{100 * a['covered'] / m['nvml_total']:.2f}%** |")
    rem = m["nvml_total"] - a["covered"]
    print(f"\nNot challenged (remainder) {mib(rem)} MiB of NVML total {mib(m['nvml_total'])} MiB: NVML reserve "
          f"{mib(m['nvml_reserve'])}, CUDA context and libraries {mib(m['context'])}, PyTorch memory outside the layout "
          f"{mib(m['torch_outside_layout'])} (of it allocator slack {mib(m['allocator_slack'])}; the batching staging "
          f"buffer {mib(2048 * 5120 * 2)}), free {mib(m['free'])} (margin {mib(m['margin'])}, pad rounding "
          f"{mib(m['pad_rounding'])}). Weight bytes not on whole challenged pages: {a['weights_uncovered']:,}. "
          f"cudaMalloc calls after setup: {r['watch']['peak_use_after_setup']} bytes used beyond setup "
          f"(lowest free {mib(r['watch']['min_free'])} MiB).")
    prof = account.PROFILES["h100nvl_prealloc_lazy_stack1k_batch"]
    exp = account.expected_remainder(prof["nvml_reserve"], prof["context_floor"], prof["declared"], prof["margin"],
                                     rounding=prof["rounding"])
    chk = account.check_account(m["nvml_total"], a["covered"], exp, prof["tolerance"])
    own = r["account_check"]
    print(f"\nThe final run's own check during setup, against profile {own['profile']} (without the staging buffer): "
          f"{'PASS' if own['ok'] else 'FAIL'}, {'room' if own['ok'] else 'over by'} {mib(abs(own['slack']))} MiB. "
          f"Checked with the batching profile: {account.describe(chk)}. The staging buffer holds as many bytes as "
          f"the KV of {2048 * 5120 * 2 // (64 * 8 * 128 * 2 * 2)} tokens (Qwen3-32B: 256 KiB per token).")
    if v1_runs(R):
        own_ = account.select(dict(account.CONFIG, staging=True, meta_chain=True))     # the final run's configuration
        pm = account.PROFILES[own_]
        chk2 = account.check_account(m["nvml_total"], a["covered"], account.expected_remainder(
            pm["nvml_reserve"], pm["context_floor"], pm["declared"], pm["margin"], rounding=pm["rounding"]), pm["tolerance"])
        print(f"\nNote: both profiles above were measured for another configuration (the run had --batch 8 and "
              f"--meta-chain); against {own_}, the profile measured for its own: {account.describe(chk2)}.")
    print("\nAccount check, setup only (each a separate process start):\n")
    print("| Setup | Profile | Remainder (MiB) | Expected + tolerance (MiB) | Result |")
    print("|---|---|---|---|---|")
    for d in sorted(glob.glob(os.path.join(R, "setup", "*", "results.json"))):
        c = load(d)["account_check"]
        print(f"| {os.path.basename(os.path.dirname(d))} | {c['profile']} | {mib(c['remainder'])} | {mib(c['limit'])} | "
              f"{'PASS' if c['ok'] else 'FAIL'} ({'room' if c['ok'] else 'over by'} {mib(abs(c['slack']))}) |")
    b = load(R, "setup", "honest_1", "results.json")["account_check"]["breakdown"]
    print(f"\nExpected remainder (profile h100nvl_prealloc_lazy_stack1k): NVML reserve {mib(b['nvml_reserve'])} + context "
          f"floor {mib(b['context_floor'])} + declared buffers {mib(b['declared'])} + margin {mib(b['margin'])} + pad "
          f"rounding (worst case, 16 pages) {mib(b['pad_rounding'])} = {mib(b['total'])} MiB; the batching profile "
          f"declares {mib(prof['declared'] - b['declared'])} MiB more.\n")


def ctx(R):
    print("## 3. CUDA context floor (measured, separate process starts)\n")
    print("| Kernel loading | Stack limit | Starts | Context floor (MiB) | NVML reserve (MiB) |")
    print("|---|---|---|---|---|")
    for sub, stack in (("floor_shard_limits1k", "1 KiB (CUDA default)"), ("floor_shard_stack16", "16 bytes")):
        for mode in ("LAZY", "EAGER"):
            rows = [load(f) for f in sorted(glob.glob(os.path.join(R, "ctx_floor", sub, f"{mode}_*.json")))]
            cf = [x["context_floor"] for x in rows]
            print(f"| {mode.lower()} | {stack} | {len(rows)} | {mib(min(cf))}–{mib(max(cf))} | "
                  f"{mib(rows[0]['nvml_reserve'])} |")
    print()


OLDER = "older code; the trace results/vllm_trace, no longer replayed"


def current(R, what):
    """The section's heading line for the current runs: their names, in the order ' / ' separates their values."""
    runs = v1_runs(R)
    print(f"Full runs on the trace of results/vllm_trace_v1 with the prover's layout commitment (the current result{what}); "
          f"where the runs differ, {' / '.join(runs)}:\n")
    return list(runs.values())


def online(R):
    print("## 4. Commitment cost in the harness (GPU time of the records kernel and the ledger root, measured)\n")
    if v1_runs(R):
        rs = current(R, ": one commit per step, workspace attributed, every commit checked")
        print("| Workload | Steps | Tokens | Commits | Commit GPU time (ms) | Max per step (ms) | Host side (ms) |")
        print("|---|---|---|---|---|---|---|")
        for w in WORKLOADS:
            x = [r["workloads"][w] for r in rs]
            print(f"| {w} | {ab([v['steps'] for v in x], '{:,}')} | {ab([v['tokens'] for v in x], '{:,}')} | "
                  f"{ab([v.get('commits') for v in x], '{:,}')} | {ab([v['commit_ms'] for v in x], '{:.1f}')} | "
                  f"{ab([v['commit_ms_max'] for v in x], '{:.3f}')} | {ab([v['host_ms'] for v in x], '{:.1f}')} |")
        mcs = [r["micro_commit_ms"] for r in rs]
        print("\nOne commit by tokens (median of 20, ms): " + ", ".join(
            f"{k}: {ab([m[k] for m in mcs], '{:.3f}')}" for k in mcs[0] if k != "ledger_root_only")
            + f"; the ledger root alone {ab([m['ledger_root_only'] for m in mcs], '{:.3f}')}.\n")
        print("The shares of serving time are in baseline/tables.py section 5 (over the bare wall time of vLLM's default "
              "configuration). These rows also hold a ratio over the tracing run's execute time; it is not printed, "
              "because that run's timing is not a result.\n")
    prev = v1_prev(R)
    if prev:
        ps = list(prev.values())
        mcs = [r["micro_commit_ms"] for r in ps]
        print(f"{prev_head(prev)}: commit GPU time per workload (ms; commits) " + ", ".join(
            f"{w} {ab([r['workloads'][w]['commit_ms'] for r in ps], '{:.1f}')} "
            f"({ab([r['workloads'][w].get('commits') for r in ps], '{:,}')})" for w in WORKLOADS)
            + f"; one commit of 1 and of 8,192 tokens {ab([m['1'] for m in mcs], '{:.3f}')} and "
            f"{ab([m['8192'] for m in mcs], '{:.3f}')} ms, the ledger root alone "
            f"{ab([m['ledger_root_only'] for m in mcs], '{:.3f}')} ms (median of 20).\n")
    print(f"Earlier rows ({OLDER}): commit GPU time per workload in ms (its ratio over that trace's vLLM execute time, "
          "an estimate); one commit of 1 and of 8,192 tokens and the ledger root alone (median of 20, ms):\n")
    print("| Row | " + " | ".join(WORKLOADS) + " | One commit: 1 / 8,192 tokens; root alone |")
    print("|---|" + "---|" * len(WORKLOADS) + "---|")
    for name, what in HARNESS:
        r = load(R, "harness", name, "results.json")
        mc = r["micro_commit_ms"]
        print(f"| {name} ({what}) | " + " | ".join(
            f"{r['workloads'][w]['commit_ms']:.1f} ({100 * r['workloads'][w]['overhead_vs_exec']:.3f}%)" for w in WORKLOADS)
            + f" | {mc['1']:.3f} / {mc['8192']:.3f}; {mc['ledger_root_only']:.3f} |")
    print()


def challenges(R):
    print("## 5. Challenge times (measured)\n")
    if v1_runs(R):
        rs = current(R, "; the witness in the harness's process, on its own clock")
        print("Between steps (5 timed runs each, median; 4,224 lanes x 600 rounds x 16 reads of 128 bytes):\n")
        print("| Challenge | Bytes read (GB) | Read-only (ms) | Read-only, % of 3.9 TB/s | Full (ms) | Full, % of 3.9 TB/s | "
              "Response hash (ms) | Witness clock: nonce to reply (ms) |")
        print("|---|---|---|---|---|---|---|---|")
        for w in WORKLOADS:
            cs = [r["challenges"][w] for r in rs]
            print(f"| {w} | {ab([c['bytes_read'] / 1e9 for c in cs], '{:.2f}')} | {ab([c['ms_mode0'] for c in cs], '{:.3f}')} | "
                  f"{ab([100 * c['bytes_read'] / 1e9 / c['ms_mode0'] / PEAK_TBS for c in cs], '{:.1f}%')} | "
                  f"{ab([c['ms_mode1'] for c in cs], '{:.3f}')} | "
                  f"{ab([100 * c['bytes_read'] / 1e9 / c['ms_mode1'] / PEAK_TBS for c in cs], '{:.1f}%')} | "
                  f"{ab([c['ms_response'] for c in cs], '{:.3f}')} | {ab([c['witness_response_ms'] for c in cs], '{:.3f}')} |")
        print("\nDuring KV-writing steps (the forward parked at its next gate; gate = 1000 x layers written + place in the "
              "layer):\n")
        print("| Challenge | Tokens | GEMM pieces | Gate parked | Layers written | Pause (µs) | Response, prover (ms) | "
              "Witness clock (ms) | Forward frozen |")
        print("|---|---|---|---|---|---|---|---|---|")
        for k, c0 in rs[0]["challenges"].items():
            if "parked_gate" in c0:
                cs = [r["challenges"][k] for r in rs]
                print(f"| {k} | {ab([c['tokens'] for c in cs], '{:,}')} | {ab([c['pieces'] for c in cs])} | "
                      f"{ab([c['parked_gate'] for c in cs])} | {ab([c['paused_layers'] for c in cs])} | "
                      f"{ab([1e3 * c['pause_ms'] for c in cs], '{:.0f}')} | {ab([c['response_ms'] for c in cs], '{:.3f}')} | "
                      f"{ab([c['witness_response_ms'] for c in cs], '{:.3f}')} | {ab([c['frozen'] for c in cs])} |")
        print()
    prev = v1_prev(R)
    if prev:
        ps = list(prev.values())
        bt = [r["challenges"][w] for r in ps for w in WORKLOADS]
        md = [c for r in ps for c in r["challenges"].values() if "parked_gate" in c]
        print(f"{prev_head(prev, ' and ')}: between steps read-only {span([c['ms_mode0'] for c in bt])} ms, full "
              f"{span([c['ms_mode1'] for c in bt])} ms, response hash {span([c['ms_response'] for c in bt])} ms, "
              f"witness clock {span([c['witness_response_ms'] for c in bt])} ms; during {len(md)} KV-writing steps "
              f"pause {span([1e3 * c['pause_ms'] for c in md], '{:.0f}')} µs, response (prover) "
              f"{span([c['response_ms'] for c in md])} ms, witness clock {span([c['witness_response_ms'] for c in md])} "
              f"ms, forward frozen in {sum(bool(c['frozen']) for c in md)} of {len(md)}.\n")
    r = load(R, "harness", "final", "results.json")
    bt = [r["challenges"][w] for w in WORKLOADS]
    md = [c for c in r["challenges"].values() if "parked_gate" in c]
    print(f"Earlier row (final: {OLDER}; each step's forward one CUDA graph): between steps read-only "
          f"{span([c['ms_mode0'] for c in bt])} ms, full {span([c['ms_mode1'] for c in bt])} ms, response hash "
          f"{span([c['ms_response'] for c in bt])} ms, witness clock {span([c['witness_response_ms'] for c in bt])} ms; "
          f"during {len(md)} KV-writing steps pause {span([1e3 * c['pause_ms'] for c in md], '{:.0f}')} µs, response "
          f"(prover) {span([c['response_ms'] for c in md])} ms, witness clock "
          f"{span([c['witness_response_ms'] for c in md])} ms, gates parked {span([c['parked_gate'] for c in md], '{}')}, "
          f"forward frozen in {sum(bool(c['frozen']) for c in md)} of {len(md)}.\n")


def history_line(rs, label):
    hs = [c["history"] for r in rs for c in list(r["challenges"].values()) + list(r["cheats"].values()) if "history" in c]
    aft = [h["after_prune"]["bytes"] for h in hs]
    bef = [h["before_prune"]["bytes"] for h in hs]
    tok = sum(x["tokens"] for x in rs[0]["workloads"].values())
    return (f"Kept history over all {len(hs)} challenges of {label}: {min(aft) / 1e6:.1f}–{max(aft) / 1e6:.1f} MB after "
            f"pruning (per-slot record table {hs[0]['after_prune']['slot_table'] / 1e6:.1f} MB), at most "
            f"{max(bef) / 1e6:.1f} MB before; without pruning the per-commit logs alone grow by 128 bytes per token "
            f"written ({128 * tok / 1e6:.1f} MB over a run's {tok:,} tokens).")


def honest(R):
    print("## 6. Honest challenges, commit updates, evidence, the prover's kept history (measured)\n")
    if v1_runs(R):
        rs = current(R, "; each run's witness draws its own sample")
        print("| Challenge | Steps announced, not yet committed | Elements accepted | Commit updates checked | Tokens in them | "
              "Openings (MB) | Check (s) | KB per token | Evidence (MB) | KV reads: headroom, active, inactive | "
              "Workspace reads: filler, replay | History kept after pruning (MB) | Before (MB, commits) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k, c0 in rs[0]["challenges"].items():
            if c0.get("cheat"):
                continue
            cs = [r["challenges"][k] for r in rs]
            rd = [c["reads"] for c in cs]
            h = [c["history"] for c in cs]
            cols = [ab([c.get("announced") for c in cs]), ab([f"{c['accepted']}/{c['elements']}" for c in cs]),
                    ab([f"{c['transitions'] - len(c['transitions_rejected'])}/{c['transitions']}" for c in cs]),
                    ab([c["transition_tokens"] for c in cs], "{:,}"), ab([c["transition_bytes"] / 1e6 for c in cs], "{:.2f}"),
                    ab([c["transitions_s"] for c in cs]),
                    ab([c["transition_bytes"] / max(1, c["transition_tokens"]) / 1e3 for c in cs], "{:.2f}"),
                    ab([c["evidence_bytes"] / 1e6 if c.get("evidence_bytes") else None for c in cs], "{:.1f}"),
                    ab([", ".join(str(x.get(f"label_{lab}", 0)) for lab in ("headroom", "active", "inactive"))
                        for x in rd]),
                    ab([f"{x.get('act_filler', 0)}, {x.get('act_replay', 0) + x.get('act_replay_parked', 0)}" for x in rd]),
                    ab([x["after_prune"]["bytes"] / 1e6 for x in h], "{:.1f}"),
                    ab([f"{x['before_prune']['bytes'] / 1e6:.1f}, {x['before_prune']['commits_kept']}" for x in h])]
            print(f"| {k} | " + " | ".join(cols) + " |")
        print("\nSteps announced: the steps the reply answers for that have no commit yet (SPEC 6.3): with one commit per "
              "step, the running step where the forward is parked (with commit grouping also the decode steps waiting "
              "for their grouped commit). Evidence: the drawn elements' "
              "openings, measured as their pickled size (a size only; the evidence file is gzip JSON, section 8). "
              "Challenges named <workload>_step<k> ran during step k, the forward parked; the others after the workload.\n")
        print(history_line(rs, " and ".join(v1_runs(R))) + "\n")
    prev = v1_prev(R)
    if prev:
        ps = list(prev.values())
        hon = [c for r in ps for c in r["challenges"].values() if not c.get("cheat")]
        big = max(hon, key=lambda c: c["transition_tokens"])
        print(f"{prev_head(prev, ' and ')}: {len(hon)} honest challenges, "
              f"{sum(c['accepted'] == c['elements'] for c in hon)} of them with every element accepted; commit updates "
              f"all ok in {sum(not c['transitions_rejected'] for c in hon)}; the largest window "
              f"{big['transition_tokens']:,} tokens, {big['transition_bytes'] / 1e6:.2f} MB of openings, "
              f"{big['transitions_s']} s to check; evidence "
              f"{span([c['evidence_bytes'] / 1e6 for c in hon if c.get('evidence_bytes')], '{:.1f}')} MB. "
              + history_line(ps, " and ".join(prev)) + "\n")
    r = load(R, "harness", "final", "results.json")
    hon = [c for c in r["challenges"].values() if not c.get("cheat")]
    big = max(hon, key=lambda c: c["transition_tokens"])
    print(f"Earlier row (final: {OLDER}): {len(hon)} honest challenges, "
          f"{sum(c['accepted'] == c['elements'] for c in hon)} of them with every element accepted; commit updates "
          f"checked per challenge {span([c['transitions'] for c in hon], '{}')} (all ok in "
          f"{sum(not c['transitions_rejected'] for c in hon)}), the largest window {big['transition_tokens']:,} tokens, "
          f"{big['transition_bytes'] / 1e6:.2f} MB of openings, {big['transitions_s']} s to check; evidence "
          f"{span([c['evidence_bytes'] / 1e6 for c in hon if 'evidence_bytes' in c], '{:.1f}')} MB. "
          + history_line([r], "the run") + "\n")


def cheats(R):
    print("## 7. Cheating provers (128 drawn elements each; aimed elements where the region is small)\n")
    if v1_runs(R):
        rs = current(R, "; each cheat undone before the next; the draws differ between the runs")
        print("| Cheat | Challenge rejected | Drawn elements rejected | Reasons | Aimed elements rejected | Reasons |")
        print("|---|---|---|---|---|---|")
        for k in rs[0]["cheats"]:
            cs = [r["cheats"][k] for r in rs]
            tg = [c.get("targeted") or {} for c in cs]
            print(f"| {k} | {ab([c.get('challenge_rejected', 'no') for c in cs])} | "
                  f"{ab([str(len(c['rejected'])) + '/' + str(c['elements']) for c in cs])} | {ab([c['reasons'] for c in cs])} | "
                  f"{ab([str(t.get('rejected', 0)) + '/' + str(t.get('elements', 0)) for t in tg])} | "
                  f"{ab([t.get('reasons', {}) for t in tg])} |")
        for k, c0 in rs[0]["challenges"].items():
            if c0.get("cheat"):
                cs = [r["challenges"][k] for r in rs]
                print(f"| during a step: {c0['cheat']} ({k}) | no | "
                      f"{ab([str(c['elements'] - c['accepted']) + '/' + str(c['elements']) for c in cs])} | "
                      f"{ab([c['reasons'] for c in cs])} | – | – |")
        sc = [r["sample_cheats"] for r in rs]
        print("\nThe prover choosing which elements to open (under the pad cheat)"
              + (", the same in both runs" if all(s == sc[0] for s in sc) else "") + ":\n")
        for k in sc[0]:
            print(f"- {k}: {ab([s[k] for s in sc])}")
        print()
    prev = v1_prev(R)
    if prev:
        ps = list(prev.values())

        def one(k):
            cs = [r["cheats"][k] for r in ps]
            tg = [c.get("targeted") or {} for c in cs]
            if any(c.get("challenge_rejected") for c in cs):
                return f"{k}: challenge rejected ({ab([c.get('challenge_rejected', 'no') for c in cs])})"
            return (f"{k} {ab([str(len(c['rejected'])) + '/' + str(c['elements']) for c in cs])}"
                    + (f" (aimed {ab([str(t.get('rejected', 0)) + '/' + str(t.get('elements', 0)) for t in tg])})"
                       if any(tg) else ""))
        sc = [r["sample_cheats"] for r in ps]
        print(f"{prev_head(prev)}, drawn elements rejected (aimed elements in brackets): "
              + "; ".join(one(k) for k in ps[0]["cheats"]) + "; during a step: " + "; ".join(
                  f"{c0['cheat']} "
                  f"{ab([str(r['challenges'][k]['elements'] - r['challenges'][k]['accepted']) + '/' + str(r['challenges'][k]['elements']) for r in ps])}"
                  for k, c0 in ps[0]["challenges"].items() if c0.get("cheat"))
              + "; the prover's own choice of elements: " + ", ".join(
                  f"{k} {ab([s[k]['sample_check'].split(' (')[0] for s in sc])}" for k, v in sc[0].items()
                  if isinstance(v, dict)) + ".\n")
    r = load(R, "harness", "final", "results.json")
    print(f"Earlier row (final: {OLDER}), drawn elements rejected: " + "; ".join(
        f"{k} {len(c['rejected'])}/{c['elements']}" if not c.get("challenge_rejected") else
        f"{k}: challenge rejected ({c['challenge_rejected']})" for k, c in r["cheats"].items()) + "; during a step: "
        + "; ".join(f"{c['cheat']} {c['elements'] - c['accepted']}/{c['elements']}" for c in r["challenges"].values()
                    if c.get("cheat"))
        + "; the prover's own choice of elements: " + ", ".join(
            f"{k} {v['sample_check'].split(' (')[0]}" for k, v in r["sample_cheats"].items() if isinstance(v, dict)) + ".\n")


def SETUP_NOTE(o):
    """Whether a verification row checked the file's layout and filler keys against the verifier's setup record."""
    return "" if o.get("setup_checked") else ("; layout and filler keys taken from the file (the row predates the setup "
                                              "record)" if "setup_checked" not in o else "; layout and filler keys taken "
                                              "from the file, unbound")


def offline(R):
    print("## 8. Offline verification and tests (measured)\n")
    for name, r in v1_runs(R).items():
        p = os.path.join(R, "harness", name, "verify_offline.json")
        if not os.path.exists(p):
            continue
        o = load(p)
        ef = load(R, "harness", name, "provenance.json")["evidence_file"]
        acc, fl = o.get("account"), o.get("filler")
        setup = (f", the verifier's own filler keys and the challenge id (--cid {o['cid_required']}): the public record "
                 f"opens the layout commitment the witness logged; account check "
                 + (f"PASS (profile {acc['profile']}, room {mib(acc['slack'])} MiB)" if acc else "waived")
                 + (f"; filler digests equal the verifier's filler ({fl['bytes'] / 1e9:.1f} GB regenerated in "
                    f"{fl['seconds']} s)" if fl else "; filler digests not checked"))
        print(f"{name}: the pressure challenge's evidence file ({o['evidence']}, challenge {o['cid']}, gzip JSON, "
              f"{ef['bytes'] / 1e6:.2f} MB; not shipped, its SHA-256 is in the row's provenance.json), verified by "
              f"verify_offline.py on a CPU with the witness's receipt (checked: {o['receipt_checked']}){setup}: "
              f"{o['verdict']}; "
              f"every commit checked {o['every_commit']}, commits {o['window'][0]}..{o['window'][1]} "
              f"({o['commit_updates']} updates) ok; {o['accepted']}/{o['elements']} elements accepted, {o['rejected']} "
              f"rejected, {o['need_replay']} need a workspace replay (a GPU here); {o['seconds']} s.")
        v = (r.get("evidence_file") or {}).get("verified_offline")
        if v:
            print(f"The run's own verification of the same file at the end of the pressure workload, with the receipt, "
                  f"the layout opening, the account check and the filler digests, the workspace reads replayed on the GPU: "
                  f"{v['verdict']}; {v['accepted']}/{v['elements']} elements accepted, {v['rejected']} rejected, "
                  f"{v['need_replay']} need a replay; {v['seconds']} s.")
        print()
    prev = v1_prev(R)
    pv = {k: load(R, "harness", k, "verify_offline.json") for k in prev
          if os.path.exists(os.path.join(R, "harness", k, "verify_offline.json"))}
    if pv:
        os_ = list(pv.values())
        eb = [load(R, "harness", k, "provenance.json")["evidence_file"]["bytes"] / 1e6 for k in pv]
        print(f"{prev_head(pv)}: the pressure challenge's evidence file ({ab(eb, '{:.2f}')} MB) verified on a CPU with "
              f"the witness's receipt{SETUP_NOTE(os_[0])}: {ab([o['verdict'] for o in os_])}; commits "
              f"{ab([str(o['window'][0]) + '..' + str(o['window'][1]) for o in os_])}; "
              f"{ab([str(o['accepted']) + '/' + str(o['elements']) for o in os_])} elements accepted, "
              f"{ab([o['rejected'] for o in os_])} rejected, {ab([o['need_replay'] for o in os_])} need a workspace "
              f"replay; {ab([o['seconds'] for o in os_])} s.\n")
    o = load(R, "offline_verify.json")
    print(f"Earlier row (final: {OLDER}; results/offline_verify.json, evidence file {o['evidence']}, challenge "
          f"{o['cid']}): every commit checked {o['every_commit']}, commits {o['window'][0]}..{o['window'][1]} "
          f"({o['commit_updates']} updates) ok; {o['accepted']}/{o['elements']} elements accepted, {o['rejected']} "
          f"rejected, {o['need_replay']} need a workspace replay (a GPU); {o['seconds']} s. The shipped small evidence "
          f"file: section 15.\n")
    print("Test rows (results/tests and its dated folders; each row's recorded code against the shipped code, as in "
          "section 0; GPU rows: model and power cap):\n")
    order = ("witness_test", "offline_test", "replay_test", "attribution_test", "meta_test")
    subs = [""] + sorted(os.path.basename(p) for p in glob.glob(os.path.join(R, "tests", "*")) if os.path.isdir(p))
    for sub in subs:
        for t in order:
            f = os.path.join(R, "tests", sub, f"{t}.json")
            if not os.path.exists(f):
                continue
            d = load(f)
            m = d["meta"]
            n = f", {sum(c['ok'] for c in d['checks'])}/{len(d['checks'])} checks" if "checks" in d else ""
            if "unbound_without_setup" in d:
                n += (f" ({len(d['unbound_without_setup'])} of the copies accepted without the setup record: "
                      f"{'; '.join(d['unbound_without_setup'])})")
            cc = code_check(m)
            ch = m.get("files_changed_during_run")
            gpu = f" on {m['gpu']} (power cap {m['power_cap_w']:.0f} W)" if m.get("gpu") else ""
            print(f"- {'tests/' + sub + '/' if sub else ''}{t}: passed {d['passed']}{n}; made {m['date_utc'][:10]}"
                  f"{gpu}; recorded files equal to the shipped ones {sum(cc.values())} of {len(cc)}"
                  + ("" if ch is None else f"; hashes from the start of the run, files changed during it: "
                     f"{', '.join(ch) or 'none'}"))
    print("\nscripts/coverage_check.py writes results/coverage_check (section 18).\n")


def pause(R):
    p = load(R, "pause_graph", "results.json")
    warm = float(np.median(p["warm"]))
    print("## 9. Pause gates in the stand-in forward (CUDA graph; measured; forward costs relative to the stand-in)\n")
    print(f"Idle challenge (warm, back to back): median {warm:.3f} ms; rested (after 1 s): median "
          f"{float(np.median(p['rested'])):.3f} ms.\n")
    print("| Tokens | GEMM pieces | Gates | Forward (ms) | Cutting | Cutting and gates | Challenges | Pause median / "
          "max (µs) | Response median / max (x warm idle) | Frozen |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for c in p["configs"]:
        pm, rs = np.array(c["pause_ms"]) * 1e3, np.array(c["response_ms"])
        print(f"| {c['tokens']:,} | {c['pieces']} | {c['gates']} | {c['fwd_ms']:.2f} | "
              f"{100 * (c['fwd_cut_ms'] / c['fwd_ms'] - 1):+.1f}% | {100 * (c['fwd_gated_ms'] / c['fwd_ms'] - 1):+.1f}% | "
              f"{len(rs)} | {np.median(pm):.0f} / {pm.max():.0f} | {np.median(rs) / warm:.2f} / {rs.max() / warm:.2f} | "
              f"{c['all_frozen']} |")
    print()


def relocate(R):
    d = load(R, "relocate.json")
    h = d["honest"]
    print("## 10. Part of the challenged space read from elsewhere (timing only, measured)\n")
    print(f"Honest: median {h['median']:.3f} ms (min {h['min']:.3f}, max {h['max']:.3f}).\n")
    print("| Moved to | Layout | GiB | Median (ms) | Slower than honest | Trials above the honest maximum |")
    print("|---|---|---|---|---|---|")
    for k, v in d.items():
        if k in ("honest", "meta"):
            continue
        where, lay, gib = k.split("_")
        print(f"| {'NVLink peer GPU' if where == 'peer' else 'pinned host memory'} | {lay} | {gib} | {v['median']:.3f} | "
              f"{v['slowdown_pct']:+.1f}% | {100 * v['over_honest_max']:.0f}% |")
    print()


def sanitizer(R):
    d = load(R, "sanitizer.json")
    print("## 11. compute-sanitizer on every custom kernel (reduced size)\n")
    print("| Run | Errors | Exit |")
    print("|---|---|---|")
    for x in d["rows"]:
        print(f"| {x['run']} | {x['errors']} | {x['exit']} |")
    print()


def detection(R):
    runs = v1_runs(R) or v1_prev(R)
    r = next(iter(runs.values())) if runs else load(R, "harness", "final", "results.json")
    L = r["account"]["covered"]
    m = r["challenges"]["pressure"]["elements"]
    print("## 12. Detection probability for data missing from the challenged layout (computed, not measured)\n")
    print(f"Each challenge opens m = {m} drawn elements of 16 reads (128 bytes each) over the {L / 1e9:.1f} GB layout; a "
          "read that lands on a missing byte is rejected. Probability that one challenge catches a missing amount "
          "(1 - (1 - f)^(16 m), f = missing bytes / layout bytes), and challenges needed for 99.99%:\n")
    print("| Missing | f | One challenge | Challenges for 99.99% |")
    print("|---|---|---|---|")
    for lab, b in (("1 MB", 1e6), ("10 MB", 1e7), ("100 MB", 1e8), ("1 GB", 1e9)):
        f = b / L
        p1 = 1 - (1 - f) ** (16 * m)
        n = int(np.ceil(np.log(1e-4) / np.log(1 - p1)))
        print(f"| {lab} | {f:.2e} | {100 * p1:.2f}% | {n:,} |")
    print()


VCFG = {"default": "A", "v2_sync": "B", "v1_sync": "C", "v1_sync_eager": "D", "v1_sync_full512": "E",
        "v1_sync_mbt512": "F"}


def vcfg_runs(R):
    """{board: {run: dict(p=provenance, st=startup, sm=summary, d=folder)}} from results/vllm_config/<board>/<run>/
    (the survey's board_* folders; the 30-minute bare runs w30_* beside them are read by vllm_trace_v1_tables.py)."""
    base = os.path.join(R, "vllm_config")
    out = {}
    for b in sorted(x for x in os.listdir(base) if x.startswith("board_")):
        for run in sorted(os.listdir(os.path.join(base, b))):
            d = os.path.join(base, b, run)
            out.setdefault(b, {})[run] = dict(p=load(d, "provenance.json"), st=load(d, "startup.json"),
                                              sm=load(d, "summary.json"), d=d)
    return out


def vcfg_measured(rr):
    """{configuration: [runs of the measured (warm) rounds, in round order]}"""
    m = {}
    for x in sorted(rr.values(), key=lambda x: x["p"]["round"]):
        if x["p"]["role"].startswith("measured"):
            m.setdefault(x["p"]["configuration"], []).append(x)
    return {c: m[c] for c in VCFG if c in m}


def graph_pool(pools):
    """Bytes in the PyTorch pools other than the default one (CUDA-graph private pools)."""
    return sum(v["total"] for k, v in pools.items() if k != "(0, 0)")


def engine_config(R):
    if not os.path.isdir(os.path.join(R, "vllm_config")):
        return
    sys.path.insert(0, os.path.join(HERE, "baseline"))
    from common import VOCAB  # noqa: E402
    runs = vcfg_runs(R)
    print("## 13. vLLM engine configurations: bare serving time and memory (measured)\n")
    print("Six configurations of vLLM 0.28.1 serving Qwen3-32B (BF16, model length 32,768, 256 sequences, 92% memory "
          "budget, prefix caching on, greedy), the same five workloads token for token (sized for 88,416 KV tokens), "
          "each run a fresh in-process engine. Bare: no hooks; each workload timed from a GPU synchronize to a GPU "
          "synchronize. A: vLLM's defaults (V2 runner, async scheduling as vLLM resolves it); B: V2, async scheduling off "
          "(the trace's configuration); C: V1 runner, async off; D: C eager; E: C with CUDA graphs FULL and 512 tokens "
          "per step; F: C with 512 tokens per step.\n")
    for b, rr in runs.items():
        p = next(iter(rr.values()))["p"]
        g, v = p["gpu"], p["versions"]
        meas = vcfg_measured(rr)
        rounds = sorted({x["p"]["round"] for xs in meas.values() for x in xs})
        order = {x["p"]["round"]: x["p"]["round_order"] for xs in meas.values() for x in xs}
        print(f"{b}: {g['gpu']}, power cap {g['power_cap_w']:.0f} W, driver {g['driver']}, vLLM {v['vllm']}, torch "
              f"{v['torch']}; job id {p['job_id']}; measured rounds " + ", ".join(
                  f"{r} (" + ", ".join(VCFG[c] for c in order[r]) + ")" for r in rounds) + ".")
    for b, rr in runs.items():
        meas = vcfg_measured(rr)
        if not meas:
            continue
        print(f"\n{b}, bare seconds per workload, median [min–max] over the measured rounds:\n")
        print("| Configuration | KV capacity (tokens) | " + " | ".join(WORKLOADS) + " | total |")
        print("|---|---|" + "---|" * (len(WORKLOADS) + 1))
        med, worst = {}, 0.0
        for c, xs in meas.items():
            caps = sorted({x["sm"]["capacity_tokens"] for x in xs})
            cells = []
            for w in WORKLOADS + ["total"]:
                s = [sum(x["sm"]["workloads"][k]["seconds"] for k in WORKLOADS) if w == "total"
                     else x["sm"]["workloads"][w]["seconds"] for x in xs]
                med[(c, w)] = float(np.median(s))
                if w != "total":
                    worst = max(worst, (max(s) - min(s)) / med[(c, w)])
                cells.append(f"{med[(c, w)]:.2f} [{min(s):.2f}–{max(s):.2f}]")
            print(f"| {VCFG[c]} {c} | {'/'.join(f'{k:,}' for k in caps)} | " + " | ".join(cells) + " |")
        print(f"\nLargest spread between rounds on one workload: {100 * worst:.2f}% of its median.")
        if "default" in meas:
            print(f"\n{b}, ratio of medians to A:\n")
            print("| Configuration | " + " | ".join(WORKLOADS) + " | total |")
            print("|---|" + "---|" * (len(WORKLOADS) + 1))
            for c in meas:
                print(f"| {VCFG[c]} {c} | " + " | ".join(f"{med[(c, w)] / med[('default', w)]:.3f}"
                                                         for w in WORKLOADS + ["total"]) + " |")
        print(f"\n{b}, engine steps (engine.step() calls; with async scheduling one more call drains the queue) per "
              "measured round, and preemptions in pressure where recorded:\n")
        print("| Configuration | " + " | ".join(WORKLOADS) + " | pressure preemptions |")
        print("|---|" + "---|" * (len(WORKLOADS) + 1))
        for c, xs in meas.items():
            pre = [x for x in rr.values() if x["p"]["configuration"] == c and x["p"]["round"] == "hooked"]
            pre_s = "not recorded (bare)"
            if pre:
                n = sum(json.loads(r).get("preempted", 0) for r in open(os.path.join(pre[0]["d"], "steps_pressure.jsonl")))
                pre_s = f"{n} (hooked run, {pre[0]['sm']['workloads']['pressure']['steps']:,} steps)"
            print(f"| {VCFG[c]} {c} | " + " | ".join(" / ".join(f"{x['sm']['workloads'][w]['steps']:,}" for x in xs)
                                                     for w in WORKLOADS) + f" | {pre_s} |")
        ok = all(x["sm"]["workloads"][w].get(k) == xs[0]["sm"]["workloads"][w].get(k) for xs in meas.values() for x in xs
                 for w in WORKLOADS for k in ("finished", "prompt_tokens", "generated_tokens"))
        x0 = next(iter(meas.values()))[0]["sm"]["workloads"]
        print("\nFinished requests, prompt and generated tokens per workload, " + ("identical in every measured run" if ok
              else "NOT identical across runs") + ": " + "; ".join(
                  f"{w} {x0[w]['finished']}, {x0[w]['prompt_tokens']:,}, {x0[w]['generated_tokens']:,}" for w in WORKLOADS)
              + ".")
    tr = [json.loads(r) for r in open(os.path.join(R, "vllm_trace", "steps_pressure.jsonl"))]
    print(f"\nFor comparison, results/vllm_trace (configuration B, hooked, earlier token content of the same lengths): "
          f"{len(tr):,} pressure steps, {sum(r.get('preempted', 0) for r in tr)} preemptions.")
    both = [b for b in runs if "default" in vcfg_measured(runs[b])]
    if len(both) > 1:
        print("\nA and C on each board (bare seconds, median over the measured rounds; C/A):\n")
        print("| Board | Configuration | " + " | ".join(WORKLOADS) + " | total |")
        print("|---|---|" + "---|" * (len(WORKLOADS) + 1))
        for b in both:
            meas = vcfg_measured(runs[b])
            t = {c: {w: float(np.median([sum(x["sm"]["workloads"][k]["seconds"] for k in WORKLOADS) if w == "total"
                                         else x["sm"]["workloads"][w]["seconds"] for x in meas[c]]))
                     for w in WORKLOADS + ["total"]} for c in ("default", "v1_sync") if c in meas}
            for c in t:
                print(f"| {b} | {VCFG[c]} {c} | " + " | ".join(f"{t[c][w]:.2f}" for w in WORKLOADS + ["total"]) + " |")
            if len(t) == 2:
                print(f"| {b} | C/A | " + " | ".join(f"{t['v1_sync'][w] / t['default'][w]:.3f}"
                                                   for w in WORKLOADS + ["total"]) + " |")
    print("\nRecords outside the medians (cold starts compile torch.compile in-process and get less KV memory; "
          "warm-ups and the smoke test ran reduced workloads):\n")
    print("| Board | Run | Role | Compile cache | KV capacity (tokens) | pressure (s, steps) | total (s) |")
    print("|---|---|---|---|---|---|---|")
    for b, rr in runs.items():
        for run, x in rr.items():
            if x["p"]["role"].startswith(("measured", "hooked")):
                continue
            wl = x["sm"]["workloads"]
            print(f"| {b} | {run} | {x['p']['role'].split(' (')[0].split(';')[0]} | {x['p']['compile_cache'].split(' (')[0]} | "
                  f"{x['sm']['capacity_tokens']:,} | {wl['pressure']['seconds']:.2f}, {wl['pressure']['steps']:,} | "
                  f"{sum(wl[w]['seconds'] for w in WORKLOADS):.2f} |")
    print("\nMemory per configuration (measured runs; identical in every measured round unless a range is shown). "
          "Activation peak and graph estimate: vLLM's profile. Graph pool: vLLM's log line \"CUDA graph pool memory "
          "(actual)\", and the PyTorch pools other than the default one in the tracer's snapshots at the start and the "
          "end of serving.\n")
    print("| Board | Configuration | KV blocks | KV capacity (tokens) | KV pool (GiB) | Activation peak (GiB) | Graph "
          "estimate (GiB) | Graph pool, vLLM log (GiB) | Graph pool, PyTorch start / end (GiB) | PyTorch reserved start → "
          "end (GiB) | NVML used at end (GiB) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for b, rr in runs.items():
        for c, xs in vcfg_measured(rr).items():
            cols = []
            for x in xs:
                st, sm = x["st"], x["sm"]
                m = re.search(r"CUDA graph pool memory: ([0-9.]+) GiB \(actual\)", open(os.path.join(x["d"], "run.log")).read())
                cols.append((f"{st['kv']['num_blocks']:,}", f"{sm['capacity_tokens']:,}",
                             f"{st['torch_blocks_by_class']['kv'] / GiB:.2f}", f"{st['peak_activation_memory'] / GiB:.2f}",
                             f"{st['cudagraph_memory_estimate'] / GiB:.2f}", m.group(1) if m else "none",
                             f"{graph_pool(st['torch_pools']) / GiB:.3f} / {graph_pool(sm['end_torch_pools']) / GiB:.3f}",
                             f"{st['torch_reserved'] / GiB:.2f} → {sm['end_torch_reserved'] / GiB:.2f}",
                             f"{sm['end_nvml_used'] / GiB:.2f}"))
            cells = [v[0] if len(set(v)) == 1 else "–".join(sorted(set(v))) for v in zip(*cols)]
            print(f"| {b} | {VCFG[c]} {c} | " + " | ".join(cells) + " |")
    hooked = [(b, x) for b, rr in runs.items() for x in rr.values() if x["p"]["round"] == "hooked"]
    if hooked:
        print("\nPer-step activation memory allocated outside the CUDA-graph pools (the tracer's act_peak: peak allocated "
              "during execute_model above the allocation before it), hooked runs; results/vllm_trace for comparison:\n")
        print("| Rows | Max tokens per step | Max requests per step | decode steps: n, median, max (MiB) | mixed steps | "
              "prefill steps | act_peak / (requests x vocabulary x 2 bytes), min–max | PyTorch reserved over the steps "
              "(GiB) |")
        print("|---|---|---|---|---|---|---|---|")
        srcs = [(f"{b}/{x['p']['run']} ({VCFG.get(x['p']['configuration'])}, {x['st']['cudagraph_mode']}, "
                 f"{x['st']['max_num_batched_tokens']} tokens per step)", x["d"]) for b, x in hooked]
        srcs.append(("vllm_trace (B, FULL_AND_PIECEWISE, 8192 tokens per step)", os.path.join(R, "vllm_trace")))
        for lab, d in srcs:
            rows = [json.loads(r) for w in WORKLOADS for r in open(os.path.join(d, f"steps_{w}.jsonl"))]
            rows = [r for r in rows if "act_peak" in r]
            kinds = {"decode": [], "mixed": [], "prefill": []}
            for r in rows:
                if r["prefill_tokens"] == 0 and r["decode_tokens"] > 0:
                    kinds["decode"].append(r["act_peak"])
                elif r["prefill_tokens"] > 0 and r["decode_tokens"] > 0:
                    kinds["mixed"].append(r["act_peak"])
                elif r["prefill_tokens"] > 0:
                    kinds["prefill"].append(r["act_peak"])
            ratio = [r["act_peak"] / ((r["n_new_reqs"] + r["n_cached_reqs"]) * VOCAB * 2) for r in rows
                     if r["n_new_reqs"] + r["n_cached_reqs"] > 0]
            f = lambda v: f"{len(v):,}, {np.median(v) / MiB:.2f}, {max(v) / MiB:.2f}" if v else "0"
            print(f"| {lab} | {max(r['tokens'] for r in rows):,} | {max(r['n_new_reqs'] + r['n_cached_reqs'] for r in rows)} | "
                  f"{f(kinds['decode'])} | {f(kinds['mixed'])} | {f(kinds['prefill'])} | {min(ratio):.3f}–{max(ratio):.3f} | "
                  f"{min(r['torch_reserved'] for r in rows) / GiB:.3f}–{max(r['torch_reserved'] for r in rows) / GiB:.3f} |")
        for b, x in hooked:
            bare = vcfg_measured(runs[b]).get(x["p"]["configuration"], [])
            if bare:
                print(f"\n{b}/{x['p']['run']}: hooked seconds vs the bare median: " + "; ".join(
                    f"{w} {x['sm']['workloads'][w]['seconds']:.2f} vs "
                    f"{np.median([y['sm']['workloads'][w]['seconds'] for y in bare]):.2f}" for w in WORKLOADS) + ".")
    print()


def _spread(x, unit=1.0, fmt="{:.0f}"):
    x = np.asarray([v for v in x if v is not None], dtype=float) / unit
    if not len(x):
        return "–"
    p10, p50, p90 = np.percentile(x, [10, 50, 90])
    return f"{fmt.format(p50)} ({fmt.format(p10)}–{fmt.format(p90)}), {len(x)}"


KINDS = ("during a forward, parked at its next gate", "during the forward's launch call, parked when it returned",
         "before the forward's launch (its graphs being captured), parked at its first gate",
         "during a step, its forward already done (gate -1)", "between steps")


def stall_rows(R):
    """The stall rows' stall.json files: the current ones (made with the prover's layout commitment), the previous
    measurement (made with the verifier's setup record, setup_sha256), the older rest on other traces. The rows on the
    trace of results/vllm_trace_v1 before the setup record (v1trace_r6_1hz_board_*) are listed in section 0 only."""
    cur, prev, old = [], [], []
    for f in sorted(glob.glob(os.path.join(R, "challenge_stall", "*", "stall.json"))):
        d = load(f)
        if d.get("layout_commitment"):
            cur.append(f)
        elif d.get("setup_sha256"):
            prev.append(f)
        elif d.get("trace") != "results/vllm_trace_v1":
            old.append(f)
    return cur, prev, old


FORWARD = KINDS[0]


def stall_compact(f):
    """A stall row in one paragraph: the intervals of the README's table, challenges during a forward."""
    d = load(f)
    cs = [c for c in d["challenges"] if c["arrived_during"] != "round end"]
    ver = d["verification"]
    ok = sum(1 for v in ver if not v.get("challenge_rejected") and not v.get("rejected"))

    def sp(pol, a, b, kind=FORWARD, med=False):
        x = [c["prover_ns"][b] - c["prover_ns"][a] for c in cs if c.get("policy", "reply") == pol and c["kind"] == kind
             and a in c["prover_ns"] and b in c["prover_ns"]]
        return f"{np.median(x) / 1e3:.0f}" if med else _spread(x, 1e3)

    def med(pol, fn, kind=FORWARD):
        x = [fn(c) for c in cs if c.get("policy", "reply") == pol and c["kind"] == kind]
        return f"{np.median(x) / 1e3:.0f}"
    wit = lambda c: c["witness_ns"]["reply"] - c["witness_ns"]["nonce"]                        # noqa: E731
    asm = lambda c: c["prover_ns"]["openings"] - max(c["prover_ns"]["draw"], c["prover_ns"]["end"])  # noqa: E731
    print(f"- {os.path.basename(os.path.dirname(f))} (`{d['meta']['command']}`): {len(d['challenges'])} challenges, "
          f"verified from the sealed log: {ok}/{len(ver)} accepted; missed {d['missed']}, stray {d['stray']}. During a "
          f"forward, µs, median (10th–90th percentile), n, prover's clock: reply: nonce received → serving resumes "
          f"{sp('reply', 'received', 'resume')}, of it challenge starts → reply sent {sp('reply', 'start', 'reply')}; "
          f"hold: nonce received → serving resumes {sp('hold', 'received', 'resume')}, of it reply sent → draw received "
          f"{sp('hold', 'reply', 'draw')}, drawn reads copied out (copy_reads) "
          f"{sp('hold', 'draw', 'copied')}. Medians: witness's clock, nonce sent → reply received, hold / reply "
          f"{med('hold', wit)} / {med('reply', wit)}; evidence assembly, hold / reply {med('hold', asm)} / "
          f"{med('reply', asm)}; between steps, nonce received → serving resumes, hold / reply "
          f"{sp('hold', 'received', 'resume', KINDS[4], True)} / {sp('reply', 'received', 'resume', KINDS[4], True)}.")


def stall(R):
    cur, prev, old = stall_rows(R)
    if not cur + prev + old:
        return
    print("## 14. Challenge stall with the witness as a separate process (emulation on one GPU, measured)\n")

    def full(f):
        d = load(f)
        m, ck = d["meta"], d["clock"]
        mid = (ck["origin_lo_ns"] + ck["origin_hi_ns"]) / 2           # the witness's start on the prover's clock
        cs = [c for c in d["challenges"] if c["arrived_during"] != "round end"]
        parked = KINDS[:3]
        ver = d["verification"]
        ok = sum(1 for v in ver if not v.get("challenge_rejected") and not v.get("rejected"))
        how = (" with the receipt and the opened public record (the layout commitment of the witness's genesis "
               "line; account check and filler digests with the first challenge)" if d.get("layout_commitment") else
               " with the receipt and the verifier's setup record (setup_sha256, computed at setup)"
               if d.get("setup_sha256") else "")
        commits = (f"decode steps committed {d['batch']} at a time" if (d.get("batch") or 0) > 1 else
                   "one commit per step")
        print(f"{os.path.basename(os.path.dirname(f))}: {m['gpu']}, power cap {m['power_cap_w']:.0f} W, driver "
              f"{m['driver']}, torch {m['torch']}; job id {m['job_id'] or 'none (no scheduler)'}; `{m['command']}`. "
              f"Load: the vLLM trace replayed {d['rounds']} times ({d['steps_per_workload'] or 'all'} steps of each of "
              f"{len(d['workloads'])} workloads per round), every step's stand-in forward gated, {commits}. The witness challenges on its own Poisson schedule (mean {d['rate_hz']} Hz), "
              f"{d['kind']}, m = {d['elements']}; {len(d['challenges'])} challenges, {len(d['challenges']) - len(cs)} "
              f"of them arrived while the harness did its per-round bookkeeping (left out below); missed "
              f"{d['missed']}, stray {d['stray']}; verified from the sealed log{how}: {ok}/{len(ver)} accepted. Clocks: "
              f"CLOCK_MONOTONIC on one host; the witness's start placed on the prover's clock to within "
              f"{ck['width_us']:.0f} µs (one-way times below: midpoint, ± {ck['width_us'] / 2:.0f} µs). Policies, "
              f"rounds interleaved: hold (SPEC 6.4: a parked forward stays parked until the draw and the copy-out of "
              f"the drawn elements' reads), reply (it resumes right after the reply; the openings are rebuilt from "
              f"snapshots and replays after the step). Between steps no new step starts before the openings are "
              f"built, under both." + ("" if any("control_word_on_arrival" in c for c in cs) else
              " This row predates the control word set on a nonce's arrival and the forward launched in parts: each "
              "forward was one graph, a nonce was seen only when its launch call returned, and arrivals during the "
              "step's graph capture count as during the launch call.") + "\n")

        def iv(c, a, b):
            p = c["prover_ns"]
            return p[b] - p[a] if a in p and b in p else None

        def cross(c, which):
            p, w = c["prover_ns"], c["witness_ns"]
            return p["received"] - (mid + w["nonce"]) if which == "nonce" else (mid + w["reply"]) - p["reply"]

        def held(c):
            p = c["prover_ns"]
            if "park" in p and "resume" in p:
                return (p["resume"] - p["park"]) + (p["openings"] - p["end"])
            return p["openings"] - p["start"]

        def on_path(c, a, b):          # the draw and the copy-out are on the serving path under hold only
            return iv(c, a, b) if c.get("policy", "reply") == "hold" else None

        def reads_pass(c):
            r = c.get("evidence_reads_s")
            return 1e9 * r if r is not None else None

        rows = [("serving path: nonce received → serving resumes (the forward resumes, or the next step may start)",
                 "prover", lambda c: iv(c, "received", "resume")),
                ("serving path: received → challenge starts (a gate, or the end of the step under way)", "prover",
                 lambda c: iv(c, "received", "start")),
                ("serving path: challenge starts → forward parked", "prover",
                 lambda c: iv(c, "start", "park") if c["kind"] in parked else None),
                ("serving path: challenge starts → reply sent (response)", "prover", lambda c: iv(c, "start", "reply")),
                ("serving path (hold): reply sent → draw received", "prover", lambda c: on_path(c, "reply", "draw")),
                ("serving path (hold): draw received → drawn elements' reads copied out (copy_reads)", "prover",
                 lambda c: on_path(c, "draw", "copied")),
                ("serving path: forward parked → resumed", "prover",
                 lambda c: iv(c, "park", "resume") if c["kind"] in parked else None),
                ("nonce sent → received", "both", lambda c: cross(c, "nonce")),
                ("nonce sent → reply received (response time the witness logs)", "witness",
                 lambda c: c["witness_ns"]["reply"] - c["witness_ns"]["nonce"]),
                ("reply sent → received", "both", lambda c: cross(c, "reply")),
                ("reply received → draw sent", "witness", lambda c: c["witness_ns"]["draw"] - c["witness_ns"]["reply"]),
                ("reply sent → draw received", "prover", lambda c: iv(c, "reply", "draw")),
                ("evidence assembly (emulation): the draw, or the step's end if later → openings built", "prover",
                 lambda c: c["prover_ns"]["openings"] - max(c["prover_ns"]["draw"], c["prover_ns"]["end"])),
                ("evidence assembly (emulation): of it, the openings' pass over the drawn reads", "prover", reads_pass),
                ("emulation: serving held by the challenge (forward parked + held for the openings)", "prover", held)]
        for pol in [p for p in ("hold", "reply", "end") if any(c.get("policy", "reply") == p for c in cs)]:
            cp = [c for c in cs if c.get("policy", "reply") == pol]
            kinds = [k for k in KINDS if any(c["kind"] == k for c in cp)]
            print(f"Policy {pol}: {len(cp)} challenges in rounds {sorted({c['round'] for c in cp})}. Median (10th–90th "
                  f"percentile), number of challenges; µs. Serving path: from the nonce's arrival until serving may go "
                  f"on (under hold after the draw and the copy-out, under reply after the reply). Evidence assembly: "
                  f"the openings, which the emulation builds from snapshots and replays before its next step; a "
                  f"deployment builds them from the copied bytes, off the serving path.\n")
            print("| Interval | Clock | " + " | ".join(kinds) + " |")
            print("|---|---|" + "---|" * len(kinds))
            for name, clk, fn in rows:
                print(f"| {name} | {clk} | " + " | ".join(_spread([fn(c) for c in cp if c["kind"] == k], 1e3)
                                                         for k in kinds) + " |")
            hc = [c for c in cp if "copied_match" in c]
            if hc:
                n_ok = sum(int(c["copied_match"].split("/")[0]) for c in hc)
                n_all = sum(int(c["copied_match"].split("/")[1]) for c in hc)
                print(f"\nCopied while parked: {sum(c['copied_chunks'] for c in hc):,} chunks of 1 KiB over {len(hc)} "
                      f"challenges; equal to the openings' chunks where those keep one: {n_ok:,}/{n_all:,}; elements "
                      f"whose rounds, folded again from the copied bytes, missed their checkpoint: "
                      f"{sum(c['copied_fold_bad'] for c in hc)}.")
            big = [c for c in cp if c["kind"] in parked and c["tokens"] >= 4096 and (c.get("gate") or -1) >= 0]
            if big:
                lay = [c["gate"] // 1000 for c in big]
                print(f"\nWhere forwards of steps with 4,096 tokens or more parked (layer = gate // 1000, of 64; the "
                      f"step's KV and output written at 64): layer {_spread(lay, fmt='{:.0f}')}; gates "
                      f"{min(c['gate'] for c in big):,}–{max(c['gate'] for c in big):,}.")
            lc = [c for c in cp if "launch" in c["prover_ns"] and "launched" in c["prover_ns"]]
            if lc:
                print("\nThe forward's launch calls (launch → returned; µs): " + "; ".join(
                      f"steps of {lo:,}–{hi:,} tokens {_spread([iv(c, 'launch', 'launched') for c in lc if lo <= c['tokens'] <= hi], 1e3)}"
                      for lo, hi in ((1, 2047), (2048, 4095), (4096, 8192))
                      if any(lo <= c["tokens"] <= hi for c in lc)) + ".")
            if any("control_word_on_arrival" in c for c in cp):
                print(f"\nControl word set by the link's reader thread on the nonce's arrival (a forward was running): "
                      f"{sum(1 for c in cp if c.get('control_word_on_arrival'))} of {len(cp)}.")
            print("\nWhat the prover was doing when the nonce arrived: " + "; ".join(
                f"{k}: " + ", ".join(f"{p} {n}" for p, n in sorted(collections.Counter(
                    c["arrived_during"] for c in cp if c["kind"] == k).items())) for k in kinds) + ".")
            print("\nServing held by the challenge, median per round (ms): " + "; ".join(
                f"round {r}: " + ", ".join(
                    f"{k.split(',')[0]} {np.median([held(c) for c in cp if c['round'] == r and c['kind'] == k]) / 1e6:.1f}"
                    for k in kinds if any(c["round"] == r and c["kind"] == k for c in cp))
                for r in sorted({c["round"] for c in cp})) + ".")
            print("\nServing path (nonce received → serving resumes), median per round (ms): " + "; ".join(
                f"round {r}: " + ", ".join(
                    f"{k.split(',')[0]} {np.median(v) / 1e6:.1f}" for k in kinds
                    if (v := [x for c in cp if c['round'] == r and c['kind'] == k
                              if (x := iv(c, 'received', 'resume')) is not None]))
                for r in sorted({c["round"] for c in cp})) + ".\n")
    for f in cur:
        full(f)
    if prev:
        print(f"Previous measurement ({PREV}; the copy-out under hold then gathered each region's drawn chunks at once, "
              f"through the step output rows):\n")
        for f in prev:
            stall_compact(f)
        print()
    if old and cur + prev:
        print("Older rows:\n")
    for f in old:
        full(f)


def offline_file(R):
    """The shipped small evidence files: the current one (results/offline_evidence_layout, format 2: the public record
    opens the prover's layout commitment) and the previous one (results/offline_evidence, format 1), compactly."""
    cur, prev = (os.path.join(R, d, "provenance.json") for d in ("offline_evidence_layout", "offline_evidence"))
    if not os.path.exists(cur) and not os.path.exists(prev):
        return
    print("## 15. An evidence file verified offline on a CPU (measured)\n")
    if os.path.exists(cur):
        d = load(cur)
        v, m = load(os.path.dirname(cur), "verify_offline.json"), d["harness_meta"]
        fl = v.get("filler")
        print(f"results/offline_evidence_layout/{d['file']}: {d['bytes'] / 1e6:.2f} MB ({d['format']}: JSON with hex "
              f"bytes, gzip), challenge {d['cid']} of a harness run on a small image ({d['small_image']}); {m['gpu']}, "
              f"power cap {m['power_cap_w']:.0f} W, torch {m['torch']}; job id {d['job_id']}; `{m['command']}`. "
              f"verify_offline.py on a CPU, with the witness's receipt and the verifier's own filler keys (verifier "
              f"secret {d['verifier_secret']!r}): the public record opens the layout commitment the witness logged; "
              + ("account check waived (no profile declared); " if v.get("account_waived") else "")
              + (f"filler digests equal the verifier's filler ({fl['bytes'] / 1e9:.2f} GB regenerated in "
                 f"{fl['seconds']} s); " if fl else "")
              + f"{v['verdict']}, {v['accepted']}/{v['elements']} elements accepted, {v['need_replay']} need a replay, "
              f"commits {v['window'][0]}..{v['window'][1]} ({v['commit_updates']} updates) checked, reads {v['reads']}; "
              f"{v['seconds']} s.\n")
    if os.path.exists(prev):
        d = load(prev)
        v, m = d["verified_offline"], d["harness_meta"]
        print(f"Previous file (results/offline_evidence/{d['file']}, {d['format']}, {d['bytes'] / 1e6:.2f} MB; decode "
              f"steps committed 8 at a time; `{m['command']}`): with the witness's receipt{SETUP_NOTE(v)}: "
              f"{v['verdict']}, {v['accepted']}/{v['elements']} elements accepted, commits {v['window'][0]}.."
              f"{v['window'][1]} ({v['commit_updates']} updates); {v['seconds']} s.\n")


def vllm_v1_remainder(R):
    """vLLM's remainder on the trace of results/vllm_trace_v1: the memory classes at the end of serving and the
    coverage average (SPEC 11: per step, all five workloads in sequence) of the remainder class."""
    sys.path.insert(0, os.path.join(HERE, "scripts"))
    from coverage_check import events_of
    from vllm_obs.coverage import integrate, trace_intervals
    T = os.path.join(R, "vllm_trace_v1")
    st, mem = load(T, "startup.json"), load(T, "memory.json")
    served = next(x for x in mem["series"] if x["label"] == "served")
    W, cuda, board, ws = st["geometry"]["sizes"]["weight"], st["total"], served["nvml_total"], st["peak_activation_memory"]
    header = dict(format="kvtrace1", blocks=st["kv"]["num_blocks"], block_size=16, layers=64, kv_heads=8, head_dim=128,
                  element_bytes=2)
    acc = dict(cuda=0.0, board=0.0)
    n = 0
    for w in WORKLOADS:
        rows = steps_rows(T, w)
        iv, _, _ = trace_intervals(events_of(np.load(os.path.join(T, f"trace_{w}.npz"))), [r["act_peak"] for r in rows],
                                   [1] * len(rows), dict(header))
        g = integrate(iv, len(rows), dict(slots=header["blocks"] * 16, weights=W), cuda, board=board, workspace=ws)
        acc["cuda"] += g["fraction_of_nonweight"]["other"] * len(rows)
        acc["board"] += g["fraction_of_board_nonweight"]["other"] * len(rows)
        n += len(rows)
    return dict(W=W, cuda=cuda, board=board, ws=ws, classes=served["classes"]["classes"],
                avg_cuda=acc["cuda"] / n, avg_board=acc["board"] / n)


def remainder(R):
    """Requirement P2: what is not challenged, per engine and profile, by measured class."""
    runs = v1_runs(R)
    if not runs or not os.path.exists(os.path.join(R, "vllm_trace_v1", "memory.json")):
        return
    print("## 16. The remainder per engine and profile (requirement P2, measured)\n")
    print("Emulation: the full runs on the trace of results/vllm_trace_v1, at setup (the remainder is fixed then: "
          "allocation-free serving). MiB; share of the board's non-weight bytes (NVML total minus the weights).\n")
    print("| Class | " + " | ".join(f"{k} ({r['account_check']['profile']})" for k, r in runs.items()) +
          " | Could a leaner implementation use it (from the measured class) |")
    print("|---|" + "---|" * len(runs) + "---|")

    def col(f):
        return " | ".join(f"{mib(f(r))} ({100 * f(r) / (r['memory']['nvml_total'] - r['account']['weights_bytes']):.2f}%)"
                          for r in runs.values())

    def floor(sub):                                  # section 3's rows, lazy loading
        return min(load(f)["context_floor"] for f in glob.glob(os.path.join(R, "ctx_floor", sub, "LAZY_*.json")))
    stack = floor("floor_shard_limits1k") - floor("floor_shard_stack16")
    rows = [("NVML reserve", lambda r: r["memory"]["nvml_reserve"], "no: fixed per GPU model and driver"),
            ("CUDA context and libraries (outside PyTorch)", lambda r: r["memory"]["context"],
             f"partly: a 16-byte per-thread stack limit instead of CUDA's 1 KiB takes {mib(stack)} MiB off it "
             f"(section 3)"),
            ("PyTorch outside the layout: declared buffers", lambda r: r["memory"]["torch_outside_layout"] -
             r["memory"]["allocator_slack"], "partly: the step output rows (8,192 x 5,120 BF16, 80 MiB) are the serving engine's own; the "
             "rest is the prover's (arena, cuBLAS workspaces, the checkpoint buffer; with commit grouping the staging buffer)"),
            ("PyTorch outside the layout: allocator slack", lambda r: r["memory"]["allocator_slack"],
             "yes: rounding of the allocator's blocks"),
            ("free: margin", lambda r: r["memory"]["margin"], "no: the protocol's margin"),
            ("free: the rest (under one 2 MiB page beyond margin and rounding)",
             lambda r: r["memory"]["free"] - r["memory"]["margin"] - r["memory"]["pad_rounding"],
             "no: less than a page"),
            ("free: pad rounding (G-slice rule)", lambda r: r["memory"]["pad_rounding"],
             "no: the slice rule leaves 0 to G - 1 pages"),
            ("**remainder**", lambda r: r["memory"]["nvml_total"] - r["account"]["covered"], "")]
    for name, f, why in rows:
        print(f"| {name} | {col(f)} | {why} |")
    for name, r in runs.items():
        c = r["account_check"]
        print(f"\n{name}: profile {c['profile']} expects {mib(c['expected'])} MiB + tolerance {mib(c['tolerance'])}; the "
              f"remainder is {mib(c['remainder'])} MiB ({'room' if c['ok'] else 'over by'} {mib(abs(c['slack']))} MiB). "
              f"Measured context {mib(r['memory']['context'])} MiB against the profile's floor "
              f"{mib(c['breakdown']['context_floor'])} MiB (the floor was measured with each step's forward captured "
              f"as one graph; the forward is now launched in parts, whose driver memory is reserved at setup).")
    prev = v1_prev(R)
    if prev:
        ps = list(prev.values())
        mm = lambda k: ab([mib(r["memory"][k]) for r in ps])           # noqa: E731
        print(f"\n{prev_head(prev)}: remainder " + ab(
            [f"{mib(r['memory']['nvml_total'] - r['account']['covered'])} MiB "
             f"({100 * (r['memory']['nvml_total'] - r['account']['covered']) / (r['memory']['nvml_total'] - r['account']['weights_bytes']):.2f}%)"
             for r in ps]) + f": NVML reserve {mm('nvml_reserve')}, CUDA context and libraries {mm('context')}, PyTorch "
              f"outside the layout {mm('torch_outside_layout')} (allocator slack {mm('allocator_slack')}), free "
              f"{mm('free')} (margin {mm('margin')}, pad rounding {mm('pad_rounding')}); account check against "
              f"{ab([r['account_check']['profile'] for r in ps])}, room {ab([mib(r['account_check']['slack']) for r in ps])} "
              f"MiB.")
    v = vllm_v1_remainder(R)
    c = v["classes"]
    bnw = v["board"] - v["W"]
    parts = [("NVML reserve", v["board"] - v["cuda"], "no: fixed per GPU model and driver"),
             ("Outside PyTorch (CUDA context, libraries)", c["outside_torch"], "partly: the stack limit (measured on "
              "the emulation, section 3)"),
             ("Other PyTorch allocations (vLLM's buffers)", c["other_torch"], "no: serving's own buffers"),
             ("The tracer's buffers (this run only)", c["tracer"], "yes: not in a deployment"),
             ("CUDA graph pool", c["graph_pool"], "no: the captured graphs' memory (FULL decode graphs keep their "
              "activations here)"),
             ("PyTorch reserved, free, beyond the workspace", c["reserved_free"] - v["ws"], "yes: cached by the "
              "allocator, not in use at the end of serving"),
             ("Free (outside vLLM's 92% budget, and KV not taken by the pinned pool)", c["free"], "yes: unused")]
    print(f"\nvLLM (results/vllm_trace_v1, CUDA graphs configuration, end of serving; the workspace, vLLM's profiled "
          f"activation peak {v['ws'] / GiB:.2f} GiB, is not remainder: coverage credits its declared part). GiB; share of "
          f"the board's non-weight bytes ({bnw / GiB:.2f} GiB):\n")
    print("| Class | GiB | Share | Could a leaner implementation use it (from the measured class) |")
    print("|---|---|---|---|")
    for name, b, why in parts:
        print(f"| {name} | {b / GiB:.2f} | {100 * b / bnw:.2f}% | {why} |")
    tot = sum(b for _, b, _ in parts)
    print(f"| **remainder at the end of serving** | **{tot / GiB:.2f}** | **{100 * tot / bnw:.2f}%** | |")
    em = sorted({mib(r["memory"]["nvml_total"] - r["account"]["covered"]) for r in runs.values()})
    print(f"\nCoverage's remainder class (SPEC 11), averaged per step over the five workloads in sequence: "
          f"{100 * v['avg_cuda']:.2f}% of the CUDA-visible non-weight bytes, {100 * v['avg_board']:.2f}% of the "
          f"board's. Against the emulation's {em[0] if len(em) == 1 else em[0] + '–' + em[-1]} MiB: what vLLM leaves "
          f"free or cached ({(c['free'] + c['reserved_free'] - v['ws'] + c['tracer']) / GiB:.2f} GiB, the classes "
          f"marked yes) is what an implementation with a pad would challenge.\n")


def commits_by_rule(T, w, k=8, stage_rows=2048):
    """Commits and announced steps of workload w of trace folder T under the prover's commit-grouping rule
    (prover.Image._join: a decode step of at most 256 tokens joins the pending batch; the batch is committed first if
    the step does not join, the batch holds k steps, the staging rows would overflow, or the step writes a pending slot
    again; any other step is committed on its own; k = 1: every step with writes is committed on its own). Challenges,
    which commit a pending batch too, are not counted."""
    z = np.load(os.path.join(T, f"trace_{w}.npz"))
    lens, slots = z["lens"], z["writes"][:, 2]
    off = np.concatenate([[0], np.cumsum(lens)])
    steps = steps_rows(T, w)
    commits = announced = pend_steps = pend_n = 0
    pend = set()
    for i, st in enumerate(steps):
        sl = slots[off[i]:off[i + 1]]
        n = len(sl)
        if n == 0:
            continue
        announced += 1
        batch = st.get("prefill_tokens", 1) == 0 and n <= 256
        if pend_n and (not batch or pend_steps >= k or pend_n + n > stage_rows or not pend.isdisjoint(sl.tolist())):
            commits, pend_steps, pend_n, pend = commits + 1, 0, 0, set()
        if batch:
            pend_steps, pend_n = pend_steps + 1, pend_n + n
            pend.update(sl.tolist())
        else:
            commits += 1
    return commits + (1 if pend_n else 0), announced, len(steps), int(lens.sum())



def steps_path(d, w):
    """The step rows of workload w in d: steps_<w>.jsonl, or steps_<w>.jsonl.gz (the 30-minute rows ship compressed);
    None if neither is there."""
    p = os.path.join(d, f"steps_{w}.jsonl")
    return p if os.path.exists(p) else (p + ".gz" if os.path.exists(p + ".gz") else None)


def steps_rows(d, w):
    p = steps_path(d, w)
    with (gzip.open(p, "rt") if p.endswith(".gz") else open(p)) as f:
        return [json.loads(x) for x in f]


def storage(R):
    """Requirement R5: storage per GPU-day: bytes measured in the harness rows, rates of bare default vLLM."""
    runs = v1_runs(R)
    if not runs or not os.path.exists(os.path.join(R, "vllm_config", "board_a")):
        return
    DAY = 86400
    print("## 17. Storage per GPU-day (requirement R5; bytes measured, rates of vLLM's default configuration)\n")
    cols = {}
    A = vcfg_measured(vcfg_runs(R)["board_a"])["default"]
    T = os.path.join(R, "vllm_trace_v1")
    K = max(1, int(next(iter(runs.values())).get("batch") or 1))      # the current runs' commit grouping (--batch)
    for w in ("pressure", "continuous"):
        c_, a_, S, wr = commits_by_rule(T, w, K)
        rows = [x["sm"]["workloads"][w] for x in A]
        meas = [r["workloads"][w]["commits"] / r["workloads"][w]["steps"] for r in runs.values()]
        cols[w] = dict(src=f"results/vllm_trace_v1, A", sps=float(np.median([x["steps"] / x["seconds"] for x in rows])),
                       tps=float(np.median([wr / x["seconds"] for x in rows])), cpst=float(np.median(meas)),
                       rule=c_ / S, apst=a_ / S)
    T30 = os.path.join(R, "vllm_trace_v1_30min")
    w30 = sorted(glob.glob(os.path.join(R, "vllm_config", "w30_default_r*", "summary.json")))
    w30t = sorted(load(T30, "summary.json")["workloads"]) if os.path.exists(os.path.join(T30, "summary.json")) else []
    have30 = bool(w30t) and all(os.path.exists(os.path.join(T30, f"trace_{w}.npz")) and steps_path(T30, w)
                                for w in w30t)
    if have30 and w30:
        bare = [load(f) for f in w30]
        for w in w30t:
            c_, a_, S, wr = commits_by_rule(T30, w, K)
            rows = [b["workloads"][w] for b in bare if w in b["workloads"]]
            cols[w] = dict(src="results/vllm_trace_v1_30min, bare default", sps=float(np.median([x["steps"] / x["seconds"] for x in rows])),
                           tps=float(np.median([wr / x["seconds"] for x in rows])), cpst=c_ / S, rule=c_ / S, apst=a_ / S)
    r0 = next(iter(runs.values()))
    L = r0["witness_log"]
    per = lambda t: L[t]["bytes"] / L[t]["lines"] if t in L else 0.0          # noqa: E731
    nch = L.get("nonce", dict(lines=0))["lines"]
    ch_b = sum(L[t]["bytes"] for t in ("nonce", "reply", "draw", "missed") if t in L) / max(1, nch)
    hon = [c for r in runs.values() for k, c in r["challenges"].items() if not c.get("cheat") and "history" in c]
    aft = [c["history"]["after_prune"]["bytes"] for c in hon]
    bef = [c["history"]["before_prune"]["bytes"] for c in hon]
    opb = float(np.median([c["transition_bytes"] / c["transition_tokens"] for c in hon if c.get("transition_tokens")]))
    evb = [c["evidence_bytes"] for c in hon if "evidence_bytes" in c]
    evf = [(k, r["evidence_file"]["bytes"]) for k, r in runs.items() if "evidence_file" in r]
    print(f"Bytes: records 32 B per KV slot write (the ledger entry), record contents 80 B (KV digest 32, output-row "
          f"digest 32, header 16); the witness's log lines as it writes them (JSON; "
          f"{', '.join(f'{t} {per(t):.0f} B' for t in ('commit', 'sched', 'nonce', 'reply', 'draw') if t in L)} per "
          f"line in {next(iter(runs))}); chain values 32 B per commit; the commit-update openings per token written "
          f"(median over the honest challenges of {', '.join(runs)}); the evidence of one challenge: the m drawn "
          f"elements' reads (pickled size, median over the same challenges; the openings are their own row). Rates: per workload, steps per second as served bare in vLLM's default "
          f"configuration (pressure, continuous: A, results/vllm_config/board_a, measured rounds "
          f"{', '.join(x['p']['run'] for x in A)}; the 30-minute workloads: the bare default runs "
          f"results/vllm_config/w30_default_r*), median over rounds; token writes per second: the trace's writes of "
          f"the workload over the bare run's seconds; commits per step: measured in the full runs (pressure, "
          f"continuous) or from the trace by the commit-grouping rule of the full runs (k = {K} step"
          f"{'s' if K > 1 else ''} per commit at most; the 30-minute workloads; the rule gives "
          + ", ".join(f"{w} {c['rule']:.3f}" for w, c in cols.items() if w in ("pressure", "continuous")) +
          f" against the measured " + ", ".join(f"{w} {c['cpst']:.3f}" for w, c in cols.items() if w in ("pressure", "continuous"))
          + "; each challenge can add one commit); one challenge per second. GB = 10^9 B.\n")
    if len(cols) == 2:
        print("results/vllm_trace_v1_30min: " + ("its per-step files (trace_*.npz, steps_*.jsonl) are not in this "
              "checkout" if w30t else "not in the rows") + "; its columns are left out.\n")
    print("| Item | Unit size | " + " | ".join(f"{w} ({c['src']}: {c['sps']:.1f} steps/s, {c['tps']:,.0f} tokens/s, "
                                             f"{c['cpst'] * c['sps']:.1f} commits/s)" for w, c in cols.items()) + " |")
    print("|---|---|" + "---|" * len(cols))
    items = [("Records (prover)", "32 B per write", lambda c: 32 * c["tps"] * DAY / 1e9, "GB/day"),
             ("Record contents (prover, for the openings)", "80 B per write", lambda c: 80 * c["tps"] * DAY / 1e9, "GB/day"),
             ("Witness log: commit lines", f"{per('commit'):.0f} B per commit",
              lambda c: per("commit") * c["cpst"] * c["sps"] * DAY / 1e9, "GB/day"),
             ("Witness log: announcement lines", f"{per('sched'):.0f} B per step with writes",
              lambda c: per("sched") * c["apst"] * c["sps"] * DAY / 1e9, "GB/day"),
             ("Witness log: challenge lines", f"{ch_b:.0f} B per challenge", lambda c: ch_b * DAY / 1e9, "GB/day"),
             ("Chain values", "32 B per commit", lambda c: 32 * c["cpst"] * c["sps"] * DAY / 1e6, "MB/day"),
             ("Commit-update openings (sent per challenge)", f"{opb:,.0f} B per token", lambda c: opb * c["tps"] * DAY / 1e9,
              "GB/day"),
             ("Evidence of the drawn elements, if every challenge's is kept", f"{np.median(evb) / 1e6:.2f} MB per challenge",
              lambda c: np.median(evb) * DAY / 1e9, "GB/day")]
    items[2:2] = [("Record headers (request, position, token, slot; what a replay needs)", "16 B per write",
                   lambda c: 16 * c["tps"] * DAY / 1e9, "GB/day"),
                  ("Step boundaries (writes per step, for a replay in the same batches)", "4 B per step",
                   lambda c: 4 * c["sps"] * DAY / 1e9, "GB/day")]
    for name, unit, f, u in items:
        print(f"| {name} | {unit} | " + " | ".join(f"{f(c):,.2f} {u}" for c in cols.values()) + " |")
    kept = [it for it in items if it[0].startswith(("Record headers", "Step boundaries", "Witness log"))]
    print("\nKept indefinitely, under the retention assumption of 2026-12-15 (the metadata a replay needs and the "
          "commitments sent to the witness; the witness's log holds those commitments, the chain values among them): "
          "record headers, step boundaries and the witness's log lines, "
          + ", ".join(f"{w} {sum(f(c) for _, _, f, _ in kept):,.2f} GB/day" for w, c in cols.items())
          + ". The records, their contents and the commit-update openings follow from them by a replay of the "
          "committed inference (deterministic, SPEC 8.4). A challenge's drawn checkpoints do not: they are an output "
          "of the challenge, in its checkpoint buffer ("
          f"{r0['account']['ck_cur_uncovered'] / 1e6:.2f} MB, not challenged), which the next challenge overwrites; "
          "nor do the filler bytes the drawn reads touch, whose keys the prover never has. So the drawn elements' "
          "evidence is built after the draw, while both are at hand, and kept until the challenge is proven or left "
          "unchosen (the row above, per challenge); a draw long after the reply would instead need every challenge's "
          f"checkpoints kept until then ({r0['account']['ck_cur_uncovered'] * DAY / 1e12:.2f} TB/day at one challenge "
          "per second) and a copy of the filler.")
    print(f"\nThe prover's kept history is not per day: it is pruned at every challenge. Over the {len(hon)} honest "
          f"challenges of {', '.join(runs)} (about a workload apart): {min(aft) / 1e6:.1f}–{max(aft) / 1e6:.1f} MB "
          f"after pruning, at most {max(bef) / 1e6:.1f} MB before. At one challenge per second the history between "
          f"two challenges holds about " + ", ".join(f"{w} {c['cpst'] * c['sps']:.0f}" for w, c in cols.items()) +
          " commits." + (" The evidence file for offline verification (one challenge with its openings and the "
          "witness's whole log since genesis, gzip JSON): " + ", ".join(f"{k} {b / 1e6:.2f} MB" for k, b in evf) + "."
          if evf else "") + "\n")
    prev = v1_prev(R)
    if prev:
        ps = list(prev.values())
        Lp = ps[0]["witness_log"]
        hp = [c for r in ps for k, c in r["challenges"].items() if not c.get("cheat") and "history" in c]
        opp = float(np.median([c["transition_bytes"] / c["transition_tokens"] for c in hp if c.get("transition_tokens")]))
        evp = [c["evidence_bytes"] for c in hp if "evidence_bytes" in c]
        print(f"{prev_head(prev, ', ')}: witness log lines "
              + ", ".join(f"{t} {Lp[t]['bytes'] / Lp[t]['lines']:.0f} B" for t in ('commit', 'sched', 'nonce', 'reply', 'draw')
                          if t in Lp) + f" ({next(iter(prev))}); commit-update openings {opp:,.0f} B per token; the drawn "
              f"elements' evidence {np.median(evp) / 1e6:.2f} MB per challenge; over the {len(hp)} honest challenges "
              f"{min(c['history']['after_prune']['bytes'] for c in hp) / 1e6:.1f}–"
              f"{max(c['history']['after_prune']['bytes'] for c in hp) / 1e6:.1f} MB of history after pruning, at most "
              f"{max(c['history']['before_prune']['bytes'] for c in hp) / 1e6:.1f} MB before; the evidence files "
              + ", ".join(f"{k} {r['evidence_file']['bytes'] / 1e6:.2f} MB" for k, r in prev.items() if "evidence_file" in r)
              + ".\n")


def coverage_check(R):
    """Requirement M: the verifier's sampled labels against coverage.py's, from results/coverage_check: the current
    row (2026-12-15/, on the previous and the current full and stall runs) in full, the previous row in one line."""
    p = os.path.join(R, "coverage_check", "2026-12-15", "coverage_check.json")
    prev = os.path.join(R, "coverage_check", "coverage_check.json")
    if not os.path.exists(p):
        p, prev = prev, None
    if not os.path.exists(p):
        return
    d = load(p)
    print("## 18. The verifier's sampled labels against the scheduler's (requirement M, measured and computed)\n")
    print(f"scripts/coverage_check.py on the rows {', '.join(d['sources'])}: {len(d['challenges'])} honest challenges on "
          f"the trace of {d['trace']}, KV pool {d['nslots']:,} slots. Per class: the challenges whose sampled share's "
          f"Wilson 95% interval holds the other computation's share at the same step, and the pooled z over them "
          f"(z = (sum k - sum n p) / sqrt(sum n p (1 - p))). Scheduler: coverage.py's labels from the replayed "
          f"scheduler events; prover: the prover's full count at its last commit, with the slots its announced steps "
          f"are writing moved to active (the verifier's definitions). Headroom is the same definition "
          f"on both sides; active and inactive are not (the verifier's active: the record's request wrote in the "
          f"last commit, or the slot is being written by an announced step; coverage's: a written slot in a block a "
          f"live request holds).\n")
    print("| Workload | Challenges | KV reads | Class | Sampled | Scheduler: inside, pooled z | Prover's full count "
          "(verifier's definitions): inside, pooled z |")
    print("|---|---|---|---|---|---|---|")
    for w, pw in d["pooled"].items():
        rw = [r for r in d["challenges"] if w == "all" or r["workload"] == w]
        for c in ("headroom", "active", "inactive"):
            s, q = pw.get(f"{c}_scheduler"), pw.get(f"{c}_prover")
            print(f"| {w} | {len(rw)} | {sum(r['kv_reads'] for r in rw):,} | {c} | {s['sampled'] if s else '–':,} | "
                  + (f"{s['inside']}/{s['challenges']}, z {s['z']}" if s else "–") + " | "
                  + (f"{q['inside']}/{q['challenges']}, z {q['z']}" if q else "–") + " |")
    a = d["pooled"]["all"]
    dif = [100 * (r["prover"]["active"] - r["scheduler"]["active"]) / d["nslots"] for r in d["challenges"]
           if r["prover"] is not None]
    print(f"\nExact (no sampling): the prover's headroom count equals the scheduler's at "
          f"{a['exact_headroom_equal']} of {a['exact_with_prover']} challenges with a prover count. Active by the "
          f"verifier's definition minus active by coverage's, share of the pool: {min(dif):+.2f} to {max(dif):+.2f} "
          f"points (median {np.median(dif):+.2f}); inactive differs by the opposite amount, and the total credited "
          f"KV (active plus inactive) is the same on both sides wherever headroom is.\n")
    if prev and os.path.exists(prev):
        q = load(prev)
        qa = q["pooled"]["all"]
        print(f"Previous row (results/coverage_check/coverage_check.json; the rows {', '.join(q['sources'])}): "
              f"{len(q['challenges'])} honest challenges; inside, pooled z: "
              + "; ".join(f"{c} scheduler {qa[c + '_scheduler']['inside']}/{qa[c + '_scheduler']['challenges']} "
                          f"(z {qa[c + '_scheduler']['z']}), prover {qa[c + '_prover']['inside']}/"
                          f"{qa[c + '_prover']['challenges']} (z {qa[c + '_prover']['z']})"
                          for c in ("headroom", "active", "inactive"))
              + f"; exact headroom equal at {qa['exact_headroom_equal']} of {qa['exact_with_prover']}.\n")


def age_limit(R):
    """An age limit on inactive residue in HBM (KV and the activation workspace), from results/age_limit: computed by
    scripts/age_limit.py from the recorded vLLM traces."""
    p = os.path.join(R, "age_limit", "age_limit.json")
    if not os.path.exists(p):
        return
    d = load(p)
    PCIE_GBS = 64                     # PCIe 5.0 x16, nominal, per direction (the H100 NVL's host link)
    T30, T5 = "results/vllm_trace_v1_30min", "results/vllm_trace_v1"
    t30, t5 = d["traces"].get(T30), d["traces"].get(T5)
    t0 = t30 or t5
    slot, bs = t0["kv_bytes_per_slot"], t0["header"]["block_size"]
    print("## 19. An age limit on inactive residue in HBM (computed from the recorded vLLM traces)\n")
    print(f"scripts/age_limit.py ({d['seconds_cpu']:.0f} s on a CPU), row results/age_limit/age_limit.json. The rule: "
          f"inactive content older than N engine steps is overwritten with filler; inactive KV may be copied to host "
          f"memory or disk first, so that a later prefix-cache hit is served from there; active KV is not touched. Ages "
          f"count forward passes at step boundaries: a KV block whose last holder was released in step s's events has, "
          f"after step t, been inactive t - s + 1 steps, and a hit in step t on it finds it in HBM iff t - s <= N; "
          f"workspace bytes last written by step s's forward are t - s steps old after step t. N = 0 leaves no inactive "
          f"content at a step boundary. KV: the replay of the scheduler's events (src/vllm_obs/replay.py), blocks of "
          f"{bs} slots of {slot:,} B (KV pool bytes over slots: {t0['kv_pool_bytes']:,} B over "
          f"{t0['header']['blocks'] * bs:,}); hits are the trace's hit binds (whole blocks): on active KV (shared) when "
          f"a request not released in that step holds the block, otherwise on residue. Each workload starts from an "
          f"empty pool; the scheduler's allocations and hits are as recorded. Rates: per step; per second over the "
          f"trace's own time; and at the bare step rate of vLLM's default configuration (section 17's, from "
          f"results/vllm_config/w30_default_r*: "
          + ", ".join(f"{w} {x['bare_steps_per_s']:.2f}" for w, x in (t30 or {}).get("workloads", {}).items())
          + " steps/s), which applies the trace's bytes per step (the bare runs take their own number of steps). GB = "
          "10^9 B, MB = 10^6 B.\n")

    def kvrow(w, x, N):
        k, l = x["kv"], x["kv"]["limits"][N]
        S, ht = k["steps"], k["hits"]["tokens"]
        sec, sps = x["trace_seconds"], x["bare_steps_per_s"]
        rate = lambda v: (v / sec / 1e9, v / S * sps / 1e9)            # noqa: E731
        r = l["residue_share"]
        old = (f"{l['oldest_since_inactive_unheld']['max']:,.0f} / {l['oldest_since_inactive_held']['max']:,.0f} | "
               f"{l['oldest_since_written']['max']:,.0f}")
        res = f"{100 * r['median']:.2f} ({100 * r['min']:.2f}–{100 * r['max']:.2f})"
        if N == "none":
            return (f"| {w} | none | 0 | 0% | 0% | – | – | – | – | {res} | {old} |")
        e = l["expired_hit_tokens"]
        sc, of, rl = l["scrub_slots"] * slot, l["offload_slots"] * slot, l["reload_blocks"] * bs * slot
        return (f"| {w} | {N} | {e:,} | {100 * e / ht if ht else 0:.2f}% | {100 * e / x['prompt_tokens']:.2f}% | "
                f"{sc / S / 1e6:,.2f} | {rate(sc)[0]:.3f} / {rate(sc)[1]:.3f} | {rate(of)[1]:.3f} | {rate(rl)[1]:.3f} | "
                f"{res} | {old} |")

    def wsrow(w, x, N):
        ws = x["workspace"]["act_peak"]
        l, S = ws["limits"][N], ws["steps"]
        o, r = l["older_bytes"], l["remaining_bytes"]
        sc = l["scrub_bytes"]
        return (f"| {w} | {N} | {o['median'] / 1e9:.3f} ({o['min'] / 1e9:.3f}–{o['max'] / 1e9:.3f}) | "
                f"{r['median'] / 1e9:.3f} ({r['min'] / 1e9:.3f}–{r['max'] / 1e9:.3f}) | {sc / S / 1e6:,.2f} | "
                f"{sc / x['trace_seconds'] / 1e9:.3f} / {sc / S * x['bare_steps_per_s'] / 1e9:.3f} |")

    if t30:
        print("### KV (30-minute workloads, results/vllm_trace_v1_30min)\n")
        print("Hits on residue older than N would be served from host or disk (offload) or recomputed (no offload). "
              "Scrub: bytes overwritten with filler (written slots of blocks no request bound again before their age "
              "passed N); if the filler is copied from a host copy, the same rate is needed host to device. Offload: "
              "those bytes copied to host first, less content already there (reloaded and not written since). Reload: "
              "the blocks of hits on expired residue, host to device. Residue: written slots outside active KV, after "
              "the boundary's scrub, share of the KV pool's slots, per step. Oldest inactive content: the largest age "
              "over the trace, in unheld blocks and in the stale tail of a held block (slots of an earlier owner its "
              "new holder has not overwritten, which the rule as stated does not scrub; a stale tail keeps its age "
              "when the block is released again, so an unheld block can hold content older than N), and its age "
              "since it was written. A resumed request's hits cover its generated tokens too, so their share of the "
              "prompt tokens is a ratio, not a part.\n")
        print("| Workload | N (steps) | Hit tokens from host | of hit tokens | of prompt tokens | Scrub MB/step | Scrub "
              "GB/s, trace / bare | Offload GB/s, bare | Reload GB/s, bare | Residue % of KV pool, median (range) | "
              "Oldest inactive, steps since inactive (max): unheld / held | Oldest inactive, steps since written (max) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for w, x in t30["workloads"].items():
            for N in [str(n) for n in d["limits_steps"]] + ["none"]:
                print(kvrow(w, x, N))
        print()
        for w, x in t30["workloads"].items():
            k, h = x["kv"], x["kv"]["hits"]
            q, o = h["residue_age_quantiles"], x["kv"]["active_write_age"]["at_max"]
            sc0 = k["limits"]["0"]["scrub_slots"] * slot / k["steps"] * x["bare_steps_per_s"] / 1e9
            print(f"- {w}: {x['requests']:,} requests, {x['preemptions']} preemptions, {k['steps']:,} steps; "
                  f"{h['tokens']:,} prefix-hit tokens ({h['blocks']:,} blocks), {h['shared_tokens']:,} on blocks a live "
                  f"request held (active) and {h['residue_tokens']:,} on residue, {h['residue_resumed_tokens']:,} of "
                  f"these by requests resumed after preemption (vLLM's step rows count "
                  f"{k['prefix_hit_tokens_step_rows']:,}: new requests' hits only); residue age at the hit: median "
                  + (f"{q['50']:.0f}, 90th percentile {q['90']:.0f}, 99th {q['99']:.0f}, max {h['residue_age_max']} steps"
                     if q else "–") + f"; {h['co_hit_blocks']} residue blocks hit by two requests in one step. "
                  f"Request lifetimes (first bind to last release, preemptions included): median "
                  f"{k['lifetimes']['median']:,.0f}, 99th percentile {k['lifetimes']['p99']:,.0f}, max "
                  f"{k['lifetimes']['max']:,} steps; the oldest active content was written up to "
                  f"{k['active_write_age']['max']:,} steps earlier (median over steps "
                  f"{k['active_write_age']['median']:,.0f}; at its oldest, step {o['step']:,}: {o['slots']:,} slots in "
                  f"{o['blocks']} blocks, positions {o['positions'][0]:,}–{o['positions'][1]:,} of {o['writers']} "
                  f"request(s) that wrote them in step {o['written_in_step']:,}, "
                  f"{'still live' if o['writer_live'] else 'released since'}, held by {o['holders']} live "
                  f"request(s)). Scrub at N = 0 and the bare rate: {sc0:.3f} GB/s, "
                  f"{100 * sc0 / PCIE_GBS:.2f}% of PCIe 5.0 x16's nominal {PCIE_GBS} GB/s per direction, "
                  f"{100 * sc0 / (PEAK_TBS * 1e3):.3f}% of {PEAK_TBS} TB/s of HBM.")
        print()
        print("### Activation workspace (30-minute workloads)\n")
        W = t30["workspace_bytes"]
        print(f"Footprint model: the workspace is vLLM's profiled peak activation ({W:,} B, {W / 1e9:.3f} GB); step "
              f"t's forward writes its first act_peak bytes (the step row's measured act_peak: bytes its forward "
              f"allocated outside the CUDA graph pool), a prefix; bytes beyond it hold the activations of the last step "
              f"whose footprint reached them, residue whose age is the steps since that step. Limits of the model: "
              f"PyTorch's caching allocator does not place a step's tensors as one prefix, so which bytes hold which "
              f"step's activations differs on the GPU; FULL CUDA graphs keep decode activations in the graph pool, "
              f"which act_peak does not see and this does not age. Bytes no traced step wrote are not counted (vLLM's "
              f"profiling run fills the workspace at startup: one scrub of it before serving). Residue older than N: "
              f"in the recorded state (what the limit would turn into filler); left: with the limit. GB per step "
              f"boundary, median (range).\n")
        print("| Workload | N (steps) | Residue older than N, GB | Residue left, GB | Scrub MB/step | Scrub GB/s, trace / "
              "bare |")
        print("|---|---|---|---|---|---|")
        for w, x in t30["workloads"].items():
            for N in [str(n) for n in d["limits_steps"]]:
                print(wsrow(w, x, N))
        print()
        for w, x in t30["workloads"].items():
            a, dc = x["workspace"]["act_peak"], x["workspace"]["declared"]
            r = a["residue_bytes"]
            print(f"- {w}, no limit: residue {r['median'] / 1e9:.3f} GB median ({r['min'] / 1e9:.3f}–"
                  f"{r['max'] / 1e9:.3f}); the oldest residue {a['oldest_no_limit']['max']:,} steps old at most (median "
                  f"over steps {a['oldest_no_limit']['median']:,.0f}). With the declared activation as footprint "
                  f"(coverage.declared_activation): residue {dc['residue_bytes']['median'] / 1e9:.3f} GB median, scrub "
                  + ", ".join(f"N = {N} {dc['limits'][N]['scrub_bytes'] / dc['steps'] / 1e6:,.2f} MB/step"
                              for N in ("0", "1024")) + f"; oldest {dc['oldest_no_limit']['max']:,} steps.")
        print()
    if t5:
        print("### The five study workloads (results/vllm_trace_v1; shorter than most limits)\n")
        print("| Workload | Steps | Hit tokens: on active / on residue | Hit tokens from host at N = 0 / 64 / 256 | KV scrub "
              "MB/step at N = 0 / 64 / 1024 | KV residue % of pool, median, no limit | Request lifetime max (steps) | "
              "Oldest active content, steps since written | Workspace scrub MB/step at N = 0 / 64 / 1024 | Oldest "
              "workspace residue, no limit (steps) |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for w, x in t5["workloads"].items():
            k, h, a = x["kv"], x["kv"]["hits"], x["workspace"]["act_peak"]
            L, S = k["limits"], k["steps"]
            print(f"| {w} | {S:,} | {h['shared_tokens']:,} / {h['residue_tokens']:,} | "
                  + " / ".join(f"{L[N]['expired_hit_tokens']:,}" for N in ("0", "64", "256")) + " | "
                  + " / ".join(f"{L[N]['scrub_slots'] * slot / S / 1e6:,.2f}" for N in ("0", "64", "1024")) + " | "
                  f"{100 * L['none']['residue_share']['median']:.2f} | {k['lifetimes']['max']:,} | "
                  f"{k['active_write_age']['max']:,} | "
                  + " / ".join(f"{a['limits'][N]['scrub_bytes'] / S / 1e6:,.2f}" for N in ("0", "64", "1024")) + " | "
                  f"{a['oldest_no_limit']['max']:,} |")
        print()


def units(R):
    """An age limit on emulated busy prefill and decode units, from results/age_limit/age_limit_units.json: computed
    by scripts/age_limit.py from the tracing runs of scripts/vllm_trace_v1.py --unit."""
    p = os.path.join(R, "age_limit", "age_limit_units.json")
    if not os.path.exists(p):
        return
    d = load(p)
    PCIE_GBS = 64                     # PCIe 5.0 x16, nominal, per direction (the H100 NVL's host link)
    trs = [(tr["workloads"][w]["steps"]["unit"], w, tr, tr["workloads"][w]) for tr in d["traces"].values()
           for w in tr["workloads"]]
    t0 = trs[0][2]
    slot, bs = t0["kv_bytes_per_slot"], t0["header"]["block_size"]
    print("## 20. An age limit on busy prefill and decode units (emulation on one GPU each; computed from tracing runs)\n")
    print(f"scripts/age_limit.py ({d['seconds_cpu']:.0f} s on a CPU) over the tracing runs of scripts/vllm_trace_v1.py "
          f"--unit prefill and --unit decode ({', '.join(d['traces'])}), row results/age_limit/age_limit_units.json. "
          f"Emulation: each unit is one vLLM engine in the tracing configuration (section 18's) on one H100 NVL, with "
          f"the 30-minute workloads' requests all queued at time 0, so that the unit stays busy until the queue drains. "
          f"Prefill unit: each prompt with one output token; its blocks are released when the request finishes (no "
          f"hold for a transfer). Decode unit: each request's prompt KV, but its last token, injected by vLLM's "
          f"DecodeBenchConnector (random values) in the request's first step, as if transferred; then the listed "
          f"output tokens; a preempted request recomputes its prompt on the decode unit. The KV pool is the same "
          f"{t0['header']['blocks']:,} blocks of {bs} slots of {slot:,} B as in sections 18-19. Rule and ages as in "
          f"section 19. Rates: over the steps' engine time less the tracer's own time in each step (an estimate of an "
          f"untraced run in the tracing configuration; no bare run of these units). GB = 10^9 B.\n")
    print("| Unit | Workload | Requests | Steps | Step time, ms, median | Forward KV written, GB/s | Injected KV, GB/s | "
          "Free blocks at schedule, median (min) | Allocations per step, median (max) | Freed blocks bound again after, "
          "steps: median / 90th / 99th percentile | Freed blocks never bound again |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for u, w, tr, x in trs:
        st, k = x["steps"], x["kv"]
        sec = st["seconds_less_tracer"]
        v, q = k["vacancies"], k["vacancies"]["steps_to_bind_quantiles"]
        print(f"| {u} | {w} | {x['requests']:,} | {k['steps']:,} | {st['step_ms']['median']:.1f} | "
              f"{st['forward_written_slots'] * slot / sec / 1e9:.3f} | {st['injected_slots'] * slot / sec / 1e9:.3f} | "
              f"{st['free_blocks_at_schedule']['median']:,.0f} ({st['free_blocks_at_schedule']['min']:,.0f}) | "
              f"{st['fresh_binds_per_step']['median']:,.0f} ({st['fresh_binds_per_step']['max']:,.0f}) | "
              f"{q['50']:.0f} / {q['90']:.0f} / {q['99']:.0f} | {v['open_at_end']:,} of "
              f"{v['ended_by_bind'] + v['open_at_end']:,} |")
    print()
    print("Per age limit N. Scrub: bytes overwritten with filler; copied from a host copy of the filler, the same rate "
          "is needed host to device. Hit tokens from host: prefix hits on residue older than N (served from host if "
          "the block was copied there first, else recomputed). Reload: those blocks, host to device. Offload: the "
          "scrubbed bytes copied to host first (less content already there), device to host. Residue: written slots "
          "outside active KV after the boundary's scrub, share of the pool's slots, median over steps. Bound within "
          "N: share of freed blocks that a request binds again within N steps (no scrub needed).\n")
    print("| Unit | Workload | N (steps) | Scrub GB/s | of PCIe 5.0 x16 nominal | Hit tokens from host, of hit tokens | "
          "Reload GB/s | Offload GB/s | Residue % of pool, median | Bound within N |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for u, w, tr, x in trs:
        k = x["kv"]
        sec, ht = x["steps"]["seconds_less_tracer"], k["hits"]["tokens"]
        for N in [str(n) for n in d["limits_steps"]] + ["none"]:
            l = k["limits"][N]
            res = f"{100 * l['residue_share']['median']:.2f}"
            if N == "none":
                print(f"| {u} | {w} | none | – | – | 0 | – | – | {res} | – |")
                continue
            sc, of, rl = (l["scrub_slots"] * slot / sec / 1e9, l["offload_slots"] * slot / sec / 1e9,
                          l["reload_blocks"] * bs * slot / sec / 1e9)
            e = l["expired_hit_tokens"]
            print(f"| {u} | {w} | {N} | {sc:.3f} | {100 * sc / PCIE_GBS:.2f}% | {e:,} ({100 * e / ht if ht else 0:.1f}%) "
                  f"| {rl:.3f} | {of:.3f} | {res} | {100 * k['vacancies']['bound_within'][N]:.1f}% |")
    print()
    for u, w, tr, x in trs:
        k, h = x["kv"], x["kv"]["hits"]
        print(f"- {u}, {w}: {x['preemptions']} preemptions; {h['tokens']:,} prefix-hit tokens, {h['shared_tokens']:,} on "
              f"active KV (a live holder, or a block another request fills in the same step) and "
              f"{h['residue_tokens']:,} on residue ({h['residue_resumed_tokens']:,} of these by resumed requests)"
              + (f"; injected: {k['injected']['tokens']:,} tokens of {k['injected']['requests']:,} requests"
                 if k.get("injected", {}).get("requests") else "") + ".")
    print("\nA prefill unit's transfer hold of h steps (blocks released h steps after the request finishes, once the "
          "decode unit has read them) shifts every vacancy by h steps: its row for N + h applies, as long as the free "
          "list holds more than h steps of allocations (free blocks at schedule over allocations per step, table "
          "above), so that the held blocks would not have been allocated anyway.\n")



def tails(R):
    """Stale tails under the age limit, from results/tail_resets/tail_resets.json: computed by scripts/tail_resets.py
    from the unit traces of section 20, with the rule of src/agelimit.py as the replay runs of section 21 apply it."""
    f = os.path.join(R, "tail_resets", "tail_resets.json")
    if not os.path.exists(f):
        return
    d = load(f)
    print("### Stale tails (computed from the unit traces)\n")
    print("scripts/tail_resets.py runs the age rule (src/agelimit.py, as in section 21's runs) over each unit's trace and "
          "classes every slot it resets: in a block a live request holds (a stale tail: slots past the positions the "
          "holder has written) or in a free block. Padding at the bind, an alternative rule: for each block bound "
          "without a prefix hit, the slots that hold an earlier holder's KV and that the step does not write. Runs: "
          "maximal ranges of consecutive slots, each one contiguous write per layer. GB at the traced "
          f"{d['units'][0]['slot_bytes']:,} B per slot (BF16 KV; FP8 halves it), GB/s over the traced engine time "
          "(section 20). Total: the rule's resets, equal to section 21's.\n")
    print("| Unit | Workload | kv_age | Steps | Resets, slots: total (tail) | Tail share | Tail: steps with any; slots, "
          "runs per such step, max | Padding at the bind: slots | Padding, GB (GB/s) | Padding: steps with any; slots, "
          "runs per such step, median (max) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for u in d["units"]:
        t, ps, sec = u["totals"], u["per_step"], u["seconds_less_tracer"]
        assert t["policy_reset_slots"] == u["replay_v1_reset_slots"]
        gb = t["pad_slots"] * u["slot_bytes"] / 1e9
        share = t["tail_slots"] / t["policy_reset_slots"] if t["policy_reset_slots"] else 0.0
        tail = (f"{ps['tail_slots']['n']:,}; {ps['tail_slots']['max']:,.0f}, {ps['tail_runs']['max']:,.0f}"
                if ps["tail_slots"]["n"] else "0; –")
        pad = (f"{ps['pad_slots']['n']:,}; {ps['pad_slots']['median']:,.0f} ({ps['pad_slots']['max']:,.0f}), "
               f"{ps['pad_runs']['median']:,.0f} ({ps['pad_runs']['max']:,.0f})" if ps["pad_slots"]["n"] else "0; –")
        print(f"| {u['unit']} | {u['workload']} | {u['kv_age']} | {t['steps']:,} | {t['policy_reset_slots']:,} "
              f"({t['tail_slots']:,}) | {share:.2%} | {tail} | {t['pad_slots']:,} | {gb:,.1f} ({gb / sec:.3f}) | {pad} |")
    print()

STANDIN = ("kv_standin", "inflight", "workspace_standin")       # the stand-in inference's share of a challenge
PROTO = ("replay_set", "clean", "records", "closure", "digests", "challenge")


def replay(R):
    """The revised protocol (SPEC.md, age limit and replay) on the unit traces, from results/replay_v1: the prover and
    the verifier of scripts/run_replay.py, each on one H100 NVL, with stand-ins for the model."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(R, "replay_v1", "*", "prove.json"))):
        d = os.path.dirname(f)
        v = os.path.join(d, "verify.json")
        runs[os.path.basename(d)] = (load(f), load(v) if os.path.exists(v) else None)
    if not runs:
        return
    print("## 21. The revised protocol on the busy units (emulation with stand-ins for the model; measured)\n")
    print("scripts/run_replay.py over the unit traces of section 20, rows results/replay_v1/UNIT_WORKLOAD (run by "
          "scripts/run_replay_unit.sh). Prover: the challenged image of the trace's pool (KV, ledger, digest array, "
          "workspace, pad) on one H100 NVL, every step of the trace replayed with stand-in KV and a stand-in forward; "
          "before each step, the age-limit resets and restores of the rule (prefill kv_age 0, decode 256; workspace "
          "age 0), from host copies of the filler; injected prompt KV (decode unit) committed as the step's first "
          "rows; the witness as a separate process, timed challenges at a Poisson rate of 1 Hz, no draw. Verifier: "
          "the same image on one H100 NVL; one pass over the commitments (policy, announcements, ledger, chain), "
          "then for each verified challenge the image rebuilt from the kept metadata (replay set only) and the "
          "challenge rerun. Stand-in inference: the KV and output rows a model would have computed, generated from "
          "the simulation key, and the stand-in forwards; the protocol's own work is listed apart. Seconds per "
          "challenge: median (max) over the verified challenges.\n")
    print("GB/s: over the traced engine time of the unit's workload (section 20), as vLLM would have to sustain them. "
          "Age-limit GPU work (CUDA events on the forward's stream): before the forward, the KV resets from the host copy "
          "of the filler, the restores and the injected rows (restores and injected rows written by the stand-in, "
          "not copied); at the commit, the ledger and digest-array entries and the workspace scrub. "
          "Witness response: nonce to reply on the prover's clock; a challenge that arrives while the prover finishes "
          "a step that already had one waits for that step to end (the harness parks a forward once): queued, more than "
          "5 ms from arrival to start.\n")
    units_p = os.path.join(R, "age_limit", "age_limit_units.json")
    traced = {}
    if os.path.exists(units_p):
        for tr_, x in load(units_p)["traces"].items():
            for w_, y in x["workloads"].items():
                traced[(tr_, w_)] = y["steps"]["seconds_less_tracer"]
    print("| Unit | Workload | kv_age | Steps | Challenges (verified) | Verdict | Resets, GB (GB/s) | Restores, GB | "
          "Injected rows | Prover host ms per step: policy, commit (median) | Witness response ms, median (p99); queued "
          "| Kept metadata, KB per step: all (records; reset and restore lists) | Kept metadata, GB per day at the traced "
          "rate | Age-limit GPU ms per step: before the forward; at the commit (share of the traced engine time) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, (p, v) in runs.items():
        sc, ps = p["scrub"], p["per_step"]
        run_s = traced.get((p["trace"], p["workload"]), float("nan"))
        cs = p["challenges"]
        queued = sum(1 for c in cs if c["where"] == "between steps"
                     and c["prover_ns"]["start"] - c["prover_ns"]["received"] > 5e6)
        nv = len(v["challenges"]) if v else 0
        verdict = ("accepted" if v["accepted"] else "REJECTED") if v else "not verified"
        print(f"| {p['unit']} | {p['workload']} | {p['replay']['kv_age']} | {p['steps']:,} | {len(p['challenges'])} "
              f"({nv}) | {verdict} | {sc['kv_bytes'] / 1e9:,.1f} ({sc['kv_bytes'] / 1e9 / run_s:.2f}) | "
              f"{sc['restore_bytes'] / 1e9:,.2f} | {sc['inject_slots']:,} | {ps['policy_ms']['median']:.2f}, "
              f"{ps['commit_ms']['median']:.2f} | {p['witness_response_ms']['median']:.1f} "
              f"({p['witness_response_ms']['p99']:.0f}); {queued} | {p['kept_bytes_total'] / p['steps'] / 1e3:,.1f} "
              f"({p['kept_bytes']['recs'] / p['steps'] / 1e3:,.1f}; "
              f"{sum(p['kept_bytes'][k] for k in ('resets', 'restores')) / p['steps'] / 1e3:,.1f}) | "
              f"{p['kept_bytes_total'] / run_s * 86400 / 1e9:,.1f} | {sc['kv_ms'] / p['steps']:.2f}; "
              f"{(sc['led_ms'] + sc['ws_ms']) / p['steps']:.2f} "
              f"({100 * (sc['kv_ms'] + sc['led_ms'] + sc['ws_ms']) / 1e3 / run_s:.2f}%) |")
    print()
    print("| Unit | Workload | Verifier pass over the commitments, s | Window, steps, median (max) | Replay set, "
          "requests, median | Replayed rows, median | Protocol work per challenge, s | Stand-in inference per challenge, "
          "s | Verifier total, s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, (p, v) in runs.items():
        if not v:
            continue
        cs = v["challenges"]
        pr = [sum(c["seconds"][k] for k in PROTO) for c in cs]
        si = [sum(c["seconds"][k] for k in STANDIN) for c in cs]
        win = [c["window"] for c in cs]
        print(f"| {p['unit']} | {p['workload']} | {sum(v['pass_s'].values()):.1f} | {np.median(win):,.0f} "
              f"({max(win):,}) | {np.median([c['replay_set'] for c in cs]):.0f} | "
              f"{np.median([c['replay_rows'] for c in cs]):,.0f} | {np.median(pr):.3f} ({max(pr):.3f}) | "
              f"{np.median(si):.3f} ({max(si):.3f}) | {v['seconds']:,.0f} |")
    print()
    tests = {}
    for f in sorted(glob.glob(os.path.join(R, "replay_v1", "tests", "*", "prove.json"))):
        d = os.path.dirname(f)
        v = os.path.join(d, "verify.json")
        tests[os.path.basename(d)] = (load(f), load(v) if os.path.exists(v) else None)
    if tests:
        print("Short runs (results/replay_v1/tests; witness at 5 Hz, or 20 Hz for the cheats; every challenge "
              "verified). A cheat changes the prover at one step; the verdict is the verifier's first rejection.\n")
        print("| Run | Unit | kv_age | Steps | Cheat | Challenges | First challenge during or after the cheated step | "
              "Verdict |")
        print("|---|---|---|---|---|---|---|---|")
        for name, (p, v) in tests.items():
            ch = p.get("cheat")
            what = "none" if not ch else f"{ch['name']} at step {ch['step']}"
            first = "–"
            if ch:
                after = sorted((c["cid"] for c in p["challenges"] if c["t"] >= ch["t"]
                                or (c["t"] == ch["t"] - 1 and c.get("gate") is not None)))
                first = str(after[0]) if after else "none"
            verdict = ("accepted" if v["accepted"] else "rejected: " + v.get("reason", "")) if v else "not verified"
            print(f"| {name} | {p['unit']} | {p['replay']['kv_age']} | {p['steps']:,} | {what} | "
                  f"{len(p['challenges'])} | {first} | {verdict} |")
        print()
    replay_account(R, runs, tests)


def account_on_record(pub, name):
    """account.check_public on a public record with profile name, without torch (check_public imports verify): the
    layout must show the profile's configuration, and the remainder must be within the profile's limit."""
    pr = account.PROFILES[name]
    cfg = pr["config"]
    act = [r for r in pub["regions"] if r["kind"] == "act"]
    shown = dict(nblocks=pub["nslots"] // 16, weights=bool(pub["wnames"]), C=pub["C"], ws_chain=bool(pub["ws_chain"]),
                 meta_chain="led" in [r["kind"] for r in pub["regions"]])
    same = shown == {k: cfg[k] for k in shown} and (not act or act[0]["pages"] == -(-cfg["workspace"] // account.PAGE))
    exp = account.expected_remainder(pr["nvml_reserve"], pr["context_floor"], pr["declared"], pr["margin"], G=pub["G"],
                                     rounding=pr.get("rounding", "worst"))
    return same, account.check_account(account.GPU_MEMORY[cfg["gpu"]], account.challenged_bytes(pub), exp,
                                       pr["tolerance"])


def replay_account(R, runs, tests):
    """The account check for the revision's runs: device memory of the replay prover measured at setup (rows
    results/replay_v1/setup), and the check on every replay record against the profile measured for its
    configuration (the records of the full and short runs declare none)."""
    setup = {}
    for f in sorted(glob.glob(os.path.join(R, "replay_v1", "setup", "*", "prove.json"))):
        setup[os.path.basename(os.path.dirname(f))] = load(f)
    if not setup:
        return
    M_ = 2 ** 20
    names = {p["account_profile"] for p in setup.values()}
    print("**How the memory adds up (the account check, SPEC 9).** scripts/run_replay.py prove --setup-only, rows "
          "results/replay_v1/setup/UNIT_board_X: the replay prover's image on one H100 NVL, stopped after setup. The "
          "board's NVML total = the challenged pages + the remainder; the remainder's parts measured at the image's "
          "setup end and once the prover is ready to serve (after pinning its host copies of the filler). MiB.\n")
    print("| Unit, board | At | NVML total | Challenged (pad) | Remainder | NVML reserve | CUDA context and libraries | "
          "PyTorch outside the layout (allocator slack) | Free | Profile the run selected | Account check |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, p in setup.items():
        for at, m in p["memory"].items():
            ck = p["account_check"]
            print(f"| {name.replace('_board_', ', board ')} | {m['tag']} | {m['nvml_total'] / M_:,.1f} | "
                  f"{m['covered'] / M_:,.1f} ({m['pad'] / M_:,.1f}) | {m['remainder'] / M_:,.1f} | "
                  f"{m['nvml_reserve'] / M_:,.1f} | {m['context'] / M_:,.1f} | {m['torch_outside_layout'] / M_:,.1f} "
                  f"({m['allocator_slack'] / M_:,.1f}) | {m['free'] / M_:,.1f} | {p['account_profile']} | "
                  f"{('pass, room ' + format(ck['slack'] / M_, ',.1f')) if ck and ck['ok'] else ck} |")
    print()
    for nm in sorted(names):
        pr = account.PROFILES[nm]
        exp = account.expected_remainder(pr["nvml_reserve"], pr["context_floor"], pr["declared"], pr["margin"],
                                         G=16, rounding=pr.get("rounding", "worst"))
        print(f"Profile {nm} (src/account.py), expected remainder: NVML reserve {exp['nvml_reserve'] / M_:,.1f} + "
              f"CUDA context floor {exp['context_floor'] / M_:,.1f} + declared PyTorch buffers {exp['declared'] / M_:,.1f} "
              f"+ margin {exp['margin'] / M_:,.1f} + pad rounding (worst case) {exp['pad_rounding'] / M_:,.1f} = "
              f"{exp['total'] / M_:,.1f}, limit {(exp['total'] + pr['tolerance']) / M_:,.1f} with the tolerance.\n")
    if len(names) != 1:
        return
    nm = names.pop()
    print(f"The account check on the records of the full and short runs (their public_record.json; they declare no "
          f"profile, so it is checked against {nm}, the one the setup rows selected for the same configuration):\n")
    print("| Record | Declared profile | Layout shows the profile's configuration | Challenged | Remainder | Limit | "
          "Account check |")
    print("|---|---|---|---|---|---|---|")
    for grp, rs in (("", runs), ("tests/", tests)):
        for name in rs:
            pub = load(os.path.join(R, "replay_v1", grp + name, "public_record.json"))["public"]
            same, ck = account_on_record(pub, nm)
            print(f"| {grp}{name} | {pub.get('account_profile')} | {'yes' if same else 'NO'} | "
                  f"{ck['challenged'] / M_:,.1f} | {ck['remainder'] / M_:,.1f} | {ck['limit'] / M_:,.1f} | "
                  f"{'pass' if ck['ok'] else 'FAIL'}, {'room' if ck['ok'] else 'over by'} {abs(ck['slack']) / M_:,.1f} |")
    print()


def replay_cost(R):
    """What the replay would cost on the real model: computed on a CPU from the unit traces (scripts/replay_cost.py,
    results/age_limit/replay_cost_units.json)."""
    p = os.path.join(R, "age_limit", "replay_cost_units.json")
    if not os.path.exists(p):
        return
    d = load(p)
    print("## 22. Replay on the real model (estimated from the unit traces; computed on a CPU)\n")
    print("scripts/replay_cost.py, row results/age_limit/replay_cost_units.json: the rule of section 21 over every "
          "step of each unit trace, with a challenge once a second of the tracing run's clock (between steps). Per "
          "challenge: the replay set and the tokens its requests wrote up to then (prompt, injected or not, and "
          "generated tokens), recomputed as a prefill of each request; with prefix reuse, a shared prefix computed "
          "once (as vLLM's prefix cache did). Estimated seconds: those tokens over the prefill unit's own rate in its "
          "trace (tokens written over engine time less the tracer's time, section 20), as one GPU of the same model "
          "would prefill them (an estimate: longer contexts cost more per token than the trace's average). Content "
          "KV: the slots that hold written content at the challenge. Median (max) over the challenges.\n")
    print("| Unit | Workload | kv_age | Challenges | Replay set, requests | Window, steps | Content KV, GB | Tokens to "
          "recompute | Tokens per content slot | Estimated s | With prefix reuse: tokens | Tokens per content slot | "
          "Estimated s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in d["rows"]:
        print(f"| {r['unit']} | {r['workload']} | {r['kv_age']} | {r['challenges']:,} | "
              f"{r['requests']['median']:.0f} ({r['requests']['max']:.0f}) | {r['window']['median']:,.0f} "
              f"({r['window']['max']:,.0f}) | {r['content_kv_gb']['median']:.1f} | {r['tokens']['median']:,.0f} "
              f"({r['tokens']['max']:,.0f}) | {r['tokens_over_content']['median']:.2f} | "
              f"{r['replay_seconds_est']['median']:.1f} ({r['replay_seconds_est']['max']:.1f}) | "
              f"{r['tokens_reuse']['median']:,.0f} ({r['tokens_reuse']['max']:,.0f}) | "
              f"{r['reuse_over_content']['median']:.2f} | "
              f"{r['replay_reuse_seconds_est']['median']:.1f} ({r['replay_reuse_seconds_est']['max']:.1f}) |")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    R = ap.parse_args().results
    for f in (provenance, survey, image, ctx, online, challenges, honest, cheats, offline, pause, relocate, sanitizer, detection,
              engine_config, stall, offline_file, remainder, storage, coverage_check, age_limit, units, tails, replay,
              replay_cost):
        f(R)


if __name__ == "__main__":
    main()
