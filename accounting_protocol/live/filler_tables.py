"""Tables of the filler comparison (host copy against bf512 from a seed) and of the account check, from the rows in
results/live/integrate, on a CPU. Run from the study directory: python live/filler_tables.py"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

import remainder

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "live" / "integrate"
UNITS = ("prefill", "decode")
PATHS = ("host", "bf512")
MiB, GiB = 1 << 20, 1 << 30
GROUPS = {"at gate 1000": lambda p, g: (p == 1) & (g == 1000), "at later gates": lambda p, g: (p == 1) & (g > 1000),
          "no step in flight": lambda p, g: p == 0, "forward finished (gate -1)": lambda p, g: (p == 1) & (g == -1)}
STAGES = (("witness", "nonce to reply (witness)"), ("enqueued", "wait for the forward's enqueue"),
          ("gate_wait", "wait for a gate"), ("answer", "answer (challenge, root, copy)"), ("lock", "state lock"),
          ("before", "before the listener"), ("send", "send"))


def span(xs, f="{:.2f}"):
    xs = list(xs)
    return (f + " [" + f + "-" + f + "]").format(median(xs), min(xs), max(xs)) if len(xs) > 1 else f.format(xs[0])


def q4(x, f="{:.2f}"):
    x = np.asarray(x, float)
    return " / ".join(f.format(v) for v in (np.median(x), np.percentile(x, 90), np.percentile(x, 99), x.max()))


def load(folder):
    runs = {}
    for f in sorted(folder.glob("*.json")):
        if f.name.endswith(".detail.json"):
            continue
        row = json.loads(f.read_text())
        detail = json.loads(f.with_suffix(".detail.json").read_text())
        assert detail["receipt"] == row["protocol"]["receipt"]
        r, path = f.stem.split("-")
        assert row["filler"] == path and row["mode"] == "live" and not row["quick"] and not row["check"]
        runs[int(r), path] = (row, detail)
    return runs


def rows_table(groups):
    print("### 0. Rows")
    for name, runs in groups.items():
        for (r, path), (row, _) in sorted(runs.items()):
            m = row["meta"]
            diffs = [f for f, h in m["script_sha256"].items()
                     if not (ROOT / f).is_file() or hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
            print(f"- {name} round {r} {path}: job {m['job_id']}, {m.get('board')}, {m['gpu']}, cap "
                  f"{m['power_cap_w']:.0f} W, driver {m['driver']}, vLLM {m['vllm']}, torch {m['torch']}, command "
                  f"`{m['command']}`; changed since: {diffs or 'none'}")


def calm(row, detail):
    """Wall time less the stalls: the excess of commit intervals over 3 s above the run's median interval."""
    x = np.asarray(detail["steps"]["interval_ns"], float)
    return row["work"]["seconds"] - (x[x > 3e9] - np.median(x)).sum() / 1e9


def fillers(unit, runs):
    rounds = sorted({r for r, _ in runs})
    work = runs[rounds[0], "host"][0]["work"]
    for (r, path), (row, _) in runs.items():
        for k in ("inputs_digest", "requests", "forward_tokens", "injected_tokens", "generated_tokens", "steps"):
            assert row["work"][k] == work[k], (unit, r, path, k)
    print(f"\n### {unit} unit: {work['requests']} requests, {work['steps']} steps, {work['forward_tokens']:,} forward "
          f"tokens, {work['injected_tokens']:,} incoming; challenge rate "
          f"{runs[rounds[0], 'host'][0]['protocol']['rate_hz']:g} per second; rounds {rounds} (order in each round "
          + ", ".join(" then ".join(sorted((p for p in PATHS if (r, p) in runs),
                                          key=lambda p: runs[r, p][0]["start_utc_ns"])) for r in rounds) + ")")
    ratios = [100 * (runs[r, "bf512"][0]["work"]["seconds"] / runs[r, "host"][0]["work"]["seconds"] - 1)
              for r in rounds]
    print(f"Wall time, bf512 against host in the same round: {', '.join(f'{x:+.2f}%' for x in ratios)} "
          f"(median {median(ratios):+.2f}%)")
    net = [100 * (calm(*runs[r, "bf512"]) / calm(*runs[r, "host"]) - 1) for r in rounds]
    print(f"The same without stalls (diagnostic: wall time less the excess of commit intervals over 3 s above the "
          f"run's median interval): {', '.join(f'{x:+.2f}%' for x in net)} (median {median(net):+.2f}%)")
    print("| Filler | Wall s per round | Without stalls, s | Resets per run (steps, GB) | Reset stream time per step with resets, ms: "
          "median / p90 / p99 / max | Reset stream time, s per run (% of wall) | Digest-array reset per step, ms "
          "(median) | Setup s | Filler setup s | Host RSS at setup end, GiB | Pinned filler copy, GiB | Authority "
          "stream, GiB | Free device memory at setup end, MiB | Replies | Reply ms: median / p99 / max | Commit "
          "intervals over 3 s (count, s) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for path in PATHS:
        rs = [runs[r, path] for r in rounds]
        kv = np.concatenate([np.asarray(d["resets"]["kv_gpu_ns"])[np.asarray(d["resets"]["slots"]) > 0]
                             for _, d in rs]) / 1e6
        meta = np.concatenate([np.asarray(d["resets"]["meta_gpu_ns"])[np.asarray(d["resets"]["slots"]) > 0]
                               for _, d in rs]) / 1e6
        res = [row["protocol"]["resets"] for row, _ in rs]
        kvb = [row["protocol"]["setup_memory"]["kv"] / 393216 * x["slots"] / 1e9 for (row, _), x in zip(rs, res)]
        tot = [x["kv_gpu_total_s"] for x in res]
        share = [100 * t / row["work"]["seconds"] for t, (row, _) in zip(tot, rs)]
        reply = np.concatenate([np.asarray(d["replies"]["witness"]) for _, d in rs]) / 1e6
        sm = [row["protocol"]["setup_memory"] for row, _ in rs]
        print(f"| {path} | {span(row['work']['seconds'] for row, _ in rs)} | {span(calm(*x) for x in rs)} | "
              f"{res[0]['steps']}, "
              f"{span(kvb, '{:.1f}')} | {q4(kv)} | {span(tot, '{:.2f}')} ({span(share, '{:.2f}')}%) | "
              f"{np.median(meta):.3f} | {span((row['setup_seconds'] for row, _ in rs), '{:.1f}')} | "
              f"{span((row['setup_timing']['filler'] for row, _ in rs), '{:.2f}')} | "
              f"{span((m['host']['vmrss'] / GiB for m in sm), '{:.1f}')} | "
              f"{span((m['host']['pinned_filler'] / GiB for m in sm), '{:.2f}')} | "
              f"{span((m['host']['authority_stream'] / GiB for m in sm), '{:.2f}')} | "
              f"{span((m['free'] / MiB for m in sm), '{:.1f}')} | {len(reply)} | "
              f"{np.median(reply):.2f} / {np.percentile(reply, 99):.2f} / {reply.max():.2f} | "
              + ", ".join(f"{int((x > 3e9).sum())} ({x[x > 3e9].sum() / 1e9:.1f})"
                          for x in (np.asarray(d["steps"]["interval_ns"]) for _, d in rs)) + " |")
    for (r, path), (_, d) in sorted(runs.items()):
        x = np.asarray(d["steps"]["interval_ns"])
        if (x > 3e9).any():
            print(f"{r}-{path}: commit intervals over 3 s (step: s): "
                  + ", ".join(f"{i}: {x[i] / 1e9:.2f}" for i in np.nonzero(x > 3e9)[0]))
    for path in PATHS:
        rs = [runs[r, path][0] for r in rounds]
        rate = [row["protocol"]["setup_memory"]["kv"] / 393216 * row["protocol"]["resets"]["slots"] / 1e9
                / row["protocol"]["resets"]["kv_gpu_total_s"] for row in rs]
        print(f"{path}: KV reset rate {span(rate, '{:.1f}')} GB/s (reset bytes over reset stream time, per run)")
    print("Reset stream time: CUDA events around the KV resets in the forward's stream before the forward, which the "
          "forward waits for (steps with resets only; host copy: one cudaMemcpy2DAsync per run of slots; bf512: one "
          "slot-list copy and one kernel). Pooled over the rounds; [min-max] over rounds.")

    print(f"\nReply stages ({unit}), ms: median / p90 / p99 / max, pooled over the rounds (prover clock except the "
          f"witness's)")
    print("| Group | Filler | Replies | " + " | ".join(label for _, label in STAGES) + " |")
    print("|---|---|---|" + "---|" * len(STAGES))
    for g, test in GROUPS.items():
        for path in PATHS:
            d = [runs[r, path][1]["replies"] for r in rounds]
            m = [test(np.asarray(x["pending"]), np.asarray(x["gate"])) for x in d]
            n = sum(int(x.sum()) for x in m)
            if not n:
                continue
            cells = [q4(np.concatenate([np.asarray(x[k])[mm] for x, mm in zip(d, m)]) / 1e6) for k, _ in STAGES]
            print(f"| {g} | {path} | {n} | " + " | ".join(cells) + " |")
    print("\nReplies at gate 1000 by whether the step in flight reset KV slots, ms: replies, nonce to reply median / "
          "p90 / max; that step's reset stream time median")
    for path in PATHS:
        cells = []
        for has in (True, False):
            w, kv = [], []
            for r in rounds:
                d = runs[r, path][1]
                rep, res = d["replies"], d["resets"]
                slots = dict(zip(res["t"], res["slots"]))
                gpu = dict(zip(res["t"], res["kv_gpu_ns"]))
                for t, g, p, x in zip(rep["t"], rep["gate"], rep["pending"], rep["witness"]):
                    if p == 1 and g == 1000 and (slots.get(t + 1, 0) > 0) == has:
                        w.append(x / 1e6)
                        kv.append(gpu.get(t + 1, 0) / 1e6)
            cells.append(f"{'with' if has else 'without'} resets: {len(w)}, " + (
                f"{np.median(w):.2f} / {np.percentile(w, 90):.2f} / {max(w):.2f}; {np.median(kv):.2f}" if w else "-"))
        print(f"- {path}: " + "; ".join(cells))
    print("Round medians of the nonce-to-reply time at gate 1000, ms: " + "; ".join(
        f"{path} " + ", ".join(
            f"{np.median(np.asarray(runs[r, path][1]['replies']['witness'])[np.asarray(runs[r, path][1]['replies']['gate']) == 1000]) / 1e6:.2f}"
            for r in rounds) for path in PATHS))


def account(unit, runs, kind="fillers"):
    what = "the filler comparison" if kind == "fillers" else "the runs with --account profile"
    print(f"\n### Remainder parts at the peak of serving, {unit} unit, {what} (MiB; measured, live/remainder.py)")
    keys = list(remainder.PARTS) + ["free", "residual"]
    print("| Run | " + " | ".join(keys) + " | remainder | of it cuBLAS | of it checkpoints | growth while serving "
          "(reserved, context, free) |")
    print("|---|" + "---|" * (len(keys) + 4))
    for (r, path), (row, _) in sorted(runs.items()):
        m = remainder.measured(row)
        vals = [m["parts"][k] for k in remainder.PARTS] + [m["free"], m["residual"]]
        print(f"| {r}-{path} | " + " | ".join(f"{v / MiB:,.1f}" for v in vals) + f" | {m['remainder'] / MiB:,.1f} | "
              f"{m['of_which']['cublas_workspaces'] / MiB:.1f} | {m['of_which']['checkpoints'] / MiB:.1f} | "
              + ", ".join(f"{m['growth'][k] / MiB:.1f}" for k in ("reserved", "context", "free")) + " |")


# Whether a leaner build could reuse a part (SPEC §9's second number; an estimate by kind, not a measurement).
REUSE = {"nvml_reserve": "no (the driver's)", "context": "partly (stack reservation, unused modules; not measured)",
         "graph_pool": "no (CUDA-graph activations)", "weight_tails": "no (weights)",
         "vllm_buffers": "no (vLLM's buffers, cuBLAS)", "protocol_buffers": "no (the protocol's own)",
         "peak_activations": "no (eager activations at the peak)", "allocator_reserve": "yes (never allocated)",
         "allowance": "yes (unused until the responder's buffers are measured)",
         "margin": "yes (a stated safety)", "pad_rounding": "yes (up to G pages)"}


def profiles(groups):
    print("\n### The account check with --account profile (bf512): profiles from the bf512 rows above")
    print("A profile per unit: the parts of the reference run with the largest sum (live/remainder.py, derive), the "
          "drop of free memory while serving that the pad leaves free (growth), the margin, and the tolerance (the "
          "spread of the sums, in whole 2 MiB pages, at least one). Expected remainder = parts + allowance + margin "
          "+ G pages.")
    names = {}
    for unit in UNITS:
        runs = groups.get(f"fillers/{unit}")
        if not runs:
            continue
        d = remainder.derive([row for (r, path), (row, _) in sorted(runs.items()) if path == "bf512"])
        name = remainder.name(unit, "bf512")
        pr = remainder.PROFILES.get(name)
        same = pr is not None and all(pr[k] == d[k] for k in ("parts", "growth", "tolerance"))
        names[unit] = (name, d, pr)
        print(f"- {name}: reference jobs {', '.join(d['jobs'])}; spread of the sums {d['spread'] / MiB:.1f} MiB; "
              f"growth {d['growth'] / MiB:.1f} MiB; tolerance {d['tolerance'] / MiB:.1f} MiB; "
              + (f"margin {pr['margin'] / MiB:.0f} MiB; " if pr else "") + ("the code's profile (remainder.PROFILES) "
              "equals it" if same else "NOT the code's profile"))
    if not names:
        return
    units = list(names)
    print("\n| Part (MiB) | " + " | ".join(units) + " | Could a leaner build reuse it? |")
    print("|---|" + "---|" * len(units) + "---|")
    exp = {u: remainder.expected(dict(d, margin=pr["margin"] if pr else 0, allowance=pr.get("allowance", 0) if pr
                                      else 0), 16) for u, (_, d, pr) in names.items()}
    for k in list(remainder.PARTS) + ["allowance", "margin", "pad_rounding"]:
        print(f"| {k} | " + " | ".join(f"{exp[u][k] / MiB:,.1f}" for u in units) + f" | {REUSE[k]} |")
    print("| expected remainder | " + " | ".join(f"{exp[u]['total'] / MiB:,.1f}" for u in units) + " | |")
    print("| bound: expected + tolerance | " + " | ".join(
        f"{(exp[u]['total'] + names[u][1]['tolerance']) / MiB:,.1f}" for u in units) + " | |")
    print("| of it a leaner build could reuse (yes rows) | " + " | ".join(
        f"{sum(exp[u][k] for k in REUSE if REUSE[k].startswith('yes')) / MiB:,.1f}" for u in units) + " | estimate |")

    print("\nRuns with --account profile against the fixed budget (bf512 rows of the filler comparison), MiB")
    print("| Unit | Run | Account | Profile | Check | Challenged | Pad | Remainder | Limit (expected + tolerance) | "
          "Room left | Free at setup end | Lowest free while serving | Wall s (without stalls) | Replies, median / p99 / max "
          "ms |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for unit in units:
        for kind in ("fillers", "account"):
            for (r, path), (row, det) in sorted(groups.get(f"{kind}/{unit}", {}).items()):
                if path != "bf512":
                    continue
                m = row["protocol"]["setup_memory"]
                w = np.asarray(det["replies"]["witness"]) / 1e6
                print(f"| {unit} | {kind} {r} | {row.get('account', 'fixed')} | {m.get('profile', 'fixed budget')} | "
                      f"{'passed' if m['ok'] else 'FAILED'} | {m['challenged'] / MiB:,.0f} | {m['pad'] / MiB:,.0f} | {m['remainder'] / MiB:,.1f} | "
                      f"{m['limit'] / MiB:,.1f} | {m['slack'] / MiB:,.1f} | {m['free'] / MiB:,.1f} | "
                      f"{row['protocol']['serving_memory']['min_free'] / MiB:,.1f} | {row['work']['seconds']:.1f} "
                      f"({calm(row, det):.1f}) | "
                      f"{len(w)}, {np.median(w):.2f} / {np.percentile(w, 99):.2f} / {w.max():.2f} |")
    for unit in units:
        before = {(row["protocol"]["setup_memory"]["remainder"], row["protocol"]["setup_memory"]["pad"])
                  for (r, path), (row, _) in groups.get(f"fillers/{unit}", {}).items() if path == "bf512"}
        after = {(row["protocol"]["setup_memory"]["remainder"], row["protocol"]["setup_memory"]["pad"])
                 for row, _ in groups.get(f"account/{unit}", {}).values()}
        if len(before) == 1 and len(after) == 1:
            (rb, pb), (ra, pa) = before.pop(), after.pop()
            print(f"- {unit}: the profile changes the remainder by {(ra - rb) / MiB:+,.1f} MiB and the pad by "
                  f"{(pa - pb) / MiB:+,.1f} MiB (same in every run)")
        for (r, path), (row, det) in sorted(groups.get(f"account/{unit}", {}).items()):
            x = np.asarray(det["steps"]["interval_ns"])
            for i in np.nonzero(x > 3e9)[0]:
                print(f"- account/{unit} {r}: commit interval {i} took {x[i] / 1e9:.2f} s, of it "
                      f"{det['steps']['to_synced_ns'][i] / 1e9:.2f} s from the step's start to the forward's stream "
                      f"synchronize and {det['steps']['to_commit_ns'][i] / 1e9:.2f} s after it (host clock)")
            b = row.get("bank_stages")
            if b:
                print(f"- account/{unit} {r}: pinning the input bank grew the memory outside PyTorch by "
                      f"{(b[1]['nontorch'] - b[0]['nontorch']) / MiB:,.1f} MiB (free {b[0]['cuda_free'] / MiB:,.1f} -> "
                      f"{b[1]['cuda_free'] / MiB:,.1f} MiB); it is part of the context in the profile")


def audits(root, groups):
    """Offline audits of the runs above: every chosen or sampled challenge rebuilt and rerun by a fresh worker."""
    files = sorted((root / "audits").glob("*.json"))
    if not files:
        return
    print("\n### Offline audits (live/audit.py on a fresh worker; filler regenerated by the verifier)")
    print("| Audit | Run | Filler | Account | Selection | Challenges (cid: gate or none if no step in flight, T) | Records | Responses match | Labels "
          "match | Rebuild s, median [min-max] | Job |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    receipts = {row["protocol"]["receipt"]: (name, k) for name, runs in groups.items() for k, (row, _) in runs.items()}
    for f in files:
        row = json.loads(f.read_text())
        name, (r, path) = receipts[row["receipt"]]
        res = groups[name][r, path][1]["resets"]
        slots = dict(zip(res["t"], res["slots"]))
        v = row["verified"]
        gates = ", ".join(f"{c['cid']}: {'none' if c['gate'] is None else c['gate']}, {c['T']}"
                          + (" (step with resets)" if c["gate"] is not None and slots.get(c["T"] + 1, 0) else "")
                          for c in v)
        print(f"| {f.stem} | {name} {r}-{path} | {row['filler']} | {row.get('account', {}).get('profile', 'fixed')} | "
              f"{row['selection']} {len(v)} of {row['challenges']} | {gates} | {sum(c['records'] for c in v):,} | "
              f"{sum(c['response_match'] for c in v)} of {len(v)} | "
              f"{sum(c.get('scheduler_labels_match', False) for c in v)} of {len(v)} | "
              f"{span(c['window_seconds'] + c['rebuild_seconds'] for c in v)} | {row['meta']['job_id']} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS)
    a = parser.parse_args()
    groups = {}
    for kind in ("fillers", "account"):
        for unit in UNITS:
            folder = a.root / kind / unit
            if folder.is_dir():
                groups[f"{kind}/{unit}"] = load(folder)
    rows_table(groups)
    for unit in UNITS:
        runs = groups.get(f"fillers/{unit}")
        if runs:
            fillers(unit, runs)
            account(unit, runs)
    for unit in UNITS:
        runs = groups.get(f"account/{unit}")
        if runs:
            account(unit, runs, "account")
    profiles(groups)
    audits(a.root, groups)


if __name__ == "__main__":
    main()
