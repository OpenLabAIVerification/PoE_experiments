"""Overhead tables from timing series (CPU only): one for decode (batches), one for prefill (chunks).

  python aggregate.py TAG [TAG ...] [--copy copy] [--s2w s2w] [--out results/overhead_X.json]

Reads results/raw/<TAG>_r<R>_<variant>.json (one launch = one round of its configurations); a configuration is taken
from the first TAG that has it. Per configuration and mode: the per-round medians of pass_ms, their median over
rounds, min-max. Overheads from the medians over rounds: total = s2w/plain - 1, panelling and data movement =
copy/plain - 1, decode work = (s2w - copy)/plain; in brackets the same ratios per round (round r of each mode; the
variants are interleaved within a round). The mixed step (decodes + a prefill chunk in one pass) is left out (out of
scope since the switch to disaggregated serving); its raw data stays in results/raw.
Estimate for comparison: an earlier energy model (not in this repository; see README.md), 7 ops/B (energy model at
the cap), weights only, KV reads 0; and the same model at 8.2 ops/B (the decoder's SASS count,
../decoder/results/sass.json).
"""
import argparse
import glob
import json
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("tags", nargs="+")
ap.add_argument("--copy", default="copy", help="variant name of the copy runs (e.g. copyP16)")
ap.add_argument("--s2w", default="s2w", help="variant name of the s2w runs (e.g. s2wP16)")
ap.add_argument("--out")
a = ap.parse_args()

P, W, E_RD = 400.0, 65.6e9, 125e-12
E_TOK = (0.4 * 143.2 - W * E_RD) / 1024


def est(n, k=7.0):
    d = (243 + 27 * (k - 6) - 127) * 1e-12
    return 100 * W * d / (W * E_RD + n * E_TOK)


def context_range(d, cfg):
    rows = [s for s in d["steps"] if s.get("cfg") == cfg]
    kept = [(i, s) for i, s in enumerate(rows) if s.get("keep")]
    if not kept:
        return None
    if "ctx" in kept[0][1]:
        return [kept[0][1]["ctx"], kept[-1][1]["ctx"]]
    return [1025 + kept[0][0], 1025 + kept[-1][0]]          # main series: 1,024-token prompts, one token per pass


names = {"plain": "plain", a.copy: "copy", a.s2w: "s2w"}
runs = {}            # tag -> mode -> round -> data
for tag in a.tags:
    for f in sorted(glob.glob(os.path.join(HERE, "results", "raw", f"{tag}_r*_*.json"))):
        m = re.search(r"_r(\d+)_([^_]+)\.json$", f)
        if not m or m.group(2) not in names:
            continue
        runs.setdefault(tag, {}).setdefault(names[m.group(2)], {})[int(m.group(1))] = json.load(open(f))
modes = ("plain", "copy", "s2w")
src = {}
for tag in a.tags:
    for c in next(iter(runs[tag]["plain"].values()))["summary"]:
        if c.startswith("mix"):
            continue
        src.setdefault(c, tag)


def key(c):
    return (0 if c.startswith("dec") else 1, int(re.sub(r"\D.*", "", c[3:])))


table = {}
for c in sorted(src, key=key):
    R = runs[src[c]]
    row = dict(config=c, series=src[c], kind="decode" if c.startswith("dec") else "prefill")
    per = {}
    for m in modes:
        ds = {r: d for r, d in R[m].items() if d["summary"].get(c)}
        vals = {r: d["summary"][c]["pass_ms"]["median"] for r, d in ds.items()}
        per[m] = vals
        nv = [d["summary"][c]["nvml"] for d in ds.values() if d["summary"][c]["nvml"]]
        row[m] = dict(rounds=len(vals), median_ms=statistics.median(vals.values()), min_ms=min(vals.values()),
                      max_ms=max(vals.values()), per_round_ms=vals,
                      passes_per_round=[d["summary"][c]["pass_ms"]["n"] for d in ds.values()],
                      complete_all_rounds=all(d["summary"][c].get("complete", True) for d in ds.values()),
                      context_tokens=[context_range(d, c) for d in ds.values()] if row["kind"] == "decode" else None,
                      sm_mhz_median=statistics.median(x["sm_mhz_median"] for x in nv),
                      sm_mhz_min=min(x["sm_mhz_min"] for x in nv),
                      power_w_mean=statistics.fmean(x["power_w_mean"] for x in nv),
                      power_w_max=max(x["power_w_max"] for x in nv))
        row["tokens_per_pass"] = next(iter(ds.values()))["summary"][c]["tokens_per_pass"]
    p = row["plain"]["median_ms"]
    rr = sorted(set.intersection(*[set(per[m]) for m in modes]))
    row["total_pct"] = 100 * (row["s2w"]["median_ms"] / p - 1)
    row["total_pct_rounds"] = [100 * (per["s2w"][r] / per["plain"][r] - 1) for r in rr]
    row["panel_pct"] = 100 * (row["copy"]["median_ms"] / p - 1)
    row["panel_pct_rounds"] = [100 * (per["copy"][r] / per["plain"][r] - 1) for r in rr]
    row["decode_pct"] = 100 * (row["s2w"]["median_ms"] - row["copy"]["median_ms"]) / p
    row["decode_pct_rounds"] = [100 * (per["s2w"][r] - per["copy"][r]) / per["plain"][r] for r in rr]
    row["estimate_pct"] = est(row["tokens_per_pass"])
    row["estimate_8p2_pct"] = est(row["tokens_per_pass"], 8.2)
    cr = [x for m in modes for x in (row[m]["context_tokens"] or []) if x]
    row["context_tokens_range"] = [min(x[0] for x in cr), max(x[1] for x in cr)] if cr else None
    table[c] = row


def rng(v):
    return f"[{min(v):+.1f}, {max(v):+.1f}]"


print(f"series {', '.join(a.tags)} (copy = {a.copy}, s2w = {a.s2w}); rounds per mode: " +
      "; ".join(f"{t}: " + ", ".join(f"{m} {len(runs[t][m])}" for m in modes) for t in a.tags))
for kind in ("decode", "prefill"):
    rows = [r for r in table.values() if r["kind"] == kind]
    if not rows:
        continue
    print(f"\n{kind.upper()}")
    first = "batch | context" if kind == "decode" else "chunk"
    print(f"| {first} | plain ms | copy ms | s2w ms | total s2w/plain-1 | panel copy/plain-1 | decode (s2w-copy)/plain "
          "| estimate 7 / 8.2 ops/B | SM MHz p/c/s | W p/c/s |")
    print("|---|" + "---|" * (10 if kind == "decode" else 9))
    for r in rows:
        ms = " | ".join(f"{r[m]['median_ms']:.2f}" for m in modes)
        sm = "/".join(f"{r[m]['sm_mhz_median']:.0f}" for m in modes)
        pw = "/".join(f"{r[m]['power_w_mean']:.0f}" for m in modes)
        lead = (f"{r['tokens_per_pass']} | {r['context_tokens_range'][0]}-{r['context_tokens_range'][1]}" if kind == "decode"
                else f"{r['tokens_per_pass']}")
        inc = "" if all(r[m]["complete_all_rounds"] for m in modes) else " (incomplete)"
        print(f"| {lead}{inc} | {ms} | {r['total_pct']:+.1f}% {rng(r['total_pct_rounds'])} | {r['panel_pct']:+.1f}% "
              f"{rng(r['panel_pct_rounds'])} | {r['decode_pct']:+.1f}% {rng(r['decode_pct_rounds'])} | "
              f"{r['estimate_pct']:.1f} / {r['estimate_8p2_pct']:.1f}% | {sm} | {pw} |")
any_run = next(iter(runs[a.tags[0]]["plain"].values()))
plug = next(iter(runs[a.tags[0]]["s2w"].values()))["meta"].get("plugin")
out = dict(tags=a.tags, variants=dict(copy=a.copy, s2w=a.s2w), kind="overhead_by_tokens_per_pass",
           gpu=any_run["meta"]["gpu"], settings=any_run["meta"]["settings"], vllm=any_run["meta"]["vllm"],
           torch=any_run["meta"]["torch"], plugin=plug,
           rounds={t: {m: sorted(runs[t][m]) for m in modes} for t in a.tags},
           launch_dates_utc={t: {m: {r: d["meta"]["date_utc"] for r, d in runs[t][m].items()} for m in modes} for t in a.tags},
           time="pass_ms: host wall time from before execute_model (synchronised) to after sample_tokens (synchronised): "
                "input preparation, forward, lm_head, greedy sampling; per round the median of the passes kept (>= 5) "
                "after 1 s of back-to-back passes, >= 2.5 s; here the median over rounds",
           estimate="../synthesis/amortization.py, Sloth 7 ops/B, weights only (an estimate, energy model); "
                    "estimate_8p2_pct: the same model at 8.2 ops/B (decoder's SASS count, ../decoder/results/sass.json)",
           omitted="mixed step (64 decodes + 2,048-token chunk): out of scope (disaggregated serving); raw data kept",
           decode=[r for r in table.values() if r["kind"] == "decode"],
           prefill=[r for r in table.values() if r["kind"] == "prefill"])
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)
