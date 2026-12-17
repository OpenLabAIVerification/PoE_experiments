"""Tables of the pause lab from its rows (results/pause_lab). python pause_lab/tables.py [ROWS_DIR]"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "pause_lab")
GEMMS = ("qkv", "o", "gate_up", "down")


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def meta_line(m):
    clk = ""
    return (f"job {m.get('job_id')}, {m.get('gpu')} (power cap {m.get('power_cap_w', 0):.0f} W, max SM clock "
            f"{m.get('sm_clock_max_mhz')} MHz), driver {m.get('driver')}, torch {m.get('torch')}, vLLM {m.get('vllm')}"
            f"{clk}; `{m.get('command')}`; files changed during the run: {m.get('files_changed_during_run') or 'none'}")


def clocks_line(c):
    if not c or not c.get("sm_clock_mhz_p5_p50_p95"):
        return ""
    s, w = c["sm_clock_mhz_p5_p50_p95"], c["power_w_p5_p50_p95"]
    return f" SM clock during the measurement {s[1]:.0f} MHz [p5 {s[0]:.0f}, p95 {s[2]:.0f}], power {w[1]:.0f} W."


def kind(name):
    if "cutlass_3x_gemm" in name:
        return "gemm"
    if "FlashAttnFwdSm90" in name:
        return "attention"
    if "FlashAttnFwdCombine" in name:
        return "attention combine"
    if "reshape_and_cache" in name:
        return "KV write"
    if "silu" in name:
        return "SiLU, quantization"
    if "rms_norm" in name:
        return "norm, quantization"
    if "_view_0" in name:
        return "attention output quantization"
    if re.fullmatch(r"triton_red_fused_\d+", name):
        return "q/k norm, rope, q quantization"
    return "other"


ORDER = ["norm, quantization (input)", "qkv", "q/k norm, rope, q quantization", "KV write", "attention",
         "attention combine", "attention output quantization", "o", "norm, quantization (post-attention)",
         "gate_up", "SiLU, quantization", "down", "other"]


def layers_of(step, nlayers):
    """Per layer: {kernel: total µs} and the layer's span (start of its first kernel to the end of its down GEMM),
    for the layers whose four GEMMs are all present."""
    ks = [k for k in step["kernels"] if k["cat"] == "kernel"]
    g = [i for i, k in enumerate(ks) if kind(k["name"]) == "gemm"]
    out = []
    for li in range(nlayers):
        if 4 * li + 3 >= len(g):
            break
        lo = g[4 * li - 1] + 1 if li else max(i for i in range(g[0]) if kind(ks[i]["name"]) == "norm, quantization")
        hi = g[4 * li + 3]
        row, gi = {}, 0
        for i in range(lo, hi + 1):
            k = ks[i]
            t = kind(k["name"])
            if t == "gemm":
                t = GEMMS[g.index(i) % 4]
            elif t == "norm, quantization":
                t += " (input)" if i < g[4 * li] else " (post-attention)"
            row[t] = row.get(t, 0) + k["us"]
        attn = [i for i in range(lo, hi + 1) if kind(ks[i]["name"]) == "attention"]
        span = ks[hi]["ts"] + ks[hi]["us"] - ks[lo]["ts"]
        out.append(dict(kernels=row, span_us=span, attn_end=ks[attn[-1]]["ts"] + ks[attn[-1]]["us"] if attn else None,
                        grids={GEMMS[j]: ks[g[4 * li + j]]["grid"] for j in range(4)}))
    return out


def profile():
    d = load("profile_vllm.json")
    if d is None:
        return
    L = d["layers"]
    print("## 1. One layer's kernels as the vLLM engine runs them (measured; µs per layer)\n")
    print(f"Real engine and kernels with the live demo's profile, synthetic weights, {L} layers; the median over the "
          f"inner layers (1 to {L - 2}) and the profiled forwards of each shape.{clocks_line(d.get('clocks'))}\n")
    groups = {}
    for s in d["steps"]:
        if s["mode"] == "prefill":
            key = f"prefill, {s['tokens']:,} tokens after {s['computed_before'][0]:,}"
        else:
            key = f"decode, {s['reqs']} sequences"
        groups.setdefault(key, []).append(s)
    cols = list(groups)
    stats = {}
    for c in cols:
        per = []
        stretch = []
        for s in groups[c]:
            ls = layers_of(s, L)
            per += ls[1:L - 1]
            ends = [x["attn_end"] for x in ls]
            stretch += [b - a for a, b in zip(ends, ends[1:])]
        stats[c] = dict(k={n: float(np.median([p["kernels"].get(n, 0) for p in per])) for n in ORDER},
                        span=float(np.median([p["span_us"] for p in per])),
                        stretch=float(np.median(stretch)) if stretch else None, n=len(per))
    print("| Kernel | " + " | ".join(cols) + " |")
    print("|---|" + "---:|" * len(cols))
    for n in ORDER:
        if any(stats[c]["k"][n] for c in cols):
            print(f"| {n} | " + " | ".join(f"{stats[c]['k'][n]:,.1f}" for c in cols) + " |")
    print("| **layer, first kernel to last (with gaps)** | " + " | ".join(f"**{stats[c]['span']:,.1f}**" for c in cols)
          + " |")
    print("| gate to gate with the demo's gates (end of attention to end of the next layer's attention) | " +
          " | ".join(f"{stats[c]['stretch']:,.1f}" for c in cols) + " |")
    print("| layers in the median | " + " | ".join(str(stats[c]["n"]) for c in cols) + " |")
    print("\nKernels: GEMMs are vLLM's CUTLASS FP8 kernel (`cutlass_3x_gemm_sm90_fp8`, ScaledEpilogue), attention FA3 "
          "(`FlashAttnFwdSm90`, FP8 query and KV, `VarlenDynamicPersistentTileScheduler`); the elementwise kernels "
          "are Inductor's Triton kernels. Configurations (grid):")
    for c in cols:
        ks = [k for k in groups[c][0]["kernels"] if k["cat"] == "kernel"]
        gem = [k for k in ks if kind(k["name"]) == "gemm"][4:8]           # layer 1
        att = [k for k in ks if kind(k["name"]) == "attention"][1]
        desc = []
        for role, k in zip(GEMMS, gem):
            t = re.findall(r"C<(\d+)>", k["name"])
            sch = re.search(r"KernelTmaWarpSpecialized(\w*?)FP8FastAccum", k["name"]).group(1) or "non-persistent"
            desc.append(f"{role} {'x'.join(t[:3])} {sch.lower()} grid {k['grid']}")
        t = re.findall(r"C<(\d+)>", att["name"])
        desc.append(f"attention {'x'.join(t[3:5])} grid {att['grid']}")
        print(f"- {c}: " + "; ".join(desc))
    print(f"\nRow: {meta_line(d['meta'])}\n")


def check(name="check.json", title="2. Pieces against the uncut forward (measured, same inputs)"):
    d = load(name)
    if d is None:
        return
    print(f"## {title}\n")
    print("First layer's attention output; after two layers the hidden output and the new tokens' KV of both layers. "
          "Identical = bit for bit.\n")
    print("Paused runs: the same two layers with a pause request at a random time, parked 2 ms, released; their "
          "hidden output, residual and KV against the option's own unpaused run (gate ids where they parked, -1: "
          "the forward ended first).\n")
    print("| Shape | Option | Attention output identical | max abs diff (max abs value) | After 2 layers: hidden "
          "identical | KV identical | Paused runs identical (gate ids) |")
    print("|---|---|---|---|---|---|---|")
    for u, v in d["units"].items():
        for nm, r in v["options"].items():
            if nm == "none":
                continue
            pr = r.get("paused_runs") or []
            pc = (f"{sum(x['identical'] for x in pr)} / {len(pr)} ({', '.join(str(x['gate_id']) for x in pr)})"
                  if pr else "-")
            print(f"| {u} | {nm} | {r['att_identical']} | {r['att_max_abs_diff']:.4g} ({r['att_max_abs']:.3g}) | "
                  f"{r['x_identical']} | {r['kv_identical']} | {pc} |")
    print(f"\nRow: {meta_line(d['meta'])}\n")


def sweep(name, title):
    d = load(name)
    if d is None:
        return
    print(f"## {title}\n")
    ctx = d["contexts"]
    what = (f"{d['tokens']:,} new tokens after {d['prefix']:,}" if d["unit"] == "prefill" else
            f"{len(ctx)} sequences, contexts {min(ctx):,}-{max(ctx):,}")
    print(f"{what}; forwards of {d['layers_per_forward']} layers as CUDA graphs, timed in {d['rounds']} paired rounds "
          f"(uncut, option, option, uncut) after a {d.get('warm_s', 0):.0f} s warm-up; added time = the round's "
          f"ratio - 1, median [quartiles] (range); none2 is a second capture of the uncut forward (the noise floor). "
          f"Pause requests at uniformly random times, {d['trials']} per configuration."
          f"{clocks_line(d.get('clocks'))}\n")
    print("| Configuration | GEMM pieces | Attention | Gates | Layer (ms) | Added time, median [quartiles] (range) | "
          "Pause median / p99 / max (µs) | n |")
    print("|---|---|---|---|---:|---|---|---:|")
    for nm, c in d["configs"].items():
        p = c.get("pause_us")
        pq = " / ".join(f"{np.percentile(p, q):,.0f}" for q in (50, 99, 100)) if p else "-"
        gm = ", ".join(f"{k} {v}" for k, v in c["gemm"].items()) or "-"
        if "overhead_median" in c:
            lo, hi = c.get("overhead_q25_q75", c["overhead_min_max"])
            oh = (f"{100 * c['overhead_median']:+.2f}% [{100 * lo:+.2f}, {100 * hi:+.2f}] "
                  f"({100 * c['overhead_min_max'][0]:+.1f}, {100 * c['overhead_min_max'][1]:+.1f})")
        else:
            oh = "baseline"
        print(f"| {nm} | {gm} | {' '.join(map(str, c['attn']))} | {c['gates']} | {c['per_layer_ms_median']:.3f} | "
              f"{oh} | {pq} | {len(p) if p else '-'} |")
    print(f"\nRow: {meta_line(d['meta'])}\n")


def igemm_bench(name, title):
    d = load(name)
    if d is not None:
        print(f"## {title}\n")
        print(f"Per GEMM: time relative to vLLM's kernel, {d['rounds']} paired rounds (vLLM, variant, variant, vLLM; "
              f"{d['reps']} GEMMs per CUDA graph) after a {d.get('warm_s', 0):.0f} s warm-up; median [quartiles]."
              f"{clocks_line(d.get('clocks'))} plain0/plain1: CUTLASS's kernel built here, 128x128 pingpong / 256x128 "
              f"cooperative; int0/int1: the interruptible copy, launch + gate + resume launch, no pause, latch sleep "
              f"{d.get('sleep_ns', 0)} ns, "
              + ("the request relayed by CTA 0 (variants without it below)" if d.get("relay") else
                 "no relay: every cluster reads the host request word at every tile")
              + "; gated: vLLM's kernel and a gate.\n")

        def cell(x):
            r = x["vs_vllm"]
            return (f"{100 * (r['median'] - 1):+.1f}% [{100 * (r['q25_q75'][0] - 1):+.1f}, "
                    f"{100 * (r['q25_q75'][1] - 1):+.1f}]")
        for vs, title in ((["gated", "plain0", "plain1", "int0", "int1"], None),
                          (["int0host", "int1host", "int0spin", "int1spin", "int0dev", "int1dev"],
                           "Ablation: without the relay, every cluster reads the host request word at every tile "
                           "(host: the first version's design); the same with the request word in device memory "
                           "(dev: no read over PCIe)" if d.get("relay") else
                           "Ablation, all without the relay: with a tight-spin latch (spin); with the request word in "
                           "device memory (dev: no read over PCIe)")):
            vs = [v for v in vs if v in next(iter(d["times"].values()))]
            if not vs:
                continue
            if title:
                print(f"\n{title}:\n")
            print("| GEMM (N, K) | vllm | " + " | ".join(vs) + " |")
            print("|---|---|" + "---|" * len(vs))
            for nm, r in d["times"].items():
                N, K, _ = d["shapes"][nm]
                print(f"| {nm} ({N}, {K}) | {r['vllm']['median_ms']:.3f} ms | " + " | ".join(cell(r[v]) for v in vs)
                      + " |")
        print("\nPause latency, request to parked, requests at random times while GEMMs of one shape run back to "
              "back (µs):\n")
        print("| GEMM | Kernel | median | p99 | max | n |")
        print("|---|---|---:|---:|---:|---:|")
        for k, v in d["pause"].items():
            nm, var = k.split(":")
            q = v["median_p99_max_us"]
            print(f"| {nm} | {var} | {q[0]:,.1f} | {q[1]:,.1f} | {q[2]:,.1f} | {len(v['pause_us'])} |")
        print(f"\nRow: {meta_line(d['meta'])}\n")


def igemm_check():
    c = load("igemm_check.json")
    if c is not None:
        print("Correctness (igemm_check.json, M = 8,192): outputs against vLLM's kernel and with pauses\n")
        print("Paused runs: a request before the launch (the first run) or at a random time in the first 4 ms; parked: "
              "the gate after the interruptible launch parked; stopped inside: at least one CTA stopped before its "
              "last tile, the resume launch finished the rest.\n")
        print("| GEMM | Config | Plain = vLLM | Interruptible, no pause = plain | Paused runs = plain | Parked | "
              "Stopped inside |")
        print("|---|---|---|---|---|---|---|")
        for nm, r in c["results"].items():
            for cfg, x in r.items():
                ps = x["pauses"]
                print(f"| {nm} | {cfg} | {x['plain_vs_vllm_identical']} | {x['interruptible_no_pause_identical']} | "
                      f"{sum(p['identical'] for p in ps)} / {len(ps)} | {sum(p['parked'] >= 0 for p in ps)} | "
                      f"{sum((p['stopped_ctas'] or 0) > 0 for p in ps)} |")
        print(f"\nRow: {meta_line(c['meta'])}\n")


def deepgemm():
    d = load("deepgemm.json")
    if d is None:
        return
    print("## 5b. DeepGEMM (block-FP8, the kernel the serving study's r5 patch makes interruptible) against vLLM's "
          "CUTLASS FP8 kernel (measured)\n")
    print(f"{d['rounds']} paired rounds, {d['reps']} GEMMs per CUDA graph; synthetic block-scaled weights."
          f"{clocks_line(d.get('clocks'))}\n")
    print("| GEMM | vLLM CUTLASS (ms) | DeepGEMM (ms) | DeepGEMM / CUTLASS, median [quartiles] |")
    print("|---|---:|---:|---|")
    for nm, r in d["times"].items():
        x = r["deepgemm_vs_vllm"]
        print(f"| {nm} | {np.median(r['vllm_ms']):.3f} | {np.median(r['deepgemm_ms']):.3f} | {x['median']:.3f} "
              f"[{x['q25_q75'][0]:.3f}, {x['q25_q75'][1]:.3f}] |")
    print(f"\nRow: {meta_line(d['meta'])}\n")


def sanitizer():
    d = load("sanitizer.json")
    if d is None:
        return
    print("## 6. compute-sanitizer (reduced sizes)\n")
    print("| Run | Tool | Errors | Exit |")
    print("|---|---|---|---|")
    for r in d["runs"]:
        print(f"| {r['run']} | {r['tool']} | {r['errors']} | {r['exit']} |")
    print()


if __name__ == "__main__":
    profile()
    check()
    check("check_kv.json", "2b. Key-range options added after the sweeps of sections 3 and 3b (measured, same inputs)")
    sweep("sweep_prefill_24576.json", "3. Prefill: cutting options, cost and pause latency (measured, 24,576-token prefix)")
    sweep("sweep_prefill_8192.json", "3b. Prefill: cutting options, cost and pause latency (measured, 8,192-token prefix)")
    sweep("sweep_prefill_24576_kv.json", "3c. Prefill: one wave of query tiles over 2-4 key ranges (measured, 24,576-token "
          "prefix, a separate run)")
    sweep("sweep_prefill_8192_kv.json", "3d. Prefill: one wave of query tiles over 2-4 key ranges (measured, 8,192-token "
          "prefix, a separate run)")
    import prefill_tables
    import prefill_graph_tables
    import queue_probe_tables
    prefill_tables.show(load)
    queue_probe_tables.show(load, prefill_tables.describe_job)
    prefill_graph_tables.show(load, prefill_tables.describe_job, clocks_line)
    sweep("sweep_decode.json", "4. Decode: cutting options, cost and pause latency (measured)")
    igemm_bench("igemm_bench.json", "5. Interruptible CUTLASS FP8 GEMM at 8,192 tokens (measured)")
    igemm_check()
    deepgemm()
    igemm_bench("igemm_bench_v1.json", "5c. The first version, without the relay (measured; superseded by section 5)")
    sanitizer()
