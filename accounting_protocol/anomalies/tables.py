"""The rechecks' tables, from the rows in anomalies/results/ (CPU only). python anomalies/tables.py

Three rechecks of numbers in the README, each with interleaved rounds and logged clocks and power:
  1. the forward cost of cutting GEMMs and of gates (pause_graph.py timed each variant separately);
  2. the commit time per step (the harness's timing window holds host time; the power state moves it);
  3. the cost per pause gate at prefill sizes (unresolved in baseline/gates.py).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = lambda name: json.load(open(os.path.join(HERE, "results", name)))
WL = ["single_decode", "long_prefill", "batch_decode", "continuous", "pressure"]


def ci(s, f="{:.2f}"):
    return f"{f.format(s['median'])} ({f.format(s['ci95_median'][0])} to {f.format(s['ci95_median'][1])})"


def meta_line(d):
    return (f"{d['gpu']}, {d['power_cap_w']:.0f} W cap, driver {d['driver']}, torch {d['torch']}, cuBLAS "
            f"{d.get('cublas_pip', '').split()[-1]}; {d['date_utc'][:16]} UTC; `{d['command']}`")


# ---- 1. cutting and gates in the stand-in forward ----
print("## 1. Forward cost of cutting GEMMs and of gates (measured)\n")
print("Each round runs every variant once (3 replays each at 2,048 tokens) in random order, back to back, so the card "
      "stays at its power cap; cost = the variant's time over the same round's uncut forward. Median over rounds "
      "(95% bootstrap CI of the median). Rested: 0.5 s pause before each replay.\n")
print("| Tokens | Variant | Back to back: cost | SM clock (MHz, NVML) | Rested: cost |")
print("|---|---|---|---|---|")
NAMES = {"1": "uncut, no gates (reference)", "1g": "uncut, gate before every GEMM and KV write"}
for f in ("a1_cut_1024.json", "a1_cut.json", "a1_cut_8192.json"):
    d = R(f)
    n = d["method"]["tokens"]
    b, r = d["summary"]["back_to_back"], d["summary"]["rested"]
    for v, x in b.items():
        name = NAMES.get(v) or (f"{v.rstrip('g')} pieces" + (", gates" if v.endswith("g") else ", no gates"))
        cost = ("{:.2f} ms".format(x["ms"]["median"]) if v == "1"
                else ci(x["pct_vs_uncut_same_round"]) + "%")
        rest = ""
        if v in r:
            rest = ("{:.2f} ms".format(r[v]["ms"]["median"]) if v == "1"
                    else ci(r[v]["pct_vs_uncut_same_round"]) + "%")
        print(f"| {n:,} | {name} | {cost} | {x['sm_mhz']['median']:.0f} | {rest} |")
d = R("a1_cut.json")
print(f"\nRounds: {d['summary']['back_to_back']['8']['pct_vs_uncut_same_round']['n']} at 2,048 tokens, "
      f"{R('a1_cut_1024.json')['summary']['back_to_back']['4']['pct_vs_uncut_same_round']['n']} at 1,024, "
      f"{R('a1_cut_8192.json')['summary']['back_to_back']['32']['pct_vs_uncut_same_round']['n']} at 8,192. "
      f"{meta_line(d)}")
q = R("a1_seq.json")
print(f"\nReplica of pause_graph.py's own sequence (each variant timed separately as the median of 5 replays right after "
      f"its capture, against its own uncut reference), {q['method']['seqs']} sequences with clocks logged "
      "(`a1_seq.json`); the three values per cell are the three sequences:\n")
print("| Step | Uncut reference (ms) | Cut, no gates | Cut, gates | Reference's SM clock (MHz) |")
print("|---|---|---|---|---|")
for k, x in q["summary"].items():
    f3 = lambda v, f="{:+.1f}%": " / ".join(f.format(a) for a in v)
    print(f"| {k} | {f3(x['base_ms'], '{:.1f}')} | {f3(x['cut_pct'])} | {f3(x['gated_pct'])} | "
          f"{f3(x['base_sm'], '{:.0f}')} |")

# ---- 2. commit time ----
print("\n## 2. Commit time per step (measured)\n")
print("| GPU | Harness micro, 1 token: first block / later blocks (ms) | 8,192 tokens (ms) | Ledger root with read-back (ms) "
      "| GPU time only, 1 token after a 1-token forward (ms) | Root, GPU time (ms) | Host delay in the window (µs): "
      "after 1 / 2,048 tokens |")
print("|---|---|---|---|---|---|---|")
for f, g in (("a2_commit_gpu87.json", "A"), ("a2_commit_gpuC4.json", "B")):
    c = R(f)
    m = c["micro"]
    s = {k: v.get("total", v) for k, v in c["parts"]["summary"].items()}
    p = c["parts"]["paired"]
    later = [x["1"]["median"] for x in m[1:]]
    print(f"| {g} | {m[0]['1']['median']:.3f} / {min(later):.3f}–{max(later):.3f} | {m[0]['8192']['median']:.3f} | "
          f"{m[0]['ledger_root_only']['median']:.4f} | {ci(s['1|fwd|busy'], '{:.3f}')} | "
          f"{ci(s['None|fwd1|root_busy'], '{:.4f}')} | {ci(p['1|fwd|harness_minus_busy_us'], '{:.1f}')} / "
          f"{ci(p['2048|fwd|harness_minus_busy_us'], '{:.1f}')} |")
c = R("a2_commit_gpu87.json")
print(f"\nGPU A: {meta_line(c)}. GPU B: the same model and settings. Micro: {len(c['micro'])} blocks of 20; "
      f"paired rounds: {c['parts']['rounds']}. 2,048 tokens, GPU time only after a 2,048-token forward: "
      f"{ci(c['parts']['summary']['2048|fwd|busy']['total'], '{:.3f}')} ms.")

a = R("a2_replay.json")
print("\nWorkload totals: commit time over vLLM's execute time (%), one replay per row on GPU B. 'In-line' runs the "
      "same commit code with the step's inputs copied from pinned buffers without waiting, so its events queue "
      "behind the forward and the window holds GPU time only.\n")
print("| Commits | Row | " + " | ".join(WL) + " |")
print("|---|---|" + "---|" * len(WL))
for b in (0, 8):
    label = "one per step" if b == 0 else "decode batched by 8"
    print(f"| {label} | in this replay, shipped code | " +
          " | ".join(f"{a['summary'][f'{b}|{w}']['exact_pct'][0]:.3f}" for w in WL) + " |")
    print(f"| {label} | in-line (GPU time only) | " +
          " | ".join(f"{a['summary'][f'{b}|{w}']['inline_pct'][0]:.3f}" for w in WL) + " |")
print(f"\n{meta_line(a)}. long_prefill's batched rows lack the harness's challenges during steps, which change "
      "its commits.")

# ---- 3. gates ----
print("\n## 3. Cost per pause gate (measured), and the 321-gate estimate (estimate)\n")
print("Graphs of baseline/gates.py's stand-in forward without gates, with one gate per place (321) and with 8 per "
      "place (2,568); the three replayed in random order within each cycle; cost per gate = paired difference over "
      "the gate count. Median (95% bootstrap CI), µs.\n")
g1, g2 = R("a3_gates.json"), R("a3_gates_gpu87.json")
toks = sorted({int(t) for t in g1["by_tokens"]} | {int(t) for t in g2["by_tokens"]})
print("| Tokens | GPU B, 1 per place | GPU B, 8 per place | GPU A, 1 per place | GPU A, 8 per place |")
print("|---|---|---|---|---|")
for t in toks:
    cells = []
    for g in (g1, g2):
        x = g["by_tokens"].get(str(t))
        cells += ([ci(x["us_per_gate_g1"]), ci(x["us_per_gate_g8"])] if x else ["", ""])
    print(f"| {t:,} | " + " | ".join(cells) + " |")
n1 = g1["by_tokens"]["1"]["us_per_gate_g1"]["n"]
n2 = g2["by_tokens"]["1"]["us_per_gate_g1"]["n"]
print(f"\nPairs per size: {n1} on GPU B, {n2} on GPU A. GPU B: {meta_line(g1)}")
e = R("a3_estimate.json")
print("\n321 gates per step at these costs (interpolated in log token count as baseline/tables.py), over vLLM's "
      "execute time (%):\n")
print("| Workload | baseline/tables.py | GPU B: 1 / 8 per place | GPU A: 1 / 8 per place |")
print("|---|---|---|---|")
for w in WL:
    x = e["by_workload"][w]
    pc = lambda k: 100 * x[k] / x["exec_ms"]
    print(f"| {w} | {pc('shipped'):.3f} | {pc('a3_gates:g1:median'):.2f} / {pc('a3_gates:gK:median'):.2f} | "
          f"{pc('a3_gates_gpu87:g1:median'):.2f} / {pc('a3_gates_gpu87:gK:median'):.2f} |")
print(f"\n`{e['command']}`")
