"""The estimate tables, from rows only (no GPU, no new measurement).

Inputs: vLLM's recorded steps (--trace), this folder's measured rows (ceilings, commit_cost, gates) and any number of
harness runs (--harness DIR_OR_RESULTS_JSON, default: the four shipped full runs). Prints Markdown tables:

1. Ceilings (measured on this card) and vLLM's efficiency per workload and phase.
2. Commit cost per harness run, per workload: the commit time the harness measured (CUDA events: the records kernel
   and, in the final code, the ledger root), vLLM's execute time for the same steps, the central estimate (their
   ratio) and the upper estimates (the same commit time over the ideal time of an engine at this card's sustained
   ceilings, at its burst ceilings, and at the advertised peaks).
3. Commit cost from the measured cost curve (commit_cost row) applied to every recorded step: one commit per step
   and decode steps pooled 8 at a time (the final configuration).
4. Pause gates per workload: gates per step under three rules, cost per gate (gates row, by token count), the cost
   of cutting GEMMs into pieces, the central and upper estimates.
5. The commit, gate and challenge costs of each harness run over the bare wall time of vLLM's default configuration
   (results/vllm_config, configuration A, warm rounds): first the current full runs on the trace of
   results/vllm_trace_v1 (--harness-v1, default: the full runs on that trace made with the prover's layout
   commitment, one commit per step), then the previous measurement on that trace (--harness-v1-prev, default: those
   made with the verifier's setup record, decode steps committed 8 at a time) and the --harness
   runs (older code, the trace results/vllm_trace) compactly, the latter next to the estimate over that trace's
   execute time.

Every percentage is an estimate: GPU time added by in-line kernels over vLLM's measured time, assuming the added
kernels add no CPU work and overlap with nothing (see the study's README).

    python baseline/tables.py [--harness results/harness/final ...] [--harness-v1 results/harness/layout_board_a ...]
           [--harness-v1-prev results/harness/v1trace_setup_board_a ...] [--trace results/vllm_trace] [--ceilings ...]
           [--commit ...] [--gates ...] [--json OUT]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import model as M  # noqa: E402
import vllm_efficiency as E  # noqa: E402

C.register(M.__file__, E.__file__)

R = os.path.join(C.BASE, "results")
SETS = ("sustained", "burst", "advertised")


def pct(x):
    return f"{100 * x:.3f}%" if abs(x) < 0.01 else f"{100 * x:.2f}%"


def load_harness(p):
    f = p if p.endswith(".json") else os.path.join(p, "results.json")
    return json.load(open(f)), f


def by_workload(trace, ceil, first=None):
    """Per workload: vLLM's execute seconds and the ideal seconds for each ceiling set, over the first first[w] steps."""
    res, sets = E.compute(trace, ceil, first)
    out = {}
    for w in M.WORKLOADS:
        x = res[w]["all"]
        out[w] = dict(exec_s=x["vllm_exec_s"], steps=x["steps"], **{f"ideal_{k}": x[k]["ideal_s"] for k in SETS},
                      **{f"F_{k}": x[k]["factor_sum"] for k in SETS})
    return out, res, sets


def interp_log(pts, n):
    x = np.log([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    return np.interp(np.log(np.maximum(n, 1)), x, y)


def gate_cost_us(gates_row, n):
    """µs per gate at n tokens: at each measured token count the larger of the two medians (gates between uncut GEMMs;
    gates between GEMM pieces, where there are 1.2-33x more gates and the difference is better resolved), linear in
    log n between the measured token counts, nearest value outside."""
    pts = sorted((int(k), max(v["us_per_gate"]["median"], (v.get("us_per_gate_cut") or {}).get("median", -1e9)))
                 for k, v in gates_row["by_tokens"].items())
    return interp_log(pts, n)


def cut_ms(gates_row, n):
    """Measured extra time of the cut GEMMs (ms) at n tokens, linear between the measured token counts, the last
    slope beyond the largest. A measured gain (cut faster than uncut: cuBLAS picks a better kernel for the narrower
    pieces of a decode-sized GEMM) counts as zero: an engine could take that gain without the protocol."""
    pts = sorted((int(k), max(0.0, v["cut_ms"]["median"])) for k, v in gates_row["by_tokens"].items() if v.get("cut_ms"))
    if not pts:
        return np.zeros(len(n))
    x = np.array([p[0] for p in pts], float)
    y = np.array([p[1] for p in pts])
    return M.interp_ms((x, y), n)


def upper_cols(cost_ms, w, ib):
    """Central and upper estimates of cost_ms (summed over the workload's steps)."""
    return dict(central=cost_ms / (ib[w]["exec_s"] * 1e3), **{k: cost_ms / (ib[w][f"ideal_{k}"] * 1e3) for k in SETS})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", nargs="*", default=[os.path.join(C.ROOT, "results", "harness", n) for n in
                                                      ("final", "unbatched", "batched_sampled", "batched_no_workspace")])
    v1 = {os.path.dirname(f): json.load(open(f)) for f in
          sorted(glob.glob(os.path.join(C.ROOT, "results", "harness", "*", "results.json")))}
    v1 = {d: r for d, r in v1.items() if r.get("trace") == "results/vllm_trace_v1" and "--quick" not in r["meta"]["command"]}
    ap.add_argument("--harness-v1", nargs="*", default=[d for d, r in v1.items() if r.get("layout_commitment")],
                    help="full harness runs on the trace of results/vllm_trace_v1 (section 5 only: their steps are not "
                    "--trace's); default: those made with the prover's layout commitment (the current result)")
    ap.add_argument("--harness-v1-prev", nargs="*", default=[d for d, r in v1.items() if r.get("setup_sha256")],
                    help="the previous measurement on that trace, printed compactly; default: the runs made with the "
                    "verifier's setup record")
    ap.add_argument("--trace", default=M.default_trace())
    ap.add_argument("--ceilings", default=os.path.join(R, "ceilings.json"))
    ap.add_argument("--commit", default=os.path.join(R, "commit_cost.json"))
    ap.add_argument("--gates", default=os.path.join(R, "gates.json"))
    ap.add_argument("--json", default=None, help="also write the numbers as JSON here")
    ap.add_argument("--configs", default=os.path.join(C.ROOT, "results", "vllm_config"),
                    help="bare vLLM runs (<board>/<run>/), for section 5")
    a = ap.parse_args()
    ceil = json.load(open(a.ceilings))
    out = dict(inputs={C.rel(p): C.sha256(p) for p in [a.ceilings, a.commit, a.gates] if os.path.exists(p)})
    full, eff, sets = by_workload(a.trace, ceil)
    c = ceil["ceilings"]

    # ---------------- 1. ceilings and vLLM's efficiency
    print("## 1. Ceilings of this card and vLLM's efficiency\n")
    print(f"Measured ({ceil['gpu']}, power cap {ceil['power_cap_w']:.0f} W, {ceil['method']['rounds']} rounds, medians): "
          f"cuBLAS BF16 GEMM {c['gemm_tflops_sustained']:.0f} TFLOPS held for seconds ({c['gemm_sustained_shape']}), "
          f"{c['gemm_tflops_rested']:.0f} TFLOPS in the first ~40 ms after a rest; reading {c['read_tb_s_sustained']:.2f} TB/s "
          f"held ({c['read_op_sustained']}; {100 * c['read_tb_s_sustained'] / c['advertised']['hbm_tb_s']:.1f}% of the "
          f"advertised {c['advertised']['hbm_tb_s']}), {c['read_tb_s_rested']:.2f} TB/s in one pass after a rest "
          f"({100 * c['read_tb_s_rested'] / c['advertised']['hbm_tb_s']:.1f}%). Advertised: "
          f"{c['advertised']['bf16_dense_tflops']} TFLOPS dense BF16, {c['advertised']['hbm_tb_s']} TB/s.\n")
    print("Ceiling sets used for the ideal engine: " + "; ".join(
        f"{k} {v['tflops']:.0f} TFLOPS and {v['tb_s']:.2f} TB/s" for k, v in sets.items()) + ".\n")
    print("| Workload | Phase | Steps | vLLM execute time | Achieved TFLOPS | Achieved TB/s | Factor at sustained ceilings "
          "(vLLM's share of ideal) | per-step median / p95 / max | Factor at burst ceilings | Factor at advertised peaks |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for w in M.WORKLOADS:
        for ph in ("all", "prefill", "decode"):
            x = eff[w][ph]
            if not x["steps"]:
                continue
            m = x["sustained"]
            fp = m["factor_per_step"]
            print(f"| {w} | {ph} | {x['steps']} | {x['vllm_exec_s']:.2f} s | {x['achieved_tflops']:.0f} | "
                  f"{x['achieved_tb_s']:.2f} | {m['factor_sum']:.2f} ({100 * m['efficiency_sum']:.0f}%) | {fp['median']:.2f} / "
                  f"{m['factor_p95']:.2f} / {fp['max']:.2f} | {x['burst']['factor_sum']:.2f} | {x['advertised']['factor_sum']:.2f} |")
    tot = {k: sum(eff[w]["all"][k]["ideal_s"] for w in M.WORKLOADS) for k in SETS}
    tot_ex = sum(eff[w]["all"]["vllm_exec_s"] for w in M.WORKLOADS)
    worst = {k: max(eff[w][ph][k]["factor_sum"] for w in M.WORKLOADS for ph in ("prefill", "decode") if eff[w][ph]["steps"])
             for k in SETS}
    print(f"\nAll five workloads together: factor {tot_ex / tot['sustained']:.2f} (sustained ceilings, central), "
          f"{tot_ex / tot['burst']:.2f} (burst ceilings, worst case), {tot_ex / tot['advertised']:.2f} (advertised peaks, "
          f"bound). Largest single workload-and-phase factor: {worst['sustained']:.2f} / {worst['burst']:.2f} / "
          f"{worst['advertised']:.2f}.\n")
    out["ceiling_sets"] = sets
    out["efficiency"] = dict(factor_all={k: tot_ex / tot[k] for k in SETS}, factor_largest_workload_phase=worst,
                             by_workload={w: {ph: dict(steps=eff[w][ph]["steps"], vllm_exec_s=eff[w][ph]["vllm_exec_s"],
                                                       **{f"factor_{k}": eff[w][ph][k]["factor_sum"] for k in SETS})
                                              for ph in ("all", "prefill", "decode") if eff[w][ph]["steps"]}
                                          for w in M.WORKLOADS})
    hdr_up = "Upper: engine at sustained ceilings | Upper: engine at burst ceilings | Bound: advertised peaks"

    # ---------------- 2. commit cost measured in the harness
    out["harness"] = {}
    for hp in a.harness:
        h, f = load_harness(hp)
        first = {w: h["workloads"][w]["steps"] for w in M.WORKLOADS if w in h["workloads"]}
        ib, _, _ = by_workload(a.trace, ceil, first)
        mc = h.get("micro_commit_ms", {})
        print(f"## 2. Commit cost measured in the harness: {C.rel(f)} (decode steps pooled per commit: "
              f"{h.get('batch') or 'no'})\n")
        if mc:
            print("The harness's own micro-benchmark, ms per commit by tokens: " + ", ".join(
                f"{k}: {v:.3f}" for k, v in mc.items()) + "\n")
        print(f"| Workload | Steps | Commit GPU time (measured) | per step | vLLM execute time | Central estimate | {hdr_up} "
              "| Harness host side (Python; not in the estimate) |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        rows = {}
        for w in M.WORKLOADS:
            if w not in h["workloads"]:
                continue
            x = h["workloads"][w]
            ex = x["vllm_exec_ms"]
            assert abs(ex / 1e3 - ib[w]["exec_s"]) < 1e-3 * max(1.0, ex / 1e3), (w, ex, ib[w]["exec_s"])
            cm = x["commit_ms"]
            u = upper_cols(cm, w, ib)
            rows[w] = dict(steps=x["steps"], commit_ms=cm, vllm_exec_ms=ex, host_ms=x.get("host_ms"), **u,
                           **{f"F_{k}": ib[w][f"F_{k}"] for k in SETS})
            print(f"| {w} | {x['steps']} | {cm:.1f} ms | {1e3 * cm / x['steps']:.0f} µs | {ex / 1e3:.2f} s | {pct(u['central'])} | "
                  + " | ".join(f"{pct(u[k])} (x{ib[w][f'F_{k}']:.2f})" for k in SETS)
                  + f" | {x.get('host_ms', float('nan')):.0f} ms ({pct(x.get('host_ms', 0) / ex)}) |")
        rg = lambda k: f"{pct(min(r[k] for r in rows.values()))}–{pct(max(r[k] for r in rows.values()))}"
        print(f"\nRange over the workloads: central {rg('central')}; upper {rg('sustained')} (sustained), {rg('burst')} "
              f"(burst); bound {rg('advertised')}.\n")
        out["harness"][C.rel(f)] = dict(batch=h.get("batch"), micro_commit_ms=mc, workloads=rows)

    # ---------------- 3. commit cost from the measured cost curve, every recorded step
    if os.path.exists(a.commit):
        cc = json.load(open(a.commit))
        f = cc["fits"]
        fa, fl = f["after_forward.total"], f["alone.total"]
        print("## 3. Commit cost from the measured cost curve, every recorded step\n")
        print(f"Measured per commit (records kernel + ledger root; {cc['method']['rounds']} rounds, medians): alone "
              f"{fl['fixed_ms_one_token']:.3f} ms for one token, {fl['intercept_ms_from_512']:.3f} ms + "
              f"{fl['per_token_us_from_512']:.3f} µs per token from 512 tokens; right after a forward of the same size "
              f"{fa['fixed_ms_one_token']:.3f} ms for one token (median up to 128 tokens {fa['floor_ms_up_to_128']:.3f} ms), "
              f"{fa['intercept_ms_from_512']:.3f} ms + {fa['per_token_us_from_512']:.3f} µs per token from 512 tokens. "
              "The table uses the after-forward curve (linear between measured token counts).\n")
        curve = M.commit_curve(cc, "after_forward", "total")
        curve_rb = M.commit_curve(cc, "after_forward", "total_with_readback")
        st_pts = sorted((int(k), v["stage_copy_ms"]["median"]) for k, v in cc["by_tokens"].items() if v.get("stage_copy_ms"))
        stage = (np.array([p[0] for p in st_pts], float), np.array([p[1] for p in st_pts]))
        print("| Workload | Steps | vLLM execute time | One commit per step: GPU time | Central | Upper (sustained) | "
              "Upper (burst) | Central incl. read-back | Decode steps pooled 8 per commit: commits | GPU time incl. staging "
              "copies | Central | Upper (sustained) | Upper (burst) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        out["model_commit"] = {}
        for w in M.WORKLOADS:
            tr = M.load_trace(a.trace, w)
            n0, _ = M.commit_groups(tr, 0)
            c0 = float(M.interp_ms(curve, n0).sum())
            c0rb = float(M.interp_ms(curve_rb, n0).sum())
            n8, _ = M.commit_groups(tr, 8)
            pooled = tr["decode_only"] & (tr["n"] <= 256) & (tr["n"] > 0)
            c8 = float(M.interp_ms(curve, n8).sum() + M.interp_ms(stage, tr["n"][pooled]).sum())
            u0, u0rb, u8 = upper_cols(c0, w, full), upper_cols(c0rb, w, full), upper_cols(c8, w, full)
            out["model_commit"][w] = dict(steps=len(tr["n"]), commits_one_per_step=len(n0), commits_pooled8=len(n8),
                                          one_per_step_ms=c0, one_per_step=u0, with_readback=u0rb, pooled8_ms=c8, pooled8=u8)
            print(f"| {w} | {len(tr['n'])} | {full[w]['exec_s']:.2f} s | {c0:.1f} ms | {pct(u0['central'])} | "
                  f"{pct(u0['sustained'])} | {pct(u0['burst'])} | {pct(u0rb['central'])} | {len(n8)} | {c8:.1f} ms | "
                  f"{pct(u8['central'])} | {pct(u8['sustained'])} | {pct(u8['burst'])} |")
        print()

    # ---------------- 4. pause gates
    if os.path.exists(a.gates):
        g = json.load(open(a.gates))
        tab = M.gemm_seconds_table(ceil)
        bt = g["by_tokens"]
        print("## 4. Pause gates\n")
        print(f"Measured cost per gate inside a CUDA graph between real-shaped GEMMs (median over {g['method']['rounds']} "
              "rounds, min–max), between uncut GEMMs / between GEMM pieces: " + "; ".join(
                  f"{k} tokens {v['us_per_gate']['median']:.2f} ({v['us_per_gate']['min']:.2f}–{v['us_per_gate']['max']:.2f}) / "
                  f"{v['us_per_gate_cut']['median']:.2f} ({v['us_per_gate_cut']['min']:.2f}–{v['us_per_gate_cut']['max']:.2f}) µs"
                  for k, v in bt.items() if v.get("us_per_gate_cut")) + f". Graph of 321 gates alone: "
              f"{g['alone']['gate']['us_per_kernel']['median']:.2f} µs per gate ({g['alone']['noop']['us_per_kernel']['median']:.2f} "
              "µs per no-op kernel). The table takes the larger of the two medians at each token count.\n")
        cl = [f"{k} tokens {v['cut_ms']['median']:+.2f} ms ({v['cut_pct']['median']:+.1f}%), gates in the cut graph "
              f"{v['us_per_gate_cut']['median']:.2f} µs each" for k, v in bt.items() if v.get("cut_pct")]
        if cl:
            print("Cutting every GEMM into ~0.1 ms column pieces (stand-in forward without gates, vs uncut): " + "; ".join(cl) + ".\n")
        print("| Workload | Steps | vLLM execute time | Gates per step, uncut | Gate time | Central | Upper (sustained) | "
              "Upper (burst) | Gates per step, cut to ~0.1 ms | Gate time | Cutting time | Central | Upper (sustained) | "
              "Upper (burst) | Bound (advertised) | Gates per step, harness rule |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        out["gates"] = {}
        for w in M.WORKLOADS:
            tr = M.load_trace(a.trace, w)
            n = tr["n"].astype(float)
            gu = np.array([M.gates_per_step(int(k), "per_gemm") for k in tr["n"]], float)
            gm = np.array([M.gates_per_step(int(k), "measured", tab, int(r)) for k, r in zip(tr["n"], tr["nreq"])], float)
            gc = np.array([M.gates_per_step(int(k), "current") for k in tr["n"]], float)
            cu = gate_cost_us(g, n)
            t_u = float((gu * cu).sum() / 1e3)
            t_m = float((gm * cu).sum() / 1e3)
            t_cut = float(np.sum(np.where(gm > gu, cut_ms(g, n), 0.0)))
            uu, um = upper_cols(t_u, w, full), upper_cols(t_m + t_cut, w, full)
            out["gates"][w] = dict(gates_uncut=float(np.median(gu)), gates_cut_median=float(np.median(gm)),
                                   gates_cut_max=float(gm.max()), gates_harness_rule_median=float(np.median(gc)),
                                   gates_harness_rule_max=float(gc.max()), gate_ms_uncut=t_u, gate_ms_cut=t_m,
                                   cutting_ms=t_cut, uncut=uu, cut=um)
            print(f"| {w} | {len(n)} | {full[w]['exec_s']:.2f} s | {np.median(gu):.0f} | {t_u:.0f} ms | {pct(uu['central'])} | "
                  f"{pct(uu['sustained'])} | {pct(uu['burst'])} | median {np.median(gm):.0f}, max {gm.max():.0f} | {t_m:.0f} ms | "
                  f"{t_cut:.0f} ms | {pct(um['central'])} | {pct(um['sustained'])} | {pct(um['burst'])} | {pct(um['advertised'])} "
                  f"| median {np.median(gc):.0f}, max {gc.max():.0f} |")
        print()

    # ---------------- 5. the same costs over configuration A's bare wall time
    bare = {}                                     # (configuration, board) -> list of summary.json of measured runs
    if os.path.isdir(a.configs):
        for b in sorted(x for x in os.listdir(a.configs) if x.startswith("board_")):    # the survey's boards
            for run in sorted(os.listdir(os.path.join(a.configs, b))):
                d = os.path.join(a.configs, b, run)
                p = json.load(open(os.path.join(d, "provenance.json")))
                if p["role"].startswith("measured"):
                    bare.setdefault((p["configuration"], b), []).append(json.load(open(os.path.join(d, "summary.json"))))
    a_runs = {b: v for (c, b), v in bare.items() if c == "default"}
    if a_runs:
        wall = {w: float(np.median([s["workloads"][w]["seconds"] for v in a_runs.values() for s in v])) for w in M.WORKLOADS}
        n_a = sum(len(v) for v in a_runs.values())
        print("## 5. Online costs over vLLM's default configuration (A), bare wall time\n")
        print(f"Denominators: A = vLLM's defaults (V2 runner, async scheduling on), no hooks, each workload's wall time "
              f"from a GPU synchronize to a GPU synchronize, median over {n_a} warm runs on {len(a_runs)} board(s) "
              f"({', '.join(a_runs)}); B = the existing estimate's denominator, vLLM's execute time summed over the "
              "recorded trace's steps (configuration B: V2 runner, async scheduling off). Assumption: every cost is added "
              "in line to serving, with no overlap with vLLM's work and no contention, and adds no CPU work; gate counts "
              "follow the recorded trace's steps (configuration B), commit counts the steps of the trace each harness run "
              "replayed. A's wall time includes the host side and, "
              "in continuous, waiting for arrivals. Challenges: as many as the harness ran in that workload, honest ones "
              "only (one between steps, plus one during a step in long_prefill, continuous and pressure); challenge "
              "frequency is out of scope. Each challenge's cost is its GPU time as the harness measured it (between steps: "
              "the full challenge; during a step: the prover's response time, pause included).\n")
        print("| Workload | A bare wall time (s), per board: median [min–max] | A, all boards: median | Engine steps, A "
              "(engine.step() calls) / trace | B execute time, trace (s) | B bare wall time (s) |")
        print("|---|---|---|---|---|---|")
        tsteps = {w: full[w]["steps"] for w in M.WORKLOADS}
        for w in M.WORKLOADS:
            pb = "; ".join(f"{b} {np.median([s['workloads'][w]['seconds'] for s in v]):.2f} "
                           f"[{min(s['workloads'][w]['seconds'] for s in v):.2f}–{max(s['workloads'][w]['seconds'] for s in v):.2f}]"
                           for b, v in a_runs.items())
            st_a = sorted({s["workloads"][w]["steps"] for v in a_runs.values() for s in v})
            bb = [s["workloads"][w]["seconds"] for (c, b), v in bare.items() if c == "v2_sync" for s in v]
            bbs = f"{np.median(bb):.2f}" if bb else "-"
            print(f"| {w} | {pb} | {wall[w]:.2f} | {'–'.join(map(str, (st_a[0], st_a[-1]) if len(st_a) > 1 else st_a))} / "
                  f"{tsteps[w]} | {full[w]['exec_s']:.2f} | {bbs} |")
        sh = lambda ms, w: (pct(ms / (full[w]["exec_s"] * 1e3)), pct(ms / (wall[w] * 1e3)))
        out["over_default"] = dict(a_wall_s=wall, a_runs=n_a, boards=list(a_runs), harness={})
        if "gates" in out:
            print("\nPause gates (the section 4 estimate; the same for every harness run):\n")
            print("| Workload | Gate time, uncut (ms) | over B execute (existing) | over A wall | Gates cut to ~0.1 ms + "
                  "cutting (ms) | over B execute (existing) | over A wall |")
            print("|---|---|---|---|---|---|---|")
            for w in M.WORKLOADS:
                gx = out["gates"][w]
                gu, gcut = gx["gate_ms_uncut"], gx["gate_ms_cut"] + gx["cutting_ms"]
                print(f"| {w} | {gu:.0f} | {sh(gu, w)[0]} | {sh(gu, w)[1]} | {gcut:.0f} | {sh(gcut, w)[0]} | {sh(gcut, w)[1]} |")
        def costs(h):
            """Per workload: commit GPU time, the honest challenges' GPU time, the uncut gates (section 4), shares."""
            rows = {}
            for w in M.WORKLOADS:
                if w not in h["workloads"]:
                    continue
                cm = h["workloads"][w]["commit_ms"]
                ch = [v for k, v in h["challenges"].items() if (k == w or k.startswith(f"{w}_step")) and "cheat" not in k]
                cms = sum(v["response_ms"] if "parked_gate" in v else v["ms_mode1"] for v in ch)
                gu = out["gates"][w]["gate_ms_uncut"] if "gates" in out else 0.0
                tot = cm + gu + cms
                rows[w] = dict(commit_ms=cm, challenges=len(ch), challenge_ms=cms, gates_uncut_ms=gu,
                               commit_over_a=cm / (wall[w] * 1e3), challenge_over_a=cms / (wall[w] * 1e3),
                               total_over_a=tot / (wall[w] * 1e3), total_over_b=tot / (full[w]["exec_s"] * 1e3))
            return rows

        def ab(vals):
            return vals[0] if len(set(vals)) == 1 else " / ".join(vals)

        cur = [load_harness(hp) for hp in a.harness_v1]
        if cur:
            cr = [costs(h) for h, _ in cur]
            print(f"\nHarness runs on the trace of results/vllm_trace_v1 with the prover's layout commitment, one "
                  f"commit per step (the current result; where the runs differ, "
                  f"{' / '.join(C.rel(os.path.dirname(f)) for _, f in cur)}). Their commits follow that trace's steps "
                  "(vLLM's V1 runner with synchronous scheduling, configuration C of tables.py section 13, on the same "
                  "workloads token for token), so B's execute time is not their denominator; the gates are the section 4 "
                  "estimate on the recorded trace's steps.\n")
            print("| Workload | Commit GPU time (ms) | over A wall | Challenges: n, GPU time (ms) | over A wall | "
                  "Commit + uncut gates + challenges: over A wall |")
            print("|---|---|---|---|---|---|")
            for w in M.WORKLOADS:
                x = [r[w] for r in cr if w in r]
                print(f"| {w} | {ab([format(v['commit_ms'], '.1f') for v in x])} | "
                      f"{ab([pct(v['commit_over_a']) for v in x])} | "
                      f"{ab([str(v['challenges']) + ', ' + format(v['challenge_ms'], '.2f') for v in x])} | "
                      f"{ab([pct(v['challenge_over_a']) for v in x])} | {ab([pct(v['total_over_a']) for v in x])} |")
            for (h, f), r in zip(cur, cr):
                out["over_default"]["harness"][C.rel(f)] = r
        prev = [load_harness(hp) for hp in a.harness_v1_prev]
        if prev:
            print("\nPrevious measurement on the same trace (the verifier's setup record, decode steps committed 8 at a "
                  "time), range over the five workloads:\n")
            print("| Harness run | Commit: over A wall | Challenges: n, over A wall | Commit + uncut gates + challenges: "
                  "over A wall |")
            print("|---|---|---|---|")
            for h, f in prev:
                rows = costs(h)
                rg = lambda k: f"{pct(min(r[k] for r in rows.values()))}–{pct(max(r[k] for r in rows.values()))}"  # noqa: E731
                print(f"| {C.rel(os.path.dirname(f))} | {rg('commit_over_a')} | "
                      f"{sum(r['challenges'] for r in rows.values())}, {rg('challenge_over_a')} | {rg('total_over_a')} |")
                out["over_default"]["harness"][C.rel(f)] = rows
        print("\nEarlier harness runs (older code; the trace results/vllm_trace, no longer replayed), range over the five "
              "workloads:\n")
        print("| Harness run (decode steps pooled per commit) | Commit: over B execute (existing) | over A wall | "
              "Challenges: n, over A wall | Commit + uncut gates + challenges: over B execute | over A wall |")
        print("|---|---|---|---|---|---|")
        for hp in a.harness:
            h, f = load_harness(hp)
            rows = costs(h)
            rg = lambda k: f"{pct(min(r[k] for r in rows.values()))}–{pct(max(r[k] for r in rows.values()))}"  # noqa: E731
            cb = [r["commit_ms"] / (full[w]["exec_s"] * 1e3) for w, r in rows.items()]
            print(f"| {C.rel(f)} ({h.get('batch') or 'no'}) | {pct(min(cb))}–{pct(max(cb))} | {rg('commit_over_a')} | "
                  f"{sum(r['challenges'] for r in rows.values())}, {rg('challenge_over_a')} | {rg('total_over_b')} | "
                  f"{rg('total_over_a')} |")
            out["over_default"]["harness"][C.rel(f)] = rows
        print()
    if a.json:
        hs = {C.rel(f): C.sha256(f) for f in [x if x.endswith(".json") else os.path.join(x, "results.json") for x in a.harness]}
        hs.update({C.rel(os.path.join(a.trace, f)): C.sha256(os.path.join(a.trace, f)) for f in sorted(os.listdir(a.trace))
                   if f.startswith(("steps_", "trace_"))})
        out["inputs"].update(hs)
        json.dump(dict(kind="tables", **C.meta(__file__, gpu=False), **out), open(a.json, "w"), indent=1)
        print(f"wrote {C.rel(a.json)}")


if __name__ == "__main__":
    main()
