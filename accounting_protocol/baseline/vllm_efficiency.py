"""How close vLLM's measured steps come to this card's ceilings (computed from rows, no GPU).

For every recorded vLLM step (results/vllm_trace: vLLM 0.28.1, Qwen3-32B BF16, CUDA graphs, one H100 NVL at 400 W;
5 workloads, 5,471 steps) the work any engine must do (model.py: FLOPs, bytes) and the ideal time at the ceilings of
baseline/results/ceilings.json, then vLLM's fraction of the ideal (efficiency = ideal time / vLLM's execute time) and
the factor by which an engine at the ceilings could be faster (vLLM's time / ideal time), per workload and phase
(prefill = steps that schedule prompt tokens, possibly with decode tokens; decode = steps with decode tokens only).

Three ceiling sets (model.ceilings_sets): sustained (best cuBLAS BF16 GEMM and read held back to back at the power
cap; central), burst (best right after a rest; worst case among measured figures), advertised (datasheet 835.5
TFLOPS dense BF16 and 3.9 TB/s; a bound).

    python baseline/vllm_efficiency.py [--trace results/vllm_trace] [--ceilings baseline/results/ceilings.json]
           [--out baseline/results/vllm_efficiency.json]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import model as M  # noqa: E402

C.register(M.__file__)


def summarise(tr, wk, ideal, sel):
    ex = tr["exec_ms"][sel] / 1e3
    st = tr["step_ms"][sel] / 1e3
    out = {}
    for nm, (t, tc, tm) in ideal.items():
        t, tc, tm = t[sel], tc[sel], tm[sel]
        f = ex / t
        out[nm] = dict(ideal_s=float(t.sum()), factor_sum=float(ex.sum() / t.sum()), factor_vs_step_time=float(st.sum() / t.sum()),
                       factor_per_step=C.stats(f), factor_p95=float(np.percentile(f, 95)) if len(f) else None,
                       efficiency_sum=float(t.sum() / ex.sum()),
                       compute_fraction_sum=float(tc.sum() / ex.sum()), memory_fraction_sum=float(tm.sum() / ex.sum()),
                       steps_compute_bound=int((tc > tm).sum()), steps_memory_bound=int((tc <= tm).sum()))
    return dict(steps=int(sel.sum()), tokens=int(tr["n"][sel].sum()), vllm_exec_s=float(ex.sum()),
                vllm_step_s=float(st.sum()), flop=float(wk["flop"][sel].sum()), flop_attention=float(wk["flop_attn"][sel].sum()),
                bytes=float(wk["bytes"][sel].sum()), bytes_kv=float(wk["bytes_kv"][sel].sum()),
                achieved_tflops=float(wk["flop"][sel].sum() / ex.sum() / 1e12) if ex.sum() else None,
                achieved_tb_s=float(wk["bytes"][sel].sum() / ex.sum() / 1e12) if ex.sum() else None, **out)


def compute(trace, ceil_row, first=None):
    """Per workload (optionally its first `first[w]` steps): totals and the summaries by phase."""
    sets = M.ceilings_sets(ceil_row)
    res = {}
    for w in M.WORKLOADS:
        tr = M.load_trace(trace, w)
        if first and first.get(w):
            k = first[w]
            tr = {key: (v[:k] if not isinstance(v, list) else v[:k]) for key, v in tr.items()}
        wk = M.work(tr)
        ideal = {nm: M.ideal_seconds(wk, s["tflops"], s["tb_s"]) for nm, s in sets.items()}
        allsel = np.ones(len(tr["n"]), bool)
        res[w] = dict(all=summarise(tr, wk, ideal, allsel),
                      prefill=summarise(tr, wk, ideal, ~tr["decode_only"]),
                      decode=summarise(tr, wk, ideal, tr["decode_only"]))
    return res, sets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", default=M.default_trace())
    ap.add_argument("--ceilings", default=os.path.join(C.BASE, "results", "ceilings.json"))
    ap.add_argument("--out", default=os.path.join(C.BASE, "results", "vllm_efficiency.json"))
    a = ap.parse_args()
    ceil = json.load(open(a.ceilings))
    res, sets = compute(a.trace, ceil)
    st = json.load(open(os.path.join(a.trace, "startup.json")))
    inputs = {C.rel(os.path.join(a.trace, f)): C.sha256(os.path.join(a.trace, f)) for f in sorted(os.listdir(a.trace))
              if f.startswith(("steps_", "trace_", "startup", "summary"))}
    inputs[C.rel(a.ceilings)] = C.sha256(a.ceilings)
    row = dict(kind="vllm_efficiency", **C.meta(__file__, gpu=False),
               inputs=inputs,
               vllm_trace=dict(vllm=st.get("vllm"), torch=st.get("torch"), gpu=st.get("gpu"), model=st.get("model"),
                               revision=st.get("revision"), cudagraph_mode=st.get("cudagraph_mode"),
                               max_num_batched_tokens=st.get("max_num_batched_tokens"),
                               time="exec_ms: host wall time of the model runner's execute_model (forward + lm_head; "
                                    "input preparation included; sampling not), synchronised before and after"),
               counted=dict(weight_bytes_read=M.WEIGHT_BYTES_READ, linear_flop_per_token=M.LINEAR_FLOP_PER_TOKEN,
                            lm_head_flop_per_request=M.LM_FLOP_PER_ROW, attention_flop_per_query_key_pair=C.ATTN_FLOP_PER_PAIR,
                            kv_bytes_per_position=C.KV_BYTES_PER_TOKEN, parameters=C.PARAMS),
               ceiling_sets=sets, ceilings_row=dict(date_utc=ceil.get("date_utc"), ceilings=ceil["ceilings"]),
               workloads=res)
    json.dump(row, open(a.out, "w"), indent=1)
    print("ceilings: " + "; ".join(f"{k} {v['tflops']:.1f} TFLOPS / {v['tb_s']:.3f} TB/s" for k, v in sets.items()))
    print("| Workload | Phase | Steps | vLLM exec s | Achieved TFLOPS | Achieved TB/s | Efficiency (sustained) | "
          "Factor Σ sustained | per-step median / p95 / max | Factor Σ burst | Factor Σ advertised |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for w in M.WORKLOADS:
        for ph in ("all", "prefill", "decode"):
            x = res[w][ph]
            if not x["steps"]:
                continue
            m = x["sustained"]
            fp = m["factor_per_step"]
            print(f"| {w} | {ph} | {x['steps']} | {x['vllm_exec_s']:.2f} | {x['achieved_tflops']:.0f} | {x['achieved_tb_s']:.2f} "
                  f"| {100 * m['efficiency_sum']:.1f}% | {m['factor_sum']:.2f} | {fp['median']:.2f} / {m['factor_p95']:.2f} / "
                  f"{fp['max']:.2f} | {x['burst']['factor_sum']:.2f} | {x['advertised']['factor_sum']:.2f} |")
    print(f"wrote {C.rel(a.out)}")


if __name__ == "__main__":
    main()
