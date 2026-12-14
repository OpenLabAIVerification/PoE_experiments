"""Per-step quantities of vLLM's recorded steps (results/vllm_trace) and the cost models built on the measured rows.

Work of one engine step (what any engine must do for the same scheduled tokens; counted, not measured):
  FLOPs  = 2 x 31.21e9 (decoder-layer linear weights) x tokens                         [linear]
         + 2 x 0.778e9 (lm_head) x requests in the step (vLLM computes logits for each request's last scheduled token)
         + 4 x 64 heads x 128 x 64 layers x sum over the step's tokens of (position + 1)    [attention: QK^T and PV]
         Left out: norms, rotary, SiLU, softmax, residual adds, sampling (element-wise, small next to the above).
  bytes  = every weight read once except the embedding table (63.97 GB: layers, norms, lm_head)
         + the embedding rows of the step's tokens (10 KiB each)
         + every scheduled request's keys and values up to its last position in the step, all layers
           (256 KiB per position: the earlier context is read, the step's own positions are written)
         Left out: activations (they need not leave the chip for decode; for prefill the step is compute-bound).
Ideal time of the step on a card with ceilings (G FLOP/s, B bytes/s): max(FLOPs / G, bytes / B) (perfect overlap of
compute and memory traffic; a lower bound for any engine). vLLM's time: its measured execute time of the step.
"""
import json
import os

import numpy as np

import common as C

WORKLOADS = ["single_decode", "long_prefill", "batch_decode", "continuous", "pressure"]
WEIGHT_BYTES_READ = 2 * (C.LAYERS * C.LAYER_LINEAR + C.NORM_PARAMS + C.EMBED)   # all but the embedding table
LINEAR_FLOP_PER_TOKEN = 2 * C.LAYERS * C.LAYER_LINEAR
LM_FLOP_PER_ROW = 2 * C.EMBED


def default_trace():
    return os.path.join(C.ROOT, "results", "vllm_trace")


def load_trace(d, w):
    """Per step: tokens, requests, positions, slots, vLLM's times. Returns a dict of numpy arrays plus 'writes' (list
    of per-step (n, 3) arrays: request, position, slot)."""
    z = np.load(os.path.join(d, f"trace_{w}.npz"))
    lens, writes = z["lens"], z["writes"]
    off = np.concatenate([[0], np.cumsum(lens)])
    rows = [json.loads(l) for l in open(os.path.join(d, f"steps_{w}.jsonl"))]
    assert len(rows) == len(lens)
    n = lens.astype(np.int64)
    nreq = np.zeros(len(n), np.int64)
    ctx_kv = np.zeros(len(n), np.int64)                   # sum over requests of (last position + 1)
    pairs = np.zeros(len(n), np.int64)                    # sum over tokens of (position + 1)
    per = []
    for i in range(len(n)):
        wi = writes[off[i]:off[i + 1]]
        per.append(wi)
        if len(wi) == 0:
            continue
        req, pos = wi[:, 0], wi[:, 1]
        pairs[i] = int((pos + 1).sum())
        u, inv = np.unique(req, return_inverse=True)
        mx = np.full(len(u), -1, np.int64)
        np.maximum.at(mx, inv, pos)
        nreq[i] = len(u)
        ctx_kv[i] = int((mx + 1).sum())
    g = lambda k, dflt=0: np.array([r.get(k, dflt) for r in rows], dtype=float)
    return dict(n=n, nreq=nreq, ctx_kv=ctx_kv, pairs=pairs, exec_ms=g("exec_ms"), step_ms=g("step_ms"),
                prefill_tokens=g("prefill_tokens").astype(np.int64), decode_only=g("prefill_tokens") == 0,
                writes=per)


def work(tr):
    """FLOPs and bytes per step (see the module docstring)."""
    fl_lin = LINEAR_FLOP_PER_TOKEN * tr["n"].astype(float)
    fl_lm = LM_FLOP_PER_ROW * tr["nreq"].astype(float)
    fl_att = C.ATTN_FLOP_PER_PAIR * tr["pairs"].astype(float)
    by_w = np.where(tr["n"] > 0, WEIGHT_BYTES_READ, 0).astype(float) + 2.0 * C.HIDDEN * tr["n"]
    by_kv = C.KV_BYTES_PER_TOKEN * tr["ctx_kv"].astype(float)
    return dict(flop=fl_lin + fl_lm + fl_att, flop_linear=fl_lin, flop_lm=fl_lm, flop_attn=fl_att,
                bytes=by_w + by_kv, bytes_weights=by_w, bytes_kv=by_kv)


def ideal_seconds(wk, tflops, tb_s):
    tc = wk["flop"] / (tflops * 1e12)
    tm = wk["bytes"] / (tb_s * 1e12)
    return np.maximum(tc, tm), tc, tm


def ceilings_sets(ceil_row):
    """Three ceiling sets, each (GEMM TFLOPS, read TB/s):
    sustained   best cuBLAS BF16 GEMM and best read held for seconds back to back (the card at its 400 W cap, as
                vLLM runs it): the central estimate;
    burst       best in the first ~40 ms after a rest (GEMM) or one read pass after a rest, before the cap lowers the
                clock: the worst case among measured figures;
    advertised  datasheet peaks (835.5 TFLOPS dense BF16, 3.9 TB/s), raised to any measured figure above them: a
                bound no engine on this card can beat."""
    c = ceil_row["ceilings"]
    sus = dict(tflops=c["gemm_tflops_sustained"], tb_s=c["read_tb_s_sustained"])
    bur = dict(tflops=max(c["gemm_tflops_rested"], sus["tflops"]), tb_s=max(c["read_tb_s_rested"], sus["tb_s"]))
    adv = dict(tflops=max(c["advertised"]["bf16_dense_tflops"], bur["tflops"]), tb_s=max(c["advertised"]["hbm_tb_s"], bur["tb_s"]))
    return dict(sustained=sus, burst=bur, advertised=adv)


# ---------------------------------------------------------------- pause gates: how many per step
def pieces_current_rule(n):
    """scripts/run_harness.py pieces_for = src/prover.py act_pieces (14 Dec 2026), applied to every GEMM."""
    return 1 if n <= 256 else 4 if n <= 1024 else 16 if n <= 2048 else 32


def gemm_seconds_table(ceil_row):
    """GEMM name -> (m grid, seconds per GEMM) from the ceilings sweep (medians, back to back under the power cap);
    lm_head included if the sweep has it."""
    out = {}
    for name in list(C.GEMMS) + ["lm_head"]:
        xs = sorted((r["m"], r["seconds"]["median"]) for r in ceil_row["gemm_sweep"] if r["gemm"] == name)
        if xs:
            out[name] = (np.array([x[0] for x in xs], float), np.array([x[1] for x in xs], float))
    return out


def gemm_seconds(tab, name, n):
    m, t = tab[name]
    return float(np.interp(n, m, t)) if n <= m[-1] else float(t[-1] * n / m[-1])


def pieces_measured_rule(tab, n, lm_rows=None, limit_s=1e-4):
    """Per GEMM: about ceil(time / limit_s) column pieces (blocks of whole multiples of 64 columns) at the measured
    speed for n tokens, so that no piece runs much over ~limit_s; lm_head on lm_rows rows (default: n if n <= 256,
    else 1). Returns {name: requested pieces}; the actual count is len(C.col_blocks(N, p))."""
    p = {name: max(1, int(np.ceil(gemm_seconds(tab, name, n) / limit_s))) for name in C.GEMMS}
    if "lm_head" in tab:
        r = lm_rows if lm_rows is not None else (n if n <= 256 else 1)
        p["lm_head"] = max(1, int(np.ceil(gemm_seconds(tab, "lm_head", r) / limit_s)))
    return p


def gates_per_step(n, rule, tab=None, lm_rows=None):
    """Gates of one vLLM step of n tokens: one before every GEMM piece and every KV write in each of the 64 layers
    (qkv, KV write, o_proj, gate_up, down) and one before (every piece of) lm_head.
    rule: 'per_gemm' (nothing cut), 'current' (each layer GEMM in pieces_current_rule(n) pieces, lm_head whole),
    'measured' (pieces_measured_rule, lm_head included)."""
    if n <= 0:
        return 0
    if rule == "per_gemm":
        return C.LAYERS * 5 + 1
    if rule == "current":
        return C.LAYERS * (4 * pieces_current_rule(n) + 1) + 1
    p = pieces_measured_rule(tab, n, lm_rows)
    lay = sum(len(C.col_blocks(C.GEMMS[g][1], p[g])) for g in C.GEMMS)
    lm = len(C.col_blocks(C.VOCAB, p.get("lm_head", 1)))
    return C.LAYERS * (lay + 1) + lm


# ---------------------------------------------------------------- commit cost model (from commit_cost rows)
def commit_curve(row, condition="after_forward", part="total"):
    """(tokens, ms) medians of the per-commit GPU work (records kernel + ledger root) from a commit_cost row."""
    xs = sorted((int(k), v[condition][part]["median"]) for k, v in row["by_tokens"].items())
    return np.array([x[0] for x in xs], float), np.array([x[1] for x in xs], float)


def interp_ms(curve, n):
    m, t = curve
    n = np.asarray(n, float)
    out = np.interp(n, m, t)
    big = n > m[-1]
    if np.any(big):                                          # beyond the grid: the last slope
        slope = (t[-1] - t[-2]) / (m[-1] - m[-2])
        out = np.where(big, t[-1] + slope * (n - m[-1]), out)
    return out


def commit_groups(tr, k, stage_rows=2048, small=256):
    """The commits of the harness's batching rule (prover.Image.step / flush): decode-only steps of <= small tokens
    are pooled, k steps at a time; a pool is flushed before a step that is not such a step, before it would exceed
    stage_rows rows, before a slot it holds is written again, and at the end. k = 0: one commit per step.
    Returns (tokens per commit, number of pooled steps per commit)."""
    n, dec, W = tr["n"], tr["decode_only"], tr["writes"]
    commits, steps = [], []
    pend_n, pend_steps, pend_slots = 0, 0, set()
    for i in range(len(n)):
        if n[i] == 0:
            continue
        batch = k > 0 and dec[i] and n[i] <= small
        sl = W[i][:, 2]
        if pend_n and (not batch or pend_steps >= k or pend_n + n[i] > stage_rows or any(int(s) in pend_slots for s in sl)):
            commits.append(pend_n)
            steps.append(pend_steps)
            pend_n, pend_steps, pend_slots = 0, 0, set()
        if not batch:
            commits.append(int(n[i]))
            steps.append(1)
            continue
        pend_n += int(n[i])
        pend_steps += 1
        pend_slots.update(int(s) for s in sl)
    if pend_n:
        commits.append(pend_n)
        steps.append(pend_steps)
    return np.array(commits, float), np.array(steps, float)
