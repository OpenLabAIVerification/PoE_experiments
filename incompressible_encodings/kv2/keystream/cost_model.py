"""Honest-cost and cheater-cost model for the keystream KV cards on the H100 NVL (KV round 2, 14 Dec 2026).

CPU only, standard library. Run with:  CUDA_VISIBLE_DEVICES="" python3 -I cost_model.py
Reads cone_count.out.json (written by cone_count.py in this folder). Writes cost_model.out.json and prints tables.

Sources of the constants (each tagged in the code):
  [NVL-m]  measured on the H100 NVL by the accounting protocol (accounting_protocol/, pull request #4: README.md,
           results/vllm_trace (steps, smi.csv), baseline/results/ceilings.json, and its design notes for the 1 KiB
           chain and the host relocation runs).
  [SXM-r]  measured on an H100 SXM on 7 Dec, from record/ (not re-measured): co-issue rate, energy per op,
           idle integer share phi.
  [est]    my estimate; [bound] a hard limit (spec issue rate, max clock, advertised bandwidth).
"""
import json
import math

cones = json.load(open("cone_count.out.json"))

# ---------------- constants ----------------
NSM = 132
F_MAX = 1.785e9                 # [NVL-m] max SM clock
ISSUE_SPEC = 128                # [bound] lane-ops per clock per SM (4 schedulers x 32 lanes)
COISSUE = 74.3                  # [SXM-r] measured IMAD:LOP3 1:1 co-issue, lane-ops/clk/SM
COISSUE_IMM = 110.0             # [est] with immediates / .reuse (SXM-r 2-source pair co-issued at 123.8)
R_BOUND = NSM * ISSUE_SPEC * F_MAX                      # 30.2 T lane-ops/s
R_EST = {f: NSM * COISSUE * f for f in (1.0e9, 1.3e9, 1.785e9)}

# accounting chain [NVL-m]
LANES, ROUNDS = 4224, 600
P128 = LANES * ROUNDS * 16                              # 40,550,400 probes of 128 B
P1K = LANES * ROUNDS * 2                                # 5,068,800 probes of 1 KiB
T128 = (1.851e-3, 1.875e-3)                             # full challenge, 128-B reads
T1K = (1.75e-3, 1.76e-3)                                # full challenge, 1 KiB reads (quick harness)
tp128 = sum(T128) / 2 / P128                            # ~45.9 ps per probe
tp1k = sum(T1K) / 2 / P1K                               # ~346 ps per probe
ROUND128 = sum(T128) / 2 / ROUNDS                       # ~3.1 us
CHALLENGED = 94304 * 2**20                              # bytes challenged (BF16-weight layout)
KV_SHARE = {"bf16_weights": 22108 / 94304, "fp8_weights": 50.76 * 1024 / 94304}
PAGE = 64 * 1024
probes_per_page_128 = P128 * 128 / CHALLENGED * (PAGE / 128)     # per 64 KiB page per challenge
probes_per_page_1k = P1K * 1024 / CHALLENGED * (PAGE / 1024)

# vLLM on the NVL, Qwen3-32B BF16 [NVL-m]: step times (ms) and KV bytes
KV_TOKEN = 256 * 1024
STEP = {"b1_1k": 20.83, "b1_30k": 23.5, "b32_640": 23.9, "b40_kvfull": 31.4}
# power and clock while streaming at the cap [NVL-m]: GEMV m=1..8 at 2.87-3.28 TB/s, 397.8-399.7 W, 1,080-1,440 MHz
P_CAP, P_IDLE = 398.0, (62.0, 93.0)         # idle: 62 W before load, 92.6 W with a context (nvl_constants item 1) [NVL-m]
BW_STREAM = (2.5e12, 3.26e12)               # KV attention stream: 2.4-2.8 TB/s inferred from the steps; read 3.26 held
E_OP = {"low": 10e-12, "central": 12e-12, "high": 16e-12}
# [SXM-r] 12-18 pJ; NVL preliminary (nvl_constants item 1, quick mode, 14 Dec 19:08 UTC): IMAD 15.7, LOP3 14.7,
# SHF 15.6, IADD3 14.5 pJ per lane-op above idle at 1,785 MHz; 10-12 pJ = [est] at the capped clock (lower voltage)

# ---------------- honest cost ----------------
def kv_time_share():
    """KV attention's share of the decode step [est from NVL-m anchors]."""
    bw_b1 = ((30016 - 1280) * KV_TOKEN) / ((STEP["b1_30k"] - STEP["b1_1k"]) * 1e-3)          # ~2.8 TB/s
    t0_b32 = STEP["b32_640"] - (32 * 640 * KV_TOKEN) / 2.4e12 * 1e3
    bw_b40 = ((88416 - 32 * 640) * KV_TOKEN) / ((STEP["b40_kvfull"] - STEP["b32_640"]) * 1e-3)  # ~2.4 TB/s
    out = {"bw_kv_b1": bw_b1, "bw_kv_b40": bw_b40, "t0_b32_ms": t0_b32}
    def share(B, ctx, bw, t0):
        tkv = B * ctx * KV_TOKEN / bw * 1e3
        return tkv / (t0 + tkv), t0 + tkv
    t0_b1 = STEP["b1_1k"] - 1280 * KV_TOKEN / bw_b1 * 1e3
    out["grid"] = {
        "decode b1 1k": share(1, 1024, bw_b1, t0_b1),
        "decode b1 8k": share(1, 8192, bw_b1, t0_b1),
        "decode b1 32k": share(1, 32768, bw_b1, t0_b1),
        "decode b64 1k": share(64, 1024, bw_b40, t0_b32 + 0.6),
        "decode KV-full, BF16 weights (b40, 88k tokens)": share(1, 88416, bw_b40, t0_b32 + 0.4),
        # FP8 weights: 32 GB of weights at ~2.9 TB/s [est], pool 207,904 tokens [NVL-m]
        "decode KV-full, FP8 weights (207k tokens)": share(1, 207904, bw_b40, 32.03 * 2**30 / 2.9e12 * 1e3 + 0.8),
    }
    return out


def attention_multiplier(ops_per_B, extra_B_per_B=0.0, e_extra=4e-12, extra_reads=0.0):
    """Energy model at the cap: a = 1 + (k e_op + d e_d) / e_B, e_B = (P_cap - P_idle)/BW; plus extra reads.
    Issue model: a_issue = k BW / (NSM c f). Returns low / central / high (max of both models)."""
    res = {}
    for name, e_op, p_idle, bw, c, f in (("low", E_OP["low"], P_IDLE[0], BW_STREAM[0], COISSUE_IMM, 1.6e9),
                                         ("central", E_OP["central"], 80.0, 2.8e12, COISSUE, 1.3e9),
                                         ("high", E_OP["high"], P_IDLE[1], BW_STREAM[1], COISSUE, 1.1e9)):
        e_B = (P_CAP - p_idle) / bw
        a_energy = 1 + (ops_per_B * e_op + extra_B_per_B * e_extra) / e_B
        a_issue = max(1.0, ops_per_B * bw / (NSM * c * f))
        res[name] = max(a_energy, a_issue) * (1 + extra_reads)
        res[name + "_parts"] = dict(e_B_pJ=e_B * 1e12, a_energy=a_energy, a_issue=a_issue)
    return res


DESIGNS = {
    # ops per KV byte read (card), DSMEM B/B, extra reads
    "KVT-12": dict(ops=4.62, dsmem=0.0, extra_reads={"b1": 0.0, "b64": 0.0}),
    "KVT-C L13": dict(ops=4.97, dsmem=0.5, extra_reads={"b1": 0.0, "b64": 0.0}),
    "KVT-C L14": dict(ops=5.28, dsmem=0.75, extra_reads={"b1": 0.0, "b64": 0.0}),
    # card: predecessor block per split: +1.6% (b64 1k), +3.2% (b1 32k), +12.9% (b1 8k)
    "KV-CFB-2L": dict(ops=7.12, dsmem=0.0, extra_reads={"b1": 0.032, "b64": 0.016}),
}


def honest_tables():
    ks = kv_time_share()
    out = {"kv_share": ks, "designs": {}}
    for d, p in DESIGNS.items():
        rows = {}
        for g, (x, t) in ks["grid"].items():
            xr = p["extra_reads"]["b64"] if ("b64" in g or "KV-full" in g) else p["extra_reads"]["b1"]
            a = attention_multiplier(p["ops"], p["dsmem"], extra_reads=xr)
            rows[g] = dict(kv_share=x, step_ms=t,
                           attention={k: a[k] for k in ("low", "central", "high")},
                           step={k: 1 + x * (a[k] - 1) for k in ("low", "central", "high")})
        # prefill: encode at write (pad generation on new KV) and decode of the encoded prefix into a scratch
        # 2k one-shot: ~300 ms [est from 143 ms at 1k, 1233 ms at 8k]; 16k: two 8k chunks 1356 + 1696 ms [NVL-m]
        pf = {}
        for name, t_s, kv_bytes in (("prefill 2k", 0.30, 2048 * KV_TOKEN),
                                    ("prefill 16k (2 chunks of 8k)", 3.05, (16384 + 8192) * KV_TOKEN)):
            r = {}
            for k in ("low", "central", "high"):
                e = kv_bytes * p["ops"] * E_OP[k]
                r[k] = 1 + e / (P_CAP - 80.0) / t_s
            pf[name] = r
        rows.update({k: dict(step=v) for k, v in pf.items()})
        out["designs"][d] = rows
    # geometric mean over the round-2 grid points that fit (b64 at 8k and 32k do not fit the pool)
    for d, rows in out["designs"].items():
        pts = ["decode b1 1k", "decode b1 8k", "decode b1 32k", "decode b64 1k", "prefill 2k",
               "prefill 16k (2 chunks of 8k)"]
        out["designs"][d]["GM (fitting grid points)"] = {
            k: math.exp(sum(math.log(rows[q]["step"][k]) for q in pts) / len(pts)) for k in ("low", "central", "high")}
    return out


# ---------------- cheater cost ----------------
def omega(ops, tprobe, R):
    return ops / R / tprobe


def cheater_tables():
    out = {}
    cases = {
        "KVT-12": dict(c128=(cones["kvt12_line_first_bits_bestcase_total_card"],
                             cones["kvt12_line_first_bits_random_card"]["mean"]),
                       c1k=(cones["kvt12_1KiB_tokenmajor_bits0-5_card"]["min"],
                            cones["kvt12_1KiB_tokenmajor_bits0-5_card"]["mean"]),
                       page=cones["kvt12_whole_page_card"]),
        "KVT-C L13": dict(c128=(cones["kvtc_L13_line_bestcase_card"], cones["kvtc_L13_line_random_card"]["mean"]),
                          c1k=(cones["kvtc_L13_1KiB_bits0-5_card"]["min"], cones["kvtc_L13_1KiB_bits0-5_card"]["mean"]),
                          page=cones["kvtc_L13_whole_block_card"]),
        "KVT-C L14": dict(c128=(cones["kvtc_L14_line_bestcase_card"], cones["kvtc_L14_line_random_card"]["mean"]),
                          c1k=(cones["kvtc_L14_1KiB_bits0-5_card"]["min"], cones["kvtc_L14_1KiB_bits0-5_card"]["mean"]),
                          page=cones["kvtc_L14_whole_block_card"]),
    }
    for d, c in cases.items():
        r = {}
        for kind, (cmin, cmean), tp, nprobe in (("128B", c["c128"], tp128, LANES * 16),
                                                 ("1KiB", c["c1k"], tp1k, LANES * 2)):
            om_bound = omega(cmin, tp, R_BOUND)
            om_est = {f"{f/1e9:.3g}GHz": omega(cmean, tp, R) for f, R in R_EST.items()}
            r[kind] = dict(cone_ops_min=cmin, cone_ops_mean=cmean,
                           cone_ns_bound=cmin / R_BOUND * 1e9,
                           cone_ns_est={k: cmean / R * 1e9 for k, R in
                                        ((f"{f/1e9:.3g}GHz", R) for f, R in R_EST.items())},
                           omega_bound=om_bound, omega_est=om_est,
                           probes_per_round=nprobe)
        out[d] = r
    # KV-CFB-2L: bytes-priced hits (16 KiB predecessor) plus a compute cone; seeds compute only
    sig = 16 * 1024
    r = {}
    for kind, tp, cm in (("128B", tp128, cones["cfb2l_line_bits7-9"]), ("1KiB", tp1k, cones["cfb2l_1KiB_bits4-9"])):
        bytes_bound = sig / 3.9e12 / tp
        bytes_est = sig / 3.26e12 / tp
        comp_bound = cm["min"] / R_BOUND / tp
        comp_est = cm["mean"] / R_EST[1.0e9] / tp
        r[kind] = dict(omega_bytes_bound=bytes_bound, omega_bytes_est=bytes_est,
                       omega_compute_bound=comp_bound, omega_compute_est_1GHz=comp_est,
                       omega_bound=max(bytes_bound, comp_bound), omega_est=max(bytes_est, comp_est))
    seed_ops = 68.9e3
    r["seed_128B"] = dict(omega_bound=seed_ops / R_BOUND / tp128, omega_est_1GHz=seed_ops / R_EST[1.0e9] / tp128)
    # free share inside the chain's spare bus share: (3.26 held - 2.77 chain) TB/s x answer time / 16 KiB
    spare = (3.26e12 - 5.19e9 / (sum(T128) / 2)) * (sum(T128) / 2)
    r["s_free_spare_bus"] = spare / sig / P128
    out["KV-CFB-2L"] = r
    return out


def s_points(om, phi=(0.0, 0.15), margins=(0.10, 0.40)):
    """T_c/T_h = 1 + max(0, om*s - phi). Undetected: T_c <= 1+m. 3x: T_c >= 3(1+m)."""
    res = {}
    for m in margins:
        for ph in phi:
            res[f"m={m:.2f},phi={ph:.2f}"] = dict(s_undetected=(m + ph) / om, s_3x=(3 * (1 + m) - 1 + ph) / om)
    return res


def gate_tables(ch):
    out = {}
    for d in ("KVT-12", "KVT-C L13", "KVT-C L14"):
        for kind in ("128B", "1KiB"):
            ob = ch[d][kind]["omega_bound"]
            oe = ch[d][kind]["omega_est"]
            out[f"{d} {kind}"] = dict(
                bound=s_points(ob), est_1GHz=s_points(oe["1GHz"]), est_1785MHz=s_points(oe["1.78GHz"]),
                store_nothing_all_KV={lay: dict(bound=1 + ob * sh, est_1GHz=1 + oe["1GHz"] * sh)
                                      for lay, sh in KV_SHARE.items()})
    for kind in ("128B", "1KiB"):
        ob, oe = ch["KV-CFB-2L"][kind]["omega_bound"], ch["KV-CFB-2L"][kind]["omega_est"]
        out[f"KV-CFB-2L {kind}"] = dict(bound=s_points(ob), est=s_points(oe),
                                        store_nothing_all_KV={lay: dict(bound=1 + ob * sh, est=1 + oe * sh)
                                                              for lay, sh in KV_SHARE.items()})
    return out


def per_round(ch):
    """Extra time per round and over 600 rounds at s = 0.1%, 1%, all KV (BF16 layout), 128-B chain."""
    out = {}
    for d in ("KVT-12", "KVT-C L13", "KVT-C L14"):
        c = ch[d]["128B"]
        rows = {}
        for s in (0.001, 0.01, KV_SHARE["bf16_weights"]):
            n = c["probes_per_round"] * s
            ops = n * c["cone_ops_mean"]
            rows[f"s={s:.4f}"] = dict(dropped_probes_per_round=n, ops_per_round=ops,
                                      us_per_round_bound=n * c["cone_ops_min"] / R_BOUND * 1e6,
                                      us_per_round_est_1GHz=ops / R_EST[1.0e9] * 1e6,
                                      ms_per_challenge_bound=n * c["cone_ops_min"] / R_BOUND * ROUNDS * 1e3,
                                      ms_per_challenge_est_1GHz=ops / R_EST[1.0e9] * ROUNDS * 1e3)
        out[d] = rows
    return out


def baseline_plain():
    """Plain committed KV against a prover that made its KV compressible (no encoding)."""
    out = {}
    # (a) duplicated KV heads (bit-identical bytes): a probe into a duplicate reads the original: same cost
    for lay, sh in KV_SHARE.items():
        out[f"duplicated heads 8->2, {lay}"] = dict(s=sh * 0.75, T_ratio="~1.00 (same reads)")
        out[f"duplicated heads 8->1, {lay}"] = dict(s=sh * 0.875, T_ratio="~1.00 (same reads)")
    # (b) 4-bit codebook (16 levels per element): ~100 int ops per 128-B line, phi absorbs part
    ops_line = 100
    for lay, sh in KV_SHARE.items():
        extra_per_round = LANES * 16 * sh * ops_line / R_EST[1.0e9]
        out[f"4-bit codebook, {lay}"] = dict(s=sh * 0.75, T_ratio_est=1 + extra_per_round / ROUND128)
    # (c) recompute from tokens: layer l >= 1 needs layers 0..l-1's weights per dependent round
    w_bytes = 61.03 * 2**30
    out["recompute layer l (bound per round)"] = {f"l={l}": dict(ms_per_round=l / 64 * w_bytes / 3.9e12 * 1e3,
                                                                 x_round=l / 64 * w_bytes / 3.9e12 / ROUND128)
                                                  for l in (1, 8, 32, 63)}
    # layer 0: embedding row (10 KiB) per probe; MACs on tensor cores [est]
    om_bytes_l0 = 10240 / 3.26e12 / tp128
    for lay, sh in KV_SHARE.items():
        s0 = sh / 64
        out[f"recompute layer 0, {lay}"] = dict(s=s0, omega_bytes_est=om_bytes_l0, T_ratio_est=1 + om_bytes_l0 * s0)
    return out


def bulk_restore():
    """Time-shared saving: the freed memory holds transient hidden data between challenges; after the nonce the
    cheater refills every dropped page (pad + compact plaintext -> stored bytes) and then answers honestly.
    Restore rate = min(write rate, issue rate / pad ops per byte, power-limited rate)."""
    T = sum(T128) / 2
    out = {}
    for d, ops_B in (("KVT-12", cones["kvt12_whole_page_card"] / PAGE),
                     ("KVT-C L13", cones["kvtc_L13_whole_block_card"] / (2 * PAGE)),
                     ("KVT-C L14", cones["kvtc_L14_whole_block_card"] / (4 * PAGE)),
                     ("plain KV, 4-bit codebook", 0.8)):
        rate_bound = min(3.9e12, R_BOUND / ops_B)                          # advertised write, spec issue
        rate_est_issue = min(3.26e12, R_EST[1.3e9] / ops_B)
        # power at the cap: write ~ (P_cap - P_idle)/3.26 TB/s per byte, plus ops_B x 12 pJ; reading the compact
        # plaintext (1/4 of a byte per byte) adds a quarter of the stream energy
        e_B = (P_CAP - 80.0) / 3.26e12
        rate_est_power = (P_CAP - 80.0) / (1.25 * e_B + ops_B * E_OP["central"])
        rate_est = min(rate_est_issue, rate_est_power)
        k_bound = CHALLENGED / rate_bound / T
        k_est = CHALLENGED / rate_est / T
        out[d] = dict(ops_per_B=ops_B, rate_bound_TBs=rate_bound / 1e12, rate_est_TBs=rate_est / 1e12,
                      slope_bound=k_bound, slope_est=k_est,
                      s_undetected={f"m={m}": dict(bound=m / k_bound, est=m / k_est) for m in (0.1, 0.4)},
                      s_3x={f"m={m}": dict(bound=(3 * (1 + m) - 1) / k_bound, est=(3 * (1 + m) - 1) / k_est)
                            for m in (0.1, 0.4)},
                      all_KV={lay: dict(bound=1 + k_bound * sh, est=1 + k_est * sh) for lay, sh in KV_SHARE.items()})
    return out


def main():
    res = dict(constants=dict(tp128_ps=tp128 * 1e12, tp1k_ps=tp1k * 1e12, round128_us=ROUND128 * 1e6,
                              R_bound_T=R_BOUND / 1e12, R_est_T={k: v / 1e12 for k, v in R_EST.items()},
                              probes_per_page_128=probes_per_page_128, probes_per_page_1k=probes_per_page_1k,
                              kv_share=KV_SHARE))
    res["honest"] = honest_tables()
    ch = cheater_tables()
    res["cheater"] = ch
    res["gates"] = gate_tables(ch)
    res["per_round"] = per_round(ch)
    res["baseline_plain"] = baseline_plain()
    res["bulk_restore"] = bulk_restore()
    json.dump(res, open("cost_model.out.json", "w"), indent=1)

    # ---- print the tables used in REPORT.md ----
    c = res["constants"]
    print(f"probe time: 128 B {c['tp128_ps']:.1f} ps, 1 KiB {c['tp1k_ps']:.0f} ps; round {c['round128_us']:.2f} us; "
          f"R bound {c['R_bound_T']:.1f} T/s; est {', '.join(f'{v:.1f}' for v in c['R_est_T'].values())} T/s")
    print(f"probes per 64 KiB page per challenge: 128 B {c['probes_per_page_128']:.1f}, 1 KiB {c['probes_per_page_1k']:.2f}")
    print(f"KV share of challenged memory: {c['kv_share']}")
    ks = res["honest"]["kv_share"]
    print(f"\nKV stream rate from the steps: b1 {ks['bw_kv_b1']/1e12:.2f} TB/s, b40 {ks['bw_kv_b40']/1e12:.2f} TB/s")
    for d, rows in res["honest"]["designs"].items():
        print(f"\n== honest cost, {d} (low / central / high)")
        for g, r in rows.items():
            if "attention" in r:
                a, s = r["attention"], r["step"]
                print(f"  {g:48s} KV share {r['kv_share']*100:5.1f}%  attention x{a['low']:.2f}/{a['central']:.2f}/"
                      f"{a['high']:.2f}  step x{s['low']:.3f}/{s['central']:.3f}/{s['high']:.3f}")
            elif "step" in r:
                s = r["step"]
                print(f"  {g:48s} step x{s['low']:.4f}/{s['central']:.4f}/{s['high']:.4f}")
            else:
                print(f"  {g:48s} x{r['low']:.3f}/{r['central']:.3f}/{r['high']:.3f}")
    print("\n== cheater, per probe")
    for d in ("KVT-12", "KVT-C L13", "KVT-C L14"):
        for kind in ("128B", "1KiB"):
            r = ch[d][kind]
            print(f"  {d:10s} {kind:5s} cone {r['cone_ops_min']/1e3:6.1f}k (min) {r['cone_ops_mean']/1e3:6.1f}k (mean) ops; "
                  f"{r['cone_ns_bound']:.2f} ns bound, {r['cone_ns_est']['1GHz']:.2f} ns at 1 GHz; "
                  f"Omega bound {r['omega_bound']:.1f}, est {r['omega_est']['1.78GHz']:.0f}-{r['omega_est']['1GHz']:.0f}")
    r = ch["KV-CFB-2L"]
    for kind in ("128B", "1KiB"):
        print(f"  KV-CFB-2L  {kind:5s} Omega bytes {r[kind]['omega_bytes_bound']:.1f} (bound) {r[kind]['omega_bytes_est']:.1f} (est); "
              f"compute {r[kind]['omega_compute_bound']:.1f} (bound) {r[kind]['omega_compute_est_1GHz']:.0f} (est 1 GHz)")
    print(f"  KV-CFB-2L seeds: Omega {r['seed_128B']['omega_bound']:.1f} (bound), {r['seed_128B']['omega_est_1GHz']:.0f} (est); "
          f"free in spare bus share {r['s_free_spare_bus']*100:.3f}% of the table")
    print("\n== gates: s as % of challenged memory (undetected / 3x), m = deadline margin, phi = idle integer share")
    for k, g in res["gates"].items():
        line = []
        for lvl in [x for x in g if x != "store_nothing_all_KV"]:
            pts = g[lvl]
            line.append(f"{lvl}: " + "; ".join(f"{kk} {v['s_undetected']*100:.2f}/{v['s_3x']*100:.2f}"
                                                for kk, v in pts.items() if kk.endswith("phi=0.00")))
        print(f"  {k}: " + " | ".join(line))
        sn = g["store_nothing_all_KV"]
        print(f"      store nothing over all KV: " + "; ".join(f"{lay} " + ", ".join(f"{kk} x{v:.1f}" for kk, v in vv.items())
                                                       for lay, vv in sn.items()))
    print("\n== per round, 128-B chain (mean cone at 1 GHz est; min cone at bound)")
    for d, rows in res["per_round"].items():
        for s, r in rows.items():
            print(f"  {d:10s} {s}: {r['dropped_probes_per_round']:8.1f} probes/round, +{r['us_per_round_bound']:.2f} us (bound) "
                  f"+{r['us_per_round_est_1GHz']:.2f} us (est) per 3.1 us round; +{r['ms_per_challenge_bound']:.2f} / "
                  f"+{r['ms_per_challenge_est_1GHz']:.1f} ms per challenge")
    print("\n== plain committed KV, compressible-KV prover")
    for k, v in res["baseline_plain"].items():
        print(f"  {k}: {v}")
    print("\n== time-shared saving: bulk refill after the nonce (T_c/T_h = 1 + slope x s)")
    for d, r in res["bulk_restore"].items():
        print(f"  {d:26s} {r['ops_per_B']:.2f} ops/B; restore {r['rate_bound_TBs']:.2f} TB/s bound, {r['rate_est_TBs']:.2f} est; "
              f"slope {r['slope_bound']:.1f} bound / {r['slope_est']:.1f} est; "
              f"undetected m=0.1 {r['s_undetected']['m=0.1']['bound']*100:.2f}/{r['s_undetected']['m=0.1']['est']*100:.2f}%, "
              f"3x m=0.1 {r['s_3x']['m=0.1']['bound']*100:.1f}/{r['s_3x']['m=0.1']['est']*100:.1f}%; "
              f"all KV " + ", ".join(f"{lay} x{v['bound']:.1f}/{v['est']:.1f}" for lay, v in r['all_KV'].items()))


if __name__ == "__main__":
    main()
