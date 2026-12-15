"""Cost model for incompressible encodings on one H100 NVL at its 400 W power cap.

Generates every table of COST_MODEL.md (between the markers <!-- tables:start --> and <!-- tables:end -->).
Run from the repository root:
  python incompressible_encodings/synthesis/cost_model.py          (rewrites COST_MODEL.md's tables)
  python incompressible_encodings/synthesis/cost_model.py --print  (prints the tables, changes nothing)
CPU only, standard library only. The model and its assumptions are written out in COST_MODEL.md, sections 2-4.

Inputs, all printed in table T0:
- ../nvl_constants/results/item5_mix_32GiB_{87,C4}.json(.gz), item1_int_*.json: the read rate and energy per byte with
  integer work at the cap, the read-only stream, integer issue rates (measured, H100 NVL);
- ../demo/decoder/results/sass.json: the S2-64 decoder's instructions per byte (static SASS count);
- ../demo/vllm/results/overhead_final.json: power limit, encoded weight bytes, KV pool, and the plain passes the step
  model is calibrated on (measured, vLLM, Qwen3-32B BF16);
- inputs.json: the accounting protocol's figures (pull request #4, not yet on main).
"""
import gzip
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
STUDY = HERE.parent


def load_json(path):
    path = pathlib.Path(path)
    if not path.exists() and path.with_name(path.name + ".gz").exists():
        path = path.with_name(path.name + ".gz")
    with (gzip.open(path, "rt") if path.suffix == ".gz" else open(path)) as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------------------------
# Measured NVL constants (nvl_constants, 14 Dec 2026): STREAM.MIX4 = IMAD, LOP3, funnel shift, XOR in turn
# ---------------------------------------------------------------------------------------------------------------
BUS_LABEL = {"87": "GPU-10", "C4": "GPU-12"}
_MIX = {}
for bus in ("87", "C4"):
    d = load_json(STUDY / "nvl_constants" / "results" / ("item5_mix_32GiB_%s.json" % bus))
    rows = [r for r in d["rows"] if r["op"] == "STREAM.MIX4"]
    base = [r for r in rows if r["M_per_64B"] == 0][0]["cap"]["rate_per_s"]["median"]
    ro = [r for r in d["rows"] if r["op"] == "STREAM.read-only"][0]
    _MIX[bus] = dict(k=[r["k_ops_per_byte"] for r in rows],
                     ratio=[r["cap"]["rate_per_s"]["median"] / base for r in rows],
                     pj=[r["cap"]["energy_per_work_j"]["median"] * 1e12 for r in rows],
                     ro_pj=ro["cap"]["energy_per_work_j"]["median"] * 1e12, ro_single_pct=ro["single"]["pct_of_3p9"])
K_TAB = _MIX["87"]["k"]
assert K_TAB == _MIX["C4"]["k"]
R_87, R_C4 = _MIX["87"]["ratio"], _MIX["C4"]["ratio"]
PJ_TAB = [(a + b) / 2 for a, b in zip(_MIX["87"]["pj"], _MIX["C4"]["pj"])]
SLOPE = (PJ_TAB[-1] - PJ_TAB[-3]) / (K_TAB[-1] - K_TAB[-3])   # pJ/B per instr/B above k = 6 (k = 5 -> 6), extrapolation
E_RD = (_MIX["87"]["ro_pj"] + _MIX["C4"]["ro_pj"]) / 2 * 1e-12  # J per byte read at the cap, read-only stream
READ_SINGLE = (_MIX["87"]["ro_single_pct"] + _MIX["C4"]["ro_single_pct"]) / 2 / 100 * 3.9e12  # B/s, single launch


def _int_rate(op):
    vals = []
    for bus in ("87", "C4"):
        r = [r for r in load_json(STUDY / "nvl_constants" / "results" / ("item1_int_%s.json" % bus))["rows"]
             if r["op"] == op][0]
        x = r["single"]["per_sm_per_clk"]
        vals.append(x["median"] if isinstance(x, dict) else x)
    return vals


INT_RATE = (min(_int_rate("LOP3")), sum(_int_rate("IMAD+LOP3")) / 2)   # int ops per SM per clock: one type; mixed
SMS = 132                                                             # H100 NVL (specification)

# ---------------------------------------------------------------------------------------------------------------
# This study's vLLM rows (Qwen3-32B BF16, H100 NVL GPU-12, 15 Dec 2026) and the S2-64 decoder's SASS count
# ---------------------------------------------------------------------------------------------------------------
VLLM = load_json(STUDY / "demo" / "vllm" / "results" / "overhead_final.json")
P_CAP = VLLM["gpu"]["power_limit_w"]
F_MAX = VLLM["gpu"]["sm_clock_max_mhz"] * 1e6
W = VLLM["plugin"]["encoded_bytes"]              # bytes decoded and read per pass: all 257 linear matrices + lm_head
KV_POOL = VLLM["settings"]["kv_cache_memory_bytes"]
LAYERS, KV_HEADS, HEAD_DIM = 64, 8, 128          # Qwen3-32B config
KV_TOK = LAYERS * KV_HEADS * HEAD_DIM * 2 * 2    # K and V, BF16: bytes per token
K_S2 = load_json(STUDY / "demo" / "decoder" / "results" / "sass.json")["s2w_decode_v2"]["per_byte_total"]


def _plain_passes():
    out = []
    for kind in ("decode", "prefill"):
        for c in VLLM[kind]:
            pl = c["plain"]
            n = c["tokens_per_pass"]
            if kind == "decode":
                ctx = [x for rnd in pl["context_tokens"] for x in rnd]
                kv, pairs, label = n * (min(ctx) + max(ctx)) / 2, 0, "decode, batch %d, context %d-%d" % (
                    n, min(ctx), max(ctx))
            else:
                kv, pairs, label = 0, n * (n + 1) / 2, "prefill, %s tokens, empty context" % format(n, ",")
            out.append(dict(label=label, n=n, kv=kv, pairs=pairs, ms=pl["median_ms"], lo=pl["min_ms"], hi=pl["max_ms"],
                            rounds=pl["rounds"], w=pl["power_w_mean"], kind=kind))
    return out


PASSES = _plain_passes()
# Calibration: least squares over the plain prefill passes of E = P * t - W * e_r = n * e_t + pairs * e_pair
_pre = [x for x in PASSES if x["kind"] == "prefill"]
_y = [P_CAP * x["ms"] * 1e-3 - W * E_RD for x in _pre]
_a = [x["n"] for x in _pre]
_b = [x["pairs"] for x in _pre]
_saa, _sbb, _sab = sum(v * v for v in _a), sum(v * v for v in _b), sum(u * v for u, v in zip(_a, _b))
_say, _sby = sum(u * v for u, v in zip(_a, _y)), sum(u * v for u, v in zip(_b, _y))
_det = _saa * _sbb - _sab ** 2
E_TOK = (_say * _sbb - _sby * _sab) / _det       # J of forward compute per token
E_PAIR = (_saa * _sby - _sab * _say) / _det      # J per (query, key) pair of prefill attention, all layers

# Accounting protocol (inputs.json)
INP = load_json(HERE / "inputs.json")["inputs"]
T_H = sum(INP["honest_answer_ms"]["value"]) / 2 * 1e-3
M_IMG = INP["challenged_image_mib"]["value"] * 2**20
HOST_FLOOR = INP["host_offload_not_caught_gib"]["value"] * 2**30 / M_IMG
PEER_HOLE = INP["nvlink_peer_not_caught_gib"]["value"] * 2**30 / M_IMG
W_RES = INP["weights_resident_gib"]["value"] * 2**30
POOL_USABLE = W_RES + KV_POOL                    # B per GPU for weights + KV pool


def interp(xs, ys, x):
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + t * (ys[i + 1] - ys[i])
    raise ValueError(x)


def pj(k):
    """Total energy per byte read at the cap with k integer instructions per byte (J/B)."""
    if k <= 6:
        return interp(K_TAB, PJ_TAB, k) * 1e-12
    return (PJ_TAB[-1] + SLOPE * (k - 6)) * 1e-12


def d_e(k):
    """Extra energy per decoded byte at the cap (J/B): the decode work."""
    return pj(k) - pj(0)


def ratio(k, R):
    """Read rate with k instr/B relative to plain, read-bound at the cap (measured table; constant power above 6)."""
    if k <= 6:
        return interp(K_TAB, R, k)
    return R[-1] * PJ_TAB[-1] / (PJ_TAB[-1] + SLOPE * (k - 6))


def read_bound_mult(k):
    return sorted([1 / ratio(k, R_87), 1 / ratio(k, R_C4)])


def e_plain(n, kv_tokens, N=1, L_pairs=0):
    """Plain energy of one pass per GPU: weight read + compute + KV read (+ prefill attention pairs)."""
    return (W * E_RD + n * E_TOK + kv_tokens * KV_TOK * E_RD + L_pairs * E_PAIR) / N


def over_weights(k, n, kv_tokens=0, N=1):
    return 1 + (W / N) * d_e(k) / e_plain(n, kv_tokens, N)


def over_expert(k, n, ek):
    """Expert GEMMs of a sparse MoE: n tokens per pass, n/ek tokens per expert (ek = E / k_active)."""
    per_byte_compute = E_TOK / W                 # J per weight byte per token (0.73 pJ)
    return 1 + d_e(k) / (E_RD + (n / ek) * per_byte_compute)


def kv_added(k, kv_tokens, n):
    return kv_tokens * KV_TOK * d_e(k) / e_plain(n, kv_tokens)


def pool_tokens(N):
    return int(N * (POOL_USABLE - W_RES / N) / KV_TOK)


BW_REWRITE = 3.9e12                              # B/s, bound on HBM traffic for the rebuild (read kept part + write)


def time_shared(rate, saved=1.0, deadline=1.31):
    """Largest fraction of the image a cheater can free between challenges and rebuild after the nonce."""
    rate = min(rate, BW_REWRITE / (2 - saved))
    return saved * (deadline - 1) * T_H * rate / M_IMG


# ---------------------------------------------------------------------------------------------------------------
# Inputs of the scheme costs that come from outside this file
# ---------------------------------------------------------------------------------------------------------------
# S2-64 decoder (demo/decoder/results/stream.json): SM-clocks per byte of its streaming decode, single launch
_ST = {r["variant"]: r for r in load_json(STUDY / "demo" / "decoder" / "results" / "stream.json")["table"]}
S2_CLK_PER_B = SMS * _ST["decode_full"]["single_sm_mhz_kernel_twin"] * 1e6 / (_ST["decode_full"]["single_gbs"] * 1e9)
INSTR_PER_CLK = K_S2 / S2_CLK_PER_B              # the decoder's instructions per SM-clock while streaming

# 7 Dec record, one H100 SXM at 1,980 MHz (record/weights_phase2_notes/enc_ws_notes.md, decode table and decode split;
# bulk hint regeneration table; encode table). Measured there, not rerun here.
REC = dict(sxm_clk=SMS * 1.980e9, ws256_full=2155e9, ws256_sq=3341e9, ws256_philox=5906e9, ws512_sq=2500e9,
           read=3.030e12, hint256=(9.53, 5.9), hint512=(19.1, 9.2), full256=190, full512=571,
           enc256=16.18e9, enc512=5.39e9)
KEY_K = (0.0, 0.6)       # a per-word key like S2-64's, K_j = T + S(j + 1): one 64-bit multiply-add and an XOR per 8 B


def rec_k(rate):
    """Instructions per byte of a compute-bound SXM decode stream, at the S2-64 decoder's instructions per SM-clock."""
    return REC["sxm_clk"] / rate * INSTR_PER_CLK


K_WS256_SQ, K_WS256_FULL, K_WS512_SQ = rec_k(REC["ws256_sq"]), rec_k(REC["ws256_full"]), rec_k(REC["ws512_sq"])

# Referee profiles of a Sloth cheater (kv2/sloth/sloth_model.py: PROFILES, HINT_SAVE), weak to strong
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY / "kv2" / "sloth"))
import sloth_model as _sm  # noqa: E402
_PW, _PS = _sm.PROFILES["weak"], _sm.PROFILES["strong"]
S2_REB = tuple(SMS * p["f"] * 8 / (2 * p["c_root"]) for p in (_PW, _PS))   # B/s, two roots per 8-byte word
# One Sloth layer: the cheapest known rebuild is the pair-sum ("Sloth-encoded data compresses 2x when the plaintext is
# known", Amodo Design Team, 8 Dec 2026, https://amododesign.com/notes/memory-accounting-encoding-attack/; found by a
# reader of their "Memory Accounting" note): keep c1 + c2 per pair of roots, rebuild both with ~2 modular products.
# Applied to the cards in kv2/sloth/REPORT.md (addendum), sloth_checks.py section 9.
def _c_pair(p):
    return p["c_root"] * _sm.PAIR_PRODUCTS / 70          # SM-clk per word (cost of one product = a root's / 70)


S1_REB = tuple(SMS * p["f"] * 8 / _c_pair(p) for p in (_PW, _PS))           # B/s, pair-sum rebuild per 8-byte word
S1_SAVED = _sm.PAIR_SAVE


def _pct(x):
    return ("%.2f" if x >= 0.01 else "%.3f") % x


def od(card, strat, deadline=None, prof=None):
    """Undetected saving, % of the image, of the referees' on-demand cheater (kv2/sloth/sloth_model.py)."""
    s_ = _sm.find_s(card, strat, "BF16 weights", prof, deadline * _sm.T_H)
    return 100 * _sm.cheater_time(card, strat, s_, "BF16 weights", prof)[2]


def od_131(card, strat):
    d = _sm.HONEST_MAX_OVER_MED
    return "%s-%s (central %s)" % (_pct(od(card, strat, d, "weak")), _pct(od(card, strat, d, "strong")),
                                   _pct(od(card, strat, d, "central")))


def od_central(card, strat):
    return "central %s%% at 1.10 / 1.31 / 1.40 / 1.91 T_h" % " / ".join(
        "%.2f" % od(card, strat, d, "central") for d in (1.10, _sm.HONEST_MAX_OVER_MED, 1.40, 1.91))


def omega(words, c_of):
    """The cheater's work per 128-byte read over the honest work per read, weak and strong profile."""
    return tuple(words * c_of(p) / (_sm.T_H / _sm.N_PROBES * SMS * p["f"]) for p in (_PW, _PS))


# Wide Sloth (one root over n bits): the pair-sum rebuild, estimated by scaling the 7 Dec full regeneration on the SXM
# (a root per value) by product count. A root's addition chain (record/weights_phase2_notes/enc_ws_notes.md):
# (p+1)/4 = 2^s (2^k - 1) + r, k - 1 + s + log2 r squarings and ~2 log2 k multiplies; the Fermat inverse likewise.
def _ws_root(k, s_, r):
    return k - 1 + s_ + math.log2(r) + 2 * math.log2(k)


WS_ROOT = {256: _ws_root(248, 6, 17), 512: _ws_root(502, 8, 114)}


def ws_pair_reb(n, full):
    """Pair-sum rebuild rate, B/s, for a batched inversion over B = 64 values and B -> inf."""
    regen = REC["read"] / full                                   # full regeneration, one root per value (measured)
    return tuple(regen * WS_ROOT[n] / (2 + WS_ROOT[n] / B) for B in (64, math.inf))


WS_PAIR = {256: ws_pair_reb(256, REC["full256"]), 512: ws_pair_reb(512, REC["full512"])}
KS_REFILL = (1.9e12, 3.9e12)   # keystream referee (kv2/keystream/REPORT.md): refill 1.9 TB/s (estimate), 3.9 (bound)


def _f(x, nd=1):
    return format(round(x, nd), ",." + str(nd) + "f")


# ---------------------------------------------------------------------------------------------------------------
# Schemes: decode cost k (32-bit instructions per decoded byte), encode cost, rebuild model
#   reb: (rate_lo, rate_hi) in B/s of the bulk rebuild after the nonce; saved: the fraction of a word it frees
# ---------------------------------------------------------------------------------------------------------------
_WS_REC = ("pair-sum rebuild (Amodo Design, 8 Dec 2026), estimate: %sx the read (B = 64) to %sx (B -> inf), keeps n + 2 "
           "bits per pair; scaled from the full regeneration (%sx the read, measured on the SXM, 7 Dec record) by "
           "product count, a root about %s modular products and a rebuild 2 + %s/B per value. The 7 Dec hint, measured: "
           "%sx (B = 64) to %sx (fit, B -> inf), read %s TB/s, SXM at 1,980 MHz, not power-limited; keeps n/2 + 2 bits")


def _ws_src(n):
    full, hint = REC["full%d" % n], REC["hint%d" % n]
    pr_lo, pr_hi = (REC["read"] / x for x in WS_PAIR[n])
    return _WS_REC % (_f(pr_lo), _f(pr_hi), full, _f(WS_ROOT[n], 0), _f(WS_ROOT[n], 0), hint[0], hint[1],
                      REC["read"] / 1e12)
SCHEMES = [
    dict(name="TBK-64", data="weights", k=(4.4, 4.9),
         k_src="7 Dec card: 4.90 lane-ops/B (static SASS of SASH's L = 11 kernel scaled to L = 12); same L = 12 "
               "network as KVT-12, whose referee recount is 4.4-4.9",
         enc="= decode (pad generation)", reb=KS_REFILL, saved=1.0,
         reb_src="rewrite bandwidth, as the keystream referee's refill: 1.9 TB/s (estimate) to 3.9 TB/s (bound); "
                 "7 Dec: pad generation is 1.6-1.9x faster than the read",
         od_131="not judged on this chain",
         pers="7 Dec synthesis (estimate): a cheater that stores nothing pays 64-74x per probe; regenerating "
              "everything is 1.6-1.9x faster than the read, so sparse challenges only"),
    dict(name="KVT-12", data="KV", k=(4.4, 4.9),
         k_src="referee recount (card 4.62): 3.4 for the mixes + 1.0-1.5 for feed-forward, XOR, leaves, exchanges",
         enc="= decode", reb=KS_REFILL, saved=1.0, reb_src="keystream referee: refill 1.9-3.9 TB/s",
         od_131="<= 0.15 (bound), 0.05-0.08 (est.) at 1.10; <= 0.61 / 0.18-0.32 at 1.40",
         pers="Omega >= 66 (bound), 124-222 (estimate); 3x too slow at m = 0.10 from s >= 3.5% (bound), 1.0-1.9% "
              "(estimate); idle integer capacity adds <= 0.23% (bound, phi = 0.15)"),
    dict(name="KVT-C", data="KV", k=(4.97, 5.28),
         k_src="referee (L = 13 / 14), plus 0.5 / 0.75 B/B of DSMEM traffic (not in k)",
         enc="= decode", reb=KS_REFILL, saved=1.0, reb_src="keystream referee: refill 1.9-3.9 TB/s",
         od_131="about half of KVT-12's (Omega doubles)",
         pers="Omega >= 132 (bound), 244-436 (estimate) at L = 13; 3x point 1.7% (bound), 0.5-0.9% (estimate)"),
    dict(name="Wide Sloth 256, cheap key (not built)", data="weights",
         k=(K_WS256_SQ + KEY_K[0], K_WS256_SQ + KEY_K[1]),
         k_src="squaring alone %s GB/s on the SXM (7 Dec record), compute-bound: %s SM-clk/B x %s instr per SM-clk "
               "(the S2-64 decoder's) = %s; plus a per-word key like S2-64's (0-0.6) instead of Philox-10"
               % (_f(REC["ws256_sq"] / 1e9, 0), _f(REC["sxm_clk"] / REC["ws256_sq"], 3), _f(INSTR_PER_CLK),
                  _f(K_WS256_SQ, 2)),
         enc="1,450-3,760 instr/B (7 Dec estimate); %s GB/s measured on the SXM" % _f(REC["enc256"] / 1e9),
         reb=WS_PAIR[256], saved=1 - 258 / 512,
         reb_src=_ws_src(256),
         od_131="not judged on this chain",
         pers="full drop: bulk %dx the read (measured on the SXM), 12-32 us per hit (7 Dec estimate); 7 Dec hint: bulk "
              "%s-%sx the read; pair-sum: see the rate column" % (REC["full256"], REC["hint256"][1], REC["hint256"][0])),
    dict(name="Wide Sloth 256, Philox-10 (as built 7 Dec)", data="weights", k=(K_WS256_FULL, K_WS256_FULL),
         k_src="full decode %s GB/s on the SXM (7 Dec record), compute-bound = %s; Philox-10 alone %s GB/s"
               % (_f(REC["ws256_full"] / 1e9, 0), _f(K_WS256_FULL, 2), _f(REC["ws256_philox"] / 1e9, 0)),
         enc="as above", reb=WS_PAIR[256], saved=1 - 258 / 512,
         reb_src="as above", od_131="not judged on this chain", pers="as above"),
    dict(name="Wide Sloth 512, cheap key (not built)", data="weights",
         k=(K_WS512_SQ + KEY_K[0], K_WS512_SQ + KEY_K[1]),
         k_src="squaring alone %s GB/s on the SXM (7 Dec record) = %s, plus the key (0-0.6)"
               % (_f(REC["ws512_sq"] / 1e9, 0), _f(K_WS512_SQ, 2)),
         enc="as above; %s GB/s measured on the SXM" % _f(REC["enc512"] / 1e9),
         reb=WS_PAIR[512], saved=1 - 514 / 1024,
         reb_src=_ws_src(512),
         od_131="not judged on this chain",
         pers="full drop: bulk %dx the read (measured on the SXM); 7 Dec hint: bulk %s-%sx the read; pair-sum: see the "
              "rate column" % (REC["full512"], REC["hint512"][1], REC["hint512"][0])),
    dict(name="S1-64-D4K", data="KV (weights possible)", k=(6.3, 7.3),
         k_src="referee recount (card 5.9): one squaring + the 4 KiB butterfly's inverse",
         enc="160 instr/B (one root)", reb=S1_REB, saved=S1_SAVED,
         reb_src="pair-sum rebuild (Amodo Design, 8 Dec 2026) %s-%s SM-clk/word at %s-%s GHz (kv2/sloth/REPORT.md, "
                 "addendum; weak to strong profile; estimate), capped by rewriting memory; keeps 66 of 128 bits per "
                 "pair. The referee's 34-bit hint: %s-%s SM-clk/word"
                 % (_f(_c_pair(_PW), 2), _f(_c_pair(_PS), 2), _PW["f"] / 1e9, _PS["f"] / 1e9, _PW["c_hint"],
                    _PS["c_hint"]),
         od_131=od_131("S1-64-D4K", "pairsum"),
         pers="pair-sum cheater (kv2/sloth/REPORT.md, addendum): Omega %s-%s, 48%% of the block saved; %s. The "
              "referee's 34-bit hint: %s, %s"
              % (_f(omega(512, _c_pair)[1], 0), _f(omega(512, _c_pair)[0], 0), od_central("S1-64-D4K", "pairsum"),
                 od_131("S1-64-D4K", "hint"), od_central("S1-64-D4K", "hint"))),
    dict(name="S2-64", data="both", k=(K_S2, K_S2),
         k_src="MEASURED: the decoder's static SASS, %s instr/word (demo/decoder/results/sass.json); referee count "
               "7.1-7.4, card 7.4" % _f(K_S2 * 8, 2),
         enc="316 instr/B (two roots); measured %s GB/s (demo/decoder)"
             % _f(sorted(e["gbs"] for e in load_json(STUDY / "demo" / "decoder" / "results" / "stream.json")["encode"])[1]),
         reb=S2_REB, saved=1.0,
         reb_src="two roots per word at %s-%s SM-clk per root, %s-%s GHz (kv2/sloth/sloth_model.py, weak to strong "
                 "profile; estimate); SASH measured 7.6 G roots/s on the H200 (30 GB/s)"
                 % (_PW["c_root"], _PS["c_root"], _PW["f"] / 1e9, _PS["f"] / 1e9),
         od_131=od_131("S2-64", "drop"),
         pers="Omega 22-141; %s; caught with a 3x margin above 3.4%% (central); the pair-sum gains nothing (the "
              "outer layer's square needs the inner root; kv2/sloth/REPORT.md, addendum)" % od_central("S2-64", "drop")),
    dict(name="S2-64-D4K (reserve)", data="KV", k=(10.1, 11.1),
         k_src="referee recount (card 9.7)", enc="~320 instr/B (twice S1-64-D4K's)", reb=S2_REB,
         saved=1.0, reb_src="as S2-64 (at least)", od_131=od_131("S2-64-D4K", "drop"),
         pers="Omega 344-4,503; %s; the referee's condition for reviving it (a hint rebuild below 0.8 SM-clk/word) is "
              "met by the pair-sum's estimate in the strong and central profiles (kv2/sloth/REPORT.md, addendum)"
              % od_central("S2-64-D4K", "drop")),
]
WEIGHT_SCHEMES = [s for s in SCHEMES if s["data"] in ("weights", "both")]
KV_SCHEMES = [s for s in SCHEMES if s["data"].startswith("KV") or s["data"] == "both"]


def rng(f, s, kind="x"):
    lo, hi = sorted((f(s["k"][0]), f(s["k"][1])))
    nd, pre, suf = {"x": ("%.2f", "x", ""), "pct": ("%.0f", "+", "%"), "pct2": ("%.2f", "+", "%")}[kind]
    a, b = nd % lo, nd % hi
    return pre + a + suf if a == b else pre + a + "-" + b + suf


def kv_added_rng(s, kv_tokens, n):
    """Energy model at the low k (lower end) to the measured read-bound slowdown at the high k (upper end)."""
    lo = 100 * kv_added(s["k"][0], kv_tokens, n)
    share = kv_tokens * KV_TOK * E_RD / e_plain(n, kv_tokens)
    hi = 100 * share * (max(read_bound_mult(s["k"][1])) - 1)
    a, b = "%.0f" % min(lo, hi), "%.0f" % max(lo, hi)
    return "+" + a + "%" if a == b else "+" + a + "-" + b + "%"


def weights_b1_read_bound(s):
    share = W * E_RD / e_plain(1, 1024)
    m = sorted(read_bound_mult(s["k"][0]) + read_bound_mult(s["k"][1]))
    return "x%.2f-%.2f" % (1 + share * (m[0] - 1), 1 + share * (m[-1] - 1))


def kcell(s):
    lo, hi = (("%.2f" % x).rstrip("0").rstrip(".") for x in s["k"])
    return lo if lo == hi else lo + "-" + hi


def pr(a, b):
    x, y = "%.2f" % (100 * a), "%.2f" % (100 * b)
    return x + "%" if x == y else x + "-" + y + "%"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def build():
    T = []
    # T0 inputs
    rows = [
        ["Power cap P", "%.0f W" % P_CAP, "demo/vllm/results/overhead_final.json (gpu.power_limit_w)", "setting"],
        ["Read energy at the cap e_r", "%.1f pJ/B" % (E_RD * 1e12),
         "nvl_constants item 5, STREAM.read-only, mean of GPU-10 and GPU-12", "measured"],
        ["Energy per byte read with k instr/B, PJ(k)", "%s pJ/B at k = %g ... %s at k = %g" % (
            _f(PJ_TAB[0]), K_TAB[0], _f(PJ_TAB[-1]), K_TAB[-1]),
         "nvl_constants item 5, STREAM.MIX4, 32 GiB region, mean of GPU-10 and GPU-12", "measured"],
        ["Above k = %g" % K_TAB[-1], "+%s pJ/B per instr/B" % _f(SLOPE), "slope of PJ(k) from k = %g to %g" % (
            K_TAB[-3], K_TAB[-1]), "extrapolation"],
        ["Read rate ratio r(k), read-bound", "1 at k = 0 ... %.3f (GPU-10) / %.3f (GPU-12) at k = %g" % (
            R_87[-1], R_C4[-1], K_TAB[-1]), "nvl_constants item 5, as above", "measured"],
        ["Plain read, single launch", "%.0f GB/s" % (READ_SINGLE / 1e9), "nvl_constants item 5, STREAM.read-only",
         "measured"],
        ["Integer issue rate", "%.1f (one type) / %.1f (IMAD + LOP3) per SM per clock" % INT_RATE,
         "nvl_constants item 1", "measured"],
        ["SMs, top SM clock", "%d, %.0f MHz" % (SMS, F_MAX / 1e6), "specification; overhead_final.json", "-"],
        ["Bytes decoded and read per pass W", "%s B" % format(W, ","),
         "demo/vllm: encoded bytes of the 257 linear matrices and lm_head", "measured"],
        ["KV per token", "%s B" % format(KV_TOK, ","), "64 layers x 8 KV heads x 128 x (K, V) x 2 B", "exact"],
        ["Compute per token e_t", "%.1f mJ" % (E_TOK * 1e3), "fit to the plain prefill passes (T1)", "calibrated"],
        ["Prefill attention per (query, key) pair e_pair", "%.2f uJ" % (E_PAIR * 1e6), "as above", "calibrated"],
        ["Weights resident, KV pool", "%.2f GiB, %s B" % (W_RES / 2**30, format(KV_POOL, ",")),
         "inputs.json (accounting protocol); overhead_final.json", "measured"],
        ["Honest answer T_h", "%.3f ms (mean of %.3f-%.3f)" % ((T_H * 1e3,) + tuple(INP["honest_answer_ms"]["value"])),
         "inputs.json (accounting protocol)", "measured"],
        ["Challenged image M", "%s MiB" % format(INP["challenged_image_mib"]["value"], ",.1f"),
         "inputs.json (accounting protocol)", "measured"],
        ["Host offload not caught", "%.1f GiB = %.2f%% of M" % (INP["host_offload_not_caught_gib"]["value"],
                                                                100 * HOST_FLOOR), "inputs.json", "measured"],
        ["NVLink peer not caught", "%.0f GiB = %.1f%% of M" % (INP["nvlink_peer_not_caught_gib"]["value"],
                                                               100 * PEER_HOLE), "inputs.json", "measured"],
        ["S2-64 decoder: instructions per byte, per SM-clock", "%.4f; %s" % (K_S2, _f(INSTR_PER_CLK)),
         "demo/decoder/results/sass.json; stream.json (decode_full, single launch)", "measured"],
    ]
    T.append(("T0. Inputs", table(["Input", "Value", "Source", "Status"], rows)))
    # T1 model check
    rows = []
    for x in PASSES:
        model = e_plain(x["n"], x["kv"], 1, x["pairs"]) / P_CAP * 1e3
        rows.append([x["label"], "%.1f" % model, "%.2f [%.2f-%.2f]" % (x["ms"], x["lo"], x["hi"]), str(x["rounds"]),
                     "%.0f" % x["w"], "%+.0f%%" % (100 * (model / x["ms"] - 1))])
    T.append(("T1. The plain-pass model against this study's plain vLLM passes (Qwen3-32B BF16, H100 NVL GPU-12, "
              "400 W cap; median over rounds [min-max of the round medians]); e_t and e_pair are fitted to the "
              "four prefill rows", table(["Pass", "Model (ms)", "Measured (ms)", "Rounds", "Mean power (W)",
                                         "Model error"], rows)))
    # T2 budget
    rows = []
    for tgt in (1.2, 1.5):
        r = 1 / tgt
        nocap = [t * SMS * F_MAX / (r * READ_SINGLE) for t in INT_RATE]
        ks = [x / 100 for x in range(0, 601)]
        cap = [max([k for k in ks if ratio(k, R) >= r] or [0]) for R in (R_87, R_C4)]
        rows.append(["x%.1f" % tgt, "%.2f-%.2f" % (min(cap), max(cap)), "%.1f-%.1f" % (min(nocap), max(nocap))])
    T.append(("T2. Decode budget when the decoded read is the whole step (instructions per byte)",
              table(["Step at most", "At the cap (measured table)", "No power limit (pipes only, estimate)"], rows)))
    # T3 scheme parameters
    rows = [[s["name"], s["data"], kcell(s), s["k_src"], s["enc"]] for s in SCHEMES]
    T.append(("T3. Scheme parameters",
              table(["Scheme", "Data", "Decode k (instr/B)", "Source of k", "Encode cost"], rows)))
    # T4 weights floors, with MoE decode
    head = ["Scheme", "k", "Prefill 512", "Prefill 2k", "Prefill 8k", "Decode b1", "Decode b1, read-bound",
            "Decode b64", "MoE prefill 8k", "MoE decode b256", "MoE decode b1024"]
    rows = []
    for s in WEIGHT_SCHEMES:
        rows.append([s["name"], kcell(s),
                     rng(lambda k: over_weights(k, 512), s), rng(lambda k: over_weights(k, 2048), s),
                     rng(lambda k: over_weights(k, 8192), s),
                     rng(lambda k: over_weights(k, 1, 1024), s), weights_b1_read_bound(s),
                     rng(lambda k: over_weights(k, 64, 64 * 1024), s),
                     rng(lambda k: over_expert(k, 8192, 16), s), rng(lambda k: over_expert(k, 256, 16), s),
                     rng(lambda k: over_expert(k, 1024, 16), s)])
    T.append(("T4. Weights, decoded once per pass: best-case overhead (dense Qwen3-32B; MoE expert GEMMs at E/k = 16)",
              table(head, rows)))
    # T5 MoE detail
    for ek, models in ((16, "Qwen3-30B-A3B, Qwen3-235B-A22B"), (32, "DeepSeek-V3, gpt-oss-120b")):
        head = ["Scheme", "Decode b64", "b256", "b1024", "b4096", "Prefill 8k", "16k", "32k"]
        rows = [[s["name"]] + [rng(lambda k, n=n: over_expert(k, n, ek), s) for n in (64, 256, 1024, 4096, 8192, 16384, 32768)]
                for s in WEIGHT_SCHEMES]
        T.append(("T5%s. MoE expert GEMMs, E/k = %d (%s): tokens per expert = tokens per pass / %d"
                  % ("a" if ek == 16 else "b", ek, models, ek), table(head, rows)))
    # T6 KV in decode
    pool1 = pool_tokens(1)
    head = ["Scheme", "k", "Attention alone (read-bound, measured table)",
            "Added: 1 GPU, full pool (64 x %s)" % format(pool1 // 64, ","),
            "Added: 4 GPUs, 512 x 2k", "Added: 1 GPU, batch 1 x 32k"]
    rows = []
    for s in KV_SCHEMES:
        att = sorted(read_bound_mult(s["k"][0]) + read_bound_mult(s["k"][1]))
        rows.append([s["name"], kcell(s), "x%.2f-%.2f" % (att[0], att[-1]),
                     kv_added_rng(s, pool1, 64), kv_added_rng(s, 512 * 2048, 512), kv_added_rng(s, 32768, 1)])
    T.append(("T6. KV decoded in decode attention every step: added step time, on top of the weights", table(head, rows)))
    # T7 KV in prefill and encode at write
    head = ["Scheme", "Context decode, chunk 128", "chunk 512", "chunk 2k", "chunk 8k"]
    rows = []
    for s in KV_SCHEMES:
        cells = []
        for C in (128, 512, 2048, 8192):
            cells.append(rng(lambda k, C=C: 100 * 32768 * KV_TOK * d_e(k) / e_plain(C, 32768, 1, C * 32768), s, "pct2"))
        rows.append([s["name"]] + cells)
    T.append(("T7a. KV in prefill: the 32k-token context decoded once per chunk and layer (into L2), added time",
              table(head, rows)))
    enc_rows = [["Keystream (KVT-12, KVT-C)", "%.2f" % (KV_TOK * d_e(4.6) / P_CAP * 1e6)],
                ["S1-64-D4K", "2.7-8.1"], ["S2-64", "5.2-15.9"]]
    rows = []
    for name, us in enc_rows:
        lo, hi = (float(x) for x in (us.split("-") if "-" in us else (us, us)))
        cells = []
        for L in (0, 8192, 32768, 131072):
            t = (E_TOK + L * E_PAIR) / P_CAP * 1e6
            cells.append(("%.2f%%" % (100 * lo / t)) if lo == hi else "%.2f-%.2f%%" % (100 * lo / t, 100 * hi / t))
        rows.append([name, us] + cells)
    T.append(("T7b. KV encoded at write, per token written, against the forward pass per token at context L",
              table(["Scheme", "us per token (referees)", "L = 0", "L = 8k", "L = 32k", "L = 128k"], rows)))
    # T8 tensor parallel
    cfg = [(1, 1024), (64, 1024), (64, 4096), (256, 1024), (256, 4096), (512, 2048)]
    s2 = [s for s in SCHEMES if s["name"] == "S2-64"][0]
    k2 = s2["k"][0]
    head = ["Batch x context"] + ["TP = %d (pool %dk tokens)" % (N, pool_tokens(N) // 1000) for N in (1, 2, 4)] + [
        "Weights + KV encoded (any TP)"]
    rows = []
    for B, L in cfg:
        cells = []
        for N in (1, 2, 4):
            cells.append("-" if B * L > pool_tokens(N) else "x%.2f" % over_weights(k2, B, B * L, N))
        both = 1 + (W + B * L * KV_TOK) * d_e(k2) / e_plain(B, B * L)
        rows.append(["%d x %dk" % (B, L // 1024)] + cells + ["x%.2f" % both])
    T.append(("T8. Tensor parallelism, S2-64, decode steps: the overhead of a configuration does not depend on TP; "
              "TP decides what fits ('-' = does not fit)", table(head, rows)))
    # T9 security: both cheaters
    head = ["Scheme", "Bulk rebuild rate", "Freed per rebuilt word", "Rebuild after the challenge, 1.10 T_h",
            "Rebuild after the challenge, 1.31 T_h", "On demand, 1.31 T_h (referees)"]
    rows = []
    for s in SCHEMES:
        lo, hi = s["reb"]
        f = s["saved"]
        lo, hi = (min(x, BW_REWRITE / (2 - f)) for x in (lo, hi))
        rate = ("%.0f GB/s" % (lo / 1e9)) if lo == hi else "%.0f-%.0f GB/s" % (lo / 1e9, hi / 1e9)
        rows.append([s["name"], rate, "%.0f%%" % (100 * f),
                     pr(time_shared(lo, f, 1.10), time_shared(hi, f, 1.10)),
                     pr(time_shared(lo, f), time_shared(hi, f)), s["od_131"]])
    T.append(("T9. Memory a cheater frees undetected, %% of the challenged image. Ranges run from the weakest to "
              "the strongest cheater. For comparison: host offload already goes undetected for %.2f%% (measured), "
              "the NVLink peer for up to %.1f%% until a challenge covers both GPUs of a pair"
              % (100 * HOST_FLOOR, 100 * PEER_HOLE), table(head, rows)))
    rows = [[s["name"], s["reb_src"], s["pers"]] for s in SCHEMES]
    T.append(("T10. Sources of T9 and the referees' other results",
              table(["Scheme", "Rebuild after the challenge: rate", "On demand and in bulk"], rows)))
    # T11 decoder streaming
    rows = []
    for v in ("read_full", "copy_full", "decode_full", "decode_L2"):
        r = _ST[v]
        rows.append([v, "%.0f" % r["single_gbs"], "%.0f" % r["cap_gbs"], "%.1f%%" % r["cap_pct"],
                     "%.0f-%.0f" % (min(r["cap_power_w"]), max(r["cap_power_w"])),
                     "%.0f-%.0f" % (min(r["cap_sm_mhz_nvml"]), max(r["cap_sm_mhz_nvml"]))])
    T.append(("T11. Check: the S2-64 decoder streaming 8 GiB on GPU-11 (demo/decoder/results/stream.json; _full = to "
              "a full-size output, _L2 = to a 16 MiB scratch); the model's floor assumes decode work at PJ(k) with "
              "no extra traffic", table(["Kernel", "Single (GB/s)", "Cap (GB/s)", "Cap, % of 3.9 TB/s",
                                         "Cap power (W)", "Cap SM clock (MHz)"], rows)))
    # T12 vLLM: floor vs measured
    rows = []
    for kind in ("decode", "prefill"):
        for c in VLLM[kind]:
            pl, cp, sw = c["plain"]["median_ms"], c["copy"]["median_ms"], c["s2w"]["median_ms"]
            n = c["tokens_per_pass"]
            if kind == "decode":
                ctx = [x for rnd in c["plain"]["context_tokens"] for x in rnd]
                kv, pairs = n * (min(ctx) + max(ctx)) / 2, 0
            else:
                kv, pairs = 0, n * (n + 1) / 2
            floor = W * d_e(K_S2) / e_plain(n, kv, 1, pairs)
            rows.append([("decode, batch %d" % n) if kind == "decode" else "prefill, chunk %s" % format(n, ","),
                         "+%.0f%%" % (100 * floor),
                         "+%.1f%%" % (100 * (sw / pl - 1)), "+%.1f%%" % (100 * (cp / pl - 1)),
                         "+%.1f%%" % (100 * (sw - cp) / pl)])
    T.append(("T12. Check: the model's floor for S2-64 weights against vLLM (demo/vllm/results/overhead_final.json, "
              "GPU-12, 400 W cap, medians of 5 rounds). Total = s2w / plain - 1; panelling = copy / plain - 1; decode "
              "work = (s2w - copy) / plain", table(["Pass", "Model floor", "Measured total", "Panelling",
                                                    "Decode work"], rows)))
    return "\n\n".join("### %s\n\n%s" % (t, b) for t, b in T)


if __name__ == "__main__":
    tables = build()
    if "--print" in sys.argv:
        print(tables)
        sys.exit(0)
    p = pathlib.Path(__file__).with_name("COST_MODEL.md")
    s = p.read_text()
    a, b = "<!-- tables:start -->", "<!-- tables:end -->"
    i, j = s.index(a) + len(a), s.index(b)
    p.write_text(s[:i] + "\n\n" + tables + "\n\n" + s[j:])
    print("tables written to", p)
