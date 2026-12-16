"""Cost model for the Sloth KV cards on the H100 NVL against the accounting chain (KV round 2, referee: sloth).

CPU only, standard library. Run: CUDA_VISIBLE_DEVICES="" python3 -I sloth_model.py > sloth_model.out

Every input is labelled:
  [M-NVL]  measured on the H100 NVL (published accounting protocol, PR #4: README, baseline/results/vllm_efficiency.json)
  [M-SXM]  measured on the H100 SXM on 7 Dec, from record/ (not rerun)
  [C]      the card's own estimate (record/kv_round1_journal.json)
  [E]      my estimate (reason in the comment)
Outputs are estimates unless they only multiply measured numbers.
"""
import math

# ---------------------------------------------------------------------------------------------------------------
# A. Constants
# ---------------------------------------------------------------------------------------------------------------
SMS = 132                                   # [M-NVL] H100 NVL
F_CLK = {"cap_low": 1.0e9, "cap_mid": 1.4e9, "max": 1.785e9}   # [M-NVL] 840-1,200 MHz back to back at the cap, 1,785 max
READ_HELD = 3.2605e12                       # [M-NVL] held streaming read (ceilings.json), B/s
READ_DECODE = 3.08e12                       # [M-NVL] vLLM decode steps achieved 3.05-3.10 TB/s (vllm_efficiency.json)

# accounting chain (chal.py), [M-NVL]
LANES, ROUNDS, READS = 4224, 600, 16
PROBE = 128
N_PROBES = LANES * ROUNDS * READS           # 40,550,400 reads of 128 B = 5.19 GB
T_H = 1.863e-3                              # full challenge 1.851-1.875 ms
T_RO = 1.615e-3                             # read-only 1.607-1.624 ms
HONEST_MAX_OVER_MED = 2.451 / 1.874         # relocation timing rows: honest max / median (1.31)
LAYOUT_BYTES = 94304 * 2**20                # challenged image, BF16 weights (98.9 GB)
F_KV = {"BF16 weights": 22108 / 94304,      # [M-NVL] KV pool 23.4% of the challenged image
        "FP8 weights": 50.76 * 1024 / 94304}  # [M-NVL] pool 50.76 GiB; image size taken as the same 94,304 MiB
RHO = N_PROBES * PROBE / LAYOUT_BYTES       # fraction of the image read per challenge (0.0525)

# Qwen3-32B KV, [M-NVL] counted
KV_TOKEN = 262144                            # B per token (64 layers x 8 heads x 128 x 2 x BF16)
WEIGHTS_BF16 = 63.968e9                      # bytes read per decode step (counted)
WEIGHTS_FP8 = 32.0e9                         # [E] FP8 weights, about half

# vLLM step times on the NVL, BF16 weights [M-NVL] (vllm_efficiency.json, per-step means)
STEP = {
    "decode b1 ~1.3k (single_decode)": 20.87e-3,
    "decode b1 30k (long_prefill decode)": 23.17e-3,
    "decode b32 ~640 (batch_decode)": 23.90e-3,
    "prefill 1,024 tokens": 143.22e-3,
    "prefill 8,192-token chunk, empty context": 1.233,       # batch_decode step 0 (1,233 ms) / long_prefill step 0 1,355
    "prefill 8,192-token chunk, 8k-30k context": 1.634,      # long_prefill mean of 4 chunks (30,000 tokens)
}

# integer costs, SXM pipe rates [M-SXM] applied to instruction counts [C]/[E]
# one 64-bit Sloth root: 70 products (sloth_checks.py: 61 squarings + 9 multiplies), card 76
C_ROOT = {"low": 15.0, "mid": 20.0, "high": 32.0}     # SM-clk per root [C] 15-32 (474-1,028 per 32 roots)
ENC_CLK_B = {"S2-64": (3.7, 6.4, 8.0), "S2-64-D4K": (3.7, 6.5, 8.1), "S1-64-D4K": (1.9, 3.2, 4.1)}   # [C] SM-clk/B
DEC_CLK_B = {"S2-64": (0.095, 0.146, 0.183), "S2-64-D4K": (0.115, 0.171, 0.214), "S1-64-D4K": (0.068, 0.107, 0.133)}  # [C]
DEC_INSTR_B = {"S2-64": 7.4, "S2-64-D4K": 9.7, "S1-64-D4K": 5.9}                     # [C] lane-instr per byte
E_OP = (12e-12, 18e-12)                     # [M-SXM] J per 32-bit integer op next to the read (round-1 referee)
P_CAP = 400.0                               # [M-NVL] W
P_READ = (300.0, 400.0)                     # [E] NVL board power during a held read; at the cap the clock drops

# ---------------------------------------------------------------------------------------------------------------
def poisson_max(mu, n):
    """Smallest k with P(X <= k)^n >= 1/2 for X ~ Poisson(mu) (median of the maximum over n lanes)."""
    if mu <= 0:
        return 0
    k, p, cdf = 0, math.exp(-mu), math.exp(-mu)
    while cdf ** n < 0.5:
        k += 1
        p *= mu / k
        cdf += p
    return k


def line(t):
    print(t)


# ---------------------------------------------------------------------------------------------------------------
# B. Honest cost on the NVL
# ---------------------------------------------------------------------------------------------------------------
def encode_us_per_token(card, which, f):
    return KV_TOKEN * ENC_CLK_B[card][which] / (SMS * f) * 1e6


def attention_mult_compute(card, which, f, read=READ_HELD):
    budget = SMS * f / read                 # SM-clk per byte the read leaves
    return max(1.0, DEC_CLK_B[card][which] / budget), budget


def attention_mult_power(card, e_op, p_read, read=READ_HELD):
    p_dec = read * DEC_INSTR_B[card] * e_op
    return max(1.0, (p_read + p_dec) / P_CAP), p_dec


def honest_section():
    line("== B. Honest cost on the H100 NVL (estimates; inputs labelled in the source)")
    line("\nB1. Encode per token written (256 KiB of BF16 KV), whole-GPU time, by SM clock")
    line("card        clock     opt     nom    pess  (us per token)")
    for card in ENC_CLK_B:
        for fk in ("cap_low", "cap_mid", "max"):
            f = F_CLK[fk]
            v = [encode_us_per_token(card, i, f) for i in range(3)]
            line("%-11s %-8s %6.1f  %6.1f  %6.1f" % (card, fk, *v))
    line("\nB2. Encode against measured vLLM step times (serial, no overlap; clock 1.0-1.4 GHz under load)")
    cases = [("prefill 1,024 tokens", 1024, STEP["prefill 1,024 tokens"]),
             ("prefill 8,192 chunk, empty ctx", 8192, STEP["prefill 8,192-token chunk, empty context"]),
             ("prefill 8,192 chunk, 8k-30k ctx", 8192, STEP["prefill 8,192-token chunk, 8k-30k context"]),
             ("decode b1", 1, STEP["decode b1 ~1.3k (single_decode)"]),
             ("decode b32", 32, STEP["decode b32 ~640 (batch_decode)"]),
             ("decode b64 (step est. 26.5 ms)", 64, 26.5e-3)]
    for card in ENC_CLK_B:
        for name, ntok, t in cases:
            lo = ntok * encode_us_per_token(card, 0, F_CLK["cap_mid"]) * 1e-6
            hi = ntok * encode_us_per_token(card, 2, F_CLK["cap_low"]) * 1e-6
            line("  %-11s %-32s +%.2f%% .. +%.2f%%  (%.2f-%.2f ms on %.1f ms)" % (card, name, 100 * lo / t, 100 * hi / t,
                                                                               lo * 1e3, hi * 1e3, t * 1e3))
    line("  Block-fill bursts (16-token chunk encoded when the block fills; 32 sequences in step):")
    for card in ENC_CLK_B:
        lo = 32 * 16 * encode_us_per_token(card, 0, F_CLK["cap_mid"]) * 1e-6
        hi = 32 * 16 * encode_us_per_token(card, 2, F_CLK["cap_low"]) * 1e-6
        line("  %-11s every 16th step of batch_decode: +%.1f..%.1f ms on 23.9 ms" % (card, lo * 1e3, hi * 1e3))

    line("\nB3. Attention kernel multiplier (decode attention, read at 3.26 TB/s held)")
    line("  compute model: max(1, decode SM-clk/B / budget SM-clk/B)")
    for card in DEC_CLK_B:
        row = []
        for fk in ("cap_low", "cap_mid", "max"):
            a = [attention_mult_compute(card, i, F_CLK[fk])[0] for i in range(3)]
            b = attention_mult_compute(card, 0, F_CLK[fk])[1]
            row.append("%s (budget %.4f): x%.2f / %.2f / %.2f" % (fk, b, *a))
        line("  %-11s %s" % (card, "; ".join(row)))
    line("  power model: (P_read + R x instr/B x e_op) / 400 W, e_op 12-18 pJ [M-SXM], P_read 300-400 W [E]")
    for card in DEC_INSTR_B:
        vals = []
        for e in E_OP:
            for pr in P_READ:
                vals.append(attention_mult_power(card, e, pr)[0])
        pd = [attention_mult_power(card, e, 350)[1] for e in E_OP]
        line("  %-11s decode power %.0f-%.0f W at the full read rate -> attention x%.2f .. x%.2f"
             % (card, pd[0], pd[1], min(vals), max(vals)))

    line("\nB3b. Referee's count of the decode (lane-instr per byte) and its pipe-time floor (SM-clk/B)")
    # per byte: (IMAD.WIDE, IMAD, ALU); squaring = 5 IMAD.WIDE + 1 IMAD + 15 ALU per 8-B word (card), Philox-10 per
    # 128-B row = 20 products; pi^-1 9 ALU per word; D^-1 per byte: 1.0 IMAD + 2.0-3.0 ALU (8 stages of the ALT1 pair
    # mix inverted: per 32-B pair and stage 4 IMAD, 4 IADD, 4 SHF, 4 LOP3), card 1.0 IMAD + 1.25 ALU.
    counts = {"S2-64": [(1.41, 0.25, 5.4)],
              "S1-64-D4K": [(0.79, 1.125, 4.4), (0.79, 1.125, 5.4)],
              "S2-64-D4K": [(1.41, 1.25, 7.4), (1.41, 1.25, 8.4)]}
    for card, cl in counts.items():
        out = []
        for w, m, a in cl:
            fma = (2 * w + m) / 64          # IMAD.WIDE takes two FMA-pipe slots (28.7/clk/SM measured on the SXM)
            alu = a / 64
            tot = (w + m + a) / 128
            out.append("%.1f instr/B, floor %.3f SM-clk/B (FMA %.3f, ALU %.3f)" % (w + m + a, max(fma, alu, tot), fma, alu))
        line("  %-11s %s" % (card, " .. ".join(out)))
    line("  The SXM's measured 256-bit squaring decode ran at about 0.55-0.6 of such a floor; card's opt values sit at")
    line("  1.1-1.2x these floors. On the ALU pipe S1-64-D4K's decode is not cheaper than S2-64's: D^-1 adds what the")
    line("  second squaring removes.")

    line("\nB4. Whole decode step and prefill multipliers")
    # attention share of decode steps (KV bytes / read rate over the step time)
    steps = {
        "b1 1k": (1 * 1024, 20.87e-3),
        "b1 8k": (1 * 8192, 20.87e-3 + 7 * 1024 * KV_TOKEN / READ_DECODE),
        "b1 32k": (32768, 23.17e-3 + 2768 * KV_TOKEN / READ_DECODE),
        "b64 1k (BF16 weights)": (64 * 1024, WEIGHTS_BF16 / READ_DECODE + 64 * 1024 * KV_TOKEN / READ_DECODE + 0.5e-3),
        "b64 3k (FP8 weights)": (64 * 3072, WEIGHTS_FP8 / READ_DECODE + 64 * 3072 * KV_TOKEN / READ_DECODE + 0.5e-3),
    }
    ntok = {"b1 1k": 1, "b1 8k": 1, "b1 32k": 1, "b64 1k (BF16 weights)": 64, "b64 3k (FP8 weights)": 64}
    line("  attention share of the step: " + "; ".join(
        "%s %.1f%% of %.1f ms" % (k, 100 * v[0] * KV_TOKEN / READ_DECODE / v[1], v[1] * 1e3) for k, v in steps.items()))
    prefill = {"prefill 2k": (2048, 2 * STEP["prefill 1,024 tokens"] * 1.02),        # [E] 2 x the 1k step, +2% attention
               "prefill 16k": (16384, STEP["prefill 8,192-token chunk, empty context"] +
                               STEP["prefill 8,192-token chunk, 8k-30k context"] * 0.88)}   # [E] second chunk at 8k ctx
    res = {}
    for card in DEC_CLK_B:
        line("  %s:" % card)
        for prof, (fa, wi, fe, ei) in {"opt": ("max", 0, "cap_mid", 0),
                                         "nom": ("cap_mid", 1, "cap_mid", 1),
                                         "pess": ("cap_low", 2, "cap_low", 2)}.items():
            A = attention_mult_compute(card, wi, F_CLK[fa])[0]
            out = {}
            for k, (kvtok, t) in steps.items():
                att = kvtok * KV_TOKEN / READ_DECODE
                enc = ntok[k] * encode_us_per_token(card, ei, F_CLK[fe]) * 1e-6
                out[k] = (t + (A - 1) * att + enc) / t
            for k, (n, t) in prefill.items():
                enc = n * encode_us_per_token(card, ei, F_CLK[fe]) * 1e-6
                ahead = 0.004 * t                      # [E] decode-ahead of the context into a plain scratch
                out[k] = (t + enc + ahead) / t
            gm = math.exp(sum(math.log(out[k]) for k in ("b1 32k", "b64 1k (BF16 weights)", "prefill 2k", "prefill 16k")) / 4)
            res[(card, prof)] = (A, out, gm)
            line("    %-4s attention x%.2f | " % (prof, A) + "; ".join("%s x%.3f" % (k, v) for k, v in out.items())
                 + " | GM(b1 32k, b64 1k, prefill 2k, 16k) x%.3f" % gm)
    return res


# ---------------------------------------------------------------------------------------------------------------
# C. Cheater against the accounting chain
# ---------------------------------------------------------------------------------------------------------------
PROFILES = {
    # f, c_root (SM-clk), phi, kappa, latency per hit S2 (s), c_hint (SM-clk per word), cache allowed
    "strong": dict(f=1.785e9, c_root=15.0 / 2, phi=0.15, kappa=0.2, lat=2.5e-6, c_hint=0.5, cache=True),
    "central": dict(f=1.4e9, c_root=20.0, phi=0.07, kappa=0.4, lat=6e-6, c_hint=1.5, cache=True),
    "weak": dict(f=1.2e9, c_root=32.0, phi=0.0, kappa=0.8, lat=13e-6, c_hint=5.0, cache=False),
}
# strong: card's optimistic root (15 SM-clk) halved for unmeasured FP64/IMMA help [E]; idle share 0.15 ([M-SXM] B = 16
#   phi 0.13-0.21); knee 0.2 ([M-SXM] B = 16, 8 us per hit, s 1e-3); 2.5 us per hit (2 roots, host CPU or a tuned GPU
#   chain [E]); hint rebuild 0.5 SM-clk/word [E, below the phase-2 estimate 1.0-1.8].
# weak: card's pessimistic root; no idle share; knee 0.8 ([M-SXM] large stalls); 13 us per hit (2 x 5.8 us measured
#   one root on the SXM [M-SXM], scaled to 1.2-1.785 GHz); hint 5.0 SM-clk/word (as built, 7.3x the read [M-SXM]).
SCRATCH = 80e6          # [E] unchallenged room for cached blocks: L2 (50 MB) + staging 20 MiB + margins
HINT_SAVE = 30 / 64     # sloth_checks.py: 34 bits kept of 64
# Pair-sum rebuild ("Sloth-encoded data compresses 2x when the plaintext is known", Amodo Design Team, 8 Dec 2026,
# https://amododesign.com/notes/memory-accounting-encoding-attack/; found by a reader of their "Memory Accounting"
# note): keep c1 + c2 per pair of words and both parity bits; rebuild a 4 KiB block with one batched inversion.
PAIR_PRODUCTS = 2.162  # sloth_checks.out section 9: modular products per word (a root is 70) [E: cost per product
                       # taken as c_root / 70]
PAIR_SAVE = 62 / 128   # sloth_checks.out section 9: 66 of 128 bits kept per pair


def cheater_time(card, strat, s_kv, layout, prof, probe=128):
    """Answer time of a cheater that removes fraction s_kv of the KV bytes (strategy strat) and rebuilds on demand.

    Returns (time, saving as fraction of KV, saving as fraction of image, work time, stall time, per-hit SM-clk)."""
    p = PROFILES[prof]
    f_kv = F_KV[layout]
    n_kv = N_PROBES * f_kv
    hits = n_kv * s_kv
    blk_hits = 32 * RHO                                  # expected probes per 4 KiB block per challenge (1.68)
    cache = (1 - math.exp(-blk_hits)) / blk_hits         # first-hit caching factor (0.49)
    if card == "S2-64":
        w_hit = 32 * p["c_root"]
        lat = p["lat"]
        save = s_kv
    elif card == "S2-64-D4K":
        w_hit = 1024 * p["c_root"]
        lat = p["lat"] + (1e-6 if prof != "weak" else 17e-6)
        save = s_kv
    elif card == "S1-64-D4K" and strat == "hint":
        w_hit = 512 * p["c_hint"]
        lat = 0.6 * p["lat"] + 1e-6
        save = HINT_SAVE * s_kv
    elif card == "S1-64-D4K" and strat == "pairsum":
        w_hit = 512 * p["c_root"] * PAIR_PRODUCTS / 70
        lat = 0.6 * p["lat"] + 1e-6
        save = PAIR_SAVE * s_kv
    elif card == "S1-64-D4K" and strat == "drop":
        w_hit = 512 * p["c_root"]
        lat = 0.5 * p["lat"] + 1e-6
        save = s_kv
    else:
        raise ValueError
    if card != "S2-64" and p["cache"]:
        dropped_blocks = s_kv * f_kv * LAYOUT_BYTES / 4096
        need = dropped_blocks * (1 - math.exp(-blk_hits)) * 4096
        frac = min(1.0, SCRATCH / need) if need > 0 else 1.0
        w_hit *= 1 - (1 - cache) * frac
    R = SMS * p["f"]
    work = hits * w_hit / R
    work_added = max(0.0, work - p["phi"] * T_H)
    # stalls: rounds with a hit per lane, each stalls the lane by lat; probes per lane per round 16 (128 B) or 2 (1 KiB)
    per_round = READS if probe == 128 else 2
    rounds = ROUNDS
    p_round = 1 - (1 - f_kv * s_kv) ** per_round
    mu = rounds * p_round
    kmax = poisson_max(mu, LANES)
    stall = p["kappa"] * kmax * lat
    t = T_H + work_added + stall
    return t, save, save * f_kv, work, stall, w_hit


def find_s(card, strat, layout, prof, target, probe=128):
    """Largest KV fraction removed whose answer time stays <= target (bisection on log s)."""
    lo, hi = 1e-7, 1.0
    if cheater_time(card, strat, hi, layout, prof, probe)[0] <= target:
        return hi
    if cheater_time(card, strat, lo, layout, prof, probe)[0] > target:
        return 0.0
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if cheater_time(card, strat, mid, layout, prof, probe)[0] <= target:
            lo = mid
        else:
            hi = mid
    return lo


def cheater_section():
    line("\n== C. Cheater against the accounting chain (NVL), estimates")
    line("RHO (image read per challenge) = %.4f; probes per 4 KiB block per challenge = %.2f; caching factor %.3f"
         % (RHO, 32 * RHO, (1 - math.exp(-32 * RHO)) / (32 * RHO)))
    for layout, f in F_KV.items():
        line("  %s: KV share %.3f; KV probes per challenge %.3g, per round %.0f, per lane %.0f"
             % (layout, f, N_PROBES * f, LANES * READS * f, ROUNDS * READS * f))
    line("\nC1. Per probe (128 B). Honest cost per probe = T_h / probes = %.1f ps of the whole GPU (%.1f SM-clk at 1.4 GHz)"
         % (T_H / N_PROBES * 1e12, T_H / N_PROBES * SMS * 1.4e9))
    for prof in PROFILES:
        p = PROFILES[prof]
        hon = T_H / N_PROBES * SMS * p["f"]
        for card, strat in (("S2-64", "drop"), ("S2-64-D4K", "drop"), ("S1-64-D4K", "hint"), ("S1-64-D4K", "pairsum"), ("S1-64-D4K", "drop")):
            _, _, _, _, _, w = cheater_time(card, strat, 1e-6, "BF16 weights", prof)
            w_nc = {"S2-64": 32 * p["c_root"], "S2-64-D4K": 1024 * p["c_root"],
                    "S1-64-D4K": 512 * {"hint": p["c_hint"], "pairsum": p["c_root"] * PAIR_PRODUCTS / 70,
                                        "drop": p["c_root"]}[strat]}[card]
            line("  %-7s %-10s %-4s per hit %7.0f SM-clk (%.2f ns whole GPU), Omega %6.0f; with first-hit cache %6.0f"
                 % (prof, card, strat, w_nc, w_nc / (SMS * p["f"]) * 1e9, w_nc / hon, w / hon))
        line("  %-7s S2-64 per KV round at s = 1 (BF16 layout): %.3g roots, %.1f us of whole GPU (round = 3.1 us)"
             % (prof, LANES * READS * F_KV["BF16 weights"] * 32,
                LANES * READS * F_KV["BF16 weights"] * 32 * p["c_root"] / (SMS * p["f"]) * 1e6))

    line("\nC2. Full drop of all KV (s = 1): answer time / honest 1.863 ms")
    for layout in F_KV:
        for prof in PROFILES:
            vals = []
            for card, strat in (("S2-64", "drop"), ("S2-64-D4K", "drop"), ("S1-64-D4K", "hint"), ("S1-64-D4K", "pairsum"), ("S1-64-D4K", "drop")):
                t = cheater_time(card, strat, 1.0, layout, prof)[0]
                vals.append("%s/%s x%.1f" % (card, strat, t / T_H))
            line("  %-13s %-7s %s" % (layout, prof, "; ".join(vals)))

    line("\nC3. Largest undetected saving, as % of KV and (in brackets) % of the challenged image")
    targets = [("1.10 T_h", 1.10 * T_H), ("1.31 T_h", HONEST_MAX_OVER_MED * T_H), ("1.40 T_h", 1.40 * T_H),
               ("3 x 1.31 T_h", 3 * HONEST_MAX_OVER_MED * T_H)]
    for layout in F_KV:
        line("  " + layout)
        for card, strat in (("S2-64", "drop"), ("S2-64-D4K", "drop"), ("S1-64-D4K", "hint"), ("S1-64-D4K", "pairsum"), ("S1-64-D4K", "drop")):
            for prof in PROFILES:
                cells = []
                for name, tgt in targets:
                    s = find_s(card, strat, layout, prof, tgt)
                    _, save, save_img, _, _, _ = cheater_time(card, strat, s, layout, prof)
                    cells.append("%s: %.3f%% (%.3f%%)" % (name, 100 * save, 100 * save_img))
                line("    %-10s %-4s %-7s %s" % (card, strat, prof, " | ".join(cells)))

    line("\nC4. Time against s for S2-64, BF16 layout (central profile): s_KV -> answer time / T_h (work, stall in us)")
    for s in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0):
        t, _, si, w, st, _ = cheater_time("S2-64", "drop", s, "BF16 weights", "central")
        line("  s_KV %.4f (image %.5f): x%.3f (work %.0f us, stall %.0f us)" % (s, si, t / T_H, w * 1e6, st * 1e6))

    line("\nC5. 1 KiB reads (chal_kb.py: 2 reads of 1 KiB per lane per round): S2-64 central, BF16 layout")
    for name, tgt in (("1.10 T_h", 1.1 * T_H), ("1.31 T_h", HONEST_MAX_OVER_MED * T_H)):
        s128 = find_s("S2-64", "drop", "BF16 weights", "central", tgt, 128)
        s1k = find_s("S2-64", "drop", "BF16 weights", "central", tgt, 1024)
        line("  %s: s_KV 128 B %.3f%%, 1 KiB %.3f%% (same work per byte; 8x fewer stalls per lane)" % (name, 100 * s128, 100 * s1k))
    line("  D4K cards, work per byte read when a read lands in a dropped block (roots or rebuilds per byte):")
    for name, words in (("S2-64-D4K", 1024), ("S1-64-D4K", 512)):
        lam128 = 32 * RHO
        lam1k = 4 * RHO
        c128 = (1 - math.exp(-lam128)) / lam128
        c1k = (1 - math.exp(-lam1k)) / lam1k
        line("    %s: 128-B reads %.1f per B (%.1f with first-hit cache); 1 KiB reads, D over one token's 4 KiB: %.2f"
             " (%.2f cached); 1 KiB reads, D over a head's 16 tokens (4 blocks per read): %.1f"
             % (name, words / 128, words / 128 * c128, words / 1024, words / 1024 * c1k, 4 * words / 1024))
    line("  S2-64: 0.25 per B for both read sizes.")

    line("\nC6. Sensitivity: S1-64-D4K hint rebuild cost per word (SM-clk), BF16 layout, deadline 1.31 T_h, strong profile")
    saved = PROFILES["strong"]["c_hint"]
    for ch in (0.25, 0.5, 1.0, 1.5, 5.0):
        PROFILES["strong"]["c_hint"] = ch
        s = find_s("S1-64-D4K", "hint", "BF16 weights", "strong", HONEST_MAX_OVER_MED * T_H)
        _, save, si, _, _, _ = cheater_time("S1-64-D4K", "hint", s, "BF16 weights", "strong")
        line("  c_hint %.2f: saved %.3f%% of KV (%.3f%% of the image)" % (ch, 100 * save, 100 * si))
    PROFILES["strong"]["c_hint"] = saved
    line("  S2-64 strong at the same deadline, for comparison: see C3.")

    line("\nC7. Pair-sum rebuild (Amodo Design, 8 Dec 2026), S1-64-D4K: SM-clk per word = c_root x %.3f / 70, against the"
         " 34-bit hint and S2-64-D4K's revival threshold (0.8)" % PAIR_PRODUCTS)
    for prof in PROFILES:
        p = PROFILES[prof]
        c = p["c_root"] * PAIR_PRODUCTS / 70
        line("  %-7s pair-sum %.2f SM-clk/word (34-bit hint %.2f); below 0.8: %s" % (prof, c, p["c_hint"], c < 0.8))


# ---------------------------------------------------------------------------------------------------------------
# D. Baselines: plain committed KV, recompute from tokens, floors
# ---------------------------------------------------------------------------------------------------------------
def baseline_section():
    line("\n== D. What plain committed KV and the current challenge already give (estimates)")
    layer_w = WEIGHTS_BF16 / 64
    line("D1. Recompute one dropped KV slot of the honest model at layer l from the tokens: one pass of layers 0..l-1")
    for l in (1, 8, 32, 63):
        t = l * layer_w / READ_HELD
        line("  layer %2d: weights %.1f GB -> >= %.2f ms per round with such a hit (challenge 1.86 ms, round 3.1 us)"
             % (l, l * layer_w / 1e9, t * 1e3))
    line("  Layer 0 needs no other KV: K, V = norm/proj of the token's embedding (10 KiB) and 21 MB of layer-0 K and V projections")
    line("  (fit in L2): free to drop under plain KV, 1/64 = 1.6% of KV.")
    line("D2. Plain KV with a compact form (no encoding): rebuild per 128-B probe = a decompression of 64 elements,")
    line("  tens to hundreds of instructions, no extra dependent HBM read. Omega about 1. Undetected saving = the")
    line("  compressible fraction: entropy coding of honest BF16 KV about 25-30% of KV [E]; an adversarial model up to")
    line("  about 100% of KV.")
    for layout, f in F_KV.items():
        line("  %s: 25-30%% of KV = %.1f-%.1f%% of the image; 90%% of KV = %.1f%%" % (layout, 25 * f, 30 * f, 90 * f))
    line("D3. Encoding-independent floors [M-NVL]: 0.5 GiB in pinned host memory +1.0-3.3% (not caught), 1 GiB caught;")
    line("  up to 4 GiB on the NVLink peer not caught (domain challenge not built). 0.5 GiB = %.2f%% of the image."
         % (100 * 0.5 * 2**30 / LAYOUT_BYTES))


if __name__ == "__main__":
    honest_section()
    cheater_section()
    baseline_section()
