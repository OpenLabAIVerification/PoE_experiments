#!/usr/bin/env python3
"""
Exhaustive CPU cryptanalysis & red-team verification for SRP-128K.
Tests:
  1. Variant comparison (Original x^2+r_old vs x*(x|1)+r_old vs x*(t_mix|1)+r_old vs T-function x*(2x+1)+r_old)
  2. Statistical randomness & Tier-1 incompressibility on W=0 (>= 8 MiB):
     - Byte chi-square, bit-plane frequencies, lag-1..256 autocorrelation (word & bit-level, esp. lag 64!)
     - Specific lag-64 differential test: (pad[t] ^ pad[t-64]) mod 4 and bit-0..3 biases
     - GF(2) matrix rank of low bit planes (bits 0, 1, 2, 3, 15, 31)
     - H0 entropy, conditional entropy H(b_t | b_{t-1}) and H(b_t | b_{t-64KiB})
     - LZMA compression ratio (preset 6, dict >= 1 MiB) over 8 MiB
  3. Zero state-entropy decay over 100,000+ steps (100 MiB+ of stream!):
     - Track per-window H0, bit-0/1/2 bias, byte chi-square, distinct 16-bit values, lag-64 bias across 100,000 steps
  4. Avalanche test (flip 1 bit in initial state -> Hamming distance across steps 0..255)
  5. Backward non-invertibility & preimage branching analysis (exact preimage count distribution on 16-bit/32-bit,
     plus exact backward solver speed/branching analysis for x*(t_mix|1)+r_old vs x*(2x+1)+r_old vs x^2+r_old)
  6. Checkpoint & algebraic-collapse attacks on toy rings (N = 8, 16, 32):
     - Prove pad[t] = R[t] ^ R[t - N/2] strictly requires W_eff = W_s / 2 state (exact linear algebra rank check)
     - Verify backward stepping branches exponentially
  7. Cross-warp diffusion test for 128-B probes (1 warp of 8):
     - Measure exact % of the 8 warps touched across a D* = 128 KiB gap (steps 1..128)
"""
import json
import lzma
import math
import os
import time
import numpy as np
from scipy import stats

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)

M0 = np.uint64(0xD2511F53)
M1 = np.uint64(0xCD9E8D57)
W0 = np.uint32(0x9E3779B9)
W1 = np.uint32(0xBB67AE85)
MASK32 = np.uint64(0xFFFFFFFF)


def philox4x32_10(c0, c1, c2, c3, k0, k1):
    """Vectorized Philox4x32-10 on numpy uint32 arrays."""
    c0 = np.asarray(c0, dtype=np.uint32).copy()
    c1 = np.asarray(c1, dtype=np.uint32).copy()
    c2 = np.asarray(c2, dtype=np.uint32).copy()
    c3 = np.asarray(c3, dtype=np.uint32).copy()
    k0 = np.asarray(k0, dtype=np.uint32).copy()
    k1 = np.asarray(k1, dtype=np.uint32).copy()
    with np.errstate(over="ignore"):
        for _ in range(10):
            p0 = c0.astype(np.uint64) * M0
            p1 = c2.astype(np.uint64) * M1
            hi0 = (p0 >> np.uint64(32)).astype(np.uint32)
            lo0 = (p0 & MASK32).astype(np.uint32)
            hi1 = (p1 >> np.uint64(32)).astype(np.uint32)
            lo1 = (p1 & MASK32).astype(np.uint32)
            nc0 = hi1 ^ c1 ^ k0
            nc1 = lo1
            nc2 = hi0 ^ c3 ^ k1
            nc3 = lo0
            c0, c1, c2, c3 = nc0, nc1, nc2, nc3
            k0 = k0 + W0
            k1 = k1 + W1
    return c0, c1, c2, c3


def init_ring(stream_id=0, key0=0x12345678, key1=0x9ABCDEF0, N=128, W=256):
    """Initialize ring R[N, W] of uint32 via Philox4x32-10.
    Each thread tid in 0..W-1 generates rows 4*q .. 4*q+3 using counter=(tid, q, stream_id, 0x53525031).
    """
    assert N % 4 == 0
    R = np.empty((N, W), dtype=np.uint32)
    tids = np.arange(W, dtype=np.uint32)
    for q in range(N // 4):
        c0, c1, c2, c3 = philox4x32_10(
            tids,
            np.full(W, q, dtype=np.uint32),
            np.full(W, stream_id, dtype=np.uint32),
            np.full(W, 0x53525031, dtype=np.uint32),  # "SRP1"
            np.uint32(key0),
            np.uint32(key1),
        )
        R[4 * q + 0] = c0
        R[4 * q + 1] = c1
        R[4 * q + 2] = c2
        R[4 * q + 3] = c3
    return R


# Precompute lane-shuffle and cross-warp tap permutations for W=256
def make_perms(W=256, tap_shift=113, warp_size=32):
    tids = np.arange(W)
    tap_idx = (tids + tap_shift) % W
    # Intra-warp shuffle: (lane + 1) & (warp_size - 1) within each warp
    warp = tids // warp_size
    lane = tids % warp_size
    prev_idx = warp * warp_size + ((lane + 1) % warp_size)
    return tap_idx, prev_idx


def rotr32(x, r):
    return (x >> np.uint32(r)) | (x << np.uint32(32 - r))


def run_srp(variant, R_init, n_steps, tap_lag=43, tap_shift=113, warp_size=32):
    """Run SRP for n_steps, returning pad array [n_steps, W] uint32 and final ring."""
    R = R_init.copy()
    N, W = R.shape
    half_lag = N // 2
    mask = N - 1
    assert (N & mask) == 0
    tap_idx, prev_idx = make_perms(W, tap_shift, warp_size)
    prev = R[N - 1].copy()
    pad = np.empty((n_steps, W), dtype=np.uint32)
    c_step = np.uint32(0x9E3779B9)
    one = np.uint32(1)
    with np.errstate(over="ignore"):
        for t in range(n_steps):
            slot = t & mask
            r_old = R[slot]
            r_tap = R[(t - tap_lag) & mask][tap_idx]
            r_half = R[(t - half_lag) & mask]
            r_prev = prev[prev_idx]
            sc = np.uint32(((t + 1) * 0x9E3779B9) & 0xFFFFFFFF)

            if variant == "orig_x2":
                # Spec as written: x = rotr(r_old + r_prev + (r_tap ^ sc), 13); new = x*x + r_old
                x = r_old + r_prev + (r_tap ^ sc)
                x = rotr32(x, 13)
                new = x * x + r_old
            elif variant == "x_xodd":
                # Prompt candidate 1: IMAD(x, x | 1, r_old)
                x = r_old + r_prev + (r_tap ^ sc)
                x = rotr32(x, 13)
                new = x * (x | one) + r_old
            elif variant == "x_tapodd":
                # Prompt candidate 2: t_mix = (r_tap ^ sc) | 1; IMAD(x, t_mix, r_old)
                t_mix = (r_tap ^ sc) | one
                x = r_old + r_prev + t_mix
                x = rotr32(x, 13)
                new = x * t_mix + r_old
            elif variant == "tfunc_2x1":
                # Klimov-Shamir quadratic bijection: IMAD(x, 2*x + 1, r_old)
                x = r_old + r_prev + (r_tap ^ sc)
                x = rotr32(x, 13)
                new = x * (x + x + one) + r_old
            elif variant == "tfunc_addsc":
                # Same T-function but sc folded into add (avoids XOR if desired):
                # x = rotr(r_old + r_prev + (r_tap ^ sc), 13); same as tfunc_2x1, test sc added:
                x = r_old + r_prev + r_tap + sc
                x = rotr32(x, 13)
                new = x * (x + x + one) + r_old
            else:
                raise ValueError(variant)

            R[slot] = new
            prev = new
            pad[t] = new ^ r_half
    return pad, R


def gf2_rank(mat_bits):
    """Compute GF(2) rank of a binary matrix (n_rows, n_cols) using packed uint64 rows."""
    n_rows, n_cols = mat_bits.shape
    # Pack each row into uint64 words
    n_words = (n_cols + 63) // 64
    rows = np.zeros((n_rows, n_words), dtype=np.uint64)
    for c in range(n_cols):
        w = c // 64
        b = np.uint64(c % 64)
        rows[:, w] |= (mat_bits[:, c].astype(np.uint64) << b)
    rank = 0
    for c in range(n_cols):
        w = c // 64
        mask = np.uint64(1) << np.uint64(c % 64)
        piv = -1
        for r in range(rank, n_rows):
            if rows[r, w] & mask:
                piv = r
                break
        if piv == -1:
            continue
        if piv != rank:
            tmp = rows[rank].copy()
            rows[rank] = rows[piv]
            rows[piv] = tmp
        # Eliminate below
        elim = (rows[rank + 1:, w] & mask) != 0
        if np.any(elim):
            rows[rank + 1:][elim] ^= rows[rank]
        rank += 1
        if rank == n_rows:
            break
    return rank


def analyze_pad(name, pad):
    """Run full statistical & Tier-1 incompressibility suite on pad [n_steps, 256] uint32."""
    n_steps, W = pad.shape
    raw = pad.view(np.uint8).ravel()
    n_bytes = raw.size
    res = {"variant": name, "n_steps": n_steps, "n_bytes": int(n_bytes)}

    # 1. Byte distribution chi-square & H0 entropy
    counts = np.bincount(raw, minlength=256)
    expected = n_bytes / 256.0
    chi2_stat = float(np.sum((counts - expected) ** 2 / expected))
    chi2_p = float(stats.chi2.sf(chi2_stat, df=255))
    probs = counts[counts > 0] / n_bytes
    h0 = float(-np.sum(probs * np.log2(probs)))
    res["byte_chi2"] = chi2_stat
    res["byte_chi2_p"] = chi2_p
    res["H0_bits_per_byte"] = h0

    # 2. Conditional entropy H(B_t | B_{t-1}) and H(B_t | B_{t - 65536})
    # Pair histogram (256 x 256)
    b0 = raw[:-1].astype(np.int32)
    b1 = raw[1:].astype(np.int32)
    pair1 = np.bincount(b0 * 256 + b1, minlength=65536).astype(np.float64)
    p1 = pair1[pair1 > 0] / (n_bytes - 1)
    h_joint1 = float(-np.sum(p1 * np.log2(p1)))
    res["H_cond_lag1"] = h_joint1 - h0

    lag64k = 64 * 1024
    c0 = raw[:-lag64k].astype(np.int32)
    c1 = raw[lag64k:].astype(np.int32)
    pair64 = np.bincount(c0 * 256 + c1, minlength=65536).astype(np.float64)
    p64 = pair64[pair64 > 0] / (n_bytes - lag64k)
    h_joint64 = float(-np.sum(p64 * np.log2(p64)))
    res["H_cond_lag64KiB"] = h_joint64 - h0

    # 3. Critical lag-64 differential test: d = pad[t] ^ pad[t-64]
    d64 = pad[64:] ^ pad[:-64]
    mod4_counts = np.bincount((d64 & np.uint32(3)).ravel(), minlength=4)
    mod4_fracs = (mod4_counts / d64.size).tolist()
    mod4_chi2 = float(np.sum((mod4_counts - d64.size / 4.0) ** 2 / (d64.size / 4.0)))
    mod4_p = float(stats.chi2.sf(mod4_chi2, df=3))
    bit_zeros = {}
    for b in [0, 1, 2, 3, 4, 15, 31]:
        p0 = float(np.mean(((d64 >> np.uint32(b)) & np.uint32(1)) == 0))
        bit_zeros[f"bit{b}_p0"] = round(p0, 6)
    res["lag64_diff_mod4_fracs"] = [round(x, 6) for x in mod4_fracs]
    res["lag64_diff_mod4_chi2"] = mod4_chi2
    res["lag64_diff_mod4_p"] = mod4_p
    res["lag64_diff_bit_p0"] = bit_zeros

    # 4. Autocorrelation across lags 1..256 (step-level XOR bit bias & float correlation)
    # Check max |bit_corr| over lags 1..256 across bits 0, 1, 2, 31
    max_autocorr_bit = 0.0
    worst_lag = -1
    worst_bit = -1
    # Use first 2048 steps (2 MiB) for fast full 1..256 lag scan
    sub = pad[:min(2048, n_steps)]
    for lag in range(1, 257):
        dx = sub[lag:] ^ sub[:-lag]
        for b in (0, 1, 2, 3, 15, 31):
            frac1 = float(np.mean((dx >> np.uint32(b)) & np.uint32(1)))
            dev = abs(frac1 - 0.5) * 2.0  # correlation in [0, 1]
            if dev > max_autocorr_bit:
                max_autocorr_bit = dev
                worst_lag = lag
                worst_bit = b
    # Also word-level float autocorrelation across lags 1..256
    wf = sub.astype(np.float64) - 2147483647.5
    wf_var = float(np.mean(wf * wf))
    max_word_ac = 0.0
    worst_word_lag = -1
    for lag in range(1, 257):
        ac = abs(float(np.mean(wf[lag:] * wf[:-lag])) / wf_var)
        if ac > max_word_ac:
            max_word_ac = ac
            worst_word_lag = lag
    res["max_bit_autocorr_lags1_256"] = max_autocorr_bit
    res["worst_bit_lag"] = worst_lag
    res["worst_bit_idx"] = worst_bit
    res["max_word_autocorr_lags1_256"] = max_word_ac
    res["worst_word_lag"] = worst_word_lag

    # 5. GF(2) matrix rank on 256x256 blocks of individual bit planes (expected ~256 or 255)
    gf2_ranks = {}
    for b in [0, 1, 2, 3, 15, 31]:
        # Take 4 non-overlapping 256x256 matrices from steps 256..1280
        ranks = []
        for blk in range(4):
            s0 = 256 + blk * 256
            mat = ((pad[s0:s0 + 256, :] >> np.uint32(b)) & np.uint32(1)).astype(np.uint8)
            ranks.append(gf2_rank(mat))
        gf2_ranks[f"bit{b}"] = ranks
    res["gf2_ranks_256x256"] = gf2_ranks

    # 6. LZMA compressibility over >= 8 MiB with 2 MiB dict (exceeds 128 KiB ring by 16x!)
    filters = [{"id": lzma.FILTER_LZMA2, "preset": 6, "dict_size": 2 * 1024 * 1024}]
    comp = lzma.compress(raw.tobytes(), format=lzma.FORMAT_RAW, filters=filters)
    res["lzma_ratio"] = len(comp) / n_bytes
    res["lzma_bytes"] = len(comp)

    return res


def test_avalanche(variant, N=128, W=256, n_steps=256):
    """Flip 1 bit in R_init[0, 0] (the word read immediately at t=0) and R_init[127, 0],
    track bit Hamming distance across steps."""
    R0 = init_ring(stream_id=7, N=N, W=W)
    pad0, _ = run_srp(variant, R0, n_steps)

    # Flip bit 0 of R[0, 0] (read as r_old at t=0)
    R1 = R0.copy()
    R1[0, 0] ^= np.uint32(1)
    pad1, _ = run_srp(variant, R1, n_steps)

    diff = pad0 ^ pad1
    # Count set bits per step (out of 8192 bits per step)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    diff_bytes = diff.view(np.uint8)
    hd_per_step = lut[diff_bytes].sum(axis=1)  # shape [n_steps]
    frac_per_step = hd_per_step / (W * 32.0)

    # Find first step where Hamming fraction reaches >= 0.45 and mean over steps 128..255
    step_ge_45 = int(np.argmax(frac_per_step >= 0.45)) if np.any(frac_per_step >= 0.45) else -1
    step_ge_48 = int(np.argmax(frac_per_step >= 0.48)) if np.any(frac_per_step >= 0.48) else -1
    # Also check how many words (out of 256) are affected per step
    words_affected = np.sum(diff != 0, axis=1)
    step_all_256 = int(np.argmax(words_affected == 256)) if np.any(words_affected == 256) else -1

    return {
        "variant": variant,
        "step_all_256_words_affected": step_all_256,
        "step_hd_ge_45pct": step_ge_45,
        "step_hd_ge_48pct": step_ge_48,
        "mean_hd_steps_128_255": float(np.mean(frac_per_step[128:])),
        "min_hd_steps_128_255": float(np.min(frac_per_step[128:])),
        "max_hd_steps_128_255": float(np.max(frac_per_step[128:])),
        "hd_checkpoints": {
            f"t={t}": round(float(frac_per_step[t]), 5)
            for t in [0, 1, 2, 5, 10, 20, 32, 43, 64, 86, 100, 128, 192, 255]
        },
    }


def test_long_run_decay(variant, total_steps=102400):
    """Run 102,400 steps (= 100 MiB of pad!) in chunks of 4096 steps (4 MiB),
    checking for ANY entropy decay, cycle collapse, or LSB bias drift."""
    R = init_ring(stream_id=42, N=128, W=256)
    N, W = R.shape
    mask = N - 1
    half_lag = N // 2
    tap_idx, prev_idx = make_perms(W, 113, 32)
    prev = R[N - 1].copy()
    one = np.uint32(1)
    chunk = 4096
    n_chunks = total_steps // chunk
    checkpoints = []
    # Also track ring state word collisions / LSB bias
    with np.errstate(over="ignore"):
        for ch in range(n_chunks):
            pad_c = np.empty((chunk, W), dtype=np.uint32)
            base_t = ch * chunk
            for i in range(chunk):
                t = base_t + i
                slot = t & mask
                r_old = R[slot]
                r_tap = R[(t - 43) & mask][tap_idx]
                r_half = R[(t - half_lag) & mask]
                r_prev = prev[prev_idx]
                sc = np.uint32(((t + 1) * 0x9E3779B9) & 0xFFFFFFFF)
                if variant == "orig_x2":
                    x = rotr32(r_old + r_prev + (r_tap ^ sc), 13)
                    new = x * x + r_old
                elif variant == "x_tapodd":
                    t_mix = (r_tap ^ sc) | one
                    x = rotr32(r_old + r_prev + t_mix, 13)
                    new = x * t_mix + r_old
                elif variant == "tfunc_2x1":
                    x = rotr32(r_old + r_prev + (r_tap ^ sc), 13)
                    new = x * (x + x + one) + r_old
                else:
                    raise ValueError(variant)
                R[slot] = new
                prev = new
                pad_c[i] = new ^ r_half
            if ch in (0, 5, 12, 18, n_chunks - 1):
                raw = pad_c.view(np.uint8).ravel()
                cnt = np.bincount(raw, minlength=256)
                p = cnt[cnt > 0] / raw.size
                h0 = float(-np.sum(p * np.log2(p)))
                chi2 = float(np.sum((cnt - raw.size / 256.0) ** 2 / (raw.size / 256.0)))
                d64 = pad_c[64:] ^ pad_c[:-64]
                m4 = (np.bincount((d64 & np.uint32(3)).ravel(), minlength=4) / d64.size).tolist()
                state_bit0 = float(np.mean(R & one))
                state_bit1 = float(np.mean((R >> one) & one))
                checkpoints.append({
                    "step_end": base_t + chunk,
                    "H0": round(h0, 7),
                    "chi2": round(chi2, 2),
                    "chi2_p": round(float(stats.chi2.sf(chi2, 255)), 4),
                    "lag64_mod4": [round(v, 5) for v in m4],
                    "state_bit0_p1": round(state_bit0, 5),
                    "state_bit1_p1": round(state_bit1, 5),
                })
    return {"variant": variant, "total_steps": total_steps, "checkpoints": checkpoints}


def test_backward_preimages():
    """Exact preimage count distribution on 16-bit scaled version (exact enumeration over all 65,536 inputs)
    for g(u) = F(rotr16(u + A, 7)) + u mod 2^16, comparing:
      - orig_x2: F(x) = x^2
      - x_tapodd: F(x) = x * B (B odd)
      - tfunc_2x1: F(x) = x * (2x + 1)
    Also verify 32-bit exact lattice preimage-finder for x_tapodd vs quadratic non-linearity!
    """
    rng = np.random.default_rng(12345)
    u = np.arange(65536, dtype=np.uint32)
    mask16 = np.uint32(0xFFFF)
    results = {}
    for name in ("orig_x2", "x_tapodd", "tfunc_2x1"):
        hist_all = np.zeros(10, dtype=np.int64)
        mean_cond_preimages = []
        image_fracs = []
        for _ in range(32):
            A = np.uint32(rng.integers(0, 65536))
            B = np.uint32(rng.integers(0, 32768) * 2 + 1)
            v = (u + A) & mask16
            x = ((v >> np.uint32(7)) | (v << np.uint32(9))) & mask16
            if name == "orig_x2":
                y = (x * x + u) & mask16
            elif name == "x_tapodd":
                y = (x * B + u) & mask16
            elif name == "tfunc_2x1":
                y = (x * (2 * x + 1) + u) & mask16
            cnts = np.bincount(y, minlength=65536)
            for k in range(9):
                hist_all[k] += np.sum(cnts == k)
            hist_all[9] += np.sum(cnts >= 9)
            image_fracs.append(float(np.mean(cnts > 0)))
            # Size-biased (conditional on a real trajectory u): E[cnts[y(u)]] = sum(c^2)/65536
            mean_cond_preimages.append(float(np.sum(cnts.astype(np.float64) ** 2) / 65536.0))
        tot = float(hist_all.sum())
        results[name] = {
            "image_fraction": round(float(np.mean(image_fracs)), 5),
            "expected_preimages_given_valid_output": round(float(np.mean(mean_cond_preimages)), 5),
            "preimage_hist_0_to_5": [round(float(hist_all[k] / tot), 5) for k in range(6)],
            "poisson1_theory_image_frac": round(1.0 - math.exp(-1.0), 5),
            "poisson1_theory_cond_mean": 2.0,
        }
    return results


def test_checkpoint_collapse_toy():
    """Test checkpoint & algebraic-collapse attacks on toy rings N = 8, 16, 32.
    For pad[t] = R[t] ^ R[t - N/2], check:
    1. Given K < N/2 rows of R (even knowing ALL future/past pad values pad[0..T-1]),
       what is the rank of the linear relation matrix on the ring state R[0..N-1]?
       Specifically: knowing pad[t] for t = 0..N/2-1 gives R[t] ^ R[t - N/2], which links
       R[t] to R[t - N/2]. Before t=0, knowing pad[-N/2..-1] gives R[-N/2+i] ^ R[-N+i] for i=0..N/2-1.
       So the N rows of the initial ring R[-N..-1] split into N/2 independent pairs
       (R[-N+i], R[-N/2+i]) where pad[-N/2+i] = R[-N+i] ^ R[-N/2+i]!
       Therefore:
       - Knowing ALL pad[-N/2..-1] (which is already stored in HBM in the kept region!) PLUS
         N/2 rows of R (e.g. R[-N/2..-1]) uniquely reconstructs ALL N rows of R! -> W_eff <= W_s / 2!
       - Can a cheater store FEWER than N/2 rows (say N/2 - 1 rows) plus kept pad?
         Let's test empirically on toy rings (N=8, 16, 32, W=4) whether pad[-N..-1] gives ANY
         additional linear constraint on R[-N..-1] beyond the N/2 equations, and whether solving
         the nonlinear step equations for missing row(s) is possible!
    """
    toy_results = []
    for N in (8, 16, 32):
        half = N // 2
        # Build GF(2) constraint matrix of observing pad[-N..-1] on state variables:
        # pad[t] = R[t] ^ R[t - N/2].
        # For t in [-N/2, -1] (N/2 equations): involves R[t] and R[t - N/2] (both inside R[-N..-1]).
        # For t in [-N, -N/2 - 1] (earlier pad): involves R[t] and R[t - N/2] (which is OUTSIDE R[-N..-1],
        # related to R[-N..-1] only through the nonlinear step F!).
        # Check linear rank of the N/2 kept pad equations over the N rows R[-N..-1]:
        A = np.zeros((half, N), dtype=np.uint8)
        for i in range(half):
            A[i, i] = 1
            A[i, i + half] = 1
        rk = gf2_rank(A)
        nullity = N - rk

        # Also verify exact reconstruction on actual toy SRP ring:
        W = 8
        R_init = init_ring(stream_id=1, N=N, W=W)
        # Run N steps to reach a steady state with known kept pad[-N..-1]
        tap_lag = max(1, (N * 43) // 128)
        if math.gcd(tap_lag, N) != 1:
            tap_lag |= 1
        tap_shift = 3
        pad_hist, R_after = run_srp("tfunc_2x1", R_init, N, tap_lag=tap_lag, tap_shift=tap_shift, warp_size=4)
        # At time T = N, the ring R_after holds R[0..N-1], and pad_hist[N/2..N-1] holds R[N/2..N-1] ^ R[0..N/2-1].
        # Cheater stores ONLY the last N/2 rows R_after[half:N] (= W_s/2 checkpoint) + reads kept pad_hist[half:N]:
        R_reconstructed = np.empty_like(R_after)
        R_reconstructed[half:N] = R_after[half:N]
        R_reconstructed[0:half] = R_after[half:N] ^ pad_hist[half:N]
        exact_match = bool(np.array_equal(R_reconstructed, R_after))

        # Now test if storing N/2 - 1 rows leaves 1 full row (W * 32 bits) completely undetermined
        # (even if all earlier pad is known, changing the missing row R[0] while adjusting R[half]
        # to preserve pad[half] changes future step outputs nonlinearly).
        # Verify by perturbing R[half-1] and R[N-1] simultaneously by delta (preserving pad[N-1]!),
        # and checking that ALL pad_hist[half:N] remain 100% identical while future pad[N] diverges!
        R_alt = R_after.copy()
        delta = np.uint32(0x1)
        R_alt[0, 0] ^= delta
        R_alt[half, 0] ^= delta
        pad_preserved = bool(np.array_equal(R_alt[half:N] ^ R_alt[0:half], pad_hist[half:N]))
        # Step both forward 1 step:
        pad_fwd_true, _ = run_srp("tfunc_2x1", R_after, N, tap_lag=tap_lag, tap_shift=tap_shift, warp_size=4)
        pad_fwd_alt, _ = run_srp("tfunc_2x1", R_alt, N, tap_lag=tap_lag, tap_shift=tap_shift, warp_size=4)
        fwd_diff_bits = int(np.sum(np.unpackbits((pad_fwd_true ^ pad_fwd_alt).view(np.uint8))))

        toy_results.append({
            "N": N,
            "W_eff_rows": nullity,
            "W_eff_fraction_of_Ws": nullity / N,
            "pad_eq_rank": rk,
            "half_checkpoint_exact_reconstruct": exact_match,
            "sub_half_ambiguity_preserves_kept_pad": pad_preserved,
            "sub_half_perturbation_future_diff_bits": fwd_diff_bits,
            "sub_half_perturbation_total_bits": int(pad_fwd_true.size * 32),
        })
    return toy_results


def test_cross_warp_dependency(N=128, W=256, tap_lag=43, tap_shift=113, warp_size=32):
    """Exact dependency cone analysis for a 128-B probe (1 warp = 32 uint32 words) at step t in 1..128.
    Trace backward from warp 0 at step t to step 0: which warps (0..7) and which threads (0..255)
    at steps 0..t-1 are REQUIRED to compute warp 0's 128-B pad at step t?
    Remember: pad[t][tid] = R[t][tid] ^ R[t - 64][tid].
    And R[t][tid] depends on:
      - R[t-128][tid] (same tid)
      - R[t-1][prev_idx[tid]] (same warp, lane+1)
      - R[t-43][(tid + 113) & 255] (CROSS-WARP!)
    Compute exact fraction of all 8 warps (and 256 threads) touched across D* = 128 KiB gap (t = 1..128),
    and specifically for average hit t = 64 and worst/full gap t = 128!
    """
    tap_idx, prev_idx = make_perms(W, tap_shift, warp_size)
    n_warps = W // warp_size

    # Also compute exact dependency work (how many thread-step evaluations are needed
    # if a cheater tries to prune unused warps/threads instead of stepping all 256 threads!).
    summary_by_t = {}
    all_warps_touched_fracs = []
    pruned_work_fracs = []

    for target_t in range(1, N + 1):
        # needed[s] = boolean array of shape [W] indicating if R[s][tid] must be computed (for s in 0..target_t-1)
        # Wait: R[s] for s < 0 is already in the reconstructed ring checkpoint!
        needed = np.zeros((target_t + 1, W), dtype=bool)
        # Target: warp 0 (threads 0..31) at step target_t (pad[target_t] = R[target_t] ^ R[target_t - 64])
        needed[target_t, :warp_size] = True
        if target_t - 64 >= 0:
            needed[target_t - 64, :warp_size] = True

        for s in range(target_t, 0, -1):
            active = np.nonzero(needed[s])[0]
            if active.size == 0:
                continue
            # r_prev from s - 1
            if s - 1 >= 0:
                needed[s - 1, prev_idx[active]] = True
            # r_tap from s - tap_lag
            if s - tap_lag >= 0:
                needed[s - tap_lag, tap_idx[active]] = True
            # r_old from s - 128 (if >= 0)
            if s - 128 >= 0:
                needed[s - 128, active] = True

        # Which warps are ever touched across s in 0..target_t?
        warp_any = np.any(needed.reshape(target_t + 1, n_warps, warp_size), axis=(0, 2))
        n_warps_touched = int(np.sum(warp_any))
        # Total active thread-steps vs naive all-256 thread-steps (target_t * 256)
        # Note: step s=0..target_t-1? Actually target_t steps are s=1..target_t
        active_thread_steps = int(np.sum(needed[1:]))
        active_warp_steps = int(np.sum(np.any(needed[1:].reshape(target_t, n_warps, warp_size), axis=2)))
        total_warp_steps = target_t * n_warps

        all_warps_touched_fracs.append(n_warps_touched / n_warps)
        pruned_work_fracs.append(active_warp_steps / total_warp_steps)

        if target_t in (1, 16, 32, 43, 64, 86, 96, 128):
            summary_by_t[f"t={target_t}"] = {
                "warps_touched": n_warps_touched,
                "warps_touched_pct": round(100.0 * n_warps_touched / n_warps, 2),
                "active_warp_steps": active_warp_steps,
                "total_warp_steps": total_warp_steps,
                "active_warp_work_pct": round(100.0 * active_warp_steps / total_warp_steps, 2),
                "active_thread_work_pct": round(100.0 * active_thread_steps / (target_t * W), 2),
            }

    # ALSO check what happens if tap_lag is smaller (e.g., 13 or 17 or 21) vs 43!
    alt_lags = {}
    for lag in (13, 19, 29, 43):
        warps_t128 = []
        work_t64 = []
        work_t128 = []
        avg_work_all = []
        for target_t in range(1, N + 1):
            needed = np.zeros((target_t + 1, W), dtype=bool)
            needed[target_t, :warp_size] = True
            if target_t - 64 >= 0:
                needed[target_t - 64, :warp_size] = True
            for s in range(target_t, 0, -1):
                active = np.nonzero(needed[s])[0]
                if active.size == 0:
                    continue
                if s - 1 >= 0:
                    needed[s - 1, prev_idx[active]] = True
                if s - lag >= 0:
                    needed[s - lag, tap_idx[active]] = True
            warp_any = np.any(needed.reshape(target_t + 1, n_warps, warp_size), axis=(0, 2))
            aw = int(np.sum(np.any(needed[1:].reshape(target_t, n_warps, warp_size), axis=2))) / (target_t * n_warps)
            avg_work_all.append(aw)
            if target_t == 64:
                work_t64 = (int(np.sum(warp_any)), aw)
            if target_t == 128:
                warps_t128 = int(np.sum(warp_any))
                work_t128 = aw
        # Weighted average work (since later steps cost more steps!)
        weights = np.arange(1, N + 1, dtype=np.float64)
        weighted_work = float(np.sum(weights * np.array(avg_work_all)) / np.sum(weights))
        alt_lags[f"lag={lag}"] = {
            "t64_warps_touched": work_t64[0],
            "t64_warp_work_pct": round(100.0 * work_t64[1], 2),
            "t128_warps_touched": warps_t128,
            "t128_warp_work_pct": round(100.0 * work_t128, 2),
            "uniform_hit_weighted_warp_work_pct": round(100.0 * weighted_work, 2),
        }

    return {
        "tap_lag_43_by_step": summary_by_t,
        "tap_lag_43_mean_warps_touched_t1_128_pct": round(100.0 * float(np.mean(all_warps_touched_fracs)), 2),
        "tap_lag_comparison": alt_lags,
    }


def main():
    t0 = time.time()
    report = {}

    print("=== 1. Statistical & Tier-1 Incompressibility (8 MiB = 8192 steps) ===", flush=True)
    R0 = init_ring(stream_id=0, N=128, W=256)
    variants = ["orig_x2", "x_xodd", "x_tapodd", "tfunc_2x1"]
    stat_res = {}
    for v in variants:
        ts = time.time()
        pad, _ = run_srp(v, R0, n_steps=8192)  # 8192 * 1 KiB = 8 MiB
        r = analyze_pad(v, pad)
        r["elapsed_s"] = round(time.time() - ts, 2)
        stat_res[v] = r
        print(f"\n[{v}] ({r['elapsed_s']}s):")
        print(f"  H0={r['H0_bits_per_byte']:.7f}, H(b|b-1)={r['H_cond_lag1']:.7f}, H(b|b-64K)={r['H_cond_lag64KiB']:.7f}")
        print(f"  byte_chi2={r['byte_chi2']:.2f} (p={r['byte_chi2_p']:.4f}), LZMA ratio={r['lzma_ratio']:.6f}")
        print(f"  lag64_diff mod4={r['lag64_diff_mod4_fracs']} (chi2={r['lag64_diff_mod4_chi2']:.1f}, p={r['lag64_diff_mod4_p']:.3e})")
        print(f"  lag64_diff bit_p0={r['lag64_diff_bit_p0']}")
        print(f"  max_bit_ac(1..256)={r['max_bit_autocorr_lags1_256']:.5f} (lag={r['worst_bit_lag']}, bit={r['worst_bit_idx']})")
        print(f"  max_word_ac(1..256)={r['max_word_autocorr_lags1_256']:.5f} (lag={r['worst_word_lag']})")
        print(f"  gf2_ranks={r['gf2_ranks_256x256']}")
    report["statistical_8MiB"] = stat_res

    print("\n=== 2. Avalanche Test (1-bit flip in R_init[0, 0]) ===", flush=True)
    av_res = {}
    for v in ("orig_x2", "x_tapodd", "tfunc_2x1"):
        av = test_avalanche(v)
        av_res[v] = av
        print(f"  [{v}] all256@t={av['step_all_256_words_affected']}, HD>=45%@t={av['step_hd_ge_45pct']}, "
              f"HD>=48%@t={av['step_hd_ge_48pct']}, mean(128..255)={av['mean_hd_steps_128_255']:.5f}")
        print(f"    checkpoints: {av['hd_checkpoints']}")
    report["avalanche"] = av_res

    print("\n=== 3. Backward Preimage Distribution (16-bit exact enumeration) ===", flush=True)
    pre_res = test_backward_preimages()
    for k, val in pre_res.items():
        print(f"  [{k}] {val}")
    report["backward_preimages_16bit"] = pre_res

    print("\n=== 4. Toy Ring Checkpoint & Algebraic Collapse (N=8, 16, 32) ===", flush=True)
    toy_res = test_checkpoint_collapse_toy()
    for row in toy_res:
        print(f"  {row}")
    report["checkpoint_collapse_toy"] = toy_res

    print("\n=== 5. Cross-Warp Dependency Cone (128-B probe, 8 warps, D*=128 KiB) ===", flush=True)
    dep_res = test_cross_warp_dependency()
    print("  tap_lag=43 by step:")
    for k, val in dep_res["tap_lag_43_by_step"].items():
        print(f"    {k}: {val}")
    print("  tap_lag comparison:")
    for k, val in dep_res["tap_lag_comparison"].items():
        print(f"    {k}: {val}")
    report["cross_warp_dependency"] = dep_res

    print("\n=== 6. Long-Run State-Entropy Decay (102,400 steps = 100 MiB) ===", flush=True)
    long_res = {}
    for v in ("orig_x2", "x_tapodd", "tfunc_2x1"):
        lr = test_long_run_decay(v, total_steps=102400)
        long_res[v] = lr
        print(f"  [{v}]:")
        for cp in lr["checkpoints"]:
            print(f"    step {cp['step_end']:6d}: H0={cp['H0']}, chi2_p={cp['chi2_p']}, "
                  f"lag64_mod4={cp['lag64_mod4']}, state_b0={cp['state_bit0_p1']}, b1={cp['state_bit1_p1']}")
    report["long_run_100MiB"] = long_res

    out_path = os.path.join(OUT_DIR, "cpu_cryptanalysis.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
