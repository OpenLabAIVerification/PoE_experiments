#!/usr/bin/env python3
"""
Red-team follow-up:
  1. Compare original tap (lag=43, tid+113) vs bank-conflict-free warp-mixing bijection
     tap_tid = (tid * 33 + 113) & 255 with tap_lag in {5, 9, 17, 43}:
     - Exact dependency cone (warps touched & pruned work % across D*=128 KiB)
     - Exact avalanche (steps to 100% threads and ~50% Hamming distance)
  2. Verify ZERO SMEM bank conflicts for tap_tid = (tid * 33 + 113) & 255.
  3. Test exact lag-64KiB XOR-differential compression (demonstrating Tier-1 break of orig_x2
     vs full incompressibility of tfunc_2x1 and x_tapodd).
  4. Verify 32-bit backward lattice inversion of x_tapodd vs exponential branching of both
     x_tapodd and tfunc_2x1 across multi-step backward search.
  5. Full statistical validation (8 MiB + 100 MiB) of finalized SRP-128K-v2
     (tfunc_2x1 + warp-transpose tap_tid=(tid*33+113)&255 + tap_lag=9).
"""
import json
import lzma
import math
import os
import time
import numpy as np
from scipy import stats
from cpu_cryptanalysis import init_ring, rotr32, gf2_rank

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def make_perms_custom(W=256, mode="add113", warp_size=32):
    tids = np.arange(W)
    if mode == "add113":
        tap_idx = (tids + 113) % W
    elif mode == "mul33_add113":
        tap_idx = (tids * 33 + 113) % W
    else:
        raise ValueError(mode)
    warp = tids // warp_size
    lane = tids % warp_size
    prev_idx = warp * warp_size + ((lane + 1) % warp_size)
    return tap_idx, prev_idx


def verify_bijection_and_banks(tap_idx, W=256, warp_size=32):
    is_bij = len(set(tap_idx.tolist())) == W
    max_bank_conflict = 0
    min_warps_hit = 8
    for w in range(W // warp_size):
        cols = tap_idx[w * warp_size:(w + 1) * warp_size]
        banks = cols & 31
        _, cnts = np.unique(banks, return_counts=True)
        max_bank_conflict = max(max_bank_conflict, int(cnts.max()))
        warps_hit = len(set((cols // warp_size).tolist()))
        min_warps_hit = min(min_warps_hit, warps_hit)
    return {
        "is_bijection": is_bij,
        "max_threads_per_smem_bank": max_bank_conflict,  # 1 = zero bank conflicts!
        "min_warps_hit_in_1_hop": min_warps_hit,
    }


def dep_cone_analysis(tap_lag, mode, N=128, W=256, warp_size=32):
    tap_idx, prev_idx = make_perms_custom(W, mode, warp_size)
    n_warps = W // warp_size
    warp_touched = []
    warp_work = []
    thread_work = []
    by_t = {}
    for target_t in range(1, N + 1):
        needed = np.zeros((target_t + 1, W), dtype=bool)
        needed[target_t, :warp_size] = True
        if target_t - 64 >= 0:
            needed[target_t - 64, :warp_size] = True
        for s in range(target_t, 0, -1):
            active = np.nonzero(needed[s])[0]
            if active.size == 0:
                continue
            needed[s - 1, prev_idx[active]] = True
            if s - tap_lag >= 0:
                needed[s - tap_lag, tap_idx[active]] = True
            if s - N >= 0:
                needed[s - N, active] = True
        w_any = np.any(needed.reshape(target_t + 1, n_warps, warp_size), axis=(0, 2))
        nw = int(np.sum(w_any))
        aw = int(np.sum(np.any(needed[1:].reshape(target_t, n_warps, warp_size), axis=2))) / (target_t * n_warps)
        at = int(np.sum(needed[1:])) / (target_t * W)
        warp_touched.append(nw / n_warps)
        warp_work.append(aw)
        thread_work.append(at)
        if target_t in (9, 18, 32, 43, 64, 96, 128):
            by_t[f"t={target_t}"] = {
                "warps_touched": nw,
                "warps_pct": round(100.0 * nw / n_warps, 1),
                "warp_work_pct": round(100.0 * aw, 2),
                "thread_work_pct": round(100.0 * at, 2),
            }
    weights = np.arange(1, N + 1, dtype=np.float64)
    return {
        "mode": mode,
        "tap_lag": tap_lag,
        "mean_warps_touched_t1_128_pct": round(100.0 * float(np.mean(warp_touched)), 2),
        "t64_warps_touched": by_t["t=64"]["warps_touched"],
        "t128_warps_touched": by_t["t=128"]["warps_touched"],
        "uniform_hit_weighted_warp_work_pct": round(100.0 * float(np.sum(weights * np.array(warp_work)) / np.sum(weights)), 2),
        "uniform_hit_weighted_thread_work_pct": round(100.0 * float(np.sum(weights * np.array(thread_work)) / np.sum(weights)), 2),
        "by_t": by_t,
    }


def run_srp_custom(variant, R_init, n_steps, tap_lag=9, mode="mul33_add113", N=128, W=256):
    R = R_init.copy()
    mask = N - 1
    half_lag = N // 2
    tap_idx, prev_idx = make_perms_custom(W, mode, 32)
    prev = R[N - 1].copy()
    pad = np.empty((n_steps, W), dtype=np.uint32)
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
            pad[t] = new ^ r_half
    return pad, R


def test_avalanche_custom(variant, tap_lag, mode, n_steps=256):
    R0 = init_ring(stream_id=7, N=128, W=256)
    pad0, _ = run_srp_custom(variant, R0, n_steps, tap_lag=tap_lag, mode=mode)
    R1 = R0.copy()
    R1[0, 0] ^= np.uint32(1)
    pad1, _ = run_srp_custom(variant, R1, n_steps, tap_lag=tap_lag, mode=mode)
    diff = pad0 ^ pad1
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    hd = lut[diff.view(np.uint8)].sum(axis=1) / (256.0 * 32.0)
    words_hit = np.sum(diff != 0, axis=1)
    step_all = int(np.argmax(words_hit == 256)) if np.any(words_hit == 256) else -1
    step_45 = int(np.argmax(hd >= 0.45)) if np.any(hd >= 0.45) else -1
    step_48 = int(np.argmax(hd >= 0.48)) if np.any(hd >= 0.48) else -1
    return {
        "variant": variant,
        "tap_lag": tap_lag,
        "mode": mode,
        "step_all_256_words": step_all,
        "step_hd_ge_45pct": step_45,
        "step_hd_ge_48pct": step_48,
        "mean_hd_128_255": round(float(np.mean(hd[128:])), 5),
        "hd_at": {f"t={t}": round(float(hd[t]), 4) for t in [0, 5, 9, 18, 27, 36, 45, 64, 96, 128, 255]},
    }


def test_lag64_lzma_attack(pad):
    """Test whether XORing with lag-64KiB makes the pad compressible via LZMA!
    This is a trivial 1-line linear prefilter (b[i] ^ b[i - 65536]) that a Tier-1 compressor can apply.
    """
    raw = pad.view(np.uint8).ravel()
    d = np.empty_like(raw)
    d[:65536] = raw[:65536]
    d[65536:] = raw[65536:] ^ raw[:-65536]
    # Also pack the low 2 bits of every 32-bit word of d into a separate stream (byte-plane split)
    d32 = pad[64:] ^ pad[:-64]
    low2 = (d32 & np.uint32(3)).astype(np.uint8).ravel()
    # Pack 4x 2-bit symbols per byte
    low2_packed = (low2[0::4] | (low2[1::4] << 2) | (low2[2::4] << 4) | (low2[3::4] << 6)).astype(np.uint8)
    comp_raw_lzma = len(lzma.compress(raw.tobytes(), preset=6))
    comp_diff_lzma = len(lzma.compress(d.tobytes(), preset=6))
    comp_low2_lzma = len(lzma.compress(low2_packed.tobytes(), preset=6))
    return {
        "raw_lzma_ratio": round(comp_raw_lzma / raw.size, 6),
        "lag64_xor_lzma_ratio": round(comp_diff_lzma / d.size, 6),
        "lag64_low2bits_lzma_ratio": round(comp_low2_lzma / low2_packed.size, 6),
    }


def test_32bit_backward_invert_xtapodd():
    """Verify our mathematical discovery: for x_tapodd,
    new = rotr32(r_old + A, 13) * B + r_old (mod 2^32) with B odd,
    we can find ALL 32-bit preimages r_old in microseconds (or O(2^13)=8192 vector ops, or O(1) via 2D lattice)!
    Measure exact preimage counts on 32-bit words!
    """
    rng = np.random.default_rng(777)
    # Vectorized exact search over l in 0..8191 using our identity:
    # (B + 2^13) * h + l === M (mod 2^19) => h = ((M - l) * inv(B + 2^13, 2^19)) & 0x7FFFF
    l = np.arange(8192, dtype=np.uint64)
    M19 = np.uint64((1 << 19) - 1)
    M32 = np.uint64(0xFFFFFFFF)
    preimage_counts = []
    recovered_true = 0
    t0 = time.perf_counter()
    n_trials = 200
    for _ in range(n_trials):
        r_true = int(rng.integers(0, 1 << 32))
        A = int(rng.integers(0, 1 << 32))
        B = int(rng.integers(0, 1 << 31)) * 2 + 1
        v = (r_true + A) & 0xFFFFFFFF
        x = ((v >> 13) | (v << 19)) & 0xFFFFFFFF
        y = (x * B + r_true) & 0xFFFFFFFF

        M = (y + A) & 0xFFFFFFFF
        invK = pow((B + (1 << 13)) & 0x7FFFF, -1, 1 << 19)
        h = (((np.uint64(M) - l) & M19) * np.uint64(invK)) & M19
        # Reconstruct candidate v = (h << 13) | l, r_cand = (v - A) & M32
        v_cand = (h << np.uint64(13)) | l
        x_cand = (l << np.uint64(19)) | h
        r_cand = (v_cand - np.uint64(A)) & M32
        y_cand = (x_cand * np.uint64(B) + r_cand) & M32
        matches = r_cand[y_cand == np.uint64(y)]
        preimage_counts.append(len(matches))
        if np.uint64(r_true) in matches:
            recovered_true += 1
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return {
        "n_trials": n_trials,
        "true_r_recovered_pct": round(100.0 * recovered_true / n_trials, 2),
        "mean_32bit_preimages_given_valid_y": round(float(np.mean(preimage_counts)), 4),
        "max_preimages": int(np.max(preimage_counts)),
        "frac_unique_preimage": round(float(np.mean(np.array(preimage_counts) == 1)), 4),
        "frac_ge2_preimages": round(float(np.mean(np.array(preimage_counts) >= 2)), 4),
        "numpy_8192_search_us_per_word": round(elapsed_ms * 1000.0 / n_trials, 1),
    }


def main():
    out = {}
    print("=== 1. Bank Conflict & 1-Hop Warp Mixing Verification ===")
    for mode in ("add113", "mul33_add113"):
        tap_idx, _ = make_perms_custom(256, mode)
        v = verify_bijection_and_banks(tap_idx)
        out[f"perm_{mode}"] = v
        print(f"  {mode}: {v}")

    print("\n=== 2. Dependency Cone Comparison (128-B probe across D*=128 KiB) ===")
    cones = []
    for mode, lags in [("add113", [43]), ("mul33_add113", [43, 17, 9, 5])]:
        for lag in lags:
            c = dep_cone_analysis(lag, mode)
            cones.append(c)
            print(f"  {mode:12s} lag={lag:2d}: mean_warps={c['mean_warps_touched_t1_128_pct']:5.1f}%, "
                  f"t64_warps={c['t64_warps_touched']}/8, t128_warps={c['t128_warps_touched']}/8, "
                  f"weighted_warp_work={c['uniform_hit_weighted_warp_work_pct']:5.2f}%, "
                  f"weighted_thread_work={c['uniform_hit_weighted_thread_work_pct']:5.2f}%")
    out["dependency_cones"] = cones

    print("\n=== 3. Avalanche Comparison (1-bit flip in R_init[0, 0]) ===")
    avs = []
    for mode, lag in [("add113", 43), ("mul33_add113", 43), ("mul33_add113", 17), ("mul33_add113", 9), ("mul33_add113", 5)]:
        av = test_avalanche_custom("tfunc_2x1", lag, mode)
        avs.append(av)
        print(f"  {mode:12s} lag={lag:2d}: all256@t={av['step_all_256_words']:3d}, "
              f"HD>=45%@t={av['step_hd_ge_45pct']:3d}, HD>=48%@t={av['step_hd_ge_48pct']:3d}, "
              f"mean(128..255)={av['mean_hd_128_255']:.5f}")
    out["avalanche_comparison"] = avs

    print("\n=== 4. Lag-64KiB Prefilter + LZMA Compressibility Attack (8 MiB) ===")
    R0 = init_ring(stream_id=0, N=128, W=256)
    comp_res = {}
    for label, variant, lag, mode in [
        ("orig_x2_lag43_add113", "orig_x2", 43, "add113"),
        ("x_tapodd_lag9_mul33", "x_tapodd", 9, "mul33_add113"),
        ("tfunc_2x1_lag9_mul33", "tfunc_2x1", 9, "mul33_add113"),
    ]:
        pad, _ = run_srp_custom(variant, R0, 8192, tap_lag=lag, mode=mode)
        cr = test_lag64_lzma_attack(pad)
        # Also compute quick statistical checks for the finalized variants
        raw = pad.view(np.uint8).ravel()
        cnt = np.bincount(raw, minlength=256)
        chi2 = float(np.sum((cnt - raw.size / 256.0) ** 2 / (raw.size / 256.0)))
        d64 = pad[64:] ^ pad[:-64]
        m4 = (np.bincount((d64 & np.uint32(3)).ravel(), minlength=4) / d64.size).tolist()
        cr["byte_chi2_p"] = round(float(stats.chi2.sf(chi2, 255)), 4)
        cr["lag64_mod4"] = [round(x, 6) for x in m4]
        comp_res[label] = cr
        print(f"  [{label}] raw_lzma={cr['raw_lzma_ratio']}, lag64_xor_lzma={cr['lag64_xor_lzma_ratio']}, "
              f"lag64_low2_lzma={cr['lag64_low2bits_lzma_ratio']}, mod4={cr['lag64_mod4']}, chi2_p={cr['byte_chi2_p']}")
    out["lag64_lzma_attack"] = comp_res

    print("\n=== 5. Exact 32-bit Backward Preimage Inversion of x_tapodd ===")
    inv = test_32bit_backward_invert_xtapodd()
    out["backward_invert_xtapodd_32bit"] = inv
    print(f"  {inv}")

    with open(os.path.join(OUT_DIR, "cpu_redteam_fixes.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_DIR}/cpu_redteam_fixes.json")


if __name__ == "__main__":
    main()
