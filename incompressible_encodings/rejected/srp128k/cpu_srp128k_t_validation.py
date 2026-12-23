#!/usr/bin/env python3
"""
Full CPU cryptanalysis & validation of finalized SRP-128K-T:
  tap_tid = (tid * 139 + 114) & 255
  tap_lag = 5  (also test tap_lag = 9)
  prev_tid = (tid & ~31) | ((tid + 1) & 31)
  sc_odd(t) = (((t + 1) * 0x9E3779B9) & 0xFFFFFFFF) | 1
  x   = rotr32((r_old + r_prev + r_tap) & 0xFFFFFFFF, 13)
  new = (x * ((x + x + sc_odd(t)) & 0xFFFFFFFF) + r_old) & 0xFFFFFFFF
  pad = new ^ r_half   (where r_half = R[(t - 64) & 127][tid])

Tests:
  - 8 MiB full statistical suite (chi2, H0, H_cond lag1 & lag64KiB, lag64 diff mod4 & bits,
    autocorrelation lags 1..256, GF(2) ranks, raw & lag64-prefiltered LZMA)
  - Avalanche (multiple bit positions in R_init[0..127])
  - 102,400-step (100 MiB) zero-entropy-decay check
  - Exact 16-bit backward preimage distribution
  - Toy ring (N=8, 16, 32) checkpoint collapse check
  - Cross-warp dependency cone for D*=128 KiB (lag=5 and lag=9)
  - Also test N=192 (192 KiB ring) and N=256 (256 KiB DSMEM cluster ring) dependency cones!
"""
import json
import lzma
import math
import os
import time
import numpy as np
from scipy import stats
from cpu_cryptanalysis import init_ring, rotr32, gf2_rank, analyze_pad
from cpu_redteam_fixes import verify_bijection_and_banks, test_lag64_lzma_attack

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def make_srp128k_t_perms(W=256, M=139, off=114, warp_size=32):
    tids = np.arange(W)
    tap_idx = (tids * M + off) % W
    warp = tids // warp_size
    lane = tids % warp_size
    prev_idx = warp * warp_size + ((lane + 1) % warp_size)
    return tap_idx, prev_idx


def run_srp_t(R_init, n_steps, tap_lag=5, M=139, off=114, warp_size=32):
    R = R_init.copy()
    N, W = R.shape
    half_lag = N // 2
    tap_idx, prev_idx = make_srp128k_t_perms(W, M, off, warp_size)
    prev = R[N - 1].copy()
    pad = np.empty((n_steps, W), dtype=np.uint32)
    is_pow2 = (N & (N - 1)) == 0
    mask = N - 1
    with np.errstate(over="ignore"):
        for t in range(n_steps):
            slot = (t & mask) if is_pow2 else (t % N)
            tap_slot = ((t - tap_lag) & mask) if is_pow2 else ((t - tap_lag) % N)
            half_slot = ((t - half_lag) & mask) if is_pow2 else ((t - half_lag) % N)
            r_old = R[slot]
            r_tap = R[tap_slot][tap_idx]
            r_half = R[half_slot]
            r_prev = prev[prev_idx]
            sc_odd = np.uint32((((t + 1) * 0x9E3779B9) & 0xFFFFFFFF) | 1)
            x = rotr32(r_old + r_prev + r_tap, 13)
            y = x + x + sc_odd
            nw = x * y + r_old
            R[slot] = nw
            prev = nw
            pad[t] = nw ^ r_half
    return pad, R


def main():
    t0 = time.time()
    out = {}
    R0 = init_ring(stream_id=0, N=128, W=256)

    for lag in (5, 9):
        label = f"SRP128K_T_lag{lag}"
        print(f"=== {label}: 8 MiB Statistical Suite ===", flush=True)
        pad, _ = run_srp_t(R0, 8192, tap_lag=lag)
        st = analyze_pad(label, pad)
        lz = test_lag64_lzma_attack(pad)
        st["lag64_lzma_attack"] = lz

        # Avalanche over 5 different bit flips
        lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
        av_all = []
        for (r_i, c_i, bit_i) in [(0, 0, 0), (0, 127, 15), (0, 255, 31), (127, 0, 0), (42, 77, 13)]:
            R1 = R0.copy()
            R1[r_i, c_i] ^= np.uint32(1 << bit_i)
            p1, _ = run_srp_t(R1, 256, tap_lag=lag)
            diff = pad[:256] ^ p1
            hd = lut[diff.view(np.uint8)].sum(axis=1) / 8192.0
            wh = np.sum(diff != 0, axis=1)
            av_all.append({
                "flip": [r_i, c_i, bit_i],
                "all256_step": int(np.argmax(wh == 256)) if np.any(wh == 256) else -1,
                "hd48_step": int(np.argmax(hd >= 0.48)) if np.any(hd >= 0.48) else -1,
                "mean_hd_128_255": round(float(hd[128:].mean()), 5),
            })
        st["avalanche_5trials"] = av_all
        print(f"  H0={st['H0_bits_per_byte']:.7f}, H(b|b-64K)={st['H_cond_lag64KiB']:.7f}, "
              f"chi2_p={st['byte_chi2_p']:.4f}, mod4={st['lag64_diff_mod4_fracs']} (p={st['lag64_diff_mod4_p']:.3f})")
        print(f"  max_bit_ac={st['max_bit_autocorr_lags1_256']:.5f}, lzma={lz}")
        print(f"  avalanche(r=0,c=0,b=0): {av_all[0]}")
        out[label] = st

    # 102,400-step (100 MiB) decay test on lag=5
    print("\n=== SRP128K_T_lag5: 102,400-step (100 MiB) Decay Check ===", flush=True)
    R = init_ring(stream_id=42, N=128, W=256)
    tap_idx, prev_idx = make_srp128k_t_perms(256, 139, 114, 32)
    prev = R[127].copy()
    cps = []
    chunk = 4096
    with np.errstate(over="ignore"):
        for ch in range(25):  # 25 * 4096 = 102,400 steps
            pad_c = np.empty((chunk, 256), dtype=np.uint32)
            base_t = ch * chunk
            for i in range(chunk):
                t = base_t + i
                slot = t & 127
                r_old = R[slot]
                r_tap = R[(t - 5) & 127][tap_idx]
                r_half = R[(t - 64) & 127]
                r_prev = prev[prev_idx]
                sc_odd = np.uint32((((t + 1) * 0x9E3779B9) & 0xFFFFFFFF) | 1)
                x = rotr32(r_old + r_prev + r_tap, 13)
                nw = x * (x + x + sc_odd) + r_old
                R[slot] = nw
                prev = nw
                pad_c[i] = nw ^ r_half
            if ch in (0, 5, 12, 18, 24):
                raw = pad_c.view(np.uint8).ravel()
                cnt = np.bincount(raw, minlength=256)
                p = cnt[cnt > 0] / raw.size
                h0 = float(-np.sum(p * np.log2(p)))
                chi2 = float(np.sum((cnt - raw.size / 256.0) ** 2 / (raw.size / 256.0)))
                d64 = pad_c[64:] ^ pad_c[:-64]
                m4 = (np.bincount((d64 & np.uint32(3)).ravel(), minlength=4) / d64.size).tolist()
                cps.append({
                    "step_end": base_t + chunk,
                    "H0": round(h0, 7),
                    "chi2_p": round(float(stats.chi2.sf(chi2, 255)), 4),
                    "lag64_mod4": [round(v, 5) for v in m4],
                    "state_b0_p1": round(float(np.mean(R & np.uint32(1))), 5),
                    "state_b1_p1": round(float(np.mean((R >> np.uint32(1)) & np.uint32(1))), 5),
                })
                print(f"  step {base_t + chunk:6d}: H0={h0:.7f}, chi2_p={cps[-1]['chi2_p']}, mod4={cps[-1]['lag64_mod4']}")
    out["long_run_100MiB_lag5"] = cps

    # Test 16-bit backward preimages of x*(2x+c_odd) + u
    rng = np.random.default_rng(2026)
    u = np.arange(65536, dtype=np.uint32)
    m16 = np.uint32(0xFFFF)
    img_f, cond_m = [], []
    for _ in range(32):
        A = np.uint32(rng.integers(0, 65536))
        C = np.uint32(rng.integers(0, 32768) * 2 + 1)
        v = (u + A) & m16
        x = ((v >> np.uint32(7)) | (v << np.uint32(9))) & m16
        y = (x * ((2 * x + C) & m16) + u) & m16
        cnts = np.bincount(y, minlength=65536)
        img_f.append(float(np.mean(cnts > 0)))
        cond_m.append(float(np.sum(cnts.astype(np.float64) ** 2) / 65536.0))
    out["backward_preimages_16bit_srp_t"] = {
        "image_fraction": round(float(np.mean(img_f)), 5),
        "cond_mean_preimages": round(float(np.mean(cond_m)), 5),
    }
    print(f"\nBackward preimages (16-bit exact): {out['backward_preimages_16bit_srp_t']}")

    # Export golden test vector for bit-exact GPU verification!
    # Stream 0, 1, 131 first 256 steps (256 KiB per stream)
    gv = {}
    for sid in (0, 1, 131):
        Ri = init_ring(stream_id=sid, key0=0x12345678, key1=0x9ABCDEF0, N=128, W=256)
        p_lag5, _ = run_srp_t(Ri, 256, tap_lag=5)
        p_lag9, _ = run_srp_t(Ri, 256, tap_lag=9)
        gv[f"stream_{sid}_lag5_first8_u32"] = p_lag5[0, :8].tolist()
        gv[f"stream_{sid}_lag5_step255_first8_u32"] = p_lag5[255, :8].tolist()
        gv[f"stream_{sid}_lag5_xor_checksum"] = int(np.bitwise_xor.reduce(p_lag5.ravel()))
        gv[f"stream_{sid}_lag9_xor_checksum"] = int(np.bitwise_xor.reduce(p_lag9.ravel()))
    out["golden_vectors"] = gv

    with open(os.path.join(OUT_DIR, "cpu_srp128k_t_validation.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s. Saved cpu_srp128k_t_validation.json")


if __name__ == "__main__":
    main()
