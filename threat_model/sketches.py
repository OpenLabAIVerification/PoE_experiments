#!/usr/bin/env python3
"""Arithmetic behind the sketch-level figures of the threat model (README.md, sections 1, 2, 4 and 5).

CPU only, no rows: every input is a constant of rebuild_theory/model.py (the lane chain on one H100 NVL, the live
demo's layout, peak hardware rates) or an assumption named where it is used. Nothing here is measured, and the
figures are estimates [E] or counts at peak rates [B], as marked.

Run from the repository root:  python threat_model/sketches.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rebuild_theory"))
import model as m  # noqa: E402

MU = 0.31            # [A] relative deadline slack: the 1.31x deadline of the accounting protocol's emulation
NOISE = 0.01         # [A] per-token noise, relative to the normalised residual
MLP_TENSORS = 3 * m.LAYERS


def s1_bulk_cap():
    print("S1. Rebuild into freed memory after the nonce arrives: slack x write rate / image  [B]")
    print("    T_h = %.3f ms, image %.2f GB, HBM %.1f TB/s" % (1e3 * m.T_H, m.M / 1e9, m.BW / 1e12))
    print("    %-10s %10s %22s %30s" % ("deadline", "slack, ms", "% at the full rate", "% at half (read kept, write line)"))
    for dl in (1.10, 1.31, 1.50):
        slack = (dl - 1) * m.T_H
        print("    %-10s %10.3f %22.2f %30.2f" % ("%.2fx" % dl, 1e3 * slack, 100 * slack * m.BW / m.M,
                                                 100 * slack * m.BW / 2 / m.M))
    print("    per 100 us of slack or jitter: %.2f%% of the image" % (100 * 1e-4 * m.BW / m.M))


def s2_on_chip():
    d = m.D_RES
    fit = m.SCRATCH_CHIP / d
    one = d * d
    print("\nS2. What fits on chip (shared memory plus L2, %.0f MB [M, rebuild_theory])  [E]" % (m.SCRATCH_CHIP / 1e6))
    print("    one folded direction = one row of d = %d entries at one byte each" % d)
    print("    directions that fit: %.0f of %d (%d MLP tensors x %d): %.2f%%, %.0f per tensor"
          % (fit, MLP_TENSORS * d, MLP_TENSORS, d, 100 * fit / (MLP_TENSORS * d), fit / MLP_TENSORS))
    print("    one folded dictionary (d x d): %.1f MB; that many fit on chip: %d" % (one / 1e6, m.SCRATCH_CHIP // one))
    print("    one per layer (%d): %.2f GB = %.2f%% of the image" % (m.LAYERS, m.LAYERS * one / 1e9,
                                                                  100 * m.LAYERS * one / m.M))


def s4_length():
    a = m.HOST_FLOOR / MU
    print("\nS4. Challenge length T against network jitter J  [E]")
    print("    undetected(T) = (mu T + J) BW / M + a (mu + J / T),  mu = %.2f,  a = host floor %.2f%% / mu"
          % (MU, 100 * m.HOST_FLOOR))
    print("    %-8s %16s %22s %26s" % ("J", "best T, ms", "% at the best T", "%% at T_h = %.3f ms" % (1e3 * m.T_H)))

    def und(t, j):
        return (MU * t + j) * m.BW / m.M + a * (MU + j / t)
    for j in (10e-6, 100e-6, 1e-3):
        t = math.sqrt(a * j * m.M / (MU * m.BW))
        print("    %-8s %16.2f %22.1f %26.1f" % ("%g us" % (1e6 * j), 1e3 * t, 100 * und(t, j), 100 * und(m.T_H, j)))


def s5_kv_noise():
    d = m.D_RES
    h_exp = 0.0
    for k in range(-60, 8):
        p = math.erf(2.0 ** (k + 1) / math.sqrt(2)) - math.erf(2.0 ** k / math.sqrt(2))
        if p > 0:
            h_exp -= p * math.log2(p)
    b_small = 1 + 7 + h_exp                     # BF16: sign, 7 mantissa bits, the exponent's entropy
    b_small8 = 1 + 3 + h_exp                    # E4M3: sign, 3 mantissa bits, the exponent's entropy
    b_large = math.log2(math.sqrt(2 * math.pi * math.e) * NOISE * 2 ** 7) + 0.5   # mean over the mantissa
    print("\nS5. Noise of %.0f%% per token on KV: what a cheater must store or recompute  [E]" % (100 * NOISE))
    print("    exponent entropy of a Gaussian value: %.2f bits" % h_exp)
    print("    where the cheater's structure puts a zero: %.1f of 16 bits (BF16), %.1f of 8 (E4M3)" % (b_small, b_small8))
    print("    where the signal is much larger than the noise (BF16): %.1f of 16 bits" % b_large)
    print("    KV with 5%% non-zero dimensions: saving %.0f%% without noise, %.0f%% with it"
          % (95, 100 * (1 - (0.05 * 16 + 0.95 * b_small) / 16)))
    print("    dense, predictable KV: saving falls from 100%% to %.0f%%" % (100 * (1 - b_large / 16)))
    block = (m.LINE // 2) * d * m.WIDE          # FP8-equivalent multiply-adds for one 128-byte block of BF16 values
    honest = m.T_H / m.N
    print("    recomputing the noise term: %d multiply-adds per value, %d per 128-byte block" % (d, (m.LINE // 2) * d))
    print("    at the tensor cores' peak rate that is %.0f honest reads per block  [B]" % (block / m.P_MAC / honest))
    rate = m.P_MAC / (d * m.WIDE / 2)
    print("    in bulk: %.0f GB/s, %.2f%% of the image within a slack of %.2f T_h  [B]"
          % (rate / 1e9, 100 * rate * MU * m.T_H / m.M, MU))


if __name__ == "__main__":
    s1_bulk_cap()
    s2_on_chip()
    s4_length()
    s5_kv_noise()
