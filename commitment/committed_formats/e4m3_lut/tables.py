#!/usr/bin/env python3
"""Print all tables for commitment/committed_formats/e4m3_lut/README.md from shipped JSON records.

CPU only, standard library. Run from the repository root:
    python commitment/committed_formats/e4m3_lut/tables.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    b = json.loads((HERE / "results/bench_nvl.json").read_text())
    q = json.loads((HERE / "results/quality_32w.json").read_text())

    print("## 1. Streaming cb75 -> E4M3 LUT (H100 NVL, 400 W cap, gate_up 262 MB, 3 cold copies)")
    print(f"{'Kernel':28s} {'ms':>7s} {'GB/s':>7s} {'Power W':>8s} {'SM MHz':>7s} {'pJ/B':>7s}")
    for r in b["streaming_lut_gate_up"]:
        print(f"{r['kernel']:28s} {r['ms']:7.3f} {r['gbps']:7.0f} {r['power_w']:8.1f} {r['sm_mhz']:7d} {r['pj_per_b']:7.1f}")

    print("\n## 2. Drop-in cb75 -> E4M3 HBM unpack + cuBLAS FP8 (400 W NVL cap, Qwen3-32B MLP)")
    print(f"{'Shape':8s} {'M':>5s} {'cuBLAS FP8 ms':>14s} {'Unpack ms':>10s} {'Total ratio':>12s}")
    for r in b["cublas_fp8_plus_unpack"]:
        print(f"{r['shape']:8s} {r['M']:5d} {r['cublas_fp8_ms']:14.3f} {r['unpack_ms']:10.3f} {r['total_ratio']:11.3f}x")

    print("\n## 3. cb8f.py (EQ8 -> BF16 TC) on 400 W H100 NVL vs per-tensor cuBLAS FP8")
    print(f"{'Shape':8s} {'M':>4s} {'cuBLAS FP8 us':>14s} {'cb8f EQ8 us':>12s} {'E4M3 twin us':>13s} {'GB/s':>7s} {'vs FP8':>8s}")
    for r in b["cb8f_nvl_reference"]:
        print(
            f"{r['shape']:8s} {r['M']:4d} {r['cublas_fp8_us']:14.1f} {r['cb8f_eq8_us']:12.1f} "
            f"{r['e4m3twin_us']:13.1f} {r['cb8f_gbps']:7.0f} {r['ratio_vs_fp8']:7.2f}x"
        )

    print(f"\n## 4. Qwen3-8B WikiText-2 quality (all 36 layers, 32 windows; BF16 PPL = {q['bf16_master_ppl']:.4f})")
    print(f"Codebook: {q['meta']['codebook']}")
    sq = q["meta"]["gaussian_sqnr_db"]
    print(f"Gaussian N(0,1) SQNR: cb75->BF16={sq['cb75_to_bf16']:.2f} dB, cb75->E4M3={sq['cb75_to_e4m3']:.2f} dB, direct E4M3={sq['direct_e4m3']:.2f} dB")
    print(f"{'Variant':32s} {'W8A16 PPL':>10s} {'W8A16 KL':>10s} {'W8A8 PPL':>10s} {'W8A8 KL':>10s}")
    for r in q["rows"]:
        print(f"{r['variant']:32s} {r['w8a16_ppl']:10.4f} {r['w8a16_kl']:10.5f} {r['w8a8_ppl']:10.4f} {r['w8a8_kl']:10.5f}")


if __name__ == "__main__":
    main()
