# Mapping static `cb75` codes through a 1-byte `E4M3` LUT for native FP8 Tensor Cores

## Question
[`commitment/committed_formats/README.md`](../README.md) commits two separate formats for disaggregated serving: an 8-bit
`f^0.75` codebook (`cb75`, `0.37%` order-0 saving left) for decode GPUs (dequantised to BF16 via `cb8f.py`), and
Huffman-packed E4M3 (`PK4`, `0.71%` order-0 saving left) for prefill GPUs (decoded to E4M3 scratch before FP8 GEMM at
`×1.343` at `M = 2,048` and `×1.086` at `M = 8,192`).

Can prefill and decode share **one** committed `cb75` format by mapping each 1-byte `cb75` index through a 256-entry
`uint8 → uint8 (E4M3)` lookup table into native FP8 Tensor Cores, and what does that cost in kernel time and WikiText-2
quality?

**Hardware and model:**
- Kernel timings: one NVIDIA H100 NVL 94 GB (`sm_90a`, 400 W cap, CUDA 13.4), Qwen3-32B MLP shapes (`gate_up`
  `51200×5120`, `down` `5120×25600`), 3 cold HBM copies cycled per measurement.
- Quality: Qwen3-8B (all 36 layers, first 32 contiguous 2048-token WikiText-2 test windows), residual Haar rotation
  `Q_res` + neuron-side Hadamard with random signs on MLP (`gate`, `up`, `down`), attention in `128×128` tile E4M3.
- Every number below is printed from shipped JSON records by `python commitment/committed_formats/e4m3_lut/tables.py`.

## Answer
- **Drop-in prefill path (measured, 400 W NVL):** Unpacking static `cb75` codes to an HBM E4M3 scratch buffer takes
  `0.172 ms` (`1,527 GB/s`) for `gate_up` and `0.086 ms` for `down`. Followed by stock cuBLAS FP8 GEMM, total MLP ratio
  is **`×1.115–×1.118`** at `M = 2,048` and **`×1.029–×1.030`** at `M = 8,192` — roughly `3×` lower prefill overhead
  than `PK4` (`×1.343 / ×1.086`), while using the exact same committed `cb75` bytes (`0.37%` order-0 saving left) on
  both prefill and decode GPUs.
- **Read-only LUT streaming cost (measured, 400 W NVL):** Reading `cb75` and applying the 256-byte `E4M3` LUT without
  writing back to HBM runs at **`2,474 GB/s`** (`0.106 ms`, `396.4 W`, `1,545 MHz`, `160.2 pJ/B` total — `~36–45 pJ/B`
  pure LUT energy above a bare read), showing the ceiling for a future fused `cb75 → E4M3` FP8 GEMM kernel.
- **Quality (measured, 36-layer Qwen3-8B, 32 WikiText-2 windows):** Quantising the 256 `cb75` centroids to E4M3 (optimal
  table scale `70.587`, `98/256` unique E4M3 codes, Gaussian SQNR `30.37 dB` vs `31.55 dB` direct E4M3 and `36.45 dB`
  `cb75 → BF16`) gives **`PPL 9.8377 / KL 0.00948`** (W8A16) and **`PPL 9.8543 / KL 0.01404`** (W8A8) — lower
  perplexity than `Rotated MLP + E4M3` (`9.8863` / `9.9028`), with a small KL increase (`+0.0015` W8A16, `+0.0019`
  W8A8). Full 146-window confirmation and fused FP8 GEMM integration remain open.

![Unified cb75 to E4M3 LUT pipeline, prefill slowdown vs PK4, and rotated-tile byte distribution](figures/e4m3_lut_overview.png)

---

## 1. Streaming `cb75 → E4M3` LUT (measured, 400 W NVL, `gate_up` 262 MB, 3 cold copies)
| Kernel | Time (ms) | Effective GB/s | Power (W) | SM MHz | Energy (`pJ/B`) |
|---|---:|---:|---:|---:|---:|
| `cb75_to_e4m3_readonly_lut` | 0.106 | 2,474 | 396.4 | 1,545 | 160.2 |
| `cb75_to_e4m3_hbm_unpack` | 0.172 | 1,527 | 404.3 | 1,770 | 264.9 |

## 2. Drop-in HBM unpack + cuBLAS FP8 GEMM (measured, 400 W NVL, Qwen3-32B MLP)
| Shape | `M` | cuBLAS FP8 (ms) | Unpack (ms) | Total ratio |
|---|---:|---:|---:|---:|
| `gate_up` (`51200×5120`) | 64 | 0.108 | 0.172 | 2.586× |
| `gate_up` (`51200×5120`) | 256 | 0.245 | 0.172 | 1.703× |
| `gate_up` (`51200×5120`) | 2048 | 1.490 | 0.172 | 1.115× |
| `gate_up` (`51200×5120`) | 8192 | 5.811 | 0.172 | 1.030× |
| `down` (`5120×25600`) | 64 | 0.058 | 0.086 | 2.473× |
| `down` (`5120×25600`) | 256 | 0.123 | 0.086 | 1.699× |
| `down` (`5120×25600`) | 2048 | 0.729 | 0.086 | 1.118× |
| `down` (`5120×25600`) | 8192 | 2.998 | 0.086 | 1.029× |

## 3. Reference: `cb8f.py` (`EQ8 → BF16` TC) on 400 W H100 NVL vs per-tensor cuBLAS FP8 (measured)
For comparison on the same 400 W H100 NVL board, the existing BF16-TC codebook kernel (`../kernels/cb8f.py`) runs at:

| Shape | `M` | cuBLAS FP8 (µs) | `cb8f` EQ8 (µs) | E4M3 twin (µs) | `cb8f` GB/s | `cb8f` / FP8 |
|---|---:|---:|---:|---:|---:|---:|
| `gate_up` | 1 | 85.7 | 138.6 | 126.6 | 1,891 | 1.62× |
| `gate_up` | 64 | 110.8 | 220.3 | 270.8 | 1,190 | 1.99× |
| `down` | 1 | 45.4 | 73.9 | 66.9 | 1,774 | 1.63× |
| `down` | 64 | 58.4 | 117.4 | 139.1 | 1,116 | 2.01× |

## 4. Qwen3-8B WikiText-2 quality (measured, all 36 layers, 32 windows; BF16 PPL = `9.7927`)
Gaussian `N(0, 1)` SQNR: `cb75 → BF16 = 36.45 dB`, `cb75 → E4M3 = 30.37 dB`, direct `E4M3 = 31.55 dB`.

| Variant | W8A16 PPL | W8A16 KL | W8A8 PPL | W8A8 KL |
|---|---:|---:|---:|---:|
| Plain E4M3 (no rotation) | 9.8246 | 0.00547 | 9.8485 | 0.00982 |
| Rotated MLP + E4M3 | 9.8863 | 0.00794 | 9.9028 | 0.01213 |
| Rotated MLP + `cb75 → BF16` | 9.8201 | 0.00444 | 9.8445 | 0.00883 |
| Rotated MLP + `cb75 → E4M3` LUT | 9.8377 | 0.00948 | 9.8543 | 0.01404 |

---

## Running it
From the repository root, `PYTHONPATH=.`:
```bash
# CPU: reproduce every table above from the shipped JSON records
python commitment/committed_formats/e4m3_lut/tables.py

# CPU: regenerate figures/ from the shipped JSON records (requires matplotlib and numpy)
python commitment/committed_formats/e4m3_lut/plots.py

# GPU (one isolated H100 NVL, sm_90a, nvcc 13.4):
nvcc -arch=sm_90a -O3 commitment/committed_formats/e4m3_lut/cb75_e4m3_bench.cu -o /tmp/cb75_e4m3_bench -lnvidia-ml && /tmp/cb75_e4m3_bench
python commitment/committed_formats/e4m3_lut/quality_cb75_e4m3.py   # requires POE_MODEL_CACHE with Qwen3-8B
```

## Files
| Path | What |
|---|---|
| `tables.py` | CPU table script printing all four tables from `results/` |
| `plots.py`, `figures/` | CPU figure script and generated overview figure (`e4m3_lut_overview.png`) |
| `cb75_e4m3_bench.cu` | CUDA benchmark for read-only and HBM-unpack `cb75 → E4M3` LUT streaming |
| `quality_cb75_e4m3.py` | 36-layer Qwen3-8B WikiText-2 quality script (residual Haar + Hadamard MLP rotation) |
| `results/bench_nvl.json` | 400 W H100 NVL streaming LUT, unpack + cuBLAS FP8, and `cb8f.py` reference timings |
| `results/quality_32w.json` | 32-window Qwen3-8B WikiText-2 perplexity and KL rows |

## Differences from the measured code
- **Paths.** `quality_cb75_e4m3.py` resolves Qwen3-8B through `common.paths.snapshot("Qwen/Qwen3-8B")` and optional
  `POE_WIKITEXT_ARROW` instead of local cache paths.
- **Scope.** The quality evaluation covers the first 32 WikiText-2 test windows (rather than all 146 windows used in
  `../quality.py`), and `cb8f.py` reference rows compare against per-tensor cuBLAS FP8 on the 400 W H100 NVL rather than
  block-scaled CUTLASS on H100 SXM.
