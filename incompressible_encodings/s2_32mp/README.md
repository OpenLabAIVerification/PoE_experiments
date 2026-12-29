# `S2-32-MP` and `S2-32-MP-W512`: 32-bit multi-prime Sloth, Hopper dual-issue probe and hardware-scaling bounds

## Question
[`demo/decoder/`](../demo/decoder/) and [`synthesis/`](../synthesis/COST_MODEL.md) studied 64-bit Sloth (`S2-64`) on
one H100 NVL at its 400 W power cap. Does moving to a two-layer 32-bit multi-prime Sloth construction (`S2-32-MP` and
wide-diffusion `S2-32-MP-W512`) reduce decode, encode and KV write-encode cost while holding both bulk and sparse
rebuilds down, and how much of the remaining decode slowdown is caused by the H100 NVL's 400 W cap versus hardware
instruction issue limits?

(Alternative designs evaluated alongside `S2-32-MP` and rejected — `SRP-128K-T512`, `OFTM` / `OFTM-BCF` and
`S1-32-MP(OFTM-E4M3)` — are archived separately in [`../rejected/`](../rejected/).)

**Setting and hardware:**
- Same no-plaintext setting as [`incompressible_encodings/README.md`](../README.md) (weights and KV cache encoded
  bit-exactly; cheater may rebuild after the challenge arrives; deadlines `1.10 T_h` and `1.31 T_h` on `94,304 MiB`
  against the `0.543%` PCIe host-offload floor).
- Measured on NVIDIA H100 NVL 94 GB (`sm_90a`, 400 W cap, CUDA 13.4, PyTorch 2.14.1); fused GEMV/GEMM shapes match
  Qwen3-32B `gate_up` (`51200×5120`).
- Every table and figure below is printed from shipped JSON records by `python incompressible_encodings/s2_32mp/tables.py`.

## Answer
- **Honest cost (measured, 400 W NVL):** `S2-32-MP` strictly improves on `S2-64` (`7.72` vs `8.22` SASS/B,
  `1.109 IMAD.WIDE/B`), streaming at **`1,728.6 GB/s`** read-only (`100.2 pJ/B` pure decode `ΔE`), **`81.4 GB/s`** bulk
  encode (`~4×` faster than `S2-64`'s `19.4–20.6 GB/s`), **`2.58–2.73 µs/tok`** KV write-encode (`64–1024` tokens), and
  `×1.95` vs plain (`×2.12` vs cuBLAS) on fused BF16 `B = 1` GEMV. Wide `512 B` diffusion (`W512`) drops read-only
  streaming to `1,155.7 GB/s` (`211.1 pJ/B` `ΔE`) and `×2.77` (`×3.01` cuBLAS) at `B = 1`.
- **Cheaters and dual-issue ceiling (measured + bound):** Measured bulk rebuild peaks at `139.6 GB/s` burst (`0.0815%`
  at `1.31 T_h`), and measured sparse 128-B probes run at `Ω = 19.9–21.6` (`S2-32-MP`) and `Ω = 84.7–88.7` (`W512`).
  However, `kernels/pipe_probe.cu` measures Hopper `sm_90a` `IMAD.WIDE + DFMA` dual-issue at **`96.9 ops/clk/SM`**
  (`+69%` over pure `IMAD.WIDE`), giving an unthrottled dual-pipe cheater ceiling of `~183–234 GB/s` (`Ω_512 = 47.0–58.0`).
  Matching the `0.543%` host floor under that issue ceiling requires `1 KiB` diffusion if the challenge leaves idle-pipe
  share `φ ≤ 0.15`, or `4 KiB` if `φ → 1.0`. Measuring `φ` alongside the lane-chain challenge remains open.
- **Hardware scaling (estimated, first-principles roofline):** On Qwen3-32B FP8, the H100 NVL's 400 W cap (`102.6 pJ/B`
  at `3.90 TB/s`) imposes a thermodynamic floor of `×1.60–×1.98` for full `S2-32-MP` decode (`B = 1..64`) and
  `×1.29–×1.46` even for a hybrid using a `45 pJ/B` MLP codebook LUT. Removing the power cap (H100 SXM `209.0 pJ/B`,
  `10.0 ops/B`) reduces the roofline floor to `×1.11–×1.42` for full `S2-32-MP-W1K` weights (`×1.03–×1.10` hybrid
  weights, `×1.00–×1.05` prefill). Blackwell-class parts (`B200`/`GB200`/`GB300`, `125.0–175.0 pJ/B`) relieve power
  throttling but have `5.0 ops/B` scalar issue ports per HBM byte, raising both scalar-decode overhead and cheater `Ω`.

![Candidate encodings on 400 W H100 NVL: decode cost vs. worst-case undetected HBM](figures/candidate_pareto.png)

---

## 1. Construction, algebraic checks & measured GPU performance
**Construction:** Two-layer 32-bit Sloth over random 32-bit Solinas-like primes `p = 2^32 - c ≡ 3 (mod 4)` (`c < 2^14`:
`362` primes, `c ∈ [5, 16353]`, addition-chain length `35–39` modmuls/root, median `37`, mean `36.887`), using
`IMAD.WIDE` modular squaring on decode and either a 4-word (`128 B`) Feistel mixer (`S2-32-MP`) or a `512 B` warp-wide
linear diffusion layer (`S2-32-MP-W512`).

- **Algebraic & entropy checks (CPU, 2,000 trials):** Amodo pair-sum breaks 1-layer `S1` (`2000/2000`) and fails directly
  on 2-layer `S2-32-MP` (`0/2000`; partial 2-root route costs `0.533` roots/B vs `0.500` for a full drop). Rational
  reconstruction fails directly on `S2-32-MP` (`0/2000`). On all-zero plaintext (`W = 0`), byte entropy is
  `H_0 = 7.999238 b/B` (`S2-32-MP`) and `7.999263 b/B` (`W512`), both LZMA ratio `1.000275`.

### 1a. Honest streaming & static SASS (measured, `8.01 GiB`, median prime `c = 6993`, 400 W cap)
| Kernel | Single GB/s | Cap GB/s | Cap W | Cap MHz | Cap pJ/B | SASS/B | `IMAD.WIDE`/B |
|---|---:|---:|---:|---:|---:|---:|---:|
| `read_full` | 3,640.6 | 3,448.2 | 430.7 | 345 | 123.8 | 0.25 | 0.000 |
| `copy_full` | 1,692.4 | 1,604.7 | 396.1 | 1,125 | 247.6 | 0.20 | 0.000 |
| `s2_dec_full` | 1,611.4 | 1,257.6 | 395.7 | 885 | 314.6 | 7.72 | 1.109 |
| `s2_dec_L2` | 1,503.2 | 1,258.2 | 392.8 | 1,350 | 306.2 | 7.72 | 1.109 |
| `s2_dec_readonly` | 2,198.6 | 1,728.6 | 394.2 | 1,245 | 224.0 | 7.55 | 1.109 |
| `w512_dec_full` | 1,147.4 | 930.6 | 394.3 | 1,245 | 421.9 | 14.09 | 1.109 |
| `w512_dec_L2` | 1,029.5 | 907.0 | 394.4 | 1,500 | 432.9 | 14.09 | 1.109 |
| `w512_dec_readonly` | 1,459.4 | 1,155.7 | 393.6 | 1,350 | 334.9 | 13.64 | 1.109 |

- **Pure decode energy (`dec_readonly − read_full`):** `100.2 pJ/B` (`S2-32-MP`), `211.1 pJ/B` (`W512`).
- **Bulk in-place encode (`8.01 GiB`):** `81.4 GB/s` (`105.69 ms`) for `S2-32-MP`, `76.9 GB/s` (`111.84 ms`) for `W512`
  — roughly `4×` faster than `S2-64`'s `19.4–20.6 GB/s` ([`demo/decoder/README.md`](../demo/decoder/README.md)).

### 1b. Fused BF16 GEMV/GEMM (`gate_up` `51200×5120`) & KV attention/write-encode (measured, 400 W cap)
| Workload | Plain | cuBLAS | `S2-32-MP` | `S2-32-MP-W512` |
|---|---|---|---|---|
| `B=1` fused BF16 GEMV | `0.184 ms` (`2,845.3 GB/s`, `141.0 pJ/B`) | `0.170 ms` (`3,092.6 GB/s`, `127.7 pJ/B`) | `0.359 ms` (`×1.95` plain / `×2.12` cuBLAS, `266.7 pJ/B`) | `0.511 ms` (`×2.77` plain / `×3.01` cuBLAS, `377.8 pJ/B`) |
| `B=8` fused TC GEMM | `0.248 ms` (`2,111.6 GB/s`) | `0.169 ms` (`3,099.3 GB/s`) | `0.492 ms` (`×1.98` plain / `×2.91` cuBLAS) | `0.656 ms` (`×2.64` plain / `×3.88` cuBLAS) |
| `B=64` fused TC GEMM | `0.351 ms` (`1,491.6 GB/s`) | `0.211 ms` (`2,488.1 GB/s`) | `0.606 ms` (`×1.72` plain / `×2.88` cuBLAS) | `0.779 ms` (`×2.22` plain / `×3.70` cuBLAS) |
| KV attention (`G1` / `G5`) | `2,185.5` / `755.9 GB/s` | — | `1,048.2` (`×2.08`) / `552.4 GB/s` (`×1.37`) | `799.8` (`×2.73`) / `478.8 GB/s` (`×1.58`) |
| KV write-encode (`1 / 64 / 1024` tok) | — | — | `10.54 / 2.73 / 2.58 µs/tok` | `10.73 / 2.88 / 2.72 µs/tok` |

### 1c. Bulk & sparse cheaters (measured, single-launch burst & 400 W cap)
| Cheater kernel | Burst GB/s | Cap GB/s | Burst `1.10 T_h` | Burst `1.31 T_h` | Cap pJ/B |
|---|---:|---:|---:|---:|---:|
| `mont_c5` | 125.4 | 128.7 | 0.0236% | 0.0732% | 2,717 |
| `fp64_c5` | 121.8 | 115.0 | 0.0229% | 0.0711% | 3,434 |
| `hyb_int_m_c5` | 139.6 | 132.6 | 0.0263% | 0.0815% | 3,015 |
| `mont_c6993` | 116.6 | 119.8 | 0.0220% | 0.0681% | 2,949 |
| `fp64_c6993` | 115.9 | 108.3 | 0.0218% | 0.0677% | 3,830 |
| `hyb_ws_c6993` | 133.5 | 122.2 | 0.0252% | 0.0780% | 3,218 |
| `w512_hyb_c5` | 122.8 | 116.1 | 0.0231% | 0.0717% | 3,385 |
| `w512_hyb_c6993` | 127.1 | 117.4 | 0.0239% | 0.0742% | 2,957 |

Sparse 128-B probes (honest probe `45.943 ps`, `M = 94,304 MiB`, PCIe host floor `0.543%`):

| Sparse cheater | Burst Mp/s (`Ω`) | Cap Mp/s (`Ω`) | Burst strong `1.10 / 1.31` | Cap central `1.10 / 1.31` |
|---|---:|---:|---:|---:|
| `sparse_s2_hyb_c5` | `1,093.65` (`19.9`) | `1,034.38` (`21.0`) | `1.100% / 2.058%` | `0.620% / 1.443%` |
| `sparse_s2_c6993` | `1,008.90` (`21.6`) | `955.13` (`22.8`) | `1.020% / 1.908%` | `0.579% / 1.343%` |
| `sparse_w512_hyb_c5` | `256.84` (`84.7`) | `245.69` (`88.6`) | `0.310% / 0.561%` | `0.190% / 0.433%` |
| `sparse_w512_c6993` | `245.45` (`88.7`) | `232.20` (`93.7`) | `0.296% / 0.537%` | `0.180% / 0.410%` |

### 1d. Hopper `sm_90a` dual-issue probe (measured) & diffusion-width bound (estimated)
To bound an unthrottled dual-pipe cheater (no power-cap credit, per [`threat_model/`](../../threat_model/)),
`kernels/pipe_probe.cu` measures burst single-launch instruction throughput at `1,785 MHz` nominal:

| Microbenchmark kernel | Time (ms) | Tops/s | ops/clk/SM | Pipe behaviour |
|---|---:|---:|---:|---|
| `pure_IMAD_WIDE` | 0.320 | 13.51 | 57.3 | 64-wide pipe |
| `pure_DFMA` | 0.306 | 14.11 | 59.9 | 64-wide pipe |
| `pure_FFMA` | 0.174 | 24.82 | 105.3 | 128-wide pipe |
| `pure_IADD3_256t` | 0.156 | 27.72 | 117.6 | 128-wide pipe |
| `interleaved_WIDE_DFMA` | 0.189 | 22.83 | 96.9 | `+69%` over pure `IMAD.WIDE` |
| `interleaved_FFMA_DFMA` | 0.183 | 23.60 | 100.2 | dual-pipe concurrent |
| `interleaved_IADD3_DFMA` | 0.159 | 27.25 | 115.6 | `90%` of 128-wide issue limit |

At `1.31 T_h` (`slack = 0.31`, issue-ceiling `Ω_512 = 47.0–58.0` at `~183–234 GB/s`), widening the linear diffusion
block trades retained non-collision probes against `Ω_eff` (bound under idle-pipe overlap share `φ` during the
challenge):

| Diffusion block | Retained factor | `Ω_eff` (issue ceiling) | Undetected (`φ = 0.15`) | Undetected (`φ = 1.0`) |
|---:|---:|---:|---:|---:|
| `512 B` | 0.9020 | 47.0–58.0 | 0.79–0.98% | 2.26–2.79% |
| `1,024 B` | 0.8166 | 85.1–105.0 | 0.44–0.54% | 1.25–1.54% |
| `2,048 B` | 0.6766 | 141.0–174.0 | 0.26–0.33% | 0.75–0.93% |
| `4,096 B` | 0.4844 | 201.9–249.2 | 0.18–0.23% | 0.53–0.65% |

---

## 2. First-principles FP8 serving floors & cross-GPU scaling (estimated)
![Qwen3-32B FP8 serving overhead across decode batches and prefill lengths](figures/serving_regimes.png)

![Accelerator power and scalar-issue envelope and S2-32-MP diffusion-width bound](figures/gpu_envelope.png)

Model: Qwen3-32B FP8 (`32.0 GB` weights: `25.17 GB` MLP, `6.82 GB` attention/`lm_head`; `128 KiB/tok` FP8 KV).
`FullS2` uses `S2-32-MP` + optimal linear `1 KiB` diffusion (`ΔE ≈ 145 pJ/B`, `12.6` issue ops/B; `W4K`: `14.4` ops/B);
`Hyb-LUT` uses a fused `cb75 → E4M3` LUT on MLP (`45 pJ/B`, `+1.5%` Kronecker transform; see
[`commitment/committed_formats/e4m3_lut/`](../../commitment/committed_formats/e4m3_lut/)) and `S2-32-MP-W1K` on
non-MLP weights and KV.

### 2a. 400 W H100 NVL thermodynamic floor (`Slowdown ≥ 1 + ΔE·B / (400 W · T_0)`)
| Regime | Budget for `≤1.2×` | Budget for `≤1.5×` | `FullS2` (W) | `FullS2` (W+KV) | `Hyb-LUT` (W) |
|---|---:|---:|---:|---:|---:|
| Decode `B=1` (`2k` ctx) | `29.3 pJ/B` | `73.1 pJ/B` | `1.98×` | `1.99×` | `1.46×` |
| Decode `B=64` (`2k` ctx) | `31.3 pJ/B` | `78.1 pJ/B` | `1.60×` | `1.93×` | `1.29×` |
| Decode `B=128` (`2k` ctx) | `32.9 pJ/B` | `82.3 pJ/B` | `1.42×` | `1.88×` | `1.21×` |
| Decode `B=256` (`1k` ctx) | `40.8 pJ/B` | `101.9 pJ/B` | `1.34×` | `1.71×` | `1.17×` |
| Prefill `M=2048` | `450.9 pJ/B` | `1,127.3 pJ/B` | `1.06×` | `1.09×` | `1.04×` |
| Prefill `M=8192` | `1,793.2 pJ/B` | `4,483.0 pJ/B` | `1.02×` | `1.05×` | `1.02×` |

### 2b. Unthrottled H100-class roofline (`1,785 MHz`, `3.5 TB/s` HBM, `1,500 TFLOP/s` FP8 TC)
| Regime | `Hyb` (W / W+KV) | `FullS2-W1K` (W / W+KV) | `FullS2-W4K` (W / W+KV) |
|---|---:|---:|---:|
| Decode `B=1` (`2k` ctx) | `1.10× / 1.10×` | `1.42× / 1.42×` | `1.61× / 1.61×` |
| Decode `B=64` (`2k` ctx) | `1.07× / 1.21×` | `1.27× / 1.42×` | `1.40× / 1.61×` |
| Decode `B=128` (`2k` ctx) | `1.05× / 1.27×` | `1.20× / 1.42×` | `1.29× / 1.61×` |
| Decode `B=256` (`1k` ctx) | `1.03× / 1.23×` | `1.11× / 1.31×` | `1.19× / 1.48×` |
| Prefill `M=2048` | `1.01× / 1.05×` | `1.00× / 1.04×` | `1.00× / 1.04×` |
| Prefill `M=8192` | `1.01× / 1.05×` | `1.00× / 1.04×` | `1.00× / 1.04×` |

### 2c. Cross-GPU power & scalar-issue envelope per HBM byte (spec arithmetic)
| GPU | TDP (W) | HBM (TB/s) | TDP / BW (`pJ/B`) | Scalar issue (`ops/B`) |
|---|---:|---:|---:|---:|
| H100 NVL (PCIe) | 400 | 3.90 | 102.6 | 7.7 |
| H100 SXM | 700 | 3.35 | 209.0 | 10.0 |
| H200 SXM | 700 | 4.80 | 145.8 | 7.0 |
| B200 (HGX) | 1,000 | 8.00 | 125.0 | 5.0 |
| GB200 (NVL72) | 1,200 | 8.00 | 150.0 | 5.0 |
| GB300 (NVL72) | 1,400 | 8.00 | 175.0 | 5.0 |

---

## Running it
From the repository root, `PYTHONPATH=.`:
```bash
# CPU: reproduce every table above from the shipped JSON records (standard library only)
python incompressible_encodings/s2_32mp/tables.py

# CPU: regenerate figures/ from the shipped JSON records (requires matplotlib and numpy)
python incompressible_encodings/s2_32mp/plots.py

# CPU: prime-set, addition-chain, algebraic and entropy checks
python incompressible_encodings/s2_32mp/cpu_checks.py

# GPU (one isolated H100 NVL, sm_90a, nvcc 13.4; set CUDA_VISIBLE_DEVICES=0):
mkdir -p incompressible_encodings/s2_32mp/build
nvcc -arch=sm_90a -O3 -cubin incompressible_encodings/s2_32mp/kernels/s2_32mp_honest.cu -o incompressible_encodings/s2_32mp/build/s2_32mp_honest.cubin
nvcc -arch=sm_90a -O3 -cubin incompressible_encodings/s2_32mp/kernels/s2_32mp_gemm_tc.cu -o incompressible_encodings/s2_32mp/build/s2_32mp_gemm_tc.cubin
nvcc -arch=sm_90a -O3 -cubin incompressible_encodings/s2_32mp/kernels/s2_32mp_cheater.cu -o incompressible_encodings/s2_32mp/build/s2_32mp_cheater.cubin
python incompressible_encodings/s2_32mp/bench_honest.py
python incompressible_encodings/s2_32mp/bench_gemm_tc.py
python incompressible_encodings/s2_32mp/bench_cheater.py
nvcc -arch=sm_90a -O3 incompressible_encodings/s2_32mp/kernels/pipe_probe.cu -o /tmp/pipe_probe && /tmp/pipe_probe
```

## Files
| Path | What |
|---|---|
| `tables.py` | CPU table script printing every table and bound in this README |
| `plots.py`, `figures/` | CPU figure script and generated plots (`candidate_pareto.png`, `serving_regimes.png`, `gpu_envelope.png`) |
| `cpu_checks.py` | Prime enumeration, addition chains, Amodo pair-sum / rational-reconstruction checks and `W = 0` entropy |
| `gpu_common.py`, `bench_honest.py`, `bench_gemm_tc.py`, `bench_cheater.py` | NVML harness and 400 W cap / burst GPU benchmarks |
| `kernels/` | CUDA kernels (`s2_32mp_honest.cu`, `s2_32mp_gemm_tc.cu`, `s2_32mp_cheater.cu`, `pipe_probe.cu`) |
| `results/s2_32mp.json`, `results/pipe_probe.json` | Shipped measurement records |

## Differences from the measured code
- **Device selection and metadata.** Per-slot GPU UUID/PCI assertions used during measurement were replaced with
  `CUDA_VISIBLE_DEVICES` (index 0 default) and optional `POE_GPU_UUID`. Hardware UUID and PCI bus fields were removed
  from JSON metadata without altering any measured values.
- **Consolidated records.** Per-experiment JSON outputs were consolidated into `results/s2_32mp.json` and
  `results/pipe_probe.json`; compiled `.cubin` artifacts are omitted from version control.
