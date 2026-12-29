# Rejected encoding candidates: `SRP-128K-T512`, `OFTM` / `OFTM-BCF` and `S1-32-MP(OFTM-E4M3)`

## Question
Alongside [`../s2_32mp/`](../s2_32mp/), we implemented and tested three alternative incompressible-encoding families
aimed at lowering honest serving overhead on H100 NVL (400 W cap): a shared-memory ring NLFSR stream cipher
(`SRP-128K-T512`), orthogonal fast-transform masking (`OFTM` and bank-conflict-free `OFTM-BCF`), and a one-layer Sloth
wrapper over `OFTM-E4M3` (`S1-32-MP(OFTM-E4M3)`). All three were rejected. This folder preserves their code, kernels
and measurement records so future work does not repeat the same dead ends.

Every table and figure below is printed from shipped JSON records by `python incompressible_encodings/rejected/tables.py`.

## Answer
| Candidate | Scope | Honest cost (measured, 400 W NVL) | Why rejected |
|---|---|---|---|
| **`SRP-128K-T512`** | Weights + KV (bit-exact) | `3,104.9 GB/s` read-only (`×1.191`, `ΔE = +23.88 pJ/B`, `3.156` SASS/B); `×1.440` BF16 `B=1` GEMV | Refutes `COST_MODEL.md` T2's `0.5 instr/B` ceiling for cheap register/SMEM integer mixes and closes sparse probes (`Ω_net = 1,673–2,127`), but symmetric keystreams rebuild in bulk at decode speed (`2,785.5 GB/s` cap / `3,430.1 GB/s` burst → `1.627% / 2.003%` at `1.31 T_h`). |
| **`OFTM` / `OFTM-BCF`** | Linear weights only (lossy) | `BCF C=4 D=4`: `×1.157` (`M=1`) to `×1.218` (`M=64`) vLLM BF16 excl. codebook LUT (`×1.343–×1.595` vs FP8) | Four compounding limits: (1) `OFTM-E4M3` retains an `18.97%` order-0 entropy gap, and without canonical weight-to-code checks a 7-bit keyed-LSB subgrid frees `12.5%` of weights at `KL = 0.0391` with zero transform cost; (2) `D=3` loses `3.01–9.48×` to exact forward–backward block-locality pruning, forcing `D ≥ 4–5`; (3) bulk rebuild scales inversely with prefill transform share (`157–448 GB/s` cap, `175–392 GB/s` burst TC `H_256`); (4) `lm_head` (`304 KiB > 228 KiB` SMEM) and KV cache are uncovered. |
| **`S1-32-MP(OFTM-E4M3)`** | 1-layer Sloth over OFTM | Estimated `~1/2` of `S2-32-MP` decode arithmetic + OFTM transform | Direct 32-root rebuild on E4M3 entropy frees `0.59%–1.49%` (honest) or `0.98%–2.46%` (7-bit coarse) at `1.31 T_h` before the `0.543%` host floor; with unchecked plaintext, Montgomery batch-inverted Amodo pair-sum drops work to `~101` modmuls/line (`11.7×` faster, `Ω = 0.50–0.85`). |

![Rejected candidate failure modes: SRP-128K-T512 bulk rebuild and OFTM-BCF block pruning](figures/rejected_failure_modes.png)

---

## 1. `SRP-128K-T512` (rejected — symmetric bulk rebuild)
**Construction:** Single-ring `128 KiB` shared-memory NLFSR stream cipher (`512` threads/CTA, `ILP = 4`, Klimov–Shamir
T-function `new = x*(2x + sc_odd) + r_old`) XORed with plaintext weights or KV cache.

- **Pre-benchmark cryptanalysis (CPU):** Four defects in the initial NLFSR draft were caught and repaired before GPU
  timing: (1) mod-4 quadratic-residue LSB bias in `IMAD(x, x, r_old)`, (2) a bipartite `(t + tid) mod 2` parity invariant
  splitting the `128 KiB` ring into two disconnected `64 KiB` sub-rings, (3) slow cross-warp mixing allowing `3.81×`
  dead-warp pruning, and (4) single-lane piecewise-affine backward invertibility.
- **Honest streaming (measured, `8.02 GiB`, 400 W cap):** `t512_decode_readonly_u4` achieves **`3,492.1 GB/s`** single
  launch and **`3,104.9 GB/s`** steady-state cap (**`×1.191`** vs `3,697.1 GB/s` peak read, `397.7 W @ 1,275 MHz`,
  `128.08 pJ/B`, `ΔE = +23.88 pJ/B`) at **`3.156` static SASS/B** (`2.656` non-UDP, `2.016` ALU); `decode_full` hits
  `1,525.7 GB/s` cap. This refutes the `0.5 instr/B` ceiling of [`synthesis/COST_MODEL.md`](../synthesis/COST_MODEL.md)
  T2 for lightweight integer/SMEM mixes.
- **Fused BF16 `gate_up` (measured, 400 W cap):** `B = 1`: `0.2515 ms` vs `0.1746 ms` plain (`×1.440` plain / `×1.531`
  cuBLAS); `B = 8`: `0.3377 ms` (`×1.771` / `×2.018`); `B = 64`: `0.4564 ms` (`×1.402` / `×2.232`).
- **Sparse probes (measured):** `D* = 128 KiB` runs at `20.462 Mp/s` (`Ω_net = 2,127`, min `1,673` at `D = 256 KiB`),
  leaving a persistent hole with an `80 MB` cache (strong model) of only `0.051%` (`1.10 T_h`) / `0.061%` (`1.31 T_h`).
- **Rejection cause (measured bulk rebuild):** Because the cipher is symmetric, rebuilding keystream segments in bulk
  runs at full decode speed:

| Parallel streams `S` | Cap GB/s (`1.10 / 1.31 T_h`) | Burst GB/s (`1.10 / 1.31 T_h`) |
|---:|---:|---:|
| `132` | `2,785.5` (`0.525% / 1.627%`) | `3,430.1` (`0.646% / 2.003%`) |
| `64` | `2,114.9` (`0.399% / 1.235%`) | `2,151.2` (`0.405% / 1.256%`) |
| `32` | `1,098.5` (`0.207% / 0.642%`) | `1,085.8` (`0.205% / 0.634%`) |
| `16` | `548.0` (`0.103% / 0.320%`) | `547.8` (`0.103% / 0.320%`) |

At `S = 132` (`1.31 T_h`), time-shared bulk rebuild frees `1.627%` (cap) to `2.003%` (burst) — `3–3.7×` above the
`0.543%` host-offload floor — and any symmetric keystream shares this structural limit.

---

## 2. `OFTM` and `OFTM-BCF` (rejected)
**Construction:** Orthogonal Fast-Transform Masking stores `W_enc = Q(W + B)` (quantised to `cb75` or `E4M3`), where `Q`
is a `D`-round composition of `H_256` Hadamards, random signs and involutive permutations, and `B` is a thin sparse
correction (`k_B = 1–2` nonzeros per row/column). At inference time the honest prover applies `Q^T` and `B x` to
activations instead of decoding weights. `OFTM-BCF` replaces element-wise permutations with bank-preserving chunked
involutions (`C = 4` or `C = 8`) to eliminate SMEM bank conflicts.

### 2a. 64-layer Qwen3-32B honest transform overhead (`Q^T + B x`, excl. codebook LUT; measured, 400 W cap)
| Variant | `M` | `Q^T` ms | `B x` ms | Total ms | vs cuBLAS BF16 | vs cuBLAS FP8 | vs vLLM BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Elem-wise `D=8` | 1 | 8.38 | 0.82 | 9.20 | 1.461× | 1.900× | 1.411× |
| Elem-wise `D=8` | 64 | 12.85 | 1.68 | 14.52 | 1.599× | 2.180× | 1.432× |
| Elem-wise `D=8` | 512 | 35.25 | 5.00 | 40.26 | 1.510× | 1.907× | 1.459× |
| Elem-wise `D=8` | 8192 | 556.99 | 120.99 | 677.98 | 1.597× | 2.032× | 1.482× |
| `BCF C=4 D=3` | 1 | 2.06 | 0.90 | 2.96 | 1.148× | 1.290× | 1.132× |
| `BCF C=4 D=3` | 64 | 4.20 | 2.07 | 6.27 | 1.259× | 1.510× | 1.187× |
| `BCF C=4 D=3` | 8192 | 176.34 | 90.56 | 266.89 | 1.235× | 1.406× | 1.190× |
| `BCF C=4 D=4` | 1 | 2.60 | 0.90 | 3.50 | 1.175× | 1.343× | 1.157× |
| `BCF C=4 D=4` | 64 | 5.25 | 2.07 | 7.32 | 1.302× | 1.595× | 1.218× |
| `BCF C=4 D=4` | 8192 | 213.09 | 90.56 | 303.64 | 1.268× | 1.462× | 1.216× |
| `BCF C=4 D=5` | 1 | 3.16 | 0.90 | 4.06 | 1.203× | 1.397× | 1.181× |
| `BCF C=4 D=5` | 64 | 6.31 | 2.07 | 8.38 | 1.346× | 1.681× | 1.249× |
| `BCF C=4 D=5` | 8192 | 250.48 | 90.56 | 341.04 | 1.300× | 1.519× | 1.243× |

### 2b. Qwen3-8B WikiText-2 quality (measured, all 36 layers)
| Eval set & variant | PPL | KL vs BF16 | Notes |
|---|---:|---:|---|
| 146w `bf16_master` | 9.7256 | 0.00000 | baseline |
| 146w `plain_e4m3_w8a16` | 9.7570 | 0.00556 | reference block-FP8 |
| 146w `oftm_e4m3_w8a16` (`D=8`) | 9.8453 | 0.01145 | `H_0 = 6.4824 b/B` (`18.97%` saving) |
| 146w `oftm_cb75_noQres_w8a16` (`D=8`) | 8,645.4722 | 7.39886 | collapses without `Q_res` (`down_proj` outliers) |
| 146w `oftm_cb75_Qres_w8a16` (`D=8`) | 10.0551 | 0.08794 | `cb75` everywhere |
| 146w `bcf_C4_D3_cb75_qkv50_Qres_w8a16` | 9.7866 | 0.03348 | `Q_res` + `cb50(qkv)` cuts KL `2.6×` |
| 146w `bcf_C4_D4_cb75_qkv50_Qres_w8a16` | 9.8485 | 0.03906 | `C=8 D=4`: `9.7351` / `KL 0.03219` |
| 32w `OFTM-E4M3` honest (`C=4 D=4`, BF16 `9.7927`) | 9.8271 | 0.01062 | `0.0%` freed |
| 32w `OFTM-E4M3` 7-bit keyed-LSB subgrid (all layers) | 10.0231 | 0.03911 | frees `12.5%` of target weights, zero transform cost |
| 32w `INT4` (tile amax) snapped into `E4M3` (MLP only) | 12.0080 | 0.30724 | frees `11.7%` of target weights |

### 2c. Rejection causes
1. **Entropy gap and unchecked coarse codes:** On real Qwen3-8B `L17 gate`, `OFTM-E4M3` retains `H_0 = 6.4824 b/B`
   (`18.97%` order-0 saving vs `0.34%` for `cb75`, `H_0 = 7.9726 b/B`). Without canonical weight-to-code verification, a
   cheater choosing a keyed 7-bit LSB subgrid frees `12.5%` of target weights at `KL = 0.03911` with zero transform work.
2. **Exact forward–backward block-locality pruning on `W = 0` (`C = 4`, 64 chunks/block, analytical bound):** Evaluating
   only the intersection of forward-reachable blocks from `k_nz` input nonzeros and backward-reachable blocks from one
   probed output block cuts `H_256` work by **`9.48×`** (`gate_up`), **`5.85×`** (`down`), **`3.25×`** (`qkv`) and
   **`3.01×`** (`o_proj`) at `D = 3`, and `3.11× / 2.68× / 2.08× / 2.01×` at `D = 4` (`2.19×–1.67×` at `D = 5`).
   Avoiding severe pruning forces `D ≥ 4–5`, where activation transform overhead plus codebook dequantisation exceeds
   `S2-32-MP` at `M ≥ 64` and prefill.
3. **Bulk rebuild coupled to prefill overhead:** Because a cheater runs the same linear transform `Q` as honest prefill
   without GEMM work, bulk rebuild rate scales inversely with prefill transform share (`R_Q = F / (2 n X)`). Measured
   400 W cap bulk rebuild reaches `200.8–448.2 GB/s` (`D = 3`) and `157.0–337.6 GB/s` (`D = 4`, `0.092–0.197%` at
   `1.31 T_h`); single-launch burst Tensor-Core `H_256` (without swap/quant) reaches `253.8 / 175.4 GB/s` (FP16, 2/3
   rounds) and `392.1 / 290.9 GB/s` (FP8, 2/3 rounds).
4. **Incomplete memory coverage:** `lm_head` (`L = 151,936`, `304 KiB` in FP16) exceeds Hopper's `228 KiB` SMEM, and KV
   cache is not covered.

---

## 3. One-layer `S1-32-MP(OFTM-E4M3)` hybrid (rejected — bounded from measured `S2-32-MP` rates)
Wrapping `OFTM-E4M3` in a single Sloth layer (`32` roots per `128 B` line, `Ω_S1 = 9.95` measured burst down to `5.88`
at the Hopper issue ceiling) fails on both routes:
- **Direct 32-root rebuild on E4M3 entropy:** At `1.31 T_h` (`φ = 0..0.15`), compressing `18.97%` (honest E4M3) frees
  **`0.59%–1.49%`**, and compressing `31.47%` (7-bit coarse subgrid) frees **`0.98%–2.46%`**, before adding the
  `0.543%` PCIe host-offload floor.
- **Amodo pair-sum on unchecked plaintext:** Batch-inverting 16 pairs per `128 B` line with Montgomery's trick reduces
  work to `~101` vs `1,184` modmuls/line (`11.7×` faster → `Ω_S1,pair = 0.50–0.85`).

---

## Running it
From the repository root, `PYTHONPATH=.`:
```bash
# CPU: reproduce every table above from the shipped JSON records (standard library only)
python incompressible_encodings/rejected/tables.py

# CPU: regenerate figures/ from the shipped JSON records (requires matplotlib and numpy)
python incompressible_encodings/rejected/plots.py

# CPU: cryptanalysis and OFTM-BCF security checks
python incompressible_encodings/rejected/srp128k/cpu_cryptanalysis.py
python incompressible_encodings/rejected/srp128k/cpu_srp128k_t_validation.py
python incompressible_encodings/rejected/oftm/exp1_bcf_security.py

# GPU (one isolated H100 NVL, sm_90a, nvcc 13.4; set CUDA_VISIBLE_DEVICES=0):
nvcc -arch=sm_90a -O3 -shared -Xcompiler -fPIC incompressible_encodings/rejected/srp128k/kernels/srp_t512_kernels.cu -o incompressible_encodings/rejected/srp128k/libsrp_t512.so
python incompressible_encodings/rejected/srp128k/bench_t512_full.py

mkdir -p incompressible_encodings/rejected/oftm/build
nvcc -arch=sm_90a -O3 -shared -Xcompiler -fPIC incompressible_encodings/rejected/oftm/kernels/oftm_bcf_honest.cu incompressible_encodings/rejected/oftm/kernels/oftm_bcf_cheaters.cu -o incompressible_encodings/rejected/oftm/build/liboftm_bcf.so
nvcc -arch=sm_90a -O3 -shared -Xcompiler -fPIC incompressible_encodings/rejected/oftm/kernels/oftm_bcf_bulk_redteam.cu -o incompressible_encodings/rejected/oftm/build/liboftm_bcf_rt.so
python incompressible_encodings/rejected/oftm/exp2_bcf_honest.py
python incompressible_encodings/rejected/oftm/exp3_bcf_cheaters.py
python incompressible_encodings/rejected/oftm/exp3b_bulk_redteam.py
python incompressible_encodings/rejected/oftm/exp4_bcf_quality.py
```

## Files
| Path | What |
|---|---|
| `tables.py` | CPU table script printing every table and bound in this README |
| `plots.py`, `figures/` | CPU figure script and generated plot (`rejected_failure_modes.png`) |
| `srp128k/` | `SRP-128K` / `SRP-128K-T512` cryptanalysis scripts, CUDA kernels (`kernels/`), benchmark scripts and shipped results (`results/srp128k.json`) |
| `oftm/` | `OFTM` and `OFTM-BCF` security/quality scripts, CUDA kernels (`kernels/`), benchmark scripts and shipped results (`results/oftm.json`, `results/oftm_bcf.json`, `results/oftm_followup.json`) |

## Differences from the measured code
- **Paths and device selection.** Local cache paths and per-slot GPU UUID/PCI assertions used during measurement were
  replaced with `common.paths.snapshot(...)`, `CUDA_VISIBLE_DEVICES` (index 0 default), and optional `POE_GPU_UUID` /
  `POE_WIKITEXT_ARROW`. Hardware UUID, PCI bus and host identifiers were stripped from JSON metadata without altering any
  measured values.
- **Consolidated result records.** Per-experiment JSON outputs (`exp*.json`) were consolidated into one record per study
  (`srp128k.json`, `oftm.json`, `oftm_bcf.json`, `oftm_followup.json`), and compiled `.so` artifacts are omitted from
  version control.
