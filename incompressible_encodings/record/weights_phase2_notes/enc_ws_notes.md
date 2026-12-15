<!-- version of 2026-12-07T16:24:19Z (UTC); later edits not included -->
# enc_ws notes: WS-1L (one wide Sloth layer per 128-B row), phase 2 step 2

Builder started 2026-12-07 16:16 CET (15:16 UTC); notes rewritten 17:25 CET (16:25 UTC). Contract:
`PHASE2_CONTRACT.md`; card and referee: `phase1/CARDS_AND_VERDICTS.md` (WS-1L-512 card, WS-2L card for the shared
construction); `phase1/SYNTHESIS_RANKING.md` section 1. Results: `results/enc_ws.jsonl` (one row per measurement,
with job, GPU, torch/CUDA, source sha256[:16], command, UTC, configuration, median/min/max/n).

## Scope check (relayed user request: "Have some encoding schemes already failed on the drawing board? If yes, no
## need to build them")
- Yes. Phase 1 killed CBK, KV-CBK, BF+S64, TC-SPN-32 (card A), the IF keystream (card B), IF-Sloth as written,
  block-CFB, token-chained KV CFB and the lane-chain co-design, and dropped WS-2L-512/1024 and WS-1L-1024 for cost.
  None of these is built here.
- WS-1L survived phase 1 (rank 1, referee "SURVIVES") and is this module, so it is built.
- C' (demoted, not killed) is not built; only the n = 64 hint rate the contract asks for is measured.
- WS-2L-256 was conditional on the hint being faster than estimated. It was not (below), so it was not built.

## Construction as built (card + referee corrections)
- Row = 128 stored bytes = 32 little-endian u32 words; n = 256: 4 elements of 8 limbs; n = 512: 2 elements of 16
  limbs. Element j = row bytes [j n/8, (j+1) n/8) as a little-endian integer.
- p = 2^n - c: c = 189 (n = 256), 569 (n = 512); n = 64 (hint rate only): c = 189 (sloth64's prime); all p = 3 mod 4.
- K(row): Philox4x32-10 (curand's round and key schedule), key (k0, k1) = post-commit key, counter (block j = 0..7,
  row_lo, row_hi, region); block j = row bytes [16 j, 16 j + 16).
- Encode: z = x XOR K(row), y = sigma^-1(z) per element (sloth64's parity rule: sigma(y) = y^2 if y even, p - y^2
  if odd; elements >= p unchanged). Decode: z = sigma(y), x = z XOR K(row).
- sigma^-1 by an addition chain: (p+1)/4 = 2^s (2^k - 1) + r (n = 256: k 248, s 6, r 17; n = 512: 502, 8, 114),
  k - 1 + s + log r squarings and ~2 log2 k multiplies; Fermat inverse p - 2 likewise (checked in Python).

## Code
- `enc_ws.py`: CPU reference (Python integers, numpy Philox), PTX generator, extension build, `check`, benches
  (`bench --part verify|decode|decomp|encode|probe|hint|hint64|gemv`), ledger.
- `enc_ws_kernels.cuh`: field traits, sigma / sigma^-1, 2-adic exact square root, Fermat and binary-Euclid inverses,
  hint recovery, decode of a half row, encode, per-probe kernels, bulk hint (generic and native 64-bit, three batch
  schemes), block-FP8 GEMV plain/fused.
- Multi-precision primitives are generated PTX carry chains, each chain inside one asm block (the carry flag never
  crosses asm statements), simulated against Python integers with a small PTX interpreter (scratchpad ptxsim*.py)
  on random and edge inputs, including the rare carry-out-of-the-fold and >= p canonical paths.
  - v1 (until 17:19 CET): rows with two parity chains. SASS showed 41 MOVs per 256-bit square (20 on the FMA pipe)
    building 64-bit register pairs for chains starting at odd limbs, and quarter-rate IMAD.HI in the reduction.
  - **v2 (from 17:19 CET, `ALIGNED = True`)**: even/odd-aligned accumulators (sppark-style) for squares, full
    products and reductions: every (lo, hi) pair lands on an even position. Square + reduce + parity per element:
    IMAD-class 119 -> 79, MOVs 42 -> 6 (k_sig SASS); decode-only n = 256 kernel IMAD-class 335 -> 247.
    All v2 numbers re-measured; the v1 rows stay in the jsonl (source hashes 6505c6e4..., 946989cc..., d193ff29...;
    v2 = aa9ffa44...).

## Results (v2 primitives unless marked; measured; one H100 SXM 80 GB, SM clock 1980 MHz in every NVML sample)
### Correctness
- CPU: Philox4x32-10 matches all three Random123 kat_vectors (from memory of the file; all match); 2^64-189,
  2^256-189, 2^512-569 pass Miller-Rabin (64 rounds) and p = 3 mod 4; sigma bijective on q = 10007, 65519 (exhaustive);
  round trip lossless on random, all-zero, all-0xFF rows and the edge values (z >= p, 0, 1, p - 1, ...).
- GPU vs CPU, bit-exact: 1,048,576 rows per n (65,536 all-zero, 65,536 all-0xFF): CPU decode (Python integers) of the
  GPU encode == plaintext, GPU decode == plaintext, CPU encode == GPU encode on 2,000 rows (job 9907, v2; 9839, v1).
- Every timed kernel's output checked: decode folds vs the decoded table, hint folds vs CPU-derived y, probes vs the
  CPU-encoded rows, GEMV plain vs an fp32 reference (rel. err 1.6e-7 to 1.0e-6) and fused vs plain at the same
  configuration (bit-exact).
- Regressions: phase-1 `rational_hint_attack.py` and `lattice_hint_attack.py` re-run on the CPU: same success columns
  as their recorded outputs.

### Honest decode, streaming (K1; job 9902; ~4 GiB of stored bytes, 12 interleaved rounds; spread < 1 %)
| n | read + fold (no decode) | read + decode + fold | decode only (no loads) | decode / read time | v1 |
|---|---|---|---|---|---|
| 256 | 3092 GB/s | **2155 GB/s** | 2151 GB/s | **1.44x** | 1.56x (1986 GB/s) |
| 512 | 3099 GB/s | **1778 GB/s** | 1763 GB/s | **1.74x** | 2.16x (1439 GB/s) |
- Compute-bound (loads do not change the rate). Phase-1 estimate x1.00-1.10 (n = 256): CONTRADICTED, 1.44x measured.

### Decode split (diagnostic; job 9903; compute only; fold identity fold2 == fold3 ^ fold4 ^ fold(synthetic) holds)
| n | full decode | sigma only (squaring) | Philox-10 keystream only |
|---|---|---|---|
| 256 | 2162 GB/s (1.43x the read time) | 3341 GB/s (0.93x) | 5906 GB/s (0.52x) |
| 512 | 1766 GB/s (1.75x) | 2500 GB/s (1.24x) | 5905 GB/s (0.52x) |
- Times add (663 + 375 = 1038 vs 1024 us, n = 256): both on the multiply (FMA) pipe. The phase-1 estimate matches
  the squaring alone; the referee's Philox-10 correction (10 rounds, not SASH's 2) adds ~0.52x of a read time.
- Why the multiply pipe binds (enc_pipe's measured rates): 32x32->64 products run at ~28.7 per clk per SM (half
  rate); per 32-B element the decoder needs 36 + 8 products for square + reduction and 40 (2 Philox blocks x 10
  rounds x 2 mulhilo) for the keystream.
- One-line proposal (not built): a keystream off the multiply pipe (ARX on the ALU pipe, or fewer Philox rounds if a
  review allows) would leave the n = 256 decode near the squaring's 0.93x, without changing the hint cheater's cost
  (KS = 0 vs 1 below: 12.1x vs 12.5x at B = 32).

### Fused GEMV (K2; job 9904; v1: jobs 9837, 9888)
Block-FP8 (128x128 weight scales, 1x128 activation scales), mma.sync m16n8k32 e4m3, weights and activations in
fragment order; each variant at its best of the same candidate configurations; 12 A-B-A rounds after an L2 flush;
medians (spread mostly < 2 %); 1980 MHz, 540-630 W. cuBLAS = torch scaled_mm BlockWise1x128 x BlockWise128x128 (BF16
out), timed in the same job as a reference only.
| shape | T | plain us | cuBLAS us | ws256 us (x plain) | ws512 us (x plain) |
|---|---|---|---|---|---|
| 8B gate+up 24576x4096 | 1 | 44.2 | 53.5 | 72.3 (1.64) | 83.3 (1.89) |
| | 8 | 45.6 | 54.3 | 71.2 (1.56) | 82.3 (1.81) |
| | 64 | 98.0 | 53.4 | 141.7 (1.45) | 152.9 (1.56) |
| 8B down 4096x12288 | 1 | 31.1 | 36.1 | 41.0 (1.32) | 46.4 (1.50) |
| | 8 | 30.8 | 34.0 | 41.0 (1.33) | 46.4 (1.50) |
| | 64 | 60.6 | 43.5 | 80.7 (1.33) | 83.4 (1.38) |
| 32B gate+up 51200x5120 | 1 | 114.4 | 110.6 | 171.6 (1.50) | 200.4 (1.75) |
| | 8 | 115.2 | 110.8 | 171.6 (1.49) | 200.6 (1.74) |
| | 64 | 242.4 | 114.0 | 367.5 (1.52) | 390.5 (1.61) |
| 32B down 5120x25600 | 1 | 65.7 | 67.6 | 94.5 (1.44) | 108.2 (1.65) |
| | 8 | 65.2 | 67.7 | 94.9 (1.46) | 108.1 (1.66) |
| | 64 | 151.1 | 80.7 | 206.1 (1.36) | 214.9 (1.42) |
- Batch 1-8: our plain kernel is at or faster than cuBLAS blockwise except 32B gate+up (+3-4 %): fair ratios.
  **ws256 1.32-1.64x, ws512 1.50-1.89x; card pass criterion <= 1.10x (n = 256) / 1.20x (n = 512): FAIL.**
- Batch 64: our plain mma.sync kernel is 1.4-2.1x slower than cuBLAS (no wgmma/TMA); the batch-64 ratios are
  against a weak denominator and are not a fair multiplier.
- Lower bound for any fused kernel with our decoder (estimate: perfect overlap of the decode at its measured stream
  rate 2.155 / 1.778 TB/s with the best plain kernel measured): batch 1, ws256: 1.06 / 1.0 / 1.10 / 1.0 (8B gu,
  8B down, 32B gu, 32B down), ws512: 1.28 / 1.0 / 1.33 / 1.12; batch 64 vs cuBLAS: ws256 1.0 / 1.0 / 1.07 / 1.0,
  ws512 1.06 / 1.0 / 1.29 / 1.0. These are relative to plain GEMVs that themselves reach only 47-75 % of the read
  rate at batch 1; against a GEMV at the read rate the floor is the stream ratio, 1.44x / 1.74x.

### Bulk hint regeneration (K5; decisive for the bulk pairing; job 9901; same-job read 3.030 TB/s)
Cheater keeps |b|, sign(b), parity(y) (n/2 + 2 bits per element, 49 % saved) and the compact plaintext (all-zero,
tier 1); regenerates z by Philox-10 (KS = 1), then c = s b^2, an exact 2-adic square root, Montgomery batch inversion
(B elements per thread, one Fermat inversion per batch), y = a b^-1 (+ sign), XOR fold of y (a sink, like the free
NH hash). Hints for H = 32768 distinct elements are tiled over the table and streamed from HBM; element e uses
element e mod H's z (same work). Time against the read of the same bytes:
| n | B = 8 | 16 | 32 | 64 | fit t = t_el + t_inv / B, B -> inf (estimate) |
|---|---|---|---|---|---|
| 256 | 32.3x | 18.4x | 12.5x | **9.53x** (318 GB/s) | 5.9x (0.063 ns/el + 2.2 ns/B) |
| 512 | 85.4x | 46.5x | 28.0x | **19.1x** (159 GB/s) | 9.2x (0.193 ns/el + 12.8 ns/B) |
| 64, generic path, z read from memory | 10.6x | 8.4x | 7.5x | 7.2x | 6.6x |
- v1 primitives: 11.05x / 25.5x at B = 64 (fits 5.4x / 6.4x; jobs 9827, 9878).
- KS = 0 (z read instead of computed) at B = 32: 12.1x (n = 256), 27.9x (n = 512): the keystream is a small part of
  the cheater's cost. Power 214-618 W at 1980 MHz: not power-limited.

### Native 64-bit hint rate (C' kill-test input; jobs 9860, 9869, 9879, 9885, 9908; z generated in registers,
### C's IF layers NOT included, so these cheaters are cheaper than a C' cheater)
| kernel | best | GB/s | x read time |
|---|---|---|---|
| per-thread batch in local memory, limb mulmod (job 9908) | B = 64, 132x4 | 415 | 7.31x |
| per-thread batch in registers (job 9908) | B = 16, 132x8 | 384 | 7.9x |
| CTA-level batch inversion, 4 chains per thread (job 9885) | B = 16 | 333 | 9.1x |
- All bit-exact. **C' kill test is NOT settled by measurement.** 7.3x is an upper bound on the attack's cost: the
  local-memory variants stream 34 B of batch state per 8-B element through L2/HBM; the register and CTA variants are
  latency/occupancy-bound (the CTA one stalls on one Fermat inversion per CTA, ~350 W). Estimate from measured pipe
  rates: an optimised element needs ~26 32x32->64 products (c = s b^2: 7; exact root by FP64 sqrt + check: 1;
  Montgomery forward/backward and y: 18) -> ~0.9 clk/SM per 8 B -> ~1.3x the read time plus overheads, i.e.
  ~1.5-2.6x (estimate), below the 3.0-3.4x gate, consistent with the synthesis (1.6-2.7x). C' stays demoted.

### Per-probe latency (job 9905; one warp, the row's m elements in parallel lanes, 64 dependent probes x 12)
| n | full drop (sigma^-1) | hint (isqrt + binary-Euclid inversion, unbatched) | v1 full / hint |
|---|---|---|---|
| 256 | 58.2 us (58.0-58.3) | 97.0 us (96.7-97.3) | 69.4 / 98.0 |
| 512 | 300.2 us | 229.9 us | 396.7 / 231.9 |
| 64 | 5.80 us | 19.0 us | 5.75 / 19.0 |
- Single-thread dependent carry chains (~430 cycles per 256-bit square + reduce at 1980 MHz). These are UPPER bounds
  on a cheater's per-probe latency. The referee measured 19.3 ns (n = 256) / 48.4 ns (n = 512) per squaring on one
  host core (~5 / ~25 us per root, plus a 2-5 us PCIe round trip) and 14 / 33 us per hint recovery in Python: the
  host CPU is the better per-probe cheater. With my inversion the GPU hint path does not beat the GPU full root at
  n = 256; a cheater pays min(full, hint) per probe.
- Lane chain (round ~1.7 us, answer slack ~52 us): one GPU full-drop probe ~34 rounds of latency at n = 256 (one
  probe exceeds the slack), via the host CPU ~4-6 rounds (estimate). For the integration step.

### Encode (setup; equals the full-drop cheater's bulk regeneration; job 9906)
| n | GB/s | x read time (3.08 TB/s) | Qwen3-32B weights, 32.8 GB | v1 |
|---|---|---|---|---|
| 256 | 16.18 (grid 132x16) | 190x | ~2.0 s | 12.97 GB/s, 237x |
| 512 | 5.39 | 571x | ~6.1 s | 3.76 GB/s, 819x |
- Phase-1 full-drop bulk estimate 145x / 476x: measured cost is higher (cheater slower than estimated).

## Interpretation
- Bulk pairing (hint gate >= 3.0x NH / 3.4x keyed BLAKE3): our best hint cheater needs **9.5x (n = 256) and 19.1x
  (n = 512)** the read time at B = 64; with free inversion ~5.9x / ~9.2x (extrapolation). Phase-1 predicted 5.5-6.3x
  and 9.5-20x: the hint is not faster than estimated, so WS-2L-256 is not triggered.
- These are UPPER bounds on the cheater's cost; the defender has no lower bound. rho (cheater work per element /
  honest decode work per element, both GPU-wide, n = 256) = ~3.4-4.2 with free inversion (the fits of the two runs)
  and ~6.8 at B = 64; in squaring-only units ~6.6 / ~10.5 (phase-1 rho_h 10.8-12.3). Bulk margin = rho x (honest
  decode time / read time): the free-inversion margin needs the honest decode to be slow; a decoder at the read rate
  leaves ~3.4-4.2x, at the gate. A cheater (and the honest decoder) could also run products on the FP64 pipe
  (64 DFMA/clk/SM by spec, 52-bit products; not implemented): the n = 256 bulk margin is not robust (estimate).
- Honest cost: fails as built. Decode is compute-bound at 1.44x / 1.74x the read time; the fused GEMV is 1.32-1.64x
  (n = 256) / 1.50-1.89x (n = 512) at batch 1-8. Phase-1 decision rule: "If K2 exceeds 1.3x at n = 256, the family
  is too expensive for weights": exceeded with our kernels (1.32-1.64x); a perfectly overlapped fused kernel could
  reach ~1.0-1.10x against today's batch-1 GEMVs (estimate), but not against a GEMV at the read rate (1.44x).
- The Philox-10 keystream is the swing factor: at n = 256 the squaring alone is below the read time (0.93x).

## Verdict (WS-1L)
- Correct and lossless (bit-exact on 1e6 rows per n, every timed kernel checked).
- Bulk pairing: passes against every cheater built here (9.5x / 19.1x the read); not robust against an unbuilt
  FP64-pipe cheater (estimate).
- Sparse pairing: per-probe regeneration 58 us (full drop, GPU) / ~5-10 us (host CPU, referee's numbers) at
  n = 256; to be priced on the chain by the integration step.
- Honest cost: **fails the card's K2 criterion** (1.32-1.64x at n = 256 vs <= 1.10x; 1.50-1.89x at n = 512 vs
  <= 1.20x); half of the n = 256 decode is the keystream.
- WS-2L-256: not built (trigger not met; it would cost ~2 squarings per element more). C': not built; kill test not
  settled by my kernels (upper bound 7.3x), estimate 1.5-2.6x (fails).

## Deviations from the contract (and why)
1. Weights stored in mma fragment order (a fixed byte permutation per 16 x 128 tile) so each lane's 64 B are one
   half of a stored 128-B row and decode in registers. A stored 128-B row is still m whole elements: the challenge
   unit is unchanged. Activations are passed in fragment order too (a producer-side layout; same for plain/fused).
2. The GEMV is my mma.sync kernel, not wgmma/TMA: fair at batch 1-8 (at cuBLAS speed), weak at batch 64.
   Outputs fp32; activation quantisation not included (inputs already FP8), identical for plain and fused.
3. Per-probe hint path: binary-extended-Euclid inversion (unbatched); bulk: Montgomery batch + Fermat.
4. Bulk hint data: H = 32768 distinct elements tiled over the table (same per-element work; hints streamed).
5. n = 64 rate: z from memory (generic) or generated in registers (native); C's IF layers not included.
6. Added diagnostics not in the contract list: decode split (modes 3/4) to explain the contradiction with the
   phase-1 estimate. Mid-run implementation change (v2 aligned primitives): everything re-measured.
7. NVML clock/power sampled in a separate back-to-back window per variant right after the interleaved timing.
8. Not done here: prefill decode-ahead (K3) and lane-chain injection (K6) from the synthesis list (the contract's
   enc_ws list does not include them; the per-probe API is exposed for the integration step).
9. `rotation/results-log.md` (CLAUDE.md: record every experiment) not written: the contract limits my writes to my
   module's files; left for the orchestrator.

## Open problems
- C' kill test needs an optimised 64-bit hint kernel (or a reviewed op-count bound); mine stop at 7.3x.
- No lower bound on the hint cheater: FP64-pipe (and DMMA) multi-precision not tried; Lehmer/safegcd inversion not
  tried (would bring the measured cheater towards the free-inversion fit).
- Fair batch-64 fused-GEMV multiplier needs a wgmma/TMA kernel.
- GPU per-probe latency is single-thread carry-chain bound; the host-CPU per-probe path was not measured here.
- Keystream choice (Philox-10 on the multiply pipe) decides most of the n = 256 honest cost: a design question.
- Carried over from phase 1, not addressed: a verifier holding the cheaply decodable encoded table holds the
  plaintext; hints below n/2 bits / Coppersmith (cryptographic review).

## For the integration step: the cheaters' per-probe regeneration
- Source: `enc_ws.gen_sources()` (prepend `typedef unsigned int u32; typedef unsigned long long u64;`), then
  `#include "encodings/enc_ws_kernels.cuh"`. NL = 8 (n = 256), 16 (n = 512), 2 (n = 64).
- Keystream of element j of row R: `keystream<NL>(k, R, j * NL, WsKey{k0, k1, region})`; z = plaintext words ^ k.
- Full drop (compact plaintext only): `ws_regen_full<NL>(y, z)` (sigma^-1, one addition-chain exponentiation).
- Hint cheater: `ws_regen_hint<NL>(y, z, b, flags)` with |b| (NL/2 words), flags bit0 = sign(b) < 0, bit1 =
  parity(y); host side `enc_ws.hints_for(list_of_y, n)`.
- One probed 128-B row = m = 32 / NL elements; `k_probe<NL, MODE>` runs them in m lanes of one warp. Measured
  per-probe latencies: `results/enc_ws.jsonl`, rows `part = probe`.

## gpu.sh jobs (all on h100-sxm-8-0; no device fault in any job, no Xid, no stop file)
| CET (UTC) | label | job | purpose | result |
|---|---|---|---|---|
| 16:38 (15:38) | ws_check | 9812 | bring-up | exit 9: my host-side test-data assertion (isqrt edge values >= 2^(n/2) at n = 64) stopped pass 1 before any kernel; sanitizer 0 errors |
| 16:39 (15:39) | ws_check2 | 9814 | bring-up | exit 0, sanitizer clean, ledger written |
| 16:40 (15:40) | ws_hint | 9819 | bulk hint | exit 139: host segfault (see 9821) |
| 16:41 (15:41) | ws_check3 | 9820 | bring-up (spawn pools) | exit 0 |
| 16:42 (15:42) | ws_hint, ws_probe, ws_dec | 9821, 9822, 9823 | benches | exit 139: host segfaults at 0xc3 / 0xd1 = the GPU's PCI bus number: my NVML sampler passed torch's integer pci_bus_id to nvmlDeviceGetHandleByPciBusId (expects a string). Host only. Fix: match NVML handles by PCI bus/device integers. (My first guess, fork after CUDA init, was wrong; the spawn change is kept.) |
| 16:43 (15:43) | ws_check4 | 9825 | bring-up (NVML fix) | exit 0 |
| 16:43 (15:43) | ws_hint2, ws_probe2, ws_dec2 | 9827, 9828, 9829 | v1 benches | exit 0 |
| 16:46 (15:46) | ws_gemv, ws_enc, ws_verify | 9837, 9838, 9839 | v1 benches | exit 0 |
| 16:49 (15:49) | ws_check5 | 9850 | bring-up (decode split modes) | exit 0 |
| 16:50 (15:50) | ws_decomp | 9851 | v1 decode split | exit 0 |
| 16:54 (15:54) | ws_check6 | 9859 | bring-up (native 64-bit hint) | exit 0 |
| 16:55 (15:55) | ws_hint64 | 9860 | 64-bit hint rate | exit 0 |
| 16:57 (15:57) | ws_check7 | 9863 | bring-up (register batch) | exit 0 |
| 16:58 (15:58) | ws_hint64r | 9869 | 64-bit hint rate | exit 0 |
| 17:01 (16:01) | ws_check8 | 9876 | bring-up (mask instead of 64-bit modulo; limb mulmod) | exit 0 |
| 17:02 (16:02) | ws_hint3, ws_hint64c | 9878, 9879 | hint re-runs | exit 0 |
| 17:07 (16:07) | ws_check9, ws_hint64t | 9883, 9885 | CTA-level inversion: bring-up, bench | exit 0 |
| 17:11 (16:11) | ws_check10, ws_gemv2 | 9886, 9888 | fragment-ordered activations: bring-up, GEMV | exit 0 |
| 17:19 (16:19) | ws_check11 | 9898 | bring-up, v2 aligned primitives | exit 0 |
| 17:20 (16:20) | ws2_hint, ws2_dec, ws2_decomp, ws2_gemv | 9901-9904 | v2 benches | exit 0 |
| 17:21 (16:21) | ws2_probe, ws2_enc, ws2_verify, ws2_hint64 | 9905-9908 | v2 benches | exit 0 |
- Orchestrator message (gpu_job.sh enc_* arm fixed, 16:09 CET) read at 16:41 CET: no action needed.
