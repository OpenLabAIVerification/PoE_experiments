<!-- version of 2026-12-07T15:34:31Z (UTC); later edits not included -->
# enc_tbk64 notes (phase 2, step 1: TBK-64 butterfly keystream)

Builder subagent's record. Contract: `PHASE2_CONTRACT.md` (enc_tbk64 item); card and referee:
`phase1/CARDS_AND_VERDICTS.md` (TBK-64, "Referee: SURVIVES", sparse challenges only); ranking `phase1/SYNTHESIS_RANKING.md`
section 3. Times CET (UTC+1) with UTC in brackets.

## Before building: has TBK-64 already failed on the drawing board?
the author asked (relayed by the workflow): "Have some encoding schemes already failed on the drawing board? If yes, no need
to build them." Checked phase 1 first: TBK-64 is not among the killed designs (CBK, KV-CBK, BF+S64, TC-SPN, IF
keystream, IF-Sloth as written, block-CFB, token-chained KV were killed). Its referee verdict is SURVIVES (sparse
only; bulk unprotected by a general argument), and the contract's decision "an encoding only has to make one kind of
memory challenge hard" makes it rank 1 for the sparse multi-round lane chain. So it is built. Nothing killed is built
here (no CBK variant, no Philox-2 TBK).

## What is built (files)
- `enc_tbk64_ref.py`: numpy CPU reference, bit-exact. Philox4x32-R (checked against the three Random123 KAT vectors
  for philox4x32-10), leaves, SASH's ALT1 mix (bfly.cuh MIX 7), feed-forward from stage L-4, encode/decode, the tiled
  weight layout, cone accounting, a self-test (round trip on random / all-zero / all-0xFF plaintext, determinism,
  key and block-id separation, one-leaf diffusion to all 4,096 output units, tiled layout round trip).
  Cross-check (CPU, `python -I`, scratch script, not part of the module): at L = 11 / Philox-2 / SASH counter and key,
  `pad()` equals SASH's own `bfly_ref.superchunk_ks` for 3 (block, seed) pairs (PASS).
- `enc_tbk64_kernels.cuh`: the kernels (pad only, bulk decode/restore/null, decode-ahead to row-major scratch, bulk
  read, fused block-FP8 GEMV with mma.sync e4m3, cheater cone kernels). Device API for the integration step:
  `tbk::cone_probe<L, XB>(s, q, key, bufA, bufB, t)` (one probe's 128-B pad chunk by a CTA of 2^(L-4) threads; bufA
  2^(L-1) uint4, bufB 2^(L-2) uint4 of shared memory), kernels `tbk::k_cone_many` (many independent probes) and
  `tbk::k_cone_chain` (dependent chain on one CTA).
- `enc_tbk64_sash_bfly.cuh`: SASH's `bfly.cuh` verbatim (verification-arena 9dfbc91, sha256 867b8544a4c26582...), with
  a 3-line provenance header; used for the L = 11 baseline with their own device code.
- `enc_tbk64.py`: build (torch load_inline, build dir `build/enc_tbk64/<tag>`), `check` (bring-up), `bench`.

## TBK-64 as built (construction)
- Unit 16 B, block 2^12 units = 64 KiB, block id s = matrix ordinal << 40 | block index (injective), key (k0, k1)
  64 bit. Leaf = Philox4x32-10(ctr = (s.lo, s.hi, u, 0x54424B36), key = (k0, k1)) (referee correction: 10 rounds,
  not SASH's 2). 12 stages of SASH's ALT1 mix with SASH's stage constants (h32 hashes, valid for any l), pad =
  x^12 + x^8, stored = plaintext XOR pad.
- Weight layout: block = 256 rows x 256 columns of W[N, K] (card: 128 x 512; see deviations), stored tiled (block b =
  rb * K/256 + kb at 64 KiB * b, unit u at 16 u). Unit u: tig = u & 3, g = (u >> 2) & 7, w = (u >> 5) & 7,
  hr = (u >> 8) & 3, kw = u >> 10; row 32 w + 8 hr + g, columns 64 kw + 16 tig .. + 15. With 256 threads and SASH's
  3-round register schedule (RB = 4), the last round leaves thread t with units t + 256 i, i = hr + 4 kw, i.e. exactly
  the A fragments of its mma.sync m16n8k32 e4m3 tiles (rows g / g + 8 of two 16-row tiles, 8 bytes per k-step) under
  a fixed permutation of K inside each 64-column window, which the activation tile follows. Decoded weights go
  XOR -> registers -> mma, never to shared memory or HBM.
- A 128-B chunk of stored memory (a lane-chain probe) is units 8q .. 8q+7 (bits 0..2 of u), so a probe's dependency
  cone is SASH's full cone: 4,096 leaves + 10,232 pair mixes (enc_tbk64_ref.cone_counts).
- GEMV: one persistent CTA (256 threads) per SM, stream-K over blocks in (row strip, K block) order; cp.async double
  buffer of the next block's stored bytes and activation tile while this block's pad is generated; per 128 x 128 tile
  promotion with weight scale x activation scale (1 x 128); split-K partials by FP32 atomics (output zeroed by the
  launcher, inside the timed region, for both plain and fused). Plain = the same kernel without the pad (identical
  smem, occupancy and schedule).

## Log
- 16:07 (15:07) start; read contract, phase-1 brief, phase-1b brief, synthesis, ranking, TBK-64 card + referee, gpu.sh,
  gpu_job.sh, cr_chain (build, ledger, timer, power), SASH bfly_ref.py / bfly.cuh, block-FP8 GEMM results.
- 16:15 (15:15) found that gpu_job.sh's pass-2 hash check had no enc_* arm (every enc_* bring-up would stop with
  "source changed after submission"); verified offline by replaying the snippet; told the main session once. The
  orchestrator's message (15:09 UTC stamp) says it is fixed; gpu_job.sh now has `enc_*) mdir=encodings;;`. Decision:
  proceed.
- 16:20-16:35 (15:20-15:35) reference (self-test PASS incl. Philox KAT; SASH cross-check PASS), kernels, harness;
  offline compile (nvcc 13.4, sm_90a, no GPU) for registers: padonly TBK 218 regs / 0 spill, GEMV NT1 126 (plain) /
  167 (fused) regs, GEMV NT8 255 regs with 164 / 200 B spill (both plain and fused), cone 152 regs (lv0) / 78 (lv1).
  Extension built offline (CUDA_VISIBLE_DEVICES="").

## gpu.sh jobs
(label, purpose, result)

## Deviations from the contract / card

## Open problems
