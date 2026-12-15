<!-- version of 2026-12-07T16:20:22Z (UTC); later edits not included -->
# Independent check of enc_chain (phase 2, step 0)

Checker: workflow subagent (did not write enc_chain), 2026-12-07 17:03-17:25 CET (16:03-16:25 UTC).
Scope: the builder's report, `enc_chain.py`, `enc_chain_kernels.cuh`, `enc_chain_notes.md`, the rows of jobs 9795-9868,
plus one rerun of mine (job 9895). The module was not edited; its hash is still `6fc4c7d2…` after my work.

## Verdict: core results confirmed, with issues

**Confirmed:**
- Safety is clean.
- The host reference is right; I re-derived it independently.
- Every number I recomputed matches the rows.
- My rerun on a third H100 reproduces the harness results.

**Issues the orchestrator and the author should know about:**
1. **At B = 8 the 1.05x bar is marginal, not met with room.**
   - The same honest u8 kernel measured on 4 GPUs over 6 jobs gives a challenge ratio of 1.0457-1.0502. My rerun gave 1.0491.
   - u044 gives 1.0490-1.0525. My rerun gave **1.0525, which fails the bar**.
   - In back-to-back use (700 W cap engaged), the rows' own power windows give **u8 1.076-1.088x and u044 1.086-1.096x** the read-only chain per launch (estimate, from host wall clock).
   - The builder recorded these windows but did not report the ratios.
   - B = 16 passes in both regimes: isolated 1.026-1.030, back-to-back 1.025-1.029.
2. **The GPU op outputs are checked against the host only within tolerance (2^-14 Σ|a·k|), not bit for bit.**
   - For u8 the host can compute them exactly. The rows record 0 mismatches against the exact sum, but the check never fails on a mismatch.
   - Bit-exactness of the op outputs rests on the second-GPU comparison (96/96 identical).
3. **Interpretation caveats in the harness. They do not change its direction (the defender is better off than phase 1 estimated).**
   - **B = 8 φ:** the +6% at w_bg = 0.25 comes mostly from the injection's own per-round overhead, not from about 7 instructions.
   - **Unexplained:** κ above 1 for late stalls is unexplained.
   - **Noise:** the knee values next to a GEMM are within noise.
   - **Helper warps:** at B = 8 the register file is not full, so helper warps could co-reside. The notes say it is full; that holds only at B = 16.

## 1. Safety
- **Out-of-bounds analysis of every kernel: no risk found.**
  - Probe index: `idx = umulhi(mix64(.), nblk) < nblk` by construction, with a branch-free fallback and an error flag. The region is a multiple of 128 B, asserted in Python, and `make_cfg` checks `base % 128`.
  - Trace writes: below lanes·S·B, allocated only for TRACE kernels.
  - optrace: indexed through `smap`, which is set for modes 15-18.
  - Stats, `dig64` and `out`: lane < lanes.
  - BLAKE3 kernels: unchanged from cr_chain, with `v < nv` and `i < nchunks` guards and 33 KB / 32 KB of static shared memory.
  - ktab and fks: indices checked by hand; the maxima are J·128 − 1 and 127 words.
- **Host checks:**
  - `make_cfg`: sizes, and alignment of L % 16, dig % 16 and base % 128.
  - `set_hook`: all 13 parameters are range-checked, including `stall_cyc·S < 2^30` and the iteration count < 2^31.
  - `launch`: refuses a hook kernel before `set_hook`.
- **Traps and asserts:** no `__trap`, `assert` or device assert in the `.cuh` (gpu.sh would refuse them).
  - The stall loop is bounded: at most stall_cyc + 4096 passes of nanosleep(20), then error flag 8 and exit.
  - Every timed harness launch checks the error flags.
- **Bring-up ledger:** every source hash that produced timed rows has a sanitized bring-up (`"san": true`) in `hidden_kernels/results/bfp8_bringup_ledger.jsonl`:

  | hash | bring-up job | rows from jobs |
  |---|---|---|
  | cd4d6d45 | 9793 | 9795-9798 |
  | 8e0423d4 | 9813 | 9815-9818 |
  | 2ffb61d4 | 9824 | 9830-9834 |
  | 4ffa5849 | 9852 | 9855-9858 |
  | 6fc4c7d2 | 9861 | 9865-9868, 9895 |

  - Each sanitizer log shows `ERROR SUMMARY: 0 errors` and an unchanged Xid count (the node already had Xids before these jobs).
  - Hash 980e3491 (job 9806) stopped in pass 1 on the builder's own spill check. It has no ledger entry and no rows.
- **Bring-up coverage:** every mode at both B, all 8 hook variants (skipload included), the 4224-lane geometry at S = 4, the GEMM co-run, streams, NVML and the work kernel.
- **No fault anywhere:** `GPU_FAULT_STOP` was never set, and my job 9895 exited 0.

## 2. Correctness
- **Construction against the phase-1 card** (co-design card, change 2; synthesis open question 8: "Mode 15 with a u8 -> FP16 op on a uniform-byte table").
  - The kernel is a faithful copy of cr_chain mode 15: same constants, address map, keys i/1024, and one keyed Horner row over the raw f32 bits. Only the byte → FP16 conversion changes.
  - The conversions, derived by hand:
    - **u8:** PRMT under 0x64 gives 1024 + b, and `sub.rn.f16x2` with 1024 is exact.
    - **u044:** (b << 6) + 0x400 = (1 + m/16)·2^(e−14), with no carry across halves.
    - **f143:** the sign moves to bit 15 and the exponent field is e + 1 ≤ 16. That stays finite and injective.
- **Independent reference:** `enc_check_chain_ref.py`, CPU only. It is written from the kernel source and the PTX m16n8k16 A/B/C fragment layouts, without the builder's `replay16` or cr_chain's FA/FC tables.
  - It computes addresses, exact integer op sums, the fold, the lane outputs and the records.
  - Fed its op outputs to the builder's `replay16`, at B = 8 and 16, it agrees on every address, output and record:
    - mode 16 on uniform, all-0xFF and all-zero tables;
    - mode 18: same layout, 0 bit differences against one RNE rounding.
  - So the host reference implements the card's construction correctly.
- **u8 is exact (builder's claim confirmed; it contradicts phase 1).**
  - At B = 8 the claim is a bound: |Σ|·1024 ≤ 64·255·1024 < 2^24, so every sum is exact.
  - At B = 16 the worst case (128·255·1024) exceeds 2^24. Rounding then needs a partial sum of 2^14 or more. For all-0xFF bytes that is about 10σ of the key sum, so exact is the case with overwhelming probability, not by bound.
  - The phase-1 co-design card's risk 1 (HMMA rounding "holds for u8->FP16") is wrong.
  - **A nuance for the u8/u044 decision:** a CPU or ASIC can also reproduce u044's rounding once the tensor core's accumulation is modelled. Our ZK emulator does this bit-exactly. The rounding is therefore at most an emulation-cost argument, not exactness against non-GPU hardware.
- **What the GPU checks compare bit for bit:**
  - addresses (every address of 12 sampled lanes at full size, every lane at small sizes);
  - lane outputs and records, recomputed from the traced op outputs;
  - responses against the host BLAKE3;
  - timed kernel against trace kernel (all lanes);
  - harness variant records against the honest kernel's, at every timed launch;
  - part A's timed u8/f143/u044 challenges on a second GPU, 96/96. I confirmed the compare file and the equal region sums.
- **What is only tolerance-checked:** the op outputs themselves (see verdict item 2).
  - Fix (a check-side change, not mine to make): for u8, compute D from the exact integer sums and fail on `diff_exact != 0`.

## 3. Measurements

### Recomputed from the rows
Every table in the notes matches the raw per-launch timings within rounding:
- part A ratios;
- power, clock and cap fraction;
- exact-sum shares (for example u044 B = 8: 915,521 of 921,600 = 99.3%; 733,331 = 79.6%);
- work rates, φ (+1/+2/+5% interpolation), the deterministic and random κ, the E table, jitter, and the hook baseline cost of +5.0% / +5.8%.

### My rerun: job 9895
GPU 50b1db84, a third GPU; 16:15-16:16 UTC (17:15-17:16 CET). Command: `bench --parts a,h --conds idle`, i.e. part A plus the idle harness at both B. Rows are in `results/enc_chain_9895.jsonl`.

**Part A (honest time, isolated launches):**

| | builder 9865 | rerun 9895 |
|---|---|---|
| B = 8, u8, main / challenge | 1.0170 / 1.0458 | 1.0190 / **1.0491** |
| B = 8, u044, main / challenge | 1.0200 / 1.0490 | 1.0228 / **1.0525** |
| B = 16, u8, main / challenge | 1.0124 / 1.0282 | 1.0142 / 1.0296 |
| B = 16, u044, main / challenge | 1.0148 / 1.0303 | 1.0177 / 1.0334 |
| B = 8 hook baseline (null / test on) | +5.0% / +5.8% | +5.7% / +6.5% |

- The read-only chain reproduced: 985.8 against 986.4 µs (B = 8) and 1855.1 against 1858.5 µs (B = 16).
- Back-to-back power windows, measured in 9895 by the module's power-window helper:
  - B = 8: u8 1.076x (main-only estimate 1.045x, at 1905 MHz with the cap on); u044 1.086x.
  - The read-only chain ran at 1980 MHz with the cap off.

**Harness (idle) reproduced:**
- φ(+2%) at B = 8: 0.007 / 0.007 / 0.010. At B = 16: 0.136 / 0.150 / 0.125.
- κ:

  | stall pattern | builder | rerun |
  |---|---|---|
  | deterministic, mid-run, B = 8 (1/8, 1/2, all) | 0.41, 0.46, 0.63 | 0.38, 0.42, 0.62 |
  | all lanes stalled, late, B = 8 / B = 16 | 1.32 / 1.14 | 1.33 / 1.09 |
  | all lanes stalled, mid-run, B = 16 | 0.25 | 0.12 (noisy) |

  The random-drop κ values agree within about 0.1.
- Helper at s = 1e-3: 1.228 / 1.015. At 1e-2: 2.22 / 2.05.
- Root latency, D = 32 µs at 1e-3: 1.272 / 1.139.
- Skip of dropped loads at B = 16, s = 10%: x0.931.

### Methodology: fine
- Part A: warm-up, fresh nonce per launch, L2 flush, CUDA events, variants interleaved round-robin over 15 reps.
- Harness: 10 base/variant pairs, medians of paired deltas.
- NVML clock and power recorded per block, plus 1.5 s back-to-back power windows.
- Rows carry the job, GPU, torch/CUDA versions, source hash, command, UTC time and raw timings.

### Caveats
- **Clock regime.** The idle timings run at a low duty cycle (harness power median about 240 W, 1980 MHz, cap 0%). Neither part A nor the idle harness ever measures the honest ratio with the cap engaged.
  - Under the cap the op variants clock 1800-1905 MHz while the read-only chain stays at 1980 MHz. That is the source of the 1.08x at B = 8.
  - Given the "measure under load" rule, the u8/u044 ratio against the read-only chain should be timed with CUDA events at the cap.
- **φ at B = 8 is limited by the injection itself.**
  - Fitting delta against w_bg between 1 and 8 iterations gives a marginal cost at 0.92-0.99 of the standalone rate (rows 9867 and 9895). So nothing is absorbed, and the conclusion φ ≈ 0 stands.
  - The same fit has an intercept of +124-138 µs (about 12% of T_base). That is a per-round fixed cost of the call and bookkeeping path.
  - So "+6% at 0.25 iterations, about 7 instructions" mostly measures the hook's overhead. The derived "about 0.6% per instruction per round" is the high end; the marginal rate gives about 0.35% per issued instruction (estimate).
  - At B = 16 the marginal rate is 1.1-2.0x the standalone rate, i.e. real absorption.
  - For the same reason, the B = 8 low-s helper and self-service rows, and the "free up to about 0.02%" threshold (interpolated, not measured below s = 1e-3), are overhead-inflated.
- **κ above 1 for late stalls** (1.09-1.33, reproduced) means each stalled round costs about 0.3-0.7 µs more than the cycles actually waited.
  - The same unexplained per-stall overhead is presumably inside the mid and early κ values. That would make them overstate the share of the stall that is not caught up.
  - A control with a minimal stall (stall_cyc = 1 in every round) would size it.
- **The GEMM condition measures waiting for SMs.**
  - The chain cannot co-reside with cuBLAS CTAs, so its base is 1.9-2.3 ms against 1.0 ms idle, and the clock runs 1395-1950 MHz.
  - Paired-delta IQRs are as wide as the deltas: B = 8, 1/64 of lanes stalled: median +69 µs, range −149 to +258 µs. So the GEMM κ values for partial-lane stalls (0.84, 0.24, …) are not significant.
  - φ next to the GEMM divides by an inflated T_base.
- **Timing nit:** the challenge ratio includes the response hash, 28-30 µs (2.9% at B = 8). That is more than the op itself (1.7-1.9%). Response hashing is out of scope (CLAUDE.md), but it is the larger part of the B = 8 margin problem.

## 4. Attack implementations the harness does not cover
1. **Helper warps at B = 8.**
   - The u8 (50 registers) and hook (56) kernels allocate 56 registers × 1024 threads = 57,344 of 65,536. That leaves 8,192 registers and 32 warp slots free per SM.
   - So a co-resident helper service of 4-8 warps is possible at B = 8. At B = 16 it is not (64 registers, full register file).
   - The notes' "the chain uses the whole register file" is true at B = 16 and for GEMM CTAs, not for helper warps at B = 8.
   - Not measured. Because the B = 8 chain shows no absorption even in its own warps, helper warps would probably also cost time, but that is untested.
2. **Batching.** A cheater that runs regeneration work in fewer, larger chunks avoids most of the per-round fixed cost above. At B = 8 that roughly halves the low-s cost (estimate from the fit). It does not change the marginal cost.
3. **A leaner honest path.** The cheater may implement the challenge with fewer instructions than the reference kernel; only the response is specified.
   - Headroom is bounded by the read-only chain (u8 is +1.7-1.9% over it) and by the sparse-read limit (2.68 against 2.63 TB/s, about 2%). So it is a few % of the answer time.
   - "Free" thresholds stated against the instrumented base (+5.8-6.5% over honest at B = 8) should be restated against a deadline policy.
4. **B = 8 skip of dropped loads.** The SKIP kernel branches around each load and comes out slower (x1.037 at s = 10%). A cheater would use a predicated load of an L2-resident dummy block instead. The builder already treats the B = 8 skip row as inconclusive.
5. **Not covered here:** restore into idle workspace, host offload, and L2 regeneration. These are enc_tbk64's (d) and the encoding-independent floors.

## Smaller points
- **Phase-1 kill list:** the builder's answer to the author's question is accurate but incomplete. Besides the killed designs, phase 1 also dropped WS-1L-1024 and WS-2L at n = 512 / 1024 for cost, and demoted C' to a kill test (the contract says not to build it). None of these was built.
- **Bookkeeping:** `rotation/results-log.md` was not written. The contract limits writes to `encodings/`, so this is left to the orchestrator, as the builder says.
- **Timestamp:** the builder's report says it finished at 17:10 CET. The notes file was last written at 17:03 CET (16:03 UTC).

## Files
- This report: `<private-repo>/rotation/encodings/enc_check_chain.md`
- Independent CPU reference: `<private-repo>/rotation/encodings/enc_check_chain_ref.py`
  - Run with `CUDA_VISIBLE_DEVICES=""`.
  - It is not part of the enc_chain hash; I verified that the hash is unchanged.
- Rerun rows and records: `<private-repo>/rotation/encodings/results/enc_chain_9895.jsonl`, `enc_chain_9895_a.json`, `enc_chain_9895_a_records.npz`
- Rerun gpu.sh log: `<private-repo>/rotation/hidden_kernels/logs/encchain_xchk.20261207-161531-1287649.log`
- SASS used for the placement check: compiled on the CPU with nvcc and nvdisasm into the session scratchpad, not kept.
  - The B = 8 hook kernel issues the round's LDGs before the hook CALL and the first use; the hook sits in the load shadow, as the notes say.
  - The honest u8 B = 8 loop has 364 instructions per 2 rounds.
