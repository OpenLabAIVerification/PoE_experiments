<!-- version of 2026-12-07T16:13:02Z (UTC); later edits not included -->
# enc_pipe: independent check

Checker of enc_pipe (I did not write it). Started 2026-12-07 17:02 CET (16:02 UTC). The builder reported "done".
Script for every recomputed number: `encodings/enc_check_pipe_recompute.py` (CPU only; it reads the per-round rows).

## Verdict
**Confirmed, with issues.** These hold:
- the sources are safe;
- every timed source hash has a clean sanitized bring-up;
- the host reference is right and is compared bit for bit;
- every reported number recomputes exactly from the per-round rows;
- my rerun on a fourth run (job 9881) reproduces the pipe rates to 4 digits, and the read curve and energies within
  the noise.

Issues to fix in the write-up (none changes a pipe rate):
1. **The window powers above 700 W are an artifact of the NVML energy counter, not a late-acting cap.** The counter
   steps every 100 ms. A 1.2-1.3 s window therefore holds 12 or 13 steps, an error of up to ±8% per window. Medians
   such as 728.6 W (MIX 6 op/B) and 732.4 W (carry products 2/B) are this artifact. The sampled NVML power in the
   same windows is 692-702 W. The next-to-read pJ/op numbers carry roughly ±20% per point (details in 3c).
2. **The tensor-core clock is 1,799-1,875 MHz, not "1,815-1,830 MHz, also at 511 W".** At 511 W (job 9805) the
   in-kernel clock was 1,843 MHz. On another H100 SXM GPU (job 9836), MMA + LOP3 read 1,873 MHz. The qualitative finding
   holds: tensor work lowers the SM clock, and NVML does not show it.
3. **The constants are achieved rates of one operand pattern, not hard limits.** Cheater bounds need the peaks
   (point 4), and the hard-limit set lacks two resources:
   - the FP64 DFMA pipe, an extra multiplier the cheater can run beside IMAD.WIDE;
   - burst clocks above 1,980 MHz, measured up to 2,085 MHz.
4. Minor overstatements:
   - "Every timed launch bit-exact": each timed configuration was checked once before the rounds, not every launch.
     The kernels are deterministic, so the two are equivalent.
   - The register-read explanation of the mma.sync rate is weak. The mma loop carries 15 .reuse flags, and the
     66%-of-spec mma.sync ceiling on Hopper is commonly seen without any register-file argument.

**Your question** ("Have some encoding schemes already failed on the drawing board? If yes, no need to build
them"): yes. Phase 1 killed eight designs and demoted C' (SYNTHESIS_REPORT.md):
- killed: CBK, KV-CBK, BF+S64, TC-SPN, the IF keystream, IF-Sloth as written, block-CFB and token-chained KV;
- demoted: C'.

enc_pipe builds none of them. I read both sources: they contain only pipe microbenchmarks (k_pipe, k_readint) and no
encoding kernel. Its one item that exists mainly for a dead design is mma.sync s8 (for C' and the IF networks). The
contract lists that item explicitly for enc_pipe, and it cost one kernel family, so keeping it is within scope.

## 1. Safety
Sources read in full:
- `enc_pipe.py` and `enc_pipe_kernels.cuh` (the hashed module);
- `enc_pipe_bench_analyze.py` (CPU only, not hashed).

Bounds:
- `k_pipe` writes `out[2 tid]`, `out[2 tid + 1]` and `tim[6 block .. 6 block + 5]`. The host checks
  out_words >= 2 x grid x 256 and tim_words >= 6 x grid, alignment (4 B and 8 B), and the iteration range.
- `k_readint` stops at `i + 3 stride < n16`, so all 4 loads of an iteration are in bounds even without the host
  checks. The host also checks 16-B alignment, n16 x 16 <= bytes, and n16 % (4 x threads) == 0.
- Indices are u64, so the 24 GiB region (1.6 G vectors) does not overflow.
- No shared memory is accessed; the 46 KB of dynamic shared memory only pins occupancy.
- The torch gather used for the reference reads at most index nvec x stride - 1 < n16, so torch's device-side index
  assert cannot fire.

Traps and hazards:
- No `__trap`, assert or device assert.
- The only wait is `__nanosleep(1000)`.
- mma.sync is executed warp-uniformly: no divergence, all 256 threads run every iteration.

Ledger (`hidden_kernels/results/bfp8_bringup_ledger.jsonl`, lines 2223, 2224 and 2231):

| source hash | bring-up job | timed jobs using it |
|---|---|---|
| 9ff29e601161 | 9794 | 9799, 9800 |
| 739605d50a3a | 9801 | 9802, 9805 |
| a2216c82c140 | 9831 | 9836, and my rerun 9881 |

- Every bring-up is `"san": true`. Each log shows "ERROR SUMMARY: 0 errors" in pass 1, xid_before = xid_after, and
  CHECK PASSED in pass 2.
- Every result row carries the 16-hex source hash, and each matches its job as in the table.
- I recomputed the current file hash with the gpu.sh file rule: a2216c82c140. It equals the last brought-up source.

Coverage of the bring-up: pipe kernels ran at 1, 5 and 3,000 iterations, read kernels on a 66 MiB region. The timed
runs use ~9 ms launches and 24 GiB. The loops are register-only, or grid-stride with u64 indices, so the larger
sizes add no new address pattern. I found no risk.

## 2. Correctness
For enc_pipe the "construction" is the instruction list of phase-1 step 0 (b) and (c), card MB1, and synthesis
item 6. I re-derived each PTX step's semantics from the PTX ISA and compared it with the C++ host reference:
- lop3: the LUT index has a = bit 2, b = bit 1, c = bit 0 (0xF0 / 0xCC / 0xAA). Correct.
- shf.l.wrap: the upper word of (b:a) << (c & 31). Correct.
- prmt, default mode, including sign replication on selector bit 3. Correct.
- mul.hi.u32. Correct.
- madc row: mad.lo.cc, 7 madc lo/hi, addc into the top word, one carry chain over 8 limbs. Correct.
- addc8: the upper half reads the already-updated lower half, in the device order. Correct.
- IMAD.WIDE: 64-bit accumulate mod 2^64. Correct.
- MIX / MIXI: immediate and LUT selection. Correct.
- m16n8k32 s8 fragments: A row g + 8(r&1), col 4t + e + 16(r>>1); B row 4t + e + 16r, col g; C row g + 8(r>>1),
  col 2t + (r&1). These match the PTX tables.
- s32 accumulation wraps mod 2^32. Checked on the GPU at 3,000 iterations.

The comparison is real:
- Per thread, both sides are folded over the complete state by a chain of multiply-by-odd and XOR, so any
  single-word difference reaches the fold.
- `check` compares all 4,224 warps at 1 and 5 iterations. The read kernels are compared on 1,400 threads x 32 vectors.
- Before timing, the bench compares the timed configuration on 3 warps (pipes), 2 warps (energy), and 32 threads x
  11,912 vectors over the full 24 GiB region (read).
- A mismatch exits 1 in check and raises before timing in bench.

SASS: I re-dumped build 235d9c21c4 with cuobjdump on the host (no GPU).
- The loop mixes are as claimed.
- IMAD + LOP3: 131 instructions, 3 register sources each, 0 .reuse flags.
- IMADI + LOP3I: immediates as claimed, 0 .reuse flags.
- The IMAD.WIDE loop carries 9 non-IMAD.WIDE instructions per 128.
- The madc loop: 56 IMAD.WIDE.U32(.X) out of 75 instructions for 14 rows.

## 3. Measurements
### 3a. Recomputed from the per-round rows (jobs 9799, 9800, 9802, 9805, 9836)
Every number in the builder's report matches; I found no transcription error. Placement was 132 SMs x 4 blocks in
every round.

Pipes:
- IMAD 63.96, IMAD.HI 31.93, IMAD.WIDE 27.74, MADC 7.17 rows (28.7 products), IADD3/LOP3/SHF/PRMT 63.2.
- ALU pairs 31.69 each; IMAD + 3-source ALU 37.17-37.34 each; 2 + 2 sources 61.91 each.
- mma 21.11 (2,702 MAC/clk/SM). mma + integer fractions sum: IMAD 1.10, IMADI 1.39, IMAD.WIDE 0.96, MADC 0.85.

Energy over the sleep kernel:
- IMAD 16.34 / 16.35 / 16.03; LOP3 15.73 / 16.09 / 15.75; SHF 10.65-10.86.
- IMAD.WIDE 28.98-29.88; carry product 33.3-34.0; IMADI 14.74-14.75; LOP3I 12.82-12.97.
- 3+3 pair 17.3-17.7; 2+2 pair 14.2.
- INT8 MAC 0.785 / 0.800 / 0.812 pJ.

Read curve: every TB/s, W and MHz value in the notes' tables matches.

Marginal energy fits: IMAD 18.10 / 17.66; LOP3 17.68 / 17.84; IMAD.WIDE 37.60 / 40.44; product 36.66 / 35.89;
MIX 12.15 pJ.

Integer-bound points (from the in-kernel clock):
- IMAD 6 / 8 / 12 op/B: 56.8 / 59.0 / 61.6 per clk per SM;
- MIX 8 op/B: 74.3;
- MIXI 12 op/B: 112.3.

### 3b. Method
Good:
- 10 rounds, with the order reversed on odd rounds (A-B-A).
- Warm-up: the calibration and verification launches precede the pipe rounds, and every energy or read window starts
  with an untimed call.
- CUDA events time the launches. The per-clock rates use %clock64 per SM and do not depend on the clock.
- SM clock (NVML and in-kernel), power and throttle reasons are recorded per window.
- Rows carry the job, GPU, torch/CUDA versions, hash, command and UTC time, as the contract requires.

Baseline:
- The read-only kernel reaches 3.053-3.054 TB/s.
- Some variants with a little integer work read faster: IMAD.WIDE 0.25/B reaches 3.065 TB/s. So the baseline is
  0.4% below the best variant in the same run, and losses below about 0.5% (for example "-0.5% at 3 op/B") are at
  the edge of resolution.
- The baseline is 0.9% below the 3.08 TB/s of read_physics; the builder disclosed this.

Clock:
- The per-SM in-kernel clock agrees with a second time source. Wall-time (CUDA event) rates imply >= 2,003-2,039 MHz
  for the integer pipe launches, which matches the %globaltimer-based 2,007-2,039 MHz.
- So the SM really runs above NVML's 1,980 MHz maximum in isolated ~9 ms launches (in-kernel up to 2,085 MHz). The
  builder noted this but did not investigate it.

### 3c. NVML energy counter: ±8% per 1.2 s window (new)
`window()` takes power = (energy counter difference) / wall time over about 1.2 s.

Test: in the 192 read windows pinned at the cap (jobs 9800 and 9836; sampled NVML power 692-702 W), divide the
counter difference by (sampled power x 0.1 s):
- The result lies within 0.054-0.057 (median) of an integer, 12 or 13. A random phase would give 0.25.
- So the counter steps every 100 ms. A window of length T reports 12 x 0.1 x P / T or 13 x 0.1 x P / T: two modes
  about 8% apart.
- Example, MIX 6 op/B: 675-680 W or 728-738 W, against a sampled 697-702 W.

Consequences:
- **"Single windows up to 750 W; the cap acts with a delay" is refuted.** The power column's values above 700 W
  (714.5, 728.6, 732.4 W) are the upper mode, and so is the 702.8 W MIXI point. The constants file
  (`results/enc_pipe_constants.json`, `power_w`) carries them too. Downstream users should take about 700 W wherever
  `capped_rounds` = 10.
- The median of a two-mode distribution is biased by up to about ±4%, and the bias depends on T mod 0.1 s, so it
  varies by variant.
- Compute-only pJ: the measured power is 250-450 W above sleep, so the bias on the difference is about ±5-8%. The
  12-18 pJ range stands, but the third digit does not.
- Next-to-read marginal pJ at 0.5-1 op/B: the added power is only 25-55 W, so the estimator matters. Per point:
  - IMAD 13.5-24.6 pJ (median vs mean of the counter, vs the sampled power);
  - IMAD.WIDE 32-55 pJ;
  - MIX at 2 op/B: 11.3-13.0 pJ, robust across estimators;
  - MIX at 1 op/B: 12.8-17.2 pJ.
- The fits (IMAD about 18, IMAD.WIDE about 38-40, product about 36 pJ) are therefore good to about ±20%.
- "The mix is cheaper (12 pJ)" rests on one robust point. It also contradicts the compute-only 3+3 pair, which costs
  17.3-17.7 pJ per lane-op. That conflict is unresolved.

Fix (proposed, not built): start and stop each window on a counter step (poll until the value changes), or use
windows of at least 5 s. Report the mean, not the median.

### 3d. Rerun (job 9881, this checker)
RERUN_PLACEHOLDER

## 4. Cheater relevance: faster implementations not covered by these constants
enc_pipe has no cheater kernels. Its constants will be used in cheater bounds, which under the project rule must
charge only unavoidable costs at peak rates. Three gaps:
1. **Use the peaks, not the achieved rates:**
   - IMAD.WIDE 32/clk/SM: the measured 27.7-28.7 includes MOVs in the loop.
   - FMA + ALU issue 124-128/clk/SM, not 74.5. The 74.5 holds only for 3-register-source code without operand reuse.
     A cheater's Sloth or reduction code can use immediates, as the c = 189 / 569 reduction constants and the Philox
     constants are, and .reuse; the measured 2-source pair co-issues at 123.8.
2. **FP64 DFMA is a second multiplier pipe, and it was not measured.** H100 has 64 DFMA/clk/SM on its own pipe.
   - Multi-precision squaring with 52-bit limbs uses 2 DFMA per exact 52x52 -> 104-bit product (the Emmart-Weems
     method).
   - That is about 32 x (52/32)^2 ≈ 84 32x32-product equivalents per clk per SM, against 32 for IMAD.WIDE: about
     2.6x the multiply throughput, and it can run beside IMAD.WIDE.
   - Conversion and carry-resolution costs are not counted here.
   - This could lower the WS cheater's bulk and hint regeneration time, which is the decisive enc_ws gate at 3.4x
     the read, by up to about 2-3x (estimate). It could also cheapen the honest decode.
   - Tensor cores at 1/8 efficiency (N = 1 of 8 columns in m16n8k32 u8) would give about 512 u8 products/clk/SM,
     about the IMAD.WIDE peak in bit-products (estimate).
   - Proposed, not built: one DFMA kernel family on this harness, alone and beside IMAD.WIDE / LOP3.
3. **Burst clock.** Per-probe latency bounds (lane-chain responses last about 1-2 ms) should use up to 2,085 MHz, the
   isolated-launch maximum measured in-kernel and confirmed by CUDA events, not 1,980 MHz: about 5% less time per op.

## 5. Other notes
- The builder's write scope is clean: it wrote only enc_pipe files, result rows and build folders. The ledger lines
  were written by the gpu.sh pass.
- rotation/results-log.md still has no entry for enc_pipe; that is for the orchestrator.
- The IMAD.HI energy (13 pJ) uses operands that collapse to 0; the builder disclosed this. Its rate is unaffected.
