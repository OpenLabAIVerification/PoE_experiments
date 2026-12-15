<!-- version of 2026-12-07T16:02:38Z (UTC); later edits not included -->
# enc_chain notes: any-byte lane chain and cheater-slack harness (phase 2, step 0)

Builder: enc_chain (workflow subagent), 2026-12-07 16:16-17:10 CET (15:16-16:10 UTC). Contract: `PHASE2_CONTRACT.md`
(enc_chain bullet); background: `PHASE1_BRIEF.md`, `phase1/SYNTHESIS_REPORT.md`, `phase1/SYNTHESIS_RANKING.md`
(open questions 8 and 9), `phase1/CARDS_AND_VERDICTS.md` (lane-chain co-design card and referee; TBK-64 card).
Every number below is **measured** unless marked estimate. Final data: source v5 (module sha256 prefix in every row),
jobs 9865-9868. Times CET (UTC + 1).

## Scope check against the author's question ("Have some encoding schemes already failed on the drawing board?")
Yes. Phase 1 killed CBK, KV-CBK, BF+S64, TC-SPN, the IF keystream, IF-Sloth as written, block-CFB and token-chained
KV, and rejected the lane-chain co-design *as a design*. None of them is built here. enc_chain is not an encoding. It
is the shared step-0 instrument: the challenge every sparse design pairs with, and the cheater model every design's s*
depends on. From the rejected co-design card it keeps only the rules the referee kept: an op that accepts any byte,
one-unit probes, extra probes only on top of a uniform base.

## Headline results (details and spreads in "Results")
1. **Any-byte op, honest time, S = 600, 4224 lanes (medians of 15, uniform-byte 48,000 MiB table):**

   | op | B = 8 main | B = 8 challenge | B = 16 main | B = 16 challenge |
   |---|---|---|---|---|
   | u8 | 1.0170x | 1.0458x | 1.0124x | 1.0282x |
   | u044 | 1.0200x | 1.0490x | 1.0148x | 1.0303x |

   Both are x the read-only chain, and the challenge includes the response hash. The phase-1 pass bar (<= 1.05x, bit-exact on a second
   H100) is met: 96/96 challenges were bit-identical on a second GPU. The E4M3 op of mode 15 reproduces job 9121:
   1.0156x / 1.0452x (B = 8), 1.0124x / 1.0275x (B = 16).
2. **The u8 op is exact** (contradicts phase 1). 0 of 921,600 traced outputs differ from the exact sum. With bytes
   as integers and keys i/1024, every product and every sum is exactly representable in FP32, so the HMMA rounding
   that phase 1 (co-design card, risk 1) and request 7 relied on disappears. Mode 18 `u044` maps each byte to a finite
   unsigned 0-4-4 float in FP16 and keeps the rounding: 99.3% of outputs differ from the exact sum and 79.6% from it
   rounded once (E4M3 op: 96.9% / 78.4%). It costs +0.3% over u8. Mode 17 `f143` (a sign-1-4-3 map) also keeps the
   rounding but costs 1.072x at B = 8.
3. **Idle integer share phi** (phase 1: 0.6, static SASS):
   - B = 8: phi(+2%) = 0.007-0.010. The chain has essentially no free integer capacity: about 7 added issued
     instructions per thread per round cost +6%, and at saturation the added work runs at its standalone rate, with
     no overlap.
   - B = 16: phi(+2%) = 0.13-0.14, phi(+5%) = 0.18-0.21.
   - Next to a GEMM stream: phi = 0.004-0.008 at both B.
4. **Catch-up knee kappa** (answer-time delta / most-stalled lane's stall; phase 1: 0.5). It is not one number:
   - one stalled lane: 0 (stalls up to 200 us vanish in the natural per-lane slack);
   - all lanes stalled mid-run: 0.63 (B = 8), 0.25 (B = 16);
   - random drops: 0.35-0.88 (B = 8), 0.01-0.78 (B = 16), rising with the stall per hit and with s;
   - next to a GEMM: 0.58-0.95, and even 1/64 of the lanes stalled gives 0.84 (B = 8).
5. **Added time against s** (synthetic stand-ins, per-probe costs are phase-1 estimates):
   - TBK-64 cone through a helper service (121k lane-ops, 0.5 us): B = 8 +23% at s = 0.1%, x2.2 at 1%; B = 16 +1.5%
     at 0.1%, +19% at 0.3%, x2.05 at 1%. Phase 1 predicted s_free ~ 0.76% and +20% at 1%. Measured: +5% at about
     0.02% (B = 8) or 0.15% (B = 16).
   - Latency-bound root with 12 / 32 us per hit: at s = 0.1%, +8.9% / +27.5% (B = 8) and +3.6% / +13.5% (B = 16).
6. **Serving load** (BF16 2048 x 5120 x 25600 GEMM stream): the honest u8 answer goes from 1002 to 1863 us (B = 8,
   p25-p75 1677-1894) and from 1882 to 2550 us (B = 16). Idle jitter: p90 - median = 4 us (B = 8) and 6 us (B = 16).

## What is built
- `enc_chain_kernels.cuh`: a trimmed copy of `challenge_reads/cr_chain_kernels.cuh`: modes 1 (read-only chain) and 15
  (nomix_ii: E4M3 -> FP16 HMMA op, TN = 8, one keyed 64-bit Horner row over the raw f32 bits, rule ii), with the same
  constants and address map. Added:
  - **mode 16 `u8`**: byte b -> FP16 value b: PRMT puts b under exponent byte 0x64 (1024 + b, exact), then one exact
    HADD2 of -1024. Per 32-bit word: 2 PRMT + 2 HADD2 instead of 2 F2FP.
  - **mode 17 `f143`**: b = s|e(4)|m(3) -> FP16 with sign s, exponent field e + 1 (always normal), mantissa m << 7;
    value (1 + m/8) 2^(e-14), in [2^-14, 3.75]. 4 instructions per byte pair.
  - **mode 18 `u044`**: b = e(4)|m(4) -> FP16 bits (b << 6) + 0x0400; value (1 + m/16) 2^(e-14), in [2^-14, 3.875].
    PRMT + IMAD per byte pair, the same count as u8. Finite and injective; the keys' signs give the products both
    signs.
  - **the cheater-slack hook** (template flags HOOK and SKIP, mode 16), see "Hook interface".
- `enc_chain.py`: commands `check` (bring-up), `bench` (`--parts a2,a,h`, `--conds idle,gemm`, `--B 8,16`), `bench
  --verify-only` (second GPU) and `compare` (CPU). It uses `challenge_reads/cr_chain.py` read-only for host helpers
  (keys, address map, fragment tables, filler, BLAKE3 reference, NVML power window); cr_chain's hash is in every row.
- `enc_chain_bench_analyze.py` (not hashed; CPU, numpy, no torch): tables, phi and kappa from the rows.
- Registers (ptxas, 32 warps/SM = 4 CTAs of 256 threads per SM, 0 B local memory in every timed kernel):

  | kernel | B = 8 | B = 16 |
  |---|---|---|
  | chain | 38 | 48 |
  | nomix_ii, u8, u044 | 50 | 64 |
  | f143 | 53 | 61 |
  | u8 + hook | 56 | 61 |

  Work loop per iteration (SASS): arx 8 IMAD + 8 SHF + 8 LOP3 + 3 loop = 27 issued, 24 work ops; imad 16 + 3; alu
  32 + 3.

## Hook interface (for the integration step)
Per probe (one 128-B block of a round): the probe is **dropped** iff the hook is on (`test`), the lane is in
[lane_lo, lane_hi), the round is in [rnd_lo, rnd_hi), and either `all` is set or **block index >= thr = nblk -
round(s nblk)**. The dropped set is the top fraction s of the table: fixed before the challenge, as a cheater's
would be, with one compare per probe. Addresses are uniform, so hits are too. Each round, **after its loads are
issued and before its bytes are used**:
1. **in-lane work**: `nh * w_hit` iterations of `ec_work(kind)` per thread, by the lane's own warp. nh is the
   round's dropped probes (one `__any_sync`, ballots only when a probe is dropped). Lane-ops per hit = 32 x w_hit x
   (24 / 16 / 32 for arx / imad / alu). This is the **self-service** cheater.
2. **background work** `w_bg` (iterations per thread per round, 16.16 fixed point, every lane): the issue-slot cost of
   a **helper service**, spread evenly over lanes and rounds (the cheater's best balance). For W lane-ops per dropped
   probe: w_bg = s x B x W / (32 x ops per iteration).
3. **stall** `stall_cyc` (SM cycles; the bench sets it from us at 1980 MHz and reports the cycles actually waited),
   once per round with a drop (concurrent requests overlap):
   - mode 0: until stall_cyc after the round's loads were issued. The address is known then, so a regeneration of
     latency D overlaps the other probes' loads.
   - mode 1: stall_cyc after all of the round's bytes arrived (strictly additive).
   The warp sleeps (`nanosleep(20)` + clock loop, bounded, error flag 8 on overrun).
4. **skipload** (template SKIP, its own kernel): dropped probes are not loaded and their bytes come from the
   regeneration (here: zeros). The response then changes and is checked by a host replay that zeroes the dropped
   blocks. Without skip the bytes are the stored ones, and the lane records must equal the honest kernel's bit for
   bit, which the bench checks at every timed launch.

Statistics per lane: dropped probes, rounds with drops, cycles waited, work iterations. The host checks the first two
against its own count from a full address trace; the last is computed from them and the parameters.

**Plugging in a design.**
- From measured costs: `Hook(s=..., stall_us=D, stall_mode=0, w_hit=... or w_bg=..., kind=...)`.
- With a real regeneration kernel: replace the zero bytes of the SKIP path in `cc_issue`, and the `ec_work` call,
  with a device function `uint4 regen(u64 idx, u32 sub, ...)` that returns the thread's 16 bytes of block idx (8
  threads per block).
  - A correct regeneration reproduces the stored bytes, so the response must equal the honest response. The existing
    bit-equality check is then the correctness test, with no new replay code.
  - A design whose cheap-to-drop blocks are not uniform should replace the `idx >= thr` rule.
- Compare against the harness base, the same kernel with the drop test on and nothing dropped.
  - B = 16: +0.4% over the honest u8 kernel.
  - B = 8: +5.8% (+5.0% with the test off). That is the ~8-10 bookkeeping instructions per round, which at B = 8 cost
    about 0.6% each (see phi).

## Results (final: v5 source; jobs 9865 part A, 9866 verify-only, 9867 harness B = 8, 9868 harness B = 16)
Rows: `results/enc_chain_986[5-8].jsonl`. Tables: `results/enc_chain_v5_analysis.txt` (from
`enc_chain_bench_analyze.py 9865 9867 9868`). Summary: `results/enc_chain_9865_9867_9868_summary.json`.

### A. Honest time (S = 600, 4224 lanes, 32 w/SM, 48,000 MiB, a fresh nonce per launch, L2 flushed before each)
Main = main kernel (CUDA events); challenge = main + response hash (keyed BLAKE3 over the 16-B lane records).
Medians of 15 launches (min-max of main). Power is from 1.5 s of back-to-back launches.

Uniform bytes (job 9865):

| B | op | main us (min-max) | main / chain | challenge us | challenge / chain | power, SM clock |
|---|---|---|---|---|---|---|
| 8 | chain | 986.4 (980.6-993.8) | 1 | 989.3 | 1.0029 | 721 W, 1980 MHz (cap 37%) |
| 8 | u8 | 1003.2 (997.5-1012.8) | 1.0170 | 1031.6 | 1.0458 | 692 W, 1830 MHz (cap 100%) |
| 8 | u044 | 1006.1 (1001.2-1013.0) | 1.0200 | 1034.8 | 1.0490 | 692 W, 1875 MHz (cap 100%) |
| 8 | f143 | 1028.7 (1023.8-1031.2) | 1.0429 | 1057.7 | 1.0722 | 670 W, 1905 MHz |
| 8 | u8 + hook off | 1053.5 | 1.0680 | 1082.3 | 1.0972 | |
| 8 | u8 + hook, test on, s = 0 | 1061.3 | 1.0759 | 1089.5 | 1.1045 | |
| 16 | chain | 1858.5 (1855.5-1868.4) | 1 | 1861.5 | 1.0016 | 696 W, 1980 MHz (cap 0%) |
| 16 | u8 | 1881.6 (1873.5-1892.7) | 1.0124 | 1910.9 | 1.0282 | 694 W, 1800 MHz (cap 100%) |
| 16 | u044 | 1886.1 (1877.4-1892.1) | 1.0148 | 1914.7 | 1.0303 | 686 W, 1830 MHz |
| 16 | f143 | 1901.8 (1894.4-1913.0) | 1.0233 | 1930.6 | 1.0388 | 694 W, 1800 MHz |
| 16 | u8 + hook off / test on | 1889.1 / 1890.0 | 1.0165 / 1.0170 | 1917.3 / 1918.8 | | |

Finite-E4M3 table (job 9865, part a2), main / challenge x chain:

| B | nomix_ii (E4M3 op) | u8 | u044 | f143 |
|---|---|---|---|---|
| 8 | 1.0156 / 1.0452 | 1.0157 / 1.0448 | 1.0211 / 1.0505 | 1.0430 / 1.0718 |
| 16 | 1.0124 / 1.0275 | 1.0132 / 1.0283 | 1.0166 / 1.0319 | 1.0241 / 1.0397 |

On the same table the u8 op costs the same as the E4M3 op (+0.0-0.1%). The phase-1 estimate was +1-2%.

Exact-sum shares, 12 traced lanes x 600 rounds = 921,600 outputs per point; "exact" = differs from the exact sum,
"RNE" = differs from the exact sum rounded once to f32:

| op | B = 8 exact | B = 8 RNE | B = 16 exact | B = 16 RNE |
|---|---|---|---|---|
| u8 | 0% | 0% | 0% | 0% |
| u044 | 99.3% | 79.6% | 99.8% | 91.1% |
| f143 | 98.5% | 79.2% | 99.6% | 91.0% |
| nomix_ii (E4M3) | 96.9% | 78.4% | 99.2% | 90.5% |

All outputs pass the float64 check (|y32 - y64| <= 2^-14 sum|a k|; worst 4.0e-7).

Second GPU: `compare 9865 vs 9866` (GPU 1e01ce17 vs 22afdccc): **96/96 challenges bit-identical** (u8, f143, u044;
B = 8, 16; the verification nonce and 15 timed nonces each): lane outputs, lane records and responses, and every
response equals the host BLAKE3 of the records. Same result for v3 (9830 vs 9832, GPU 4fbb9af4 vs 15277ee0). File:
`results/enc_chain_9865_9866_compare.json`.

### B. Integer rate of the work mixes alone (528 x 256 threads, 1980 MHz)
| mix | work lane-ops/s | issued/s | per SM per clock |
|---|---|---|---|
| arx | 23.2 T | 26.1 T | 88.7 work ops, 99.8 issued |
| imad | 15.7 T | 18.7 T | 60.1 IMAD (the 64/clk FMA pipe) |
| alu | 16.2 T | 17.7 T | 61.9 SHF + LOP3 (the 64/clk ALU pipe) |

### C. Idle integer share (background work in every lane and round; delta = median of 10 paired variant - base)
Delta of the answer time against w_bg (arx iterations per thread per round; 1 iteration = 27 issued instructions):

| condition | w = 0.25 | 0.5 | 1 | 2 | 4 | 8 | 16 | 64 |
|---|---|---|---|---|---|---|---|---|
| idle, B = 8 (T_base 1065 us) | +6.0% | +11.1% | +20.8% | +29.6% | +46.9% | +80.9% | +151.6% | +604% |
| idle, B = 16 (T_base 1890 us) | +0.3% | +0.2% | +1.0% | +1.2% | +4.6% | +21.8% | +60.7% | +296.9% |
| GEMM, B = 8 (T_base 2099 us) | +4.6% | +8.0% | +14.4% | +18.7% | +29.8% | +52.7% | +96.2% | |
| GEMM, B = 16 (T_base 2666 us) | +3.2% | +4.4% | +8.5% | +12.0% | +19.8% | +36.7% | +72.0% | +28x% |

phi = W_free / (R_mix x T_base), where W_free is the background work absorbed within +1 / +2 / +5% (linear
interpolation) and R_mix the standalone rate:

| | arx | imad | alu |
|---|---|---|---|
| idle B = 8, phi(+2%) | 0.007 | 0.007 | 0.010 |
| idle B = 16, phi(+1 / +2 / +5%) | 0.04 / 0.14 / 0.18 | 0.08 / 0.14 / 0.21 | 0.09 / 0.13 / 0.19 |
| idle B = 16, line fit | 0.16 | 0.20 | 0.17 |
| GEMM, phi(+2%) at B = 8 and 16 | 0.004-0.005 | 0.004-0.005 | 0.007-0.008 |

Above saturation, the added work runs at 20.7-21.0 T lane-ops/s (arx; 23.2 alone), i.e. it simply adds to the
answer time. Reading: at B = 8 the chain's round is short (1.7 us) and its critical path is compute. Any added
instruction delays the address chain of every warp on the SM through issue contention, so the free share is ~0. At
B = 16 (3.1 us per round) about 15% of the GPU's integer rate is free. Phase 1's 0.6 counted idle issue slots from
static SASS, not this contention.

### D. Catch-up knee (stalls only; kappa = delta / stall waited by the most-stalled lane)
Deterministic: 30 rounds x 2 us = 60 us, or 100 rounds = 200 us, per stalled lane, on a contiguous lane subset;
mode 1 unless noted:

| lanes stalled (mid-run, 60 us) | idle B = 8 | idle B = 16 | GEMM B = 8 | GEMM B = 16 |
|---|---|---|---|---|
| 1 lane (also 200 us, early, late) | 0.00 | 0.00 (0.05 at 200 us) | 0.00 | 0.03 (late 0.22) |
| 1/64 | 0.03 | 0.00 | 0.84 | 0.24 |
| 1/8 | 0.41 | 0.04 | 0.64 | 0.46 |
| 1/2 | 0.46 | -0.07 | 0.94 | 0.49 |
| all | 0.63 | 0.25 | 0.95 | 0.44 |
| all, early / late | 0.83 / 1.32 | 0.39 / 1.14 | 0.81 / 1.48 | 0.59 / 1.31 |
| all, 200 us mid | 0.75 | 0.30 | 0.73 | 0.49 |

Stall mode 0 (stall from issue, overlapping the round's loads) gives lower kappa when all lanes stall (B = 8 all
mid: 0.47 vs 0.63; B = 16: -0.07 vs 0.25, v4 rows).

Random drops (stall mode 0, stall only; max-lane hits 5 / 15-24 / 76-137 at s = 1e-4 / 1e-3 / 1e-2):

| D per hit | s | idle B = 8 | idle B = 16 | GEMM B = 8 | GEMM B = 16 |
|---|---|---|---|---|---|
| 8 us | 1e-4 | 0.35 (+11 us) | 0.01 (+0 us) | 0.58 | 0.38 |
| 8 us | 1e-3 | 0.49 (+56 us) | 0.19 (+34 us) | 0.65 | 0.52 |
| 8 us | 1e-2 | 0.69 (+395 us) | 0.30 (+297 us) | 0.76 | 0.71 |
| 32 us | 1e-4 | 0.51 (+81 us) | 0.29 (+56 us) | 0.78 | 0.72 |
| 32 us | 1e-3 | 0.63 (+301 us) | 0.36 (+263 us) | 0.72 | 0.62 |
| 32 us | 1e-2 | 0.88 (+2046 us) | 0.78 (+3039 us) | 0.88 | 0.81 |

Reading:
- A stall in a few lanes is absorbed: lanes finish at different times, so most have slack.
- A stall spread over many lanes shows up at 0.3-0.9 of its length. The fraction is higher at B = 8, higher for
  larger total stall, and higher next to a GEMM, where the GEMM retakes the SMs that finished lanes free.
- The phase-1 single knee of 0.5 is inside this range, but the relevant kappa depends on (s, D, B, load). Use this
  table.

### E. Added time against s, design stand-ins (per-probe costs are phase-1 estimates; times measured)
Answer time / base:

| s | self-service 131k lane-ops (B = 8 / 16) | helper, TBK cone 121k lane-ops + 0.5 us (B = 8 / 16) | root, D = 12 us (B = 8 / 16) | root, D = 32 us (B = 8 / 16) |
|---|---|---|---|---|
| 1e-5 | | | 1.005 / 1.003 | 1.030 / 1.010 |
| 1e-4 | 1.025 / 1.002 | | 1.018 / 1.007 | 1.078 / 1.030 |
| 3e-4 | 1.052 / 1.011 | | | |
| 1e-3 | 1.162 / 1.041 | 1.229 / 1.015 | 1.089 / 1.036 | 1.275 / 1.135 |
| 3e-3 | 1.457 / 1.291 | 1.448 / 1.193 | | |
| 1e-2 | 2.37 / 2.29 | 2.22 / 2.05 | | |
| 3e-2 | 4.95 / 5.09 | 4.45 / 4.55 | | |
| 1e-1 | | 12.3 / 13.0 | | |

Next to a GEMM (B = 8 / 16):
- helper at s = 1e-3: x1.150 / 1.164; at 1e-2: x1.78 / 2.14;
- root D = 32 us at s = 1e-3: x1.224 / 1.226.

Skipload (dropped probes not read, no other cost):
- B = 16, s = 0.1: -119 us (x0.937);
- B = 8, s = 0.1: x1.037, because the SKIP kernel's branch around each load costs more at B = 8 than 10% fewer
  bytes saves.

A simple additive model fits these rows to about 30% (an estimate for the integration step, not a bound):
delta = kappa(s, D) x max-lane stall + max(0, W_total / R_mix - phi x R_mix x T_base). Example, helper at B = 16,
s = 3e-3: 14.7 G lane-ops / 21.0 T = 700 us, minus phi 0.14 x 21 T x 1.89 ms (265 us), gives 435 us; measured
365 us.

### F. Serving load (absolute slack)
Honest u8 challenge, main kernel, 30 launches:

| condition | B = 8 median (p25-p75; min-max) | B = 16 median (p25-p75; min-max) |
|---|---|---|
| idle | 1002.3 us (1000.3-1003.5; 995.5-1010.5); p90 1006.3 | 1881.8 us (1877.4-1885.3; 1864.5-1898.0); p90 1888.1 |
| next to the GEMM stream | 1863.3 us (1676.5-1894.4; 1654.8-1904.4) | 2549.8 us (2493.2-2595.1; 2486.0-2627.8) |

The GEMM stream is BF16 2048 x 5120 x 25600, 0.67-0.69 ms each (775-805 TFLOP/s alone), on a low-priority stream; the
chain is on the highest-priority stream. The GEMM was still running at the chain's end in 30/30 launches. The chain
needs the whole register file, so it cannot share an SM with a GEMM CTA: its answer includes waiting for SMs.

## gpu.sh jobs (label, job, GPU, purpose, exit; all from rotation/, all verified)
- `encchain_check` 9793 (4fbb9af4), 16:28 CET: bring-up v1, sanitizer clean + full pass (92 configurations). Exit 0.
- `encchain_a` 9795, `encchain_av` 9796, `encchain_h8` 9797, `encchain_h16` 9798, 16:30 CET: v1 measurements.
  Exit 0. Harness rows superseded (the v1 hook cost +23% at B = 8 with nothing dropped).
- `encchain_check2` 9806 (15277ee0), 16:36 CET: v2 bring-up. Sanitizer 0 errors, but my own check refused the B = 16
  hook kernel's 8 B of spill (0 local bytes required). **Exit 9**, nothing at full speed, no fault.
- `encchain_check3` 9813 (50b1db84), 16:38 CET: v2 bring-up (adds f143). Exit 0.
- `encchain_a2` 9815, `encchain_av2` 9816, `encchain_h8b` 9817, `encchain_h16b` 9818, 16:40 CET: v2 measurements.
  Exit 0. Harness superseded (null hook +14% at B = 8).
- `encchain_check4` 9824 (4fbb9af4), 16:43 CET: v3 bring-up (hook gated by activity; adds u044). Exit 0.
- `encchain_a3` 9830, `encchain_av3` 9832, `encchain_h8c` 9833, `encchain_h16c` 9834, 16:45 CET: v3 measurements.
  Exit 0. Harness superseded (the keyed-hash drop test cost +27% in every random-drop variant, not in its base).
- `encchain_check5` 9852 (4fbb9af4), 16:51 CET: v4 bring-up (top-s index drop rule, test on in the base). Exit 0.
- `encchain_a4` 9855, `encchain_av4` 9856, `encchain_h8d` 9857, `encchain_h16d` 9858, 16:53 CET: v4 measurements.
  Exit 0. Valid; v5 differs only in where the B = 8 hook code sits.
- `encchain_check6` 9861 (4fbb9af4), 16:56 CET: v5 bring-up (B = 8 work and stall out of line). 136 configurations,
  429,216 addresses, fp error max 3.81e-7. Exit 0.
- **Final**: `encchain_a5` 9865 (1e01ce17, parts a2 and a), `encchain_av5` 9866 (22afdccc, verify-only),
  `encchain_h8e` 9867 (15277ee0, harness B = 8), `encchain_h16e` 9868 (5874fc48, harness B = 16), 16:58 CET. Exit 0.
Logs: `results/enc_chain_check*.txt`, `results/enc_chain_job_*.txt` (final), `results/enc_chain_v{1,2,3,4}_job_*.txt`;
gpu.sh logs in `hidden_kernels/logs/encchain_*`. No fault, no Xid, GPU_FAULT_STOP never set.

## Deviations from the contract
- **Two byte maps added (modes 17 f143 and 18 u044).** The contract allows "u8 operands or a byte mapping". I added
  the maps because the u8 op turned out exact (headline 2). The harness itself uses the u8 op; u044's op costs the
  same.
- **Drop set**: the top fraction s of block indices (v4+), not a keyed hash (v1-v3). Addresses are uniform, so hits
  are uniform. One compare per probe is the cheapest membership test a cheater could use; the keyed hash cost +27%
  at B = 8.
- **The harness base is the instrumented kernel** (drop test on, nothing dropped): +5.8% (B = 8) / +0.4% (B = 16)
  over honest u8. All harness deltas are against it.
- **Helper service as background work.** It is modeled as perfectly balanced background work plus a fixed stall, not
  as a real queue of requests served by helper CTAs. That is the cheater's best case for throughput; queueing
  latency is not modeled.
- **Co-running GEMM**: one shape and dtype (BF16 2048 x 5120 x 25600, cuBLAS). The chain and the GEMM cannot
  co-reside on an SM (the chain uses all 64K registers), so "next to" means competing for SMs under stream priority.
- **Readings written down before measuring**: knee = delta / max-lane stall actually waited; idle share = absorbed
  work within +1/2/5% over (standalone rate x answer time).
- **Not written**: `rotation/results-log.md` (CLAUDE.md asks for it, but the contract allows writes under encodings/
  only). Left to the orchestrator.

## Messages from the orchestrator
- Printed after job 9793 (written 15:09 UTC / 16:09 CET): gpu_job.sh has the enc_* arm, no action needed. Decision:
  none needed. My ~16:20 CET message to the main session about the same bug was redundant: the file I read at
  ~16:20 CET still showed the 12-04 version (likely a stale network-FS view), while the fix is dated 15:08:58 UTC.

## Open problems
- **Which op for the challenge (the author):**
  - u8: exact sums, so an ASIC or CPU computes the response exactly;
  - u044: FP rounding kept, +0.3% (B = 8: 1.049x challenge, at the edge of 1.05);
  - E4M3 (mode 15): not valid for encoded bytes.
- **B = 8 has no integer slack** (phi ~ 0). Good for the defender: every cheater instruction per probe shows up. But
  the challenge itself sits at 1.046-1.049x, and any added challenge work (hashing, mixers) costs about 0.6% per
  instruction per round. B = 16 has ~15% slack.
- **The B = 8 harness base is 5.8% slower than honest.** Integration rows at B = 8 must be read against the base. A
  real regeneration kernel adds its own bookkeeping, so the effect is realistic for a cheater, but it is not zero.
- **Skipload at B = 8** mixes the bytes saved with the SKIP kernel's structure. Only B = 16 isolates the bytes (-6.3%
  at s = 10%). A SKIP base kernel with s = 0 was not run.
- **Not built**: a real helper-CTA cone service (queues, bounded waits), real regeneration kernels (those are the
  other modules'), a decode-GEMV or FP8 GEMM co-runner, and the second-GPU check of harness variants (they are
  checked by bit-equality with the honest kernel or by host replay).
- The kappa table is for contiguous lane subsets. Lanes spread over SMs might differ (not measured).

## Log
- 16:16 CET: read the contract, phase-1 brief, synthesis, ranking, TBK-64 and co-design cards, cr_chain notes,
  kernels and driver, gpu.sh, gpu_job.sh.
- ~16:20 CET: gpu_job.sh appeared to lack the `enc_*` arm; messaged the main session (see Messages: already fixed).
- 16:27 CET: kernels and driver written; CPU-only checks: drop rates, replay16 (mode 15) equal to
  cr_chain.replay_top on a CPU table, parameter limits. SASS: hook loops between the round's LDGs and its first use.
- 16:30 CET: v1 measured. Found: u8 exact (0/921,600); null hook +23% at B = 8.
- 16:36-16:45 CET: v2 (drop test after the loads; f143; no spills), then v3 (every hook part gated on activity;
  u044). Found: B = 8 has no idle integer capacity; the keyed-hash drop test costs +27%.
- 16:51-16:53 CET: v4 (top-s drop rule, one `any` vote, test on in the base): clean deltas.
- 16:56-16:58 CET: v5 (B = 8 slow path out of line: null-hook overhead +6.0% -> +5.0%); final data, jobs 9865-9868.
- 17:00-17:10 CET: compare (96/96 bit-identical), analysis, notes.
