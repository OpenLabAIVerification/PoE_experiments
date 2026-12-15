# Incompressible encodings: phase 1 synthesis (theory only)

7 Dec 2026.

- **Inputs:** 12 idea cards from 4 angles (locality, algorithmic, tensor cores, sequential/co-design), one independent referee per angle, and a cross-check written for this synthesis (CPU only).
- **Labels:** every number is an estimate unless it says *measured* or *bound*.
- **Metric:** GM is the geometric mean of the honest wall-clock multiplier over decode at batch 1 and 64 and prefill at 2k and 16k tokens.

## Bottom line
- 4 of 12 designs survive.
- **Wide Sloth on each 128-B row (WS) is the only family that passes both asymmetry gates at a modest honest cost.**
  - One layer at n = 256 bits: GM 1.01-1.21x (estimate).
  - One layer at n = 512 bits: GM 1.01-1.28x (estimate).
- **The SASH-type keystream (TBK-64) is cheaper but can never pass the bulk gate.** It costs GM 1.04-1.18x (estimate). Its bulk failure follows from a general argument, not from a missing fix.
- **Two unmeasured H100 constants decide most of the ranking:**
  - the rate of 32-bit multiply-with-carry (madc / IMAD.WIDE);
  - the energy per integer op.
  
  Every decoder here is integer-heavy, and the FP8 read alone already draws 624 W of the 700 W cap (measured).

## What survived refutation
| Design | Verdict | Main reason |
|---|---|---|
| WS-1L: one Sloth layer per row (n = 512 carded; n = 256 costed here) | survives | Passes the sparse and bulk gates even against the best partial-storage attack found |
| WS-2L-256: two layers with an ARX permutation | survives | Largest margins; decode 1.4-1.8x |
| TBK-64: SASH butterfly, 64 KiB blocks, decode fused into the GEMV | survives, sparse only | Store-nothing cheater pays 64-74x per probe; bulk regeneration is 1.6-1.9x *faster* than the read |
| C': tensor-core diffusion around 64-bit Sloth | demoted here | The hint attack that killed BF+S64 applies unchanged: bulk 1.6-2.7x the read for a 47% saving, below the gate |
| CBK, KV-CBK (cluster blocks) | killed | Restore into idle workspace; registers and shared memory infeasible at batch 64; weak KV tail |
| BF+S64 | killed | 64-bit Sloth recovered from a 34-bit hint |
| TC-SPN, IF keystream | killed | Power floor h >= 1.94x; regeneration faster than the read |
| Block-CFB, token-chained KV | killed | Pair-hub mid-state attack (CPU-verified) |
| Lane-chain co-design | rules kept | u8 op, one-unit probes, extra probes only on top of a uniform base |

## General findings (they hold for any design, not just the ones carded)
1. **No locality-only encoding can pass the bulk gate** (bound). The cheater regenerates at the honest decode rate. To pass 3x, honest decode would have to run at least 3x slower than the read.
2. **The bulk gate, normalised.** The cheater's regeneration must take at least:
   - 3.0x the read time if the honest deadline uses the NH hash;
   - 3.4x if it uses keyed BLAKE3, because the cheater has to hash as well.
   
   The angles used three different denominators.
3. **One Sloth layer leaks half its memory to a cheap hint.**
   - The cheater keeps n/2 + 2 bits per element and rebuilds the root by rational reconstruction. Recovery is CPU-verified, 100-400 of 400 trials at n = 64-1024; the cost is an estimate.
   - The rebuild costs about 11-12 squarings, against n squarings for an honest root.
   - Margin against this cheater ≈ 11-12 × (honest squaring time / read time).
   - 64-bit fields fail (BF+S64, C'). n = 256 passes at 5.5-6.3x the read; n = 512 at 9.5-20x.
4. **Chaining blocks through one butterfly buys about √(block size) per hit, not a block** (pair hub, CPU-verified at L = 10-12).
5. **Idle workspace becomes cheater memory.** Any encoding that re-encodes at HBM speed lets a cheater use idle honest workspace (decode-ahead scratch, activations) as persistent memory during a challenge. The defence: workspace in slices of at most 64 MB, and timing slack stated in µs.
6. **Encoding-independent floors.** Host offload (1.75-2.43% saved, measured) and on-chip storage (0.1-0.23%). Every survivor's undetected saving (0.15-0.9%, estimate) is below the host floor. The ranking is therefore decided by honest cost and the gates.

## Ranked plan
1. **WS-1L, n = 256 or 512; phase 2 picks n.**
   - Construction: stored = σ⁻¹(plaintext XOR Philox-10 keystream) per element; decode is one modular squaring.
   - Decode multiplier at 4 / 8 / 15 pJ per op:
     - n = 256: x1.00 / 1.10 / 1.29;
     - n = 512: x1.03 / 1.17 / 1.41, or about x1.85 if madc runs at half rate.
   - Prefill: x1.05-1.3 at 2k tokens, at most x1.04 at 16k.
   - Cheater who drops everything: 12-32 µs per hit, bulk 145-476x the read.
   - Hint cheater: bulk 5.5-20x the read; hinting the whole table costs about x5-16 on the chain.
   - Formal argument: root depth n−2 squarings (Sloth assumption, algebraic model). The hint is a priced attack; that nothing beats it below n/2 bits is a conjecture.
   - Use: weights and filler only. Encoding costs 1,450-3,760 instructions/B, against a KV budget of 320-400.
2. **WS-2L-256: insurance** if the GPU hint cost comes in below estimate.
   - Reuses the WS-1L kernels, plus a second layer and π.
   - Decode 1.4-1.8x, GM about 1.2-1.45.
3. **TBK-64: cheapest; sparse only.** Becomes rank 1 if you rule bulk out for locality designs.
   - Corrections: Philox leaves of 7-10 rounds (2 rounds is not pseudorandom; costs +1.4-2.1 ops/B), capped workspace, a u8 challenge op.
   - Free saving about 0.9% (cones alone). With workspace restore, x1.02-1.10 at 1%.
4. **C': kill test only.** The GPU hint-recovery rate decides it.
   - If it fails, its tensor-core diffusion survives only as an option on elements of n >= 256 bits.
   - It is the only candidate inside the KV encode budget (185 instructions/B).

## Phase 2 order
**Step 0** (shared; decides every design):
- (a) a lane chain with a u8 op, because encoded bytes hit the E4M3 NaN codes;
- (b) pipe rates for IMAD, IMAD.WIDE, madc, LOP3, PRMT and mma.sync s8, alone and co-issued;
- (c) energy per integer op, and the SM clock under a full-rate read plus integer load;
- (d) the chain's cheater model, by injecting stalls and work to fit the catch-up knee (0.5 predicted), the idle integer share (0.6 predicted) and the absolute slack under serving load;
- (e) prefill decode-ahead with a null decoder, L2 panels against an HBM scratch. The +21 ms per forward of scratch traffic at 2k tokens is common to all designs.

**Step 1:** WS-1L kernels and cheaters at n = 256 and 512. The decisive pass criterion is hint regeneration at >= 3.4x the read time.

**Step 2:** TBK-64 pad generator and fused GEMV, plus the SASH and Amodo baselines on the same harness.

**Step 3:** the WS-2L increment, and the C' kill test (run with step 1's hint kernel).

## Decisions for you
1. Is the bulk gate required of every design, or only of non-locality designs (locality judged on sparse challenges only)? This decides whether TBK-64 is rank 1 or rank 3.
2. Which hash sets the bulk deadline, NH or keyed BLAKE3?
3. A verifier that holds a cheaply decodable encoded table holds the plaintext. That conflicts with "verifier never sees plaintext".
4. KV: no survivor passes every gate inside the KV encode budget. A separate round?

## Deviation
I override the tensor referee's "survives" verdict on C' on the strength of an estimate. The C' kill test in step 3 settles it either way.

## Files
- <private-repo>/rotation/encodings/phase1/scratch/synthesis/synth_model.py and synth_model.out (this synthesis: bulk-gate normalisation, rational hint across designs, the WS-1L-256 point, power model, GM table)
- <private-repo>/rotation/encodings/phase1/scratch/referee-algorithmic/rational_hint_attack.out (hint recovery, CPU-verified)
- <private-repo>/rotation/encodings/phase1/scratch/referee-sequential-codesign/midstate_attack.out (pair hub)
- <private-repo>/rotation/encodings/phase1/scratch/referee-tensor/ref_checks.out (C' checks, bulk bound for locality)
- The other angle and referee folders under the same scratch/ directory.