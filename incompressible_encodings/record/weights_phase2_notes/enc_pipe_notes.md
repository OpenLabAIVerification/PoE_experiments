<!-- version of 2026-12-07T15:29:05Z (UTC); later edits not included -->
# enc_pipe notes (phase 2, step 0: pipe rates, energy per op, clock and read rate under integer load)

Builder started 2026-12-07 16:07 CET (15:07 UTC). Contract: `PHASE2_CONTRACT.md` (enc_pipe item). Deadline 23:30 CET
(22:30 UTC).

## Scope check (user request relayed by the harness: "Have some encoding schemes already failed on the drawing board?
## If yes, no need to build them")
Yes: phase 1 killed CBK, KV-CBK, BF+S64, TC-SPN, the IF keystream, IF-Sloth as written, block-CFB and token-chained KV,
and demoted C' (SYNTHESIS_RANKING.md). enc_pipe builds no encoding: it measures shared H100 constants (step 0) that the
surviving designs (WS-1L, WS-2L, TBK-64) depend on. One item exists mainly because of a design that is no longer built:
mma.sync s8 (phase 1 asked for it for C' and the IF networks). The contract lists it, and the measurement costs one
kernel family on the same harness, so it is kept; it also tells whether integer decode work co-issues with tensor
work. No kernel for a killed design is built here.

## What is built
- `enc_pipe_kernels.cuh`
  - `k_pipe<KA, NA, KB, NB>`: register-only loop; two independent per-thread states; NA steps of kind KA and NB of KB
    per iteration, interleaved. Thread 0 of each block records %clock64, %globaltimer and %smid around the loop (after a
    barrier on both sides), so the host computes ops per SM clock per SM, independent of the clock.
  - `k_readint<KIND, K>`: streaming read (16-B `ld.global.nc.L1::no_allocate`, 4 loads in flight per thread,
    grid-stride); each vector XOR-folded (2 LOP3, the baseline) and K steps of KIND that take a loaded word as an
    operand. Same clock record.
  - Host reference (plain C++, from the PTX ISA definitions) for every step, including the m16n8k32 s8 fragment
    layout. Cross-checked against an independent Python big-integer model offline (0 mismatches, 2026-12-07 16:28 CET).
- `enc_pipe.py`: build (torch load_inline), SASS check (cuobjdump of the built .so: per-kernel loop histogram against
  the expected counts, no local memory), check/bench modes, NVML windows (energy counter + 20 ms samples of SM clock,
  power, throttle reasons), JSONL rows.
- Occupancy is pinned at 4 blocks of 256 threads per SM (32 warps/SM) for every kernel with 46 KB of unused dynamic
  shared memory, so every variant runs at the same occupancy; checked with the occupancy API and the %smid records.

## Step kinds and their SASS (verified offline 16:28 CET from the build; the check repeats it in the job)
| kind | PTX per unit | SASS per unit in the loop |
|---|---|---|
| IMAD | mad.lo.u32 | 1 IMAD |
| IMADHI | mul.hi.u32 | 1 IMAD.HI.U32 |
| IMADW | mad.lo.cc + madc.hi (64-bit accumulate) | 1 IMAD.WIDE.U32 (+6 MOV per 128) |
| IADD3 | add + add | 1 IADD3 |
| LOP3 | lop3.b32, LUTs E8/CA/96/78 | 1 LOP3.LUT |
| SHF | shf.l.wrap.b32 | 1 SHF.L.W.U32.HI |
| PRMT | prmt.b32 | 1 PRMT |
| MADC | row: mad.lo.cc, 7 madc.lo/hi.cc, addc (4 products) | 4 IMAD.WIDE.U32(.X) + 0.5 IADD3.X (+0.6 MOV) |
| ADDC | 8-limb add.cc/addc.cc | 6 IADD3.X + 1 IADD3 + 1 IMAD.X |
| MMA | mma.sync m16n8k32 s32.s8.s8.s32 | 1 IMMA.16832.S8.S8 |

ptxas findings worth keeping:
- `mad.wide.u32 d, a, b, c` with a 64-bit register addend is split by ptxas into `IMAD.WIDE.U32 d, a, b, RZ` plus
  IADD3 + IADD3.X (a 64-bit add on the ALU pipe). The `mad.lo.cc` / `madc.hi` pair maps to one IMAD.WIDE.U32 with the
  64-bit addend. A multi-word multiply written with madc chains compiles to IMAD.WIDE.U32 / IMAD.WIDE.U32.X with
  carry predicates: one IMAD.WIDE per 32x32->64 product, the final addc of two rows merged into one IADD3.X.
- ptxas moves some carry adds of an addc chain to the FMA pipe (IMAD.X), and address arithmetic to whichever pipe is
  free (read kernels with IMAD work use IADD3 for addresses, with LOP3 work IMAD.X / IMAD.IADD).
- mad.hi.u32 with an addend becomes IMAD.HI.U32 with a 64-bit addend pair {0, c} plus MOVs; mul.hi.u32 is used.

## gpu.sh jobs (label, purpose, result)
(none yet)

## Deviations from the contract
- gpu_job.sh lacked the enc_* arm at 16:07 CET; reported to the main session at 16:12 CET; the orchestrator had
  already fixed it at 16:09 CET (message in hidden_kernels/messages/enc_pipe.md, read 16:29 CET). No action needed.

## Open problems
(none yet)
