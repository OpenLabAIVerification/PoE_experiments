<!-- version of 2026-12-07T13:22:35Z (UTC) -->
# Incompressible encodings, phase 1: ideas, cost models, refutation (theory only)

Started 2026-12-07 (the author). Phase 1 is theory: idea cards with cost models grounded in measured H100 constants,
then independent refutation. No GPU work in this phase. Phases 2 (microbenchmarks, smoke tests) and 3 (small-scale
validation) follow on the cards that survive.

## The task (the author's PoE context document, tab 3, section 4.4; `context/poe_context_doc_2026-12-07.txt`, lines 1855-1881)
**Problem.** If a prover trains weights or structures KV caches to be secretly compressible, an encode-expensive /
decode-cheap scheme forces them to store full-entropy encoded bytes in HBM rather than reconstructing them on
challenge. **Task.** Design an equal-length encoding/decoding algorithm and a matching GPU decode kernel for weights
(leaderboard A) or KV cache (leaderboard B) that makes on-the-fly re-encoding too slow to pass memory challenges while
keeping honest inference fast. **Checks:** (1) memory hardness, collision resistance; (2) (almost) lossless decode;
(3) asymmetry gate: an attacker holding the compact source cannot re-encode a challenged sparse slice (or bulk shard)
faster than the honest HBM read-and-hash deadline using the full GPU, with a margin of at least 3x; (4) honest decode
+ GEMM runs end to end on real prefill (2k-16k tokens) and decode (batch 1-64). **Metric:** honest inference
wall-clock multiplier t_encoded / t_plaintext, geometric mean over prefill and decode; floor 1.0x. **Gaming risks:**
weakening hardness so re-encoding is cheap; amortising decode over large blocks that also lets an attacker amortise
re-encoding (test sparse and bulk challenges); hiding decode cost in preprocessing or extra VRAM (cap peak HBM at
1.05x baseline, time full forward passes).

The "asymmetry" can come from two places, and both are on the table:
- **Algorithmic, per element** (Amodo): encoding an element is intrinsically slow (Sloth / VDE / PoRep-style), decoding
  is fast. Holds for sparse and bulk alike.
- **Locality, per block** (SASH): every stored unit depends on a whole block; generating whole blocks in a stream is
  cheap per byte, generating one unit at a random position costs the whole block's dependency cone. Honest inference
  streams whole tiles; a sparse multi-round challenge forces the cheater into per-probe cones, in series.

## Threat model (fixed for this phase)
- Tier 1, arbitrary tensors: the prover chooses the plaintext, including all zeros (SASH's worst case). An encoding
  whose cost depends on the plaintext being "random" fails this tier.
- The key / seed is fixed after the prover commits the plaintext (Fiat-Shamir or coin flip), and is then known to the
  prover. The encoding is public; security comes from cost, not secrecy.
- The cheater keeps any compact form it likes (the plaintext's own compact form, a seed, partial or intermediate
  states) and has the whole GPU, its L2 and shared memory, host memory over the 55 GB/s link, and the time between
  challenges (whose arrival is unpredictable). It may precompute anything that fits in the memory it keeps.
- Challenges: the lane chain (sparse, multi-round, data-dependent) and bulk reads, as in `memory_challenges/`. The
  verifier knows the plaintext commitment, the key, and the encoding.
- Out of scope here: hardware modification, extra accelerators, the network path (assume the deadline at the GPU).

## Measured constants (one H100 SXM 80 GB, HBM3, 700 W cap; sources in `~/PoE-observatory/`)
Use these, not datasheet peaks, unless marked. A bound may use spec peaks if it says so; it must count every byte moved
and every operation (hard limits: unavoidable costs at peak rates, nothing omitted).
- **HBM.** Spec 3.35 TB/s. Bulk read 3.08 TB/s measured (16.35 ms for 50.33 GB, `memory_challenges/read_physics`);
  the red team's hard-limit constant 3.05 TB/s. Sparse reads: U = 32 B 28.6 G rows/s (0.92 TB/s useful), U = 128 B
  21.0 G rows/s (2.68 TB/s). Fixed latency of a one-row challenge through the launch path: 10.6 us.
- **Lane chain** (`memory_challenges/lane_chain`, mode 15): 1,033 us for 2.6 GB read (B = 8) and 1,912 us for 5.2 GB
  (B = 16), S = 600 dependent rounds, 1.046x and 1.029x the read-only chain; a table of N = 393,216,000 blocks of
  128 B (50.33 GB). Data-dependent chaining is free with >= 4 MiB in flight GPU-wide (2.7-2.8 TB/s; Little's law).
  Per round: about 4.3 MB read (B = 8), about 1.7 us.
- **Hashing.** Keyed BLAKE3 at 22-27 G compressions/s under the cap: 1.47x the read-only time for sparse U = 32/64 B,
  1.9x for U = 128 B, 1.7x bulk. The NH hash is free next to the read.
- **Tensor cores.** FP8 dense: 639 T MAC/s at the cap (red team's constant; spec 1,979 TFLOP/s = 989.5 T MAC/s; INT8
  dense spec the same). A near-ridge response y = w.X with m = 64 columns stays within 4% of read-only; m >= 384-512
  costs 1.66-1.9x.
- **Power.** The FP8 read alone draws about 624 W of 700 W; adding tensor work with m >= 16 back to back hits the cap
  (m = 64 becomes +8.5%). Bursts reach 895 W within a response.
- **ALU (datasheet, not measured here).** 132 SMs, up to 1.98 GHz; per SM 128 FP32 and 64 INT32 lanes per clock,
  i.e. about 16.7 T int32 ops/s and 33.5 T FP32 FMA/s at full clock. L2 50 MB; shared memory up to 228 KB per SM
  (about 29 MiB GPU-wide); 64 K 32-bit registers per SM.
- **Host link** (offload): 55 GB/s measured.
- **Shapes and formats.** Qwen3-32B MLP: d = 5120, n = 25600 (gate, up 25600 x 5120; down 5120 x 25600); Qwen3-8B:
  d = 4096, n = 12288. Weights block-FP8 (E4M3, one scale per 128 x 128 tile); E4M3 carries about 6.48 bits per byte
  (`memory_challenges/committed_formats`). A Qwen3-32B decode step at 32k context, batch 1: 16.4 ms
  (`honest_cost/transform_overhead`).

## Prior designs (local copies; read them)
- **SASH verification-arena** (`~/PoE-m1-m2-rotation/rotation/challenge_reads/ext_src/verification-arena@9dfbc91/`,
  scheme `schemes/memory_link_exhaustion/`): `docs/DESIGN.md` (section "Encoding"), `docs/ITERATE.md`,
  `docs/RESULTS.md`, `encodings/bfly_ref.py`, `gpu/cuda/bfly.cuh`, `encodings/sloth64.py`,
  `tests/bench_regen_probe_gpu.py`. Butterfly keystream: stored = plaintext XOR pad; pad of a block of 2^L units of
  16 B from Philox leaves through L butterfly stages (multiply-add on one half, rotate and XOR on the other) with a
  feed-forward from stage L-4; weights L = 11 (one 128 x 128 bf16 tile, 32 KiB), KV and filler L = 8 (4 KiB). Honest
  pad generation about 2,000 GB/s on H200 (HBM about 4.8 TB/s); fused into the gate_up matmul below 512 tokens,
  otherwise decoded into a 270 MiB scratch. Dropping 0.1% / 1% / 10% of weight pages adds 18 / 28 / 279 ms to one
  answer against an honest 3.8 ms. Its predecessor sloth64 was replaced on 16 Nov: cheap per dropped word (1% added
  3.3 ms) and 61 GB/s bulk decode. No cryptographic review.
- **Amodo Memory-Accounting** (`.../ext_src/Memory-Accounting@c2c06a2/`; `memory_accounting/kernels/codec89.h`,
  `field89.h`, `posm.cu`, `docs/`): Sloth-style VDE over p = 2^89 - 1, PoRep-like. Per the context document: 13
  operations to decode and 486 to encode per element; estimated honest overhead about 4x. Our like-for-like
  measurement of their challenge chain: 42x its read-only floor (`memory_challenges/comparison`).

## Our related results (`~/PoE-observatory/`)
- **Fold attack** (`cheating/inspection/fold_audits/`, `folding_experiments.py`): linear compact forms (W = S.P, S
  k-sparse) fold any linear transform Q in: W.Q^T = S.(P.Q^T), rebuild k multiply-adds per weight instead of d.
  A pad that does not depend on the plaintext cannot be folded this way; a linear encoding of the plaintext can.
- **Red team** (`memory_challenges/redteam/`): host offload bounded at 2.4-3.0% of memory saved, measured 1.75-2.43%;
  rebuild bounds 2-7% against measured 0.02-0.05%; energy-limited bounds hold only if the cap acts within a response.
- **Cache hardness** (`memory_challenges/lane_chain/`): L2 is a cheap hiding place for a cheater (w about 0.1 of a
  block read); shared memory per SM is small.
- **Read physics** (`memory_challenges/read_physics/`): a full-rate challenge needs every SM; on 100 SMs a read takes
  1.48-1.54x; no partition with a GEMM stream stays within +10%.

## What an idea card must contain
1. **Construction**, precise enough to implement: units, block size, stages, key schedule, the nonlinearity, how the
   plaintext enters (keystream XOR, data-dependent mixing, field encoding), and the decode.
2. **Honest cost** in operations per byte by unit type (int32 ALU, FP32, tensor-core MAC, shared memory, L2), and
   the resulting decode throughput against the HBM read on H100; how decode fuses into the GEMM/GEMV tile loop;
   expected multiplier in decode (batch 1-64, bandwidth-bound) and prefill (2k-16k tokens); the power-cap effect.
3. **Cheater cost**: per sparse probe (operations, bytes read, dependent latency), per bulk GB, and inside a lane
   chain round (about 4.3 MB per round, 600 rounds, about 1.7 us per round); the best attack you can find
   (precomputation, storing intermediate or partial states, time-memory tradeoffs, batching probes, using L2/shared
   memory, the host, an ASIC); the memory saving s it buys and the slowdown it pays.
4. **Formal argument**: what is lower-bounded (work, dependent latency, bytes moved, memory-time product) under which
   stated assumptions (hardware constants, pseudorandomness of a primitive, dependency structure, pebbling); where it
   is only an estimate, say so.
5. **ASIC resistance** and **KV applicability** (KV is written once per token and read many times).
6. **Risks** and the **microbenchmarks** that would test it in phase 2 (what to measure, which kernel, pass/fail).

## Rules
- No GPU. Do not import torch or anything that initialises CUDA; run any Python with `CUDA_VISIBLE_DEVICES=""`
  (numpy and the standard library are fine). This host is a GPU node: nothing may touch its GPUs outside Slurm.
- No installs, no downloads to disk. Reading papers on the web is fine; save no files from it.
- Write only under `~/PoE-m1-m2-rotation/rotation/encodings/phase1/scratch/<your label>/`; edit nothing else.
- Language: say measured, estimated or bound, with units; "secure" or "proves" only with what and under which
  assumption. Prefer defences that follow from a general argument over fixes for one attack (no whack-a-mole).
