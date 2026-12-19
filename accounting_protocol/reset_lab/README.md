# Reset lab: verifier filler generated on the GPU from a seed (kernels on two H100 NVL boards, the live demo's recorded resets replayed; not integrated)

## Question
The live demo resets released KV slots to the verifier's filler (SPEC §3.2) by copying it from a 48 GiB pinned host
copy over PCIe, made from BLAKE3 output under a key the prover never sees. Can the GPU make the filler from a seed
instead, with three properties: (1) cheap to generate in chunks, (2) a 128-byte read at an arbitrary position much
faster than generating it there, (3) incompressible? A prover that knows the seed could otherwise drop filler and
rebuild what a challenge reads. And the reply bar: a reset in progress must not hold a challenge's reply more than
about 0.1–0.2 ms over its idle time (about 2 ms).

This is an evaluation of the protocol's own design. Nothing here changes `SPEC.md` or the live demo's reset path
(`live/image.py`, `live/authority.py`, `live/online.py`); the protocol's choices are proposals at the end.

## Answer
Measured on two H100 NVL boards at the 400 W cap (6 bulk rounds, 6 chunk rounds, 6 rebuild rounds); the undetected
shares are estimates from the cost model's equations with these measurements (`tables.py`, sections 1–7).
- **The baseline fails.** Seed-keyed BLAKE3 XOF per 64-byte cell is the fastest generator (1,414 GB/s on the
  prefill unit's reset set), but every 128-byte line is two compressions away from the seed: Ω ≈ 2 (counted; 5 with
  our kernel). A prover that knows the seed frees 1.7–14% of the challenged layout undetected at 1.10 T_h and 5.2–26%
  at 1.30 T_h (weak to strong cheater; the filler is 57.5% of the layout on the prefill unit, 11.6% on the decode
  unit), against the 0.54% that host offload already leaves. Its rebuild after the nonce alone frees 0.34% / 1.0%.
- **A block butterfly closes it** by making a read cost its block. In `bf512` (32 KiB blocks: a leaf and 9 stages of
  keyed BLAKE3 per cell) one line costs 1,534 compressions from the seed (Ω 1,290 counted, 1,719 with our kernel;
  Ω 311 for a cheater that rebuilds the whole block at its first read and keeps it), while the honest generator does
  10 compressions per cell:
  - **honest cost (measured):** 153.4 GB/s on the prefill set [152.5–153.8], 148.8 on the decode set, 156.4 for the
    whole pool; 0.395% of the prefill unit's GPU time at its recorded reset rate (606 MB/s) and 0.025% of the decode
    unit's (37.6 MB/s); pool and pad at setup in 0.38 s. Today's host copy: 55.5 / 34.1 GB/s, 1.09% / 0.11% of stream
    time, and 48 GiB of pinned host memory per worker.
  - **reply (measured):** one slot (128 KiB) takes 58 µs from the host's enqueue and holds a queued challenge 24 µs;
    chunks of up to 64 slots (8 MiB) keep the hold within 100 µs in every round (68 µs median), 128 slots within
    200 µs. The challenge alone took 1.94 ms here (1.91–1.96; the live demo's 2.07–2.10 ms includes vLLM's layout).
  - **undetected (estimate):** 0.032–0.073% of the layout at 1.10 T_h, 0.097% at 1.30 T_h, 0.134% if the cheater
    can cache rebuilt blocks in the live demo's whole 6 GB remainder: 4–7× under the host-offload floor.
- **Block size decides; the other candidates.** `bf32` (2 KiB, one slot-layer) is cheaper (0.23% of the prefill
  unit) but its lines are rebuilt too cheaply (Ω 79): up to 0.29% / 0.52% at 1.10 / 1.30 T_h, just under the floor.
  The stacked butterfly `sbf512` (proof-of-space style, two passes) halves `bf512`'s hole (0.035% / 0.066%) at 1.9×
  its cost (0.735% / 0.046%) and half its chunk. Sloth, `s2bf32` (S2-64 on the leaves, a 2 KiB butterfly as the
  diffusion block), cuts it to 0.016% / 0.030% but generates at 20.8 GB/s: 2.9% of the prefill unit's GPU time,
  0.18% of the decode unit's, chunks of at most 4 slots for 100 µs, and the verifier pays the same roots.
- **Incompressible** (sanity check): every generator's 16 MiB samples compress to 1.0003 (zlib -6) and 1.00002
  (zstd -3) of their size, with no repeated 128-byte line.
- **Chunks with gates are what fix the reply**, for any source: the host copy, cut into chunks of 16 slots, holds a
  reply 86 µs (median; within 100 µs in every round).
- **Recommendation: `bf512`** (below), with resets cut into chunks of at most 64 slots and a gate between chunks.

### Why a sparse read is much faster than generation (`bf512`; `tables.py` section 8, a bound)
- **Reading (measured).** The challenge reads 4,224 × 600 × 16 lines of 128 bytes in T_h = 1.943 ms: 47.9 ps of the
  whole GPU per line.
- **Rebuilding one line (counted).** Every cell of a 32 KiB block depends on all 512 leaves through 9 stages, so one
  line takes its whole cone: 1,534 compressions. No shorter way exists if a compression's output cannot be had without
  computing it from its inputs (no shortcut through BLAKE3, the standard assumption); stored outputs do not help,
  since each is a hash of middle-stage values that are not stored.
- **The GPU's limit (bound).** A compression is at least 672 integer instructions (7 rounds × 8 mixing steps × 12
  operations). At the H100's peak issue of 128 instructions per SM per clock (measured for these operations: 61.1),
  132 SMs and the rows' maximum clock of 1,785 MHz, the whole GPU makes at most 44.9 G compressions/s (best measured
  here: 24.8 G/s).
- **The ratio (bound).** One line from the seed costs at least 34.2 ns of the whole GPU: 713× an honest read. A cheater
  that rebuilds each block once per challenge and keeps it (14.1 reads per block per challenge) still pays at least
  364 compressions per read: 169×.
- **Latency (bound under the measured instruction latency).** The rebuild has 10 levels in order (leaves, 9 stages);
  a compression has a chain of 168 dependent instructions at 4.11 cycles each (measured, `nvl_constants`): at least
  3.87 µs per line with unlimited parallel hardware, more than one honest round of a lane (3.24 µs), whose next
  addresses wait for the data. Measured with our kernel: 12.2 µs.
- **Rebuilding all after the nonce (bound).** At most 287 GB/s for the whole GPU (measured 156 GB/s), against the
  challenge's own read rate of 2.67 TB/s: within 1.10 / 1.30 T_h at most 0.059% / 0.177% of the layout, under the
  0.54% host-offload floor.
- **Why the honest side stays cheap.** The honest prover generates whole blocks, 10 compressions per 64-byte cell
  (0.4% of a busy prefill unit's GPU time); a cheater pays a cone or a block for each 128 bytes a challenge reads.
- **What this rests on.** No shortcut through BLAKE3; and no partial-storage strategy better than dropping whole
  blocks. Keeping half of the second-to-last stage halves the saving and still costs 792× a read (section 3, measured);
  other strategies are not excluded.

## The constructions
Every generator writes the live worker's KV pool ([64 layers, 393,216 slots, 2,048 B], layer-major) for a list of
slots, on the current CUDA stream (`fill.cu`, `filler.py`). A slot's 64-byte cells are numbered slot-major across
the layers (cell id = slot · 2,048 + layer · 32 + cell); a block of 2^L cells lies in one slot (2 KiB = one layer,
8 KiB = 4 layers, 32 KiB = 16 layers). All compressions are the full BLAKE3 compression of `src/b3k.py` under the
32-byte seed as key, with the 64-byte XOF output.

| Name | What | Honest work per 64-B cell | Rebuild of one 128-B line from the seed (counted) |
|---|---|---|---|
| `xof` (baseline) | each cell = BLAKE3-XOF(seed; tag, physical position), as today's filler but keyed by a seed the prover knows | 1 compression | 2 compressions |
| `bf32`, `bf128`, `bf512` | butterfly: leaves H(seed; cell id), then L = 5, 7, 9 stages; a stage pairs the cells that differ in one bit, each takes 32 bytes from both and hashes them (counter = stage and cell); every output cell depends on every leaf of its block | 1 + L | 3 · 2^L − 2 (94; 382; 1,534) |
| `sbf32`, `sbf512` | stacked butterfly (proof-of-space style labelling): the same, two passes (2L stages); the first pass must be done in full for any output of the second | 1 + 2L | 2^L (L + 1) + 2^(L+1) − 2 (254; 6,142) |
| `s2bf32` | S2-64 (`incompressible_encodings/demo/decoder`, its exact arithmetic spliced in unchanged) on every 64-bit word of the leaves, then the 2 KiB butterfly as the diffusion block: a read needs the roots of all 256 words of its block | 1 + 5, and 16 roots | 94 + 512 roots |

The earlier attempt's `tree` construction is gone: its warp reduced each 2 KiB to one 32-byte root from which every
line is one compression away (its own comment calls it deliberately bad). Its other constructions are kept
(`xof`, `bf*`), with the fixes listed under "Differences from the measured code".

Cheater strategies costed: drop whole blocks and rebuild what a challenge reads, a line's cone each time or the whole
block at its first read, kept for the rest of the challenge in unchallenged room (80 MB, the KV referees' figure,
and the live demo's whole 6 GB remainder as a sensitivity); keep half of the stage before the last (half the cone,
half the saving: `saved` in the tables); drop and regenerate everything after the nonce. Stored outputs do not help
rebuild other outputs (a compression is not inverted). No better partial-storage strategy is known to us; none is
excluded either.

## What was measured, and how
On H100 NVL boards at the 400 W cap, with the rows' job ids, clocks, power, versions, `script_sha256` and commands
(`tables.py` section 0). The first board's rows carry no label; the later rows are from board c (section 7 compares
them). Every new or changed kernel ran first under compute-sanitizer (memcheck, racecheck, synccheck, initcheck) at a
5-slot pool against a CPU oracle (`check.py`; `results/reset_lab/sanitizers.txt`).
- **Honest generation** (`bulk.py`): the recorded reset sets of the matched runs (prefill unit 1,343.6 GB over 1,591
  steps, decode unit 86.4 GB over 48,000 steps; `traces.py`, `prefill.npz`, `decode.npz`), replayed step by step into
  a full-size pool, each generator and today's host copy in turn, three interleaved rounds per board (one job per
  round).
  Share of the GPU = the unit's reset bytes per second of live time over the generator's rate.
- **Chunks and the reply** (`chunk.py`): a layout with the live demo's 45,040 pages (KV pool plus random bytes for
  the other regions, page table in the live order) and the live challenge (lane128, G = 16, C = 1, plus the
  response root) on a high-priority stream. Per generator and chunk of 1 to 1,024 consecutive slots: the chunk
  alone, and a challenge made to wait for one chunk (a gate at the chunk boundary), against the challenge alone just
  before it; 3 rounds of 10 interleaved repetitions per board. Also the whole pool filled once per round (the rate of a
  cheater that regenerates everything after the nonce).
- **The cheater's rebuild** (`sparse.py`, `patterns.py`, `masks.npz`): the first-round reads of the live challenge
  that land on filler in 7 recorded occupancy masks per unit, with 1%, 10% and 100% of the filler slots dropped,
  rebuilt by a CUDA kernel from the seed alone (and from a saved half-stage), against gathering them from the
  resident pool; single lines for latency; L2 flushed before each batch; 3 rounds of 5 per board. Compressibility:
  16 MiB samples in physical and slot order, zlib -6 and zstd -3.
- **The model** (`tables.py`, an estimate): the cost model's rebuild after the nonce,
  s ≤ (D − 1) · T_h · min(R, BW) / M (`incompressible_encodings/synthesis/COST_MODEL.md` section 4, full drop,
  BW = 3.9 TB/s), with R the whole-pool rate measured here; and the KV referees' on-demand answer time
  T_h + max(0, reads · s · w − φ T_h) + κ · kmax · lat (`incompressible_encodings/kv2/sloth/sloth_model.py`,
  `cheater_time`, their strong / central / weak φ and κ), with w the work per read: counted DAG at the best measured
  rates (strong), or the measured kernel (central, weak); lat the measured single-line rebuild; T_h the challenge
  alone measured here; M the live layout (94,455,726,080 B). The undetected share is the larger of the two cheaters,
  capped at the filler's share of the layout.

## Tables
Output of `python accounting_protocol/reset_lab/tables.py` (from the repository root).

Challenged layout M = 94,455,726,080 B; reads per challenge 40,550,400 of 128 B = 5.50% of M.
prefill: matched run local-20261216-031209-1985981, 1,591 steps in 2216 s; resets 1343.6 GB = 606.4 MB/s of live time; filler (KV headroom, mean of 7 masks 88.7% of the pool, plus the pad) = 57.5% of M
decode: matched run local-20261216-031209-1985986, 48,000 steps in 2301 s; resets 86.4 GB = 37.6 MB/s of live time; filler (KV headroom, mean of 7 masks 4.4% of the pool, plus the pad) = 11.6% of M
The digest array's filler (32 B per slot, 12.6 MB) is 0.0133% of M.

### 0. Rows
- bulk: job local-20261216-134514-2141348, first board (no label), NVIDIA H100 NVL, cap 400 W, driver 595.112.07, torch 2.13.0+cu129, Build cuda_13.4.r13.4/compiler.38855100_0, command `reset_lab/bulk.py --rounds 1 --first 0`
- bulk: job local-20261216-134835-2143831, first board (no label), NVIDIA H100 NVL, cap 400 W, driver 595.112.07, torch 2.13.0+cu129, Build cuda_13.4.r13.4/compiler.38855100_0, command `reset_lab/bulk.py --rounds 1 --first 1`
- bulk: job local-20261216-135356-2152423, first board (no label), NVIDIA H100 NVL, cap 400 W, driver 595.112.07, torch 2.13.0+cu129, Build cuda_13.4.r13.4/compiler.38855100_0, command `reset_lab/bulk.py --rounds 1 --first 2`
- bulk: job local-20261216-135940-2154611, board c, NVIDIA H100 NVL, cap 400 W, driver 595.112.07, torch 2.13.0+cu129, Build cuda_13.4.r13.4/compiler.38855100_0, command `reset_lab/bulk.py --rounds 1 --first 0`
- bulk: job local-20261216-140300-2155275, board c, NVIDIA H100 NVL, cap 400 W, driver 595.112.07, torch 2.13.0+cu129, Build cuda_13.4.r13.4/compiler.38855100_0, command `reset_lab/bulk.py --rounds 1 --first 1`
- bulk: job local-20261216-140620-2156069, board c, NVIDIA H100 NVL, cap 400 W, driver 595.112.07, torch 2.13.0+cu129, Build cuda_13.4.r13.4/compiler.38855100_0, command `reset_lab/bulk.py --rounds 1 --first 2`
- chunk: job local-20261216-134359-2140654, first board (no label), NVIDIA H100 NVL, cap 400 W, driver 595.112.07, torch 2.13.0+cu129, Build cuda_13.4.r13.4/compiler.38855100_0, command `reset_lab/chunk.py --rounds 3 --reps 10`
- chunk: job local-20261216-135825-2154325, board c, NVIDIA H100 NVL, cap 400 W, driver 595.112.07, torch 2.13.0+cu129, Build cuda_13.4.r13.4/compiler.38855100_0, command `reset_lab/chunk.py --rounds 3 --reps 10`
- sparse: job local-20261216-134331-2140330, first board (no label), NVIDIA H100 NVL, cap 400 W, driver 595.112.07, torch 2.13.0+cu129, Build cuda_13.4.r13.4/compiler.38855100_0, command `reset_lab/sparse.py --rounds 3 --reps 5`
- sparse: job local-20261216-135756-2153947, board c, NVIDIA H100 NVL, cap 400 W, driver 595.112.07, torch 2.13.0+cu129, Build cuda_13.4.r13.4/compiler.38855100_0, command `reset_lab/sparse.py --rounds 3 --reps 5`
- not used (another source of fill.cu, 9aa9716a6d5a): `reset_lab/bulk.py --rounds 3`, job local-20261216-121137-2107564 (bf128, bf32, bf512, pcie, tree, xof)
- not used (another source of fill.cu, f0c17791ee18): `reset_lab/bulk.py --rounds 1 --first 0`, job local-20261216-132958-2131802 (pcie, bf128, xof, bf512, sbf32, s2bf32, bf32, sbf512)
- not used (another source of fill.cu, 81d34e0cdcdf): `reset_lab/chunk.py --rounds 3 --reps 10`, job local-20261216-133716-2138062 (pcie, xof, bf32, bf128, bf512, sbf32, sbf512, s2bf32)
  s2bf32 chunk of 1 slot alone 361 us
- not used (another source of fill.cu, 81d34e0cdcdf): `reset_lab/sparse.py --rounds 3 --reps 5`, job local-20261216-133646-2137870 (bf128, bf32, bf512, s2bf32, sbf32, sbf512, xof)
  bf512 rebuild of a full prefill batch 2056 us; s2bf32 one line alone 335 us added

### 1. Honest generation on the GPU (measured): replay of the recorded reset sets, GB/s
| Generator | Prefill set | Decode set | Rounds | Whole pool (setup) | GPU share, prefill unit | GPU share, decode unit | Pool + pad at setup | SM clock (MHz) | Power (W) |
|---|---|---|---|---|---|---|---|---|---|
| pcie: host copy over PCIe (today) | 55.5 [55.5-55.7] | 34.1 [33.7-34.4] | 6 | - | 1.092% | 0.1102% | - | 1785 [1785-1785] | 112 [110-117] |
| xof: keyed XOF per cell (baseline) | 1413.6 [1379.5-1452.7] | 1310.8 [1281.6-1464.5] | 6 | 1661.0 [1419.9-1743.3] | 0.043% | 0.0029% | 0.04 s | 1470 [1350-1530] | 386 [287-396] |
| bf32: butterfly, 2 KiB | 262.0 [261.2-264.1] | 255.9 [247.2-258.6] | 6 | 260.7 [255.8-268.6] | 0.231% | 0.0147% | 0.23 s | 1785 [1785-1785] | 370 [368-376] |
| bf128: butterfly, 8 KiB | 192.2 [190.6-193.0] | 188.8 [180.9-190.7] | 6 | 194.6 [194.4-195.9] | 0.315% | 0.0199% | 0.31 s | 1785 [1785-1785] | 361 [357-372] |
| bf512: butterfly, 32 KiB | 153.4 [152.5-153.8] | 148.8 [148.3-152.4] | 6 | 156.4 [155.9-156.5] | 0.395% | 0.0252% | 0.38 s | 1785 [1785-1785] | 352 [346-360] |
| sbf32: stacked butterfly x2, 2 KiB | 144.3 [144.0-145.4] | 141.6 [140.0-143.0] | 6 | 147.1 [146.7-147.2] | 0.420% | 0.0265% | 0.41 s | 1785 [1785-1785] | 357 [351-360] |
| sbf512: stacked butterfly x2, 32 KiB | 82.5 [82.4-82.6] | 81.0 [80.7-81.9] | 6 | 83.7 [83.4-83.7] | 0.735% | 0.0464% | 0.72 s | 1785 [1785-1785] | 350 [341-353] |
| s2bf32: S2-64 leaves + butterfly, 2 KiB | 20.8 [20.8-20.9] | 20.8 [20.6-20.8] | 6 | 20.9 [20.7-21.0] | 2.908% | 0.1809% | 2.88 s | 1785 [1785-1785] | 319 [317-322] |
prefill: 676 steps with resets, 1,988 MB per such step on average; 66,793 runs of consecutive slots
decode: 203 steps with resets, 426 MB per such step on average; 33,311 runs of consecutive slots
GPU share: the unit's reset bytes per second of live time over the generator's rate on its set (for the host copy: the stream time of the copies, done by the copy engines, which the forward waits for).

### 2. Chunk latency and a challenge queued behind one chunk (measured), us
Challenge alone (lane128 + response root, high-priority stream): 1941.8 [1909.6-1964.4] us (round medians; 3840 replies)
| Generator | 1 slot (128 KiB) | 4 slots (512 KiB) | 16 slots (2 MiB) | 32 slots (4 MiB) | 64 slots (8 MiB) | 128 slots (16 MiB) | 256 slots (32 MiB) | 1024 slots (128 MiB) | Largest chunk with reply excess <= 100 us | <= 200 us |
|---|---|---|---|---|---|---|---|---|---|---|
| pcie | 62.1 / +6.0 | 92.1 / +29.8 | 150.7 / +85.9 | 184.6 / +122.0 | 266.3 / +191.8 | 382.9 / +320.4 | 642.9 / +578.8 | 2374.3 / +2303.2 | 16 slots (2 MiB) | 32 slots (4 MiB) |
| xof | 17.7 / +3.2 | 18.8 / +2.4 | 19.2 / +0.9 | 20.9 / +1.0 | 24.9 / +3.2 | 32.3 / -1.9 | 46.4 / +8.3 | 127.8 / +82.8 | 1024 slots (128 MiB) | 1024 slots (128 MiB) |
| bf32 | 29.1 / +1.4 | 28.5 / +6.0 | 29.5 / +5.2 | 42.7 / +9.2 | 67.2 / +31.8 | 115.9 / +77.8 | 210.5 / +176.5 | 771.3 / +729.9 | 128 slots (16 MiB) | 256 slots (32 MiB) |
| bf128 | 33.7 / +3.1 | 33.6 / +6.8 | 35.2 / +3.2 | 52.2 / +19.1 | 87.2 / +51.7 | 152.1 / +118.0 | 279.8 / +240.8 | 1018.6 / +989.9 | 64 slots (8 MiB) | 128 slots (16 MiB) |
| bf512 | 58.4 / +24.0 | 58.4 / +26.1 | 59.4 / +28.4 | 61.8 / +27.4 | 103.9 / +67.5 | 185.0 / +149.2 | 355.2 / +317.9 | 1295.9 / +1251.8 | 64 slots (8 MiB) | 128 slots (16 MiB) |
| sbf32 | 38.4 / +6.4 | 37.2 / +7.5 | 39.4 / +4.7 | 62.0 / +24.7 | 107.5 / +67.9 | 192.2 / +160.1 | 363.2 / +332.9 | 1334.2 / +1291.2 | 64 slots (8 MiB) | 128 slots (16 MiB) |
| sbf512 | 93.2 / +59.6 | 96.2 / +67.5 | 95.1 / +60.4 | 98.0 / +62.3 | 172.3 / +134.8 | 329.3 / +287.7 | 631.4 / +594.6 | 2490.4 / +2458.2 | 32 slots (4 MiB) | 64 slots (8 MiB) |
| s2bf32 | 55.5 / +16.0 | 63.3 / +28.6 | 178.1 / +149.5 | 336.2 / +313.1 | 608.1 / +574.6 | 1159.0 / +1138.4 | 2432.0 / +2403.7 | 9447.7 / +9330.4 | 4 slots (512 KiB) | 16 slots (2 MiB) |
Each cell: chunk alone (from the host's enqueue, Python launch included) / reply time behind the chunk minus the challenge alone just before it (median over the rounds of the round medians of the paired differences). 'Largest chunk': the largest size whose excess stays within the limit in every round.

### 3. The cheater's rebuild (measured kernels; counted DAG), honest time per read t = T_h / reads = 47.9 ps of the whole GPU
Best honest rates (measured, prefill set): 24.8 G compressions/s (whole GPU); S2-64 roots 5.66 G/s (s2bf32 less its compressions)
| Generator | Compressions / roots per line (counted) | Per line, measured kernel (ns of the whole GPU) | Omega, measured | Omega, counted at the best rates | Saved half-stage: per line (ns), Omega | One line alone (us added) | One round's filler reads rebuilt, prefill 1% / 10% / 100% dropped (us; honest round 3.24 us) |
|---|---|---|---|---|---|---|---|
| xof | 2 | 0.24 | 5 | 2 | - | 0.2 | 7.1 / 7.2 / 9.6 |
| bf32 | 94 | 7.71 | 161 | 79 | 7.85, 164 | 4.9 | 11.5 / 34.3 / 250.7 |
| bf128 | 382 | 20.05 | 418 | 321 | 20.35, 425 | 6.2 | 17.4 / 71.2 / 608.5 |
| bf512 | 1,534 | 82.37 | 1719 | 1290 | 37.95, 792 | 12.2 | 40.3 / 276.3 / 2622.6 |
| sbf32 | 254 | 14.60 | 305 | 214 | - | 8.6 | 15.7 / 58.8 / 462.7 |
| sbf512 | 6,142 | 254.23 | 5305 | 5166 | - | 37.3 | 111.9 / 835.6 / 8094.4 |
| s2bf32 | 94 + 512 roots | 105.12 | 2194 | 1967 | 59.47, 1241 | 39.2 | 48.7 / 332.0 / 3407.4 |
Per line: (rebuild - resident gather) / lines, batches of all first-round reads that hit filler (7 recorded masks per unit, 100% of the filler dropped); one line alone: the same for a batch of one.

### 4. Compressibility of 16 MiB samples (sanity check): compressed / original
| Generator | zlib -6, physical order | zstd -3, physical order | zlib -6, slot order | zstd -3, slot order | Repeated 128-B lines |
|---|---|---|---|---|---|
| xof | 1.00031 | 1.00002 | 1.00031 | 1.00002 | 0 / 0 |
| bf32 | 1.00031 | 1.00002 | 1.00031 | 1.00002 | 0 / 0 |
| bf128 | 1.00031 | 1.00002 | 1.00031 | 1.00002 | 0 / 0 |
| bf512 | 1.00031 | 1.00002 | 1.00031 | 1.00002 | 0 / 0 |
| sbf32 | 1.00031 | 1.00002 | 1.00031 | 1.00002 | 0 / 0 |
| sbf512 | 1.00031 | 1.00002 | 1.00031 | 1.00002 | 0 / 0 |
| s2bf32 | 1.00031 | 1.00002 | 1.00031 | 1.00002 | 0 / 0 |

### 5. Memory a cheater frees undetected, % of the challenged layout (estimate; T_h = 1.943 ms measured here)
Rebuild after the nonce: s <= (D - 1) T_h min(R, BW) / M, R = the generator's whole-pool rate (measured), full drop (f = 1). On demand: answer = T_h + max(0, reads s w - phi T_h) + kappa kmax lat (KV referees' model), w per hit: strong = counted at the best measured rates, central and weak = the measured kernel; strong and central rebuild a hit block whole when that is cheaper, cached in 80 MB of unchallenged room. Capped at the filler's share (prefill unit 57.5%, decode unit 11.6%). Host offload floor for comparison: 0.54%.
| Generator | after nonce, 1.10 T_h | on demand strong, 1.10 T_h | on demand central, 1.10 T_h | on demand weak, 1.10 T_h | after nonce, 1.30 T_h | on demand strong, 1.30 T_h | on demand central, 1.30 T_h | on demand weak, 1.30 T_h |
|---|---|---|---|---|---|---|---|---|
| xof | 0.342 | 14.055 | 3.098 | 1.657 | 1.025 | 25.877 | 6.877 | 5.208 |
| bf32 | 0.054 | 0.286 | 0.131 | 0.045 | 0.161 | 0.521 | 0.250 | 0.149 |
| bf128 | 0.040 | 0.095 | 0.062 | 0.019 | 0.120 | 0.156 | 0.118 | 0.062 |
| bf512 | 0.032 | 0.073 | 0.044 | 0.005 | 0.097 | 0.097 | 0.088 | 0.015 |
| sbf32 | 0.030 | 0.118 | 0.072 | 0.022 | 0.091 | 0.209 | 0.156 | 0.077 |
| sbf512 | 0.017 | 0.035 | 0.019 | 0.001 | 0.052 | 0.066 | 0.045 | 0.004 |
| s2bf32 | 0.004 | 0.016 | 0.009 | 0.002 | 0.013 | 0.030 | 0.022 | 0.009 |

The larger of the two cheaters, capped at the filler's share, % of the layout:
| Generator | 1.10 T_h, strong | 1.10 T_h, central | 1.10 T_h, weak | 1.30 T_h, strong | 1.30 T_h, central | 1.30 T_h, weak |
|---|---|---|---|---|---|---|
| xof | 14.055 | 3.098 | 1.657 | 25.877 | 6.877 | 5.208 |
| bf32 | 0.286 | 0.131 | 0.054 | 0.521 | 0.250 | 0.161 |
| bf128 | 0.095 | 0.062 | 0.040 | 0.156 | 0.120 | 0.120 |
| bf512 | 0.073 | 0.044 | 0.032 | 0.097 | 0.097 | 0.097 |
| sbf32 | 0.118 | 0.072 | 0.030 | 0.209 | 0.156 | 0.091 |
| sbf512 | 0.035 | 0.019 | 0.017 | 0.066 | 0.052 | 0.052 |
| s2bf32 | 0.016 | 0.009 | 0.004 | 0.030 | 0.022 | 0.013 |
(Capped at the prefill unit's filler share; the decode unit's cap is 11.6%.)

Sensitivity, strong profile on demand: caching room 80 MB (above) against the live demo's whole uncovered remainder (6.03 GB, setup_memory of the matched rows), % of the layout
| Generator | 1.10 T_h, 80 MB | 1.10 T_h, 6.0 GB | 1.30 T_h, 80 MB | 1.30 T_h, 6.0 GB |
|---|---|---|---|---|
| xof | 14.055 | 14.055 | 25.877 | 25.877 |
| bf32 | 0.286 | 0.286 | 0.521 | 0.521 |
| bf128 | 0.095 | 0.097 | 0.156 | 0.177 |
| bf512 | 0.073 | 0.073 | 0.097 | 0.134 |
| sbf32 | 0.118 | 0.118 | 0.209 | 0.216 |
| sbf512 | 0.035 | 0.035 | 0.066 | 0.066 |
| s2bf32 | 0.016 | 0.016 | 0.030 | 0.030 |

### 6. Summary per generator
| Generator | Honest rate, prefill set (GB/s) | GPU share prefill / decode unit | Chunk of 1 slot alone / reply excess (us) | Largest chunk, excess <= 100 us | Rebuild after the nonce (GB/s, whole pool) | Omega: one line from the seed (counted / measured kernel) | Omega with first-hit caching (strong) | Undetected at 1.10 T_h, weak-strong (%) | at 1.30 T_h (%) |
|---|---|---|---|---|---|---|---|---|---|
| pcie | 55.5 | 1.092% / 0.110% | 62 / +6 | 16 slots (2 MiB) | - | - | - | - | - |
| xof | 1413.6 | 0.043% / 0.003% | 18 / +3 | 1024 slots (128 MiB) | 1661 | 2 / 5 | 2 | 1.657 - 14.055 | 5.208 - 25.877 |
| bf32 | 262.0 | 0.231% / 0.015% | 29 / +1 | 128 slots (16 MiB) | 261 | 79 / 161 | 79 | 0.054 - 0.286 | 0.161 - 0.521 |
| bf128 | 192.2 | 0.315% / 0.020% | 34 / +3 | 64 slots (8 MiB) | 195 | 321 / 418 | 242 | 0.040 - 0.095 | 0.120 - 0.156 |
| bf512 | 153.4 | 0.395% / 0.025% | 58 / +24 | 64 slots (8 MiB) | 156 | 1290 / 1719 | 311 | 0.032 - 0.073 | 0.097 - 0.097 |
| sbf32 | 144.3 | 0.420% / 0.027% | 38 / +6 | 64 slots (8 MiB) | 147 | 214 / 305 | 193 | 0.030 - 0.118 | 0.091 - 0.209 |
| sbf512 | 82.5 | 0.735% / 0.046% | 93 / +60 | 32 slots (4 MiB) | 84 | 5166 / 5305 | 581 | 0.017 - 0.035 | 0.052 - 0.066 |
| s2bf32 | 20.8 | 2.908% / 0.181% | 56 / +16 | 4 slots (512 KiB) | 21 | 1967 / 2194 | 1362 | 0.004 - 0.016 | 0.013 - 0.030 |

Reads per block per challenge (lambda = lines per block x share of the layout read): bf32 0.88, bf128 3.52, bf512 14.07, sbf32 0.88, sbf512 14.07, s2bf32 0.88
bf512 in chunks of 64 slots: 54.7 us of generation per chunk at the prefill-set rate; 237 chunks per average prefill reset step; a gate per chunk at 2.36-2.64 us (cited) adds 4.3-4.8% to the reset time (estimate)

### 7. Cross-check by board (medians over each board's rounds; the tables above pool both)
| Board | Challenge alone (us) | xof prefill set / whole pool (GB/s) | bf32 prefill set / whole pool (GB/s) | bf128 prefill set / whole pool (GB/s) | bf512 prefill set / whole pool (GB/s) | sbf32 prefill set / whole pool (GB/s) | sbf512 prefill set / whole pool (GB/s) | s2bf32 prefill set / whole pool (GB/s) | bf512 per line, kernel (ns) |
|---|---|---|---|---|---|---|---|---|---|
| board c | 1961.6 | 1412.9 / 1678.5 | 262.7 / 261.5 | 192.4 / 194.6 | 152.9 / 156.1 | 144.0 / 146.8 | 82.5 / 83.5 | 20.8 / 20.9 | 82.6 |
| first board (no label) | 1927.6 | 1414.3 / 1643.5 | 261.3 / 260.0 | 192.2 / 194.4 | 153.6 / 156.5 | 145.0 / 147.1 | 82.6 / 83.7 | 20.9 / 21.0 | 82.4 |

### 8. Bound on the cheater's rebuild (BLAKE3-only generators; assumption: no shortcut through BLAKE3's compression)
Peak: 128 instructions per SM per clock x 132 SMs x 1785 MHz (the rows' maximum SM clock) / 672 instructions per compression = 44.9 G compressions/s, the whole GPU (measured integer issue: 61.1 per SM per clock, incompressible_encodings/nvl_constants). Latency floor: 168 dependent instructions per compression x 4.11 cycles (measured, nvl_constants) = 0.387 us per level of a rebuild. Honest read t = 47.9 ps; honest round 3.24 us; the challenge reads at 2.67 TB/s.
| Generator | One line from the seed: compressions, ns of the whole GPU, x the honest read | Whole block per read (reads per block): compressions, x the honest read | Levels in order, latency floor per line (us) | Whole-GPU rate (GB/s) | Rebuilt after the nonce, % of the layout, 1.10 / 1.30 T_h |
|---|---|---|---|---|---|
| xof | 2, 0.0, 1 | - | 1, 0.39 | 2872 | 0.591 / 1.773 |
| bf32 | 94, 2.1, 44 | 94 (0.9), 44 | 6, 2.32 | 479 | 0.098 / 0.295 |
| bf128 | 382, 8.5, 178 | 291 (3.5), 135 | 8, 3.09 | 359 | 0.074 / 0.222 |
| bf512 | 1,534, 34.2, 713 | 364 (14.1), 169 | 10, 3.87 | 287 | 0.059 / 0.177 |
| sbf32 | 254, 5.7, 118 | 254 (0.9), 118 | 11, 4.26 | 261 | 0.054 / 0.161 |
| sbf512 | 6,142, 136.9, 2856 | 692 (14.1), 322 | 19, 7.35 | 151 | 0.031 / 0.093 |
A bound in the sense of AGENTS.md rule 6: peak issue rate, every compression of the rebuild counted, no memory traffic charged. What it rests on: no shortcut through BLAKE3; and no partial-storage strategy better than dropping whole blocks (keeping half a middle stage is measured in section 3; others are not excluded).

## Recommendation, and what the protocol would have to say (a proposal; `SPEC.md` is unchanged)
**Recommendation: `bf512`**, the 32 KiB butterfly (a leaf and 9 stages of keyed BLAKE3 per 64-byte cell, 16 layers of
one slot per block). Reasons, from the tables:
- Its hole stays 4–7× under the host-offload floor against the strongest cheater modelled, at both deadlines and
  with the whole remainder as caching room (sections 5, 6), for 0.4% of a busy prefill unit's GPU time and 0.03% of
  a decode unit's.
- Smaller blocks are rebuilt too cheaply on demand: `bf32` (the 2 KiB slot-layer unit) comes close to the floor at
  1.30 T_h. `bf128` saves a fifth of the honest cost (0.315% against 0.395%) and leaves 1.3–1.6× the hole.
- `sbf512` halves the hole at about twice the honest cost and half the chunk size; it is the reserve if the deadline
  is looser than 1.3 T_h or a better rebuild kernel appears. `s2bf32` leaves about a third of `bf512`'s hole at 7×
  its honest cost, 7× the verifier's regeneration, and chunks of 4 slots; the Sloth asymmetry (slow roots, fast
  squaring) buys nothing for filler, which nobody decodes.

What the protocol would have to say (proposal):
1. **Seed.** The verifier draws a fresh 32-byte filler seed per session and gives it to the prover at setup, in place
   of the filler bytes (today: the authority's 48 GiB host copy). The seed is not secret; it fixes the bytes. The
   record (§4) names the construction (`bf512`, its domain and parameters) and holds the seed, or its hash, in place
   of the per-segment filler digests; the verifier recomputes any filler byte. A seed the prover could choose would
   not weaken the filler (it is a keyed PRF), but a verifier's seed costs nothing and removes the question.
2. **Fixed by seed and address.** Block b of the KV pool is the butterfly over the cells of slot b / 4, layers
   16 (b mod 4) to 16 (b mod 4) + 15; the pad and the unused tails of the prover's own buffers are 32 KiB blocks of
   consecutive bytes, numbered by region and offset. A slot gets the same bytes at every reset; no reset counter or
   step enters the bytes, so the verifier needs nothing beyond the reset list it already has. Blocks never cross a
   slot, so resets stay per slot (§3.2). The 32-byte entries of the digest array (`hid`, 12.6 MB) are too small for a
   block: keep their host copy, or make them `xof` and accept their 0.013% of the layout at Ω ≈ 2.
3. **Resets in chunks with gates.** The prover generates the step's resets on the GPU in the forward's stream before
   the forward (as now), in chunks of at most 64 slots (8 MiB; section 2: reply excess under 0.1 ms), with a gate at
   each chunk boundary; a challenge that arrives during the resets runs at the next boundary. The reply must then say
   how far the resets had got: the step's reset list is ordered (increasing slots), and the gate's position is the
   number of listed slots done. §8.3 needs a row: "a slot in the running step's reset list holds filler if it is
   among the first k listed (k from the gate), else its content at T". The same chunking with gates would also bound
   today's host copy (16 slots per chunk, section 2), at its lower rate and with its 48 GiB of pinned host memory.
   At the 2.36–2.64 µs per gate measured for the live demo's pause gates (`../README.md`), a gate per 8 MiB chunk
   (55 µs of generation) adds 4.3–4.8% to the reset time (estimate); an average prefill reset step (1,988 MB) is 237
   chunks.
4. **Checking.** The verifier checks filler by regenerating it: in the offline audit, the blocks the rerun challenge
   reads (about 14 reads per 32 KiB block per challenge, so nearly every filler block) at the generator's bulk rate
   on its own GPU (0.38 s for pool and pad, section 1). Nothing new is sent online.
5. **A deadline.** These holes assume a reply deadline of 1.1–1.3 T_h. `reply_timeout_ns` is unset today (§14);
   without it no filler construction bounds the hole.

## Running it
From `accounting_protocol/`, with the live demo's environment (`live/README.md`), one GPU job at a time:
```bash
export POE_SCRATCH=<scratch> POE_MODEL_CACHE=<hub cache> POE_BOARD_LABEL="board c"
live/job.sh <gpu> compute-sanitizer --tool memcheck python reset_lab/check.py   # and racecheck, synccheck, initcheck
live/job.sh <gpu> python reset_lab/sparse.py --rounds 3 --reps 5
live/job.sh <gpu> python reset_lab/chunk.py --rounds 3 --reps 10
for r in 0 1 2; do live/job.sh <gpu> python reset_lab/bulk.py --rounds 1 --first $r; done
python reset_lab/tables.py                                                         # CPU, from the rows
```
The traces and masks come from the matched runs' private evidence (`python reset_lab/traces.py`,
`python reset_lab/patterns.py`); the shipped `npz` files are what they wrote.

## Files
| Path | What |
|---|---|
| `fill.cu` | the generators (fill a slot list), the cheater's rebuild of single lines from the seed or a saved half-stage, the resident gather |
| `filler.py` | builds `fill.cu` with BLAKE3 from `src/b3k.py` and S2-64 from `incompressible_encodings/demo/decoder/kernels/s2w.cu`; the generators' table and counts; `Reset` |
| `check.py` | CPU oracle (`blake3`, the S2-64 reference) against every kernel on a 5-slot pool |
| `bulk.py`, `chunk.py`, `sparse.py` | the three measurements; `record.py` the row metadata, seeds and the clock and power sampler |
| `traces.py`, `patterns.py` | the reset sets and the occupancy masks of the matched runs, and the challenge reads on them |
| `tables.py` | every table of this README, from the rows |
| `../results/reset_lab/` | rows `bulk-*.json`, `chunk-*.json`, `sparse-*.json`; `sanitizers.txt`; `prefill.npz`, `decode.npz`, `masks.npz` |

## Differences from the measured code
- **Rows of other kernel sources are kept and not used** (`tables.py` section 0 lists them): the earlier attempt's
  bulk row (constructions `xof`, `tree`, `bf32`, `bf128`, `bf512`, seeds under the domain `PoE/KV-reset/v1`), and three
  rows of this study made before two fixes:
  - the earlier attempt's rebuild from a saved half-stage indexed its words with a 32-bit offset, which overflows in a
    full pool (`sparse.py`'s full-size check against a gather caught it; `check.py`'s 5-slot pool cannot); now 64-bit;
  - the first S2-64 leaves ran one thread per cell, 16 roots in series: a line alone took 335 µs to rebuild and a
    1-slot chunk 361 µs, which measured the kernel, not the construction. Now 8 threads per cell (39 µs and 56 µs).
- With the second fix the compiled one-line rebuild of `bf512` became 28% slower (2,056 µs per full prefill batch in
  the earlier row, 2,623 µs now) although its source path did not change. The measured-kernel Ω of `bf512` (1,719) is
  that much above the earlier build's; the counted figures (strong cheater) do not depend on it.
- The first board's rows carry no board label: `record.py` gained `POE_BOARD_LABEL` after them, so they record the
  earlier `record.py`. Board c's rows record the label.
- The chunk measurement's "alone" times run from the host's enqueue of a Python launch; the reply excess is the
  measure of a hold. The challenge runs on a stand-in layout with the live page count (no model loaded), so its time
  (1.94 ms) is below the live demo's 2.07–2.10 ms; the undetected shares scale about linearly with it (+7–8% at the
  live time).
- The generators ran at the full SM clock (1,785 MHz, 350–370 W); during serving at the cap they would share the
  power budget with the forward.
