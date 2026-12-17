# Can the challenge start while the forward stops?

**H100 NVL microbenchmarks with synthetic weights, KV and challenge memory.** The question is whether
the first available SMs can carry enough of the challenge to remove the pause from a verifier's deadline.

**Keep the stock cut.** Across the tested shapes, waiting at its gate gave the lowest
observed maximum for a full reply. Starting early moved the median closer to idle on long prefill, but the longest full
prefill and decode replies got slower. The benefit depended on the operation. The last attention piece
kept most SMs busy until almost the same time. In a gate-up GEMM piece many SMs could take lanes well
before the last one did. Starting early also competes with the work needed to reach the gate.

**Use in-tile checks selectively.** The cooperative output and down projections on the full prefill
step are the strongest candidates. They parked quickly at little added cost. The pingpong kernels,
including gate-up, paid a much larger cost even when no stop was requested. Attention remains the
place to target for a tighter prefill tail. The estimate below covers a key block's work. The extra cost
and drain time of an interruptible FA3 kernel remain open.

**Keep the deadline open.** These are GPU timings with a known test nonce. In the
[live responder](../live/responder.py) the effective nonce includes the parked gate. The experiment
cannot tell the live responder that gate in advance. A live early start would need a way to bind the
correct state and nonce before any lane starts. No serving path or specification was changed.

![Median share of SMs running a challenge lane against time, with quartile bands](starts.svg)

[Open the offline explorer](curves.html) locally to switch workloads, cuts and individual calls and
read the SM and lane percentages at a given time. The [supporting tables](TABLES.md) include thresholds,
all prefix comparisons, missed requests, probe effects, timings without stops and the job records.

## Results

<!-- measured tables -->

Measured on board c, NVIDIA H100 NVL, 400 W. Job `local-20261216-234026-2507305` measured the challenges. A separate job measured the GEMMs below. Values are medians [25th, 75th percentiles] across trials unless marked otherwise.

### How many SMs are needed?

4,224 lanes, 600 rounds, a fixed 80 GiB synthetic image. 48 shuffled rounds. The keyed root includes the final copy to mapped memory. The register blockers ran through publication. Every logged run used exactly the requested set size with no blocked SM among the lane stamps.

| Available SMs | Full root, ms | p99 / max, ms | Paired ratio to idle | Time to 90% of lanes, µs¹ |
| --- | --- | --- | --- | --- |
| 132 | 2.118 [2.101, 2.128] | 2.170 / 2.178 | 1.00 [1.00, 1.00] | 5 [5, 5] |
| 99 | 2.231 [2.207, 2.256] | 2.360 / 2.377 | 1.06 [1.05, 1.07] | 1,222 [1,219, 1,229] |
| 66 | 2.445 [2.419, 2.489] | 2.975 / 3.259 | 1.16 [1.15, 1.18] | 1,041 [1,038, 1,061] |
| 33 | 4.494 [4.432, 4.620] | 5.908 / 6.217 | 2.13 [2.11, 2.17] | 2,832 [2,808, 2,914] |

¹ Starts come from separate logged runs. A block has 512 threads, 16 warps and 56 registers per thread. 2 blocks fit per SM, or 32 lanes. A third needs 86,016 registers in total. The SM has 65,536.

### When does a shorter prefix help?

Idle board. The short launch computes only the fixed prefix and hashes it. The last two columns instead follow the logical prefix in a logged full launch, before hashing. Those times exclude the work of producing a partial root.

| Share | k | Short launch to root, ms | p99 / max, ms | Prefix ready in full launch, ms | Lead over last lane, µs |
| --- | --- | --- | --- | --- | --- |
| 50% | 2,112 | 1.069 [1.064, 1.077] | 1.151 / 1.205 | 1.914 [1.906, 1.931] | 54 [46, 63] |
| 80% | 3,380 | 1.781 [1.766, 1.798] | 1.992 / 2.111 | 1.947 [1.939, 1.953] | 22 [15, 37] |
| 90% | 3,802 | 1.892 [1.877, 1.904] | 1.937 / 1.940 | 1.948 [1.943, 1.958] | 20 [12, 37] |
| 100% | 4,224 | 2.118 [2.101, 2.128] | 2.170 / 2.178 | 1.971 [1.959, 1.991] | 0 [0, 0] |

### Do most SMs start early?

64 request offsets per cut. Time from request to the first logged claim on the stated share of all board SMs, in µs. “All” can be infinite when a launch skips some SMs. The last column counts runs where every SM took work. A start means the SM ran a challenge warp. It can still be running forward work.

| Shape | Cut | 10% of SMs | 50% | 90% | All | All seen / parks |
| --- | --- | --- | --- | --- | --- | --- |
| 32k | uncut | 17,687 [9,712, 25,427] | 18,053 [10,049, 25,780] | 18,065 [10,175, 25,807] | 18,149 [10,179, 25,896] | 64/64 |
| 32k | per kernel | 3,773 [410, 9,407] | 3,972 [495, 9,758] | 3,994 [530, 9,874] | 6,583 [2,324, 14,373] | 54/64 |
| 32k | stock | 121 [10, 328] | 124 [10, 331] | 138 [14, 343] | 228 [114, 356] | 64/64 |
| 40k | uncut | 20,201 [10,554, 29,752] | 20,558 [10,944, 30,111] | 20,568 [11,176, 30,118] | 20,816 [11,179, 30,365] | 64/64 |
| 40k | per kernel | 3,959 [713, 12,435] | 4,165 [888, 12,798] | 4,317 [908, 13,056] | 8,456 [2,941, 18,359] | 55/64 |
| 40k | stock | 131 [10, 309] | 135 [10, 311] | 158 [12, 330] | 238 [130, 331] | 64/64 |
| 40k short | uncut | 20,240 [10,603, 29,615] | 20,597 [10,958, 30,022] | 20,611 [11,221, 30,032] | 20,857 [11,226, 30,234] | 64/64 |
| 40k short | per kernel | 3,935 [237, 11,846] | 4,021 [253, 12,178] | 4,117 [302, 12,462] | 8,770 [2,568, 17,933] | 54/64 |
| 40k short | stock | 149 [14, 407] | 159 [14, 411] | 181 [44, 413] | 240 [135, 414] | 64/64 |
| decode | uncut | 152 [8, 330] | 258 [60, 437] | 352 [156, 529] | 426 [224, 586] | 64/64 |
| decode | per kernel | 11 [7, 71] | 14 [7, 180] | 58 [12, 272] | 136 [14, 337] | 64/64 |
| decode | stock | 12 [8, 37] | 14 [8, 45] | 18 [11, 52] | 19 [12, 53] | 64/64 |

### Where do the stragglers show up?

40k isolated calls. Time to a claim on the indicated share of SMs, in µs. The gap is the within-trial time from the 90% mark to the last SM. Saving is from separate, unlogged pairs, including the park. The pieces and full interruptible GEMMs differ in size.

| Operation | Logged parks | 50% | 90% | All | Last 10% gap | Saved, µs |
| --- | --- | --- | --- | --- | --- | --- |
| Final attention piece | 16 | 384 [202, 582] | 386 [204, 585] | 387 [205, 586] | 1 [1, 1] | 19 [0, 34] |
| Stock gate-up piece | 16 | 61 [7, 197] | 75 [7, 214] | 249 [178, 293] | 134 [72, 174] | 155 [39, 199] |
| Gate-up, tile boundary | 16 | 21 [7, 26] | 32 [7, 40] | 55 [39, ∞] | 6 [2, ∞] | 155 [-56, 1,821] |
| Gate-up, in-tile | 16 | 10 [7, 14] | 11 [7, 15] | 19 [17, ∞] | 4 [2, ∞] | -26 [-66, 773] |
| SiLU and multiply | 16 | 11 [10, 12] | 13 [13, 15] | 15 [14, 16] | 1 [1, 2] | 205 [128, 248] |
| Activation quantization | 16 | 26 [21, 29] | 28 [23, 32] | 29 [25, 34] | 2 [1, 2] | 45 [13, 80] |

### Does overlap shorten a full reply?

Unlogged, matched offsets where both trials parked. Wait starts the challenge at the gate. Early starts as soon as the protected KV window permits. “Both” is the later of root and park in the early trial. Savings are wait minus both within each pair. The idle column comes from full challenges interleaved with that shape.

| Shape | Cut | Pairs | Idle, ms | Wait, ms | Early root, ms | Both, ms | Saved, µs | Faster pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32k | uncut | 64 | 2.223 [2.207, 2.251] | 20.691 [12.185, 28.390] | 20.424 [11.911, 27.764] | 20.424 [11.911, 27.764] | 276 [-139, 653] | 42 |
| 32k | per kernel | 64 | 2.223 [2.207, 2.251] | 7.054 [4.097, 11.366] | 6.126 [3.010, 10.497] | 6.126 [3.067, 10.497] | 406 [167, 1,468] | 54 |
| 32k | stock | 64 | 2.223 [2.207, 2.251] | 2.495 [2.377, 2.617] | 2.364 [2.277, 2.502] | 2.364 [2.277, 2.502] | 112 [-29, 199] | 46 |
| 40k | uncut | 64 | 2.231 [2.219, 2.254] | 22.903 [13.539, 32.422] | 22.890 [13.079, 31.995] | 22.890 [13.079, 31.995] | 221 [33, 559] | 49 |
| 40k | per kernel | 64 | 2.231 [2.219, 2.254] | 8.746 [4.696, 15.230] | 6.952 [3.353, 15.023] | 6.952 [3.600, 15.023] | 458 [101, 1,096] | 54 |
| 40k | stock | 64 | 2.231 [2.219, 2.254] | 2.515 [2.342, 2.671] | 2.401 [2.306, 2.575] | 2.401 [2.306, 2.575] | 50 [-49, 183] | 37 |
| 40k short | uncut | 64 | 2.224 [2.215, 2.239] | 23.433 [13.924, 32.836] | 22.347 [13.348, 32.195] | 22.347 [13.348, 32.195] | 430 [61, 770] | 50 |
| 40k short | per kernel | 64 | 2.224 [2.215, 2.239] | 7.960 [4.082, 14.790] | 6.848 [2.960, 14.784] | 6.848 [3.246, 14.784] | 512 [49, 1,367] | 51 |
| 40k short | stock | 64 | 2.224 [2.215, 2.239] | 2.508 [2.307, 2.634] | 2.401 [2.308, 2.531] | 2.401 [2.308, 2.531] | 78 [-27, 188] | 42 |
| decode | uncut | 64 | 2.223 [2.209, 2.235] | 2.595 [2.418, 2.790] | 2.505 [2.325, 2.689] | 2.505 [2.325, 2.689] | 109 [68, 143] | 62 |
| decode | per kernel | 64 | 2.223 [2.209, 2.235] | 2.348 [2.247, 2.544] | 2.281 [2.224, 2.430] | 2.281 [2.224, 2.430] | 79 [18, 128] | 56 |
| decode | stock | 64 | 2.223 [2.209, 2.235] | 2.235 [2.213, 2.258] | 2.248 [2.214, 2.323] | 2.248 [2.214, 2.323] | -3 [-78, 27] | 30 |

### What happens in the tail?

Stock cut. Sample p99 and maximum, in ms. No value is a bound or a proposed deadline. Offsets were paired by time. The gate can change if the two forward replays progress at different rates.

| Shape | Wait p99 / max | Early root p99 / max | Both p99 / max | Same gate pairs | Saved at same gate, µs | Both minus idle, ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32k | 2.835 / 2.882 | 2.714 / 2.739 | 2.714 / 2.739 | 43/64 | 137 [42, 200] | 0.141 |
| 40k | 2.908 / 2.912 | 2.958 / 3.111 | 2.958 / 3.111 | 41/64 | 11 [-46, 120] | 0.171 |
| 40k short | 2.895 / 2.938 | 2.827 / 2.871 | 2.827 / 2.871 | 45/64 | 115 [2, 188] | 0.177 |
| decode | 2.309 / 2.330 | 2.430 / 2.461 | 2.430 / 2.461 | 61/64 | -3 [-84, 27] | 0.026 |

### What about partial replies under the stock cut?

In the first two timing columns the grid size is chosen before launch. The final column is the lead of the last required checkpoint over the last full-grid checkpoint in the same trace. A smaller launch and an early return from a full launch are different experiments.

| Shape | k | Wait, ms | Early root, ms | Both, ms | Saved, µs | Full-grid lead, µs |
| --- | --- | --- | --- | --- | --- | --- |
| 32k | 2,112 | 1.454 [1.361, 1.646] | 2.050 [1.651, 2.250] | 2.050 [1.651, 2.250] | -523 [-660, -281] | 62 [47, 110] |
| 32k | 3,380 | 2.161 [2.018, 2.246] | 2.208 [2.052, 2.351] | 2.208 [2.052, 2.351] | -41 [-220, 85] | 16 [4, 83] |
| 32k | 3,802 | 2.240 [2.147, 2.391] | 2.343 [2.127, 2.442] | 2.343 [2.127, 2.442] | -65 [-207, 153] | 9 [1, 73] |
| 32k | 4,224 | 2.495 [2.377, 2.617] | 2.364 [2.277, 2.502] | 2.364 [2.277, 2.502] | 112 [-29, 199] | 0 [0, 0] |
| 40k | 2,112 | 1.456 [1.342, 1.640] | 1.998 [1.603, 2.309] | 1.998 [1.603, 2.309] | -397 [-781, -259] | 57 [47, 88] |
| 40k | 3,380 | 2.225 [2.075, 2.379] | 2.178 [2.022, 2.396] | 2.178 [2.022, 2.396] | 7 [-107, 138] | 21 [3, 60] |
| 40k | 3,802 | 2.241 [2.095, 2.397] | 2.330 [2.189, 2.485] | 2.330 [2.189, 2.485] | -44 [-191, 66] | 9 [0, 44] |
| 40k | 4,224 | 2.515 [2.342, 2.671] | 2.401 [2.306, 2.575] | 2.401 [2.306, 2.575] | 50 [-49, 183] | 0 [0, 0] |
| 40k short | 2,112 | 1.470 [1.318, 1.669] | 2.004 [1.646, 2.365] | 2.004 [1.646, 2.365] | -499 [-778, -228] | 52 [40, 98] |
| 40k short | 3,380 | 2.157 [2.039, 2.393] | 2.147 [2.007, 2.304] | 2.147 [2.007, 2.304] | 61 [-124, 153] | 9 [3, 42] |
| 40k short | 3,802 | 2.222 [2.109, 2.433] | 2.312 [2.168, 2.525] | 2.312 [2.168, 2.525] | -41 [-216, 131] | 5 [0, 33] |
| 40k short | 4,224 | 2.508 [2.307, 2.634] | 2.401 [2.308, 2.531] | 2.401 [2.308, 2.531] | 78 [-27, 188] | 0 [0, 0] |
| decode | 2,112 | 1.237 [1.226, 1.256] | 1.855 [1.638, 1.909] | 1.855 [1.638, 1.909] | -615 [-664, -395] | 34 [8, 80] |
| decode | 3,380 | 1.967 [1.939, 2.000] | 2.094 [2.016, 2.163] | 2.094 [2.016, 2.163] | -136 [-202, -40] | 9 [0, 44] |
| decode | 3,802 | 2.034 [2.002, 2.055] | 2.171 [2.112, 2.231] | 2.171 [2.112, 2.231] | -128 [-212, -78] | 9 [0, 44] |
| decode | 4,224 | 2.235 [2.213, 2.258] | 2.248 [2.214, 2.323] | 2.248 [2.214, 2.323] | -3 [-78, 27] | 0 [0, 0] |

### What does a check inside a GEMM tile buy?

Job `local-20261216-233341-2504321`. 21 interleaved no-stop rounds. 64 native requests per method and matrix. Times are host request to observed park. Step cost includes polling, coordination, instrumentation, the gate and empty resume. Redo is the abandoned fraction of padded K work, per observed step park.

| Rows · GEMM · tile | Step vs vLLM, % | Step vs tile, % | Tile park, µs | Step park, µs | Step max, µs | Redone, % |
| --- | --- | --- | --- | --- | --- | --- |
| 8,192 qkv 128×128 | 26.96 [26.55, 27.99] | 17.96 [17.71, 18.15] | 39.2 [25.9, 46.4] | 9.2 [8.4, 11.8] | 15.2 | 1.23 [1.10, 1.31] |
| 8,192 o 256×128 | 1.11 [1.06, 1.15] | -1.86 [-1.95, -1.81] | 51.6 [27.4, 71.4] | 11.4 [9.1, 13.6] | 18.5 | 4.43 [2.64, 6.68] |
| 8,192 gu 128×128 | 36.68 [33.04, 38.00] | 32.96 [29.25, 37.08] | 38.5 [29.0, 45.0] | 12.0 [9.5, 13.0] | 80.1 | 0.25 [0.23, 0.25] |
| 8,192 down 256×128 | 0.40 [0.39, 0.50] | -0.65 [-0.73, -0.62] | 160.8 [113.8, 212.6] | 12.9 [9.4, 14.0] | 20.9 | 4.98 [3.06, 6.34] |
| 8,184 qkv 128×128 | 26.98 [26.40, 27.22] | 17.71 [17.40, 17.86] | 37.9 [31.9, 45.3] | 9.0 [8.3, 12.1] | 22.8 | 1.19 [1.10, 1.24] |
| 8,184 o 128×128 | 22.21 [21.94, 22.35] | 15.15 [14.79, 15.39] | 41.5 [33.4, 57.3] | 8.8 [8.4, 11.5] | 13.3 | 2.35 [1.71, 3.04] |
| 8,184 gu 128×128 | 33.62 [31.22, 36.50] | 28.12 [25.44, 32.58] | 37.3 [30.7, 42.3] | 10.8 [9.1, 12.8] | 76.7 | 0.24 [0.23, 0.25] |
| 8,184 down 128×128 | 21.17 [20.31, 23.04] | 19.47 [18.16, 21.24] | 114.5 [92.7, 127.6] | 10.2 [8.6, 12.2] | 17.1 | 2.46 [2.04, 3.07] |

All 1,024 of 1,024 request trials matched vLLM byte for byte, including 64 that missed the gate. 8/8 forced stops had only complete tiles or untouched output before resume and matched the reference afterwards.

### How short could an attention step be?

Estimated from the installed FA3 binary. The same final causal query piece ran at two key lengths. Full and shorter call times include the surrounding device markers, with no concurrent waiter. The slope divides their paired time difference by the change in key blocks. It assumes linear cost and equal fixed overhead. Neither a step check nor an attention restart was implemented.

| Shape | Queries | Tile Q × K | Blocks long / short | Long, µs | Short, µs | Long / blocks, µs | Slope, µs per block |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32k | 256 | 128 × 192 profiled | 171 / 139 | 666 [648, 678] | 536 [519, 549] | 3.90 [3.79, 3.96] | 3.81 [3.32, 4.70] |
| 40k | 256 | 128 × 192 assumed | 214 / 182 | 790 [781, 808] | 699 [677, 713] | 3.69 [3.65, 3.78] | 3.05 [2.28, 3.71] |
| 40k short | 248 | 128 × 192 assumed | 214 / 182 | 807 [793, 826] | 694 [675, 702] | 3.77 [3.71, 3.86] | 3.57 [3.10, 3.99] |

CUPTI returned the query and key tile sizes at 32k. Where no matching kernel name was recorded, the block count and time per block assume that same tile. The call times themselves were measured in every row.

<!-- end measured tables -->

## How to read these measurements

- **Idle time.** Use the idle challenge measured in the same experiment. The capacity study alternates
  small and large grids on an otherwise idle board. The in-forward study interleaves an idle full reply
  with every round. The clock distributions differ. Subtracting an idle time from a different board or
  run can make the apparent pause misleading.
- **A start is a scheduling observation.** The first warp claiming a lane on an SM is observable.
  That SM may still host a forward block. A high-priority stream can take newly available resources,
  and a launched block can delay the remaining forward or the gate itself. Some SMs never take a lane
  in a given trial because others do more work. The trace cannot timestamp the exact end of every
  forward block.
- **Capacity and bandwidth.** The comparison with half the SMs available shows a modest penalty even
  though the grid needs another wave. With a quarter available the penalty grows substantially.
  This is consistent with the lane time changing with concurrent load. It does not isolate a unique
  bandwidth limit. Each resident blocker occupies the SM's register file, waits with one polling
  thread and leaves after the root is published. The reduced capacity also applies to the hash.
- **Interpret the differences as paired observations.** The same offset can land in different
  operations across replays. The stock table also shows same-gate pairs. A difference of medians
  need not equal a median paired saving. In particular, the same-gate early benefit at the longest
  full prefill length was small. Tail observations come from a finite sample. Misses remain in the
  rows and are counted in the appendix. A miss excludes both trials from a timing pair.
- **The probe changes timing.** The unlogged response uses the original lane body. The separate
  trace records the timer and SM in the warp's first thread after a successful claim and the timer
  after the final checkpoint. The register limit keeps the same occupancy and room for the gate.
  Traced and untraced roots still differed, especially under restricted capacity. Within-trace
  checkpoint leads are paired. Never subtract a traced checkpoint time from an unlogged root to
  infer hashing cost.

## How it was measured

[The pause lab](../pause_lab/README.md) supplies the synthetic Qwen layer, FP8 weights and KV,
vLLM CUTLASS calls and installed FA3. Each graph contains consecutive layers with different weights.
The measured interval runs from just after attention to the next attention gate. The uncut option has
only that endpoint. Per-kernel adds a gate after each exposed operation, including between SiLU and
quantization and between RoPE and query quantization. An opaque vLLM call can still contain several
kernels. The stock option is the pause lab's GEMM and elementwise row pieces plus query chunks in
prefill, and capped sequence groups with GEMM gates in padded decode. The appendix prints the exact
plans, batch order and shape for each run. Isolated calls omit the rest of the forward. Decode uses
vLLM's own small-matrix kernels. The interruptible schedules implement prefill shapes.

The early and wait trials use separate prewarmed CUDA graphs on normal and high-priority streams.
A bounded trigger runs first on the high-priority stream. It starts the request on the GPU clock
at a jittered offset in the measured interval and writes the mapped stop word. The first responding
gate records its time, waits for the root and releases the forward. All handshakes run independently
of Python. This measures a pre-armed path. Host submission, deriving a gate-specific nonce, the
witness and network are excluded. The isolated native GEMM test below uses a different clock and
request path.

**Protected writes.** Only activation work may overlap the challenge. The gate immediately before
the KV update and the early trigger compete for the same device word. If the trigger wins, the
forward must park before passing that gate. If the forward wins, the challenge waits until the
post-write marker. When the only gate is after attention, the entire interval up to KV completion
is reserved for the forward. The rows record both ends of this interval and check that the challenge
is wholly outside it. The benchmark reads a separate immutable image through a permuted page table.
There are no concurrent resets, copies of challenged data or commits. The checks exercise the
scheduling rule, without testing correctness on a mutating live image.

**Trials.** Each cut or isolated operation gets a control without the waiter and one with the waiter
but no stop. The latter sets the scale for stratified request times. Within each offset the order
of early and wait trials, prefix lengths and the full logged launch is randomized. The prefill and
decode series include full output checks against the corresponding uninterrupted plan before timing.
A fixed public test vector permits a comparison of every published response with CPU keyed BLAKE3
over the reference checkpoints from [chal.py](../src/chal.py). The final short hash chunk is handled
explicitly. The logged full runs keep exact per-lane start and finish times in nanoseconds relative
to the request, plus the SM ID. Each archive is indexed by the JSON trial's `trace` and then by
logical lane. The JSON includes the archive digest.

**Inside a tile.** The lab's scheduler warp relays the mapped stop request. An elected producer in
the cluster reads the relay before each K step and shares the cumulative grant count with both CTAs.
On a stop the count freezes. Producers and MMA consumers drain the granted prefix. An incomplete
output tile never reaches the store. The original resume kernel starts at the last incomplete tile
and repeats its prefix. Redo counts those issued K steps across CTAs, including padded rows. Forced
stops verify complete output tiles and untouched poison before resume. The separate native trial
measures from a host store to observing the post-GEMM gate, including notification. An observed gate
can follow a GEMM that already finished. The appendix gives the subset with post-submission requests
and actual partial tiles.

## Partial replies · proposal for review

For each requested share the benchmark rounds the number of lanes up to a whole lane.
A shorter grid helps most when its size is known before launch. In a full launch the logical prefix
can still include a straggler. An actual return at that point would also need a way to finalize and
hash the complete prefix while the other lanes remain in flight. These runs did not implement that
path. In the stock trials even the deliberately shorter grid could be faster after waiting for the
gate than when competing with the forward.

- **Prefix.** State `k` explicitly. Cover every logical lane `0 ≤ L < k` in order, over all its
  checkpoints. Bind the length, challenge, account state and reply to the same transcript. Each
  slice has its own counter, with `L = i·G + g`. A global fastest subset would let the prover pick
  omissions. The verifier would need to reconstruct the exact requested prefix.
- **Budget.** A verifier would need to define eligible prefixes, who can select one and when, how
  often an exception may be used, how to charge omitted lanes and how to handle bursts, retries and
  exhausted budgets. Selection after seeing work would need its own analysis. Check the effect on
  detection for each slice before setting any allowance.
- **Deadline.** Define a separate deadline for each permitted `k`, measured from the original
  challenge. Require the complete authenticated reply by that deadline, with explicit handling of
  late or missing replies. Calibrate on end-to-end honest serving tails, including state binding,
  hashing and transport. No budget or deadline is selected here.

## What failed and what remains open

- Starting early did not reliably reduce the slowest stock replies. An expensive GEMM check on
  every step is a poor general trade for an infrequent stop.
- The first reduced probe run returned a Python error while recording decode context lengths.
  The partial rows are retained in `small/`. The corrected run in `checked/` completed under
  memcheck. [The job table](TABLES.md#jobs-and-checks) distinguishes the host failure from the
  sanitizer results.
- The profiler returned matching FA3 tile names only for the first full prefill shape. All other
  key-step estimates explicitly assume that tile size. No source build of FA3 was used.
- Open questions include the live nonce and state rule, pressure from other serving work, different
  challenge images and nonces, and the actual cost of stopping and restarting attention.

## Reproducing the results

Run from `accounting_protocol/`. The analysis needs NumPy. The harness tests also use the target
torch and vLLM environment, including its CUTLASS headers.

```bash
export CUDA_VISIBLE_DEVICES=""
python fast_start/tables.py
python fast_start/tables.py --all
python fast_start/tables.py --check
python fast_start/curves.py
python fast_start/test_start.py
python fast_start/tile_test.py
python pause_lab/test_prefill.py
PYTHONPATH=live:src python live/test_protocol.py
```

For a new measurement, use an idle scheduled board and a fresh output directory with the matching
environment. Set `POE_SCRATCH`, `POE_MODEL_CACHE`, `POE_BOARD_LABEL` and `GPU` before running.
Keep job starts, exits, memory queries and fresh allocations out of neighboring timed windows.
Run each reduced check first, inspect its outcome and stop after any GPU fault or hang.

```bash
set -euo pipefail
mkdir -p "$POE_SCRATCH/lab-fast-start"
out="$POE_SCRATCH/lab-fast-start/new"
mkdir "$out"
live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 python fast_start/tile.py "$out/tile_small.json" --small
live/job.sh "$GPU" python fast_start/tile.py "$out/tile.json"
live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 python fast_start/study.py "$out/checked" --small
live/job.sh "$GPU" python fast_start/study.py "$out/run"
```

## Files

- `probe.cu`, `probe_ext.py` and `probe.py` build and launch the challenge, trace, trigger, gates and blockers.
- `stimuli.py` and `study.py` construct and time the forwards and isolated operations.
- `tile_ext.py` and `tile_step.cuh` generate private CUTLASS changes in scratch. `tile.py` runs the GEMM study.
- `metrics.py`, `tables.py`, `tile_tables.py` and `curves.py` analyze the [raw rows](../results/fast_start/).
  `tables.py --write` refreshes the measured section and appendix. `curves.py --write` regenerates the
  figure and offline explorer from the rows and `explorer.template`.
- `memcheck.py` extracts the sanitizer summary and job ID from each log. `test_start.py` and
  `tile_test.py` check the analysis, harness and records on CPU.

## Differences from the measured code

The incomplete reduced run used the earlier `stimuli.py` that supplied `contexts` twice while building
metadata. The correction nests the input arguments under `inputs`. The GPU sources are identical.
The benchmark recorded an earlier version of `live/cut.py`. The [archived source](fixtures/cut.py.txt)
matches its recorded SHA-256. The CPU test reads that file when checking the original trials.
The live worker now uses [the updated module](../live/cut.py). The table and chart generators read
the measurements afterwards.
