# Side by side: the challenge on part of the board while prefill runs on the rest

**H100 NVL microbenchmark with synthetic weights, KV and challenge image. No engine, no serving.**

Prefill is limited by compute, and the lane128 challenge by memory bandwidth
([fast start](../fast_start/README.md): 99 SMs finish it in 1.06× the whole board's time). So the two might share
the board: the challenge on some SMs, the forward still computing on the others. This study measures the physics
that idea rests on:

1. How fast is the challenge on a fixed part of the board, alone and with prefill kernels running on the rest?
2. Can a leaner challenge kernel, with more lanes on each SM, reach whole-board speed on fewer SMs?
3. What does the forward lose while the challenge runs beside it?

It does not measure how the challenge would get those SMs at the moment a request arrives. Today's prefill kernels
fill every SM's registers, so the two cannot share an SM, and an attention piece holds every SM until it ends
([fast start](../fast_start/README.md#where-do-the-stragglers-show-up)). See "What this means" below.

**No gain on this board. The likely reason: the challenge and the forward share one clock.** The board's SMs
run at one clock, set by its 400 W power cap. With prefill kernels running on the other SMs the clock drops: with
attention beside it, the challenge's SMs ran at a median 1,138–1,289 MHz, with the gate-up GEMM 723–977 MHz, against
1,418–1,556 MHz with nothing beside it (all measured, tables below). The challenge slows with the clock.

- **On 96 SMs beside attention** the challenge took 2.56–2.60 ms (median, three kernel variants), 1.19–1.20× the
  stock kernel on the whole idle board. On 64 SMs, 2.96 ms at best (1.37×); on 32 SMs, 4.7 ms or more.
- **A leaner kernel helps on part of the board.** With K in shared memory and 48 lanes per SM (`k3`), 64 idle SMs
  finished all lanes in 2.24 ms (1.04×), against 3.14 ms for the stock kernel. On the whole board the lean kernels
  took 1.98–2.04 ms against 2.16 ms (0.92–0.95×). Two lanes per warp did not help once registers spilled (`p2k3`).
- **The forward loses on fewer SMs, roughly in proportion.** Whole-layer attention took 19.2 ms on 132 SMs,
  23.3 ms on 100 and 32.9 ms on 68 (its grid is sized for 132). While the challenge ran beside it, the forward
  lost up to a further 2.7 ms per challenge (medians by case; several cases are within noise).

So running the challenge beside prefill is no faster than stopping the forward at the stock cut's gate, which
gave a median of 2.52 ms and a maximum of 2.91 ms at 40k in the fast-start study, and it needs SMs that are free
at the moment of the request, which today's attention pieces do not give.

## Results

<!-- measured tables -->

Measured on board c, NVIDIA H100 NVL, 400 W. Job `local-20261217-010429-2528093`. 24 rounds, every combination once per round in shuffled order. Values are medians [25th, 75th percentiles] unless marked otherwise.

### Variants

| Variant | Registers | Spill bytes | Blocks per SM | Lanes per SM |
| --- | --- | --- | --- | --- |
| s1: like stock | 62 | 0 | 2 | 32 |
| k3: K shared, 48 lanes/SM | 40 | 0 | 3 | 48 |
| k4: K shared, 64 lanes/SM | 32 | 0 | 4 | 64 |
| p2: 2 lanes/warp, 64 lanes/SM | 64 | 8 | 2 | 64 |
| p2k3: 2 lanes/warp, 96 lanes/SM | 40 | 64 | 3 | 96 |

### The challenge on part of an idle board

Time from the mark before the launch to the mark after it, in ms. The stock kernel on the whole board took 2.156 ms. Ratio: median over that.

| Variant | 32 SMs | 64 SMs | 96 SMs | 132 SMs |
| --- | --- | --- | --- | --- |
| stock (chal.py) | 5.268 (2.44×) | 3.138 (1.46×) | 2.568 (1.19×) | 2.156 (1.00×) |
| s1: like stock | 5.691 (2.64×) | 2.938 (1.36×) | 2.579 (1.20×) | 2.131 (0.99×) |
| k3: K shared, 48 lanes/SM | 3.913 (1.81×) | 2.241 (1.04×) | 2.565 (1.19×) | 2.038 (0.95×) |
| k4: K shared, 64 lanes/SM | 4.575 (2.12×) | 2.931 (1.36×) | 2.533 (1.17×) | 2.020 (0.94×) |
| p2: 2 lanes/warp, 64 lanes/SM | 4.447 (2.06×) | 2.904 (1.35×) | 2.847 (1.32×) | 1.976 (0.92×) |
| p2k3: 2 lanes/warp, 96 lanes/SM | 5.051 (2.34×) | 3.663 (1.70×) | 3.193 (1.48×) | 2.107 (0.98×) |

### 32 SMs for the challenge, the forward on the other 100

Challenge time in ms, from the mark before its launch. The request is when the waiting kernel released it at a random point of a forward iteration; request to start is in µs.

| Variant | Forward on the rest | Challenge, ms | p99 / max, ms | vs idle part | Request to start, µs | vs whole board |
| --- | --- | --- | --- | --- | --- | --- |
| stock (chal.py) | attention | 6.248 [6.197, 6.260] | 6.296 / 6.302 | 1.19 | 3.0 / 4.0 | 2.90 |
| stock (chal.py) | gate-up GEMM | 8.743 [8.430, 8.968] | 9.311 / 9.315 | 1.66 | 4.7 / 7.1 | 4.05 |
| stock (chal.py) | whole layer | 6.735 [6.391, 7.956] | 8.991 / 9.033 | 1.28 | 3.5 / 6.2 | 3.12 |
| s1: like stock | attention | 6.464 [6.430, 6.514] | 6.868 / 6.922 | 1.14 | 3.0 / 3.3 | 3.00 |
| s1: like stock | gate-up GEMM | 8.997 [8.876, 9.200] | 9.500 / 9.503 | 1.58 | 4.6 / 5.8 | 4.17 |
| s1: like stock | whole layer | 6.980 [6.658, 7.554] | 9.618 / 9.625 | 1.23 | 3.1 / 4.4 | 3.24 |
| k3: K shared, 48 lanes/SM | attention | 4.748 [4.720, 4.774] | 4.794 / 4.794 | 1.21 | 3.0 / 3.6 | 2.20 |
| k3: K shared, 48 lanes/SM | gate-up GEMM | 6.595 [6.009, 7.308] | 7.650 / 7.661 | 1.69 | 4.3 / 5.4 | 3.06 |
| k3: K shared, 48 lanes/SM | whole layer | 4.840 [4.801, 5.105] | 7.508 / 7.806 | 1.24 | 3.1 / 4.4 | 2.24 |
| k4: K shared, 64 lanes/SM | attention | 5.132 [5.106, 5.187] | 5.249 / 5.250 | 1.12 | 3.0 / 3.5 | 2.38 |
| k4: K shared, 64 lanes/SM | gate-up GEMM | 7.283 [6.589, 7.921] | 8.204 / 8.235 | 1.59 | 4.4 / 5.8 | 3.38 |
| k4: K shared, 64 lanes/SM | whole layer | 5.220 [5.162, 5.802] | 7.723 / 8.062 | 1.14 | 3.2 / 4.9 | 2.42 |
| p2: 2 lanes/warp, 64 lanes/SM | attention | 5.162 [5.142, 5.200] | 5.465 / 5.508 | 1.16 | 3.0 / 3.5 | 2.39 |
| p2: 2 lanes/warp, 64 lanes/SM | gate-up GEMM | 6.861 [6.523, 7.760] | 8.319 / 8.339 | 1.54 | 4.1 / 6.9 | 3.18 |
| p2: 2 lanes/warp, 64 lanes/SM | whole layer | 5.332 [5.245, 6.237] | 8.199 / 8.338 | 1.20 | 3.1 / 5.2 | 2.47 |
| p2k3: 2 lanes/warp, 96 lanes/SM | attention | 5.453 [5.396, 5.531] | 5.843 / 5.891 | 1.08 | 3.1 / 3.2 | 2.53 |
| p2k3: 2 lanes/warp, 96 lanes/SM | gate-up GEMM | 8.334 [7.722, 8.541] | 9.476 / 9.680 | 1.65 | 4.0 / 6.1 | 3.86 |
| p2k3: 2 lanes/warp, 96 lanes/SM | whole layer | 5.619 [5.484, 6.990] | 8.503 / 8.698 | 1.11 | 3.2 / 5.6 | 2.61 |

### 64 SMs for the challenge, the forward on the other 68

Challenge time in ms, from the mark before its launch. The request is when the waiting kernel released it at a random point of a forward iteration; request to start is in µs.

| Variant | Forward on the rest | Challenge, ms | p99 / max, ms | vs idle part | Request to start, µs | vs whole board |
| --- | --- | --- | --- | --- | --- | --- |
| stock (chal.py) | attention | 3.681 [3.590, 3.719] | 3.795 / 3.800 | 1.17 | 3.0 / 4.0 | 1.71 |
| stock (chal.py) | gate-up GEMM | 5.945 [5.833, 6.025] | 6.638 / 6.808 | 1.89 | 3.9 / 5.3 | 2.76 |
| stock (chal.py) | whole layer | 3.745 [3.716, 3.788] | 5.603 / 5.610 | 1.19 | 3.1 / 4.1 | 1.74 |
| s1: like stock | attention | 3.800 [3.774, 3.820] | 3.875 / 3.883 | 1.29 | 3.0 / 3.3 | 1.76 |
| s1: like stock | gate-up GEMM | 6.084 [5.908, 6.133] | 6.204 / 6.208 | 2.07 | 3.8 / 4.9 | 2.82 |
| s1: like stock | whole layer | 3.829 [3.802, 4.227] | 6.053 / 6.101 | 1.30 | 3.2 / 4.6 | 1.78 |
| k3: K shared, 48 lanes/SM | attention | 2.958 [2.937, 2.972] | 2.985 / 2.986 | 1.32 | 3.1 / 3.3 | 1.37 |
| k3: K shared, 48 lanes/SM | gate-up GEMM | 4.664 [4.481, 4.738] | 4.803 / 4.809 | 2.08 | 3.7 / 5.5 | 2.16 |
| k3: K shared, 48 lanes/SM | whole layer | 2.988 [2.966, 3.024] | 4.595 / 4.685 | 1.33 | 3.2 / 4.4 | 1.39 |
| k4: K shared, 64 lanes/SM | attention | 3.470 [3.461, 3.491] | 3.518 / 3.520 | 1.18 | 3.0 / 3.5 | 1.61 |
| k4: K shared, 64 lanes/SM | gate-up GEMM | 5.299 [5.250, 5.324] | 5.412 / 5.434 | 1.81 | 3.8 / 4.7 | 2.46 |
| k4: K shared, 64 lanes/SM | whole layer | 3.560 [3.500, 4.968] | 5.301 / 5.305 | 1.21 | 3.2 / 4.2 | 1.65 |
| p2: 2 lanes/warp, 64 lanes/SM | attention | 3.506 [3.490, 3.521] | 3.653 / 3.666 | 1.21 | 3.1 / 3.4 | 1.63 |
| p2: 2 lanes/warp, 64 lanes/SM | gate-up GEMM | 5.382 [5.322, 5.422] | 5.487 / 5.489 | 1.85 | 3.7 / 4.6 | 2.50 |
| p2: 2 lanes/warp, 64 lanes/SM | whole layer | 3.598 [3.522, 4.783] | 5.374 / 5.413 | 1.24 | 3.2 / 4.1 | 1.67 |
| p2k3: 2 lanes/warp, 96 lanes/SM | attention | 4.098 [4.074, 4.141] | 4.235 / 4.235 | 1.12 | 3.1 / 3.5 | 1.90 |
| p2k3: 2 lanes/warp, 96 lanes/SM | gate-up GEMM | 6.012 [5.846, 6.072] | 6.200 / 6.204 | 1.64 | 3.6 / 5.4 | 2.79 |
| p2k3: 2 lanes/warp, 96 lanes/SM | whole layer | 4.212 [4.124, 5.654] | 6.137 / 6.137 | 1.15 | 3.2 / 4.1 | 1.95 |

### 96 SMs for the challenge, the forward on the other 36

Challenge time in ms, from the mark before its launch. The request is when the waiting kernel released it at a random point of a forward iteration; request to start is in µs.

| Variant | Forward on the rest | Challenge, ms | p99 / max, ms | vs idle part | Request to start, µs | vs whole board |
| --- | --- | --- | --- | --- | --- | --- |
| stock (chal.py) | attention | 2.772 [2.753, 2.780] | 2.832 / 2.841 | 1.08 | 3.0 / 4.0 | 1.29 |
| stock (chal.py) | gate-up GEMM | 3.353 [3.335, 3.428] | 3.807 / 3.814 | 1.31 | 3.3 / 4.6 | 1.56 |
| stock (chal.py) | whole layer | 2.798 [2.775, 3.178] | 3.436 / 3.439 | 1.09 | 3.0 / 4.5 | 1.30 |
| s1: like stock | attention | 2.557 [2.545, 2.577] | 2.785 / 2.837 | 0.99 | 2.9 / 3.1 | 1.19 |
| s1: like stock | gate-up GEMM | 3.365 [3.244, 3.411] | 3.475 / 3.482 | 1.31 | 3.2 / 4.0 | 1.56 |
| s1: like stock | whole layer | 2.566 [2.541, 2.586] | 3.306 / 3.427 | 1.00 | 2.9 / 3.2 | 1.19 |
| k3: K shared, 48 lanes/SM | attention | 2.596 [2.579, 2.639] | 2.675 / 2.677 | 1.01 | 2.9 / 3.1 | 1.20 |
| k3: K shared, 48 lanes/SM | gate-up GEMM | 3.169 [2.928, 3.226] | 3.652 / 3.763 | 1.24 | 3.2 / 3.9 | 1.47 |
| k3: K shared, 48 lanes/SM | whole layer | 2.652 [2.620, 2.886] | 3.265 / 3.278 | 1.03 | 3.0 / 3.9 | 1.23 |
| k4: K shared, 64 lanes/SM | attention | 2.572 [2.560, 2.597] | 2.613 / 2.614 | 1.02 | 2.8 / 3.1 | 1.19 |
| k4: K shared, 64 lanes/SM | gate-up GEMM | 3.279 [3.197, 3.299] | 3.381 / 3.384 | 1.29 | 3.2 / 3.5 | 1.52 |
| k4: K shared, 64 lanes/SM | whole layer | 2.610 [2.573, 3.126] | 3.311 / 3.316 | 1.03 | 3.0 / 3.9 | 1.21 |
| p2: 2 lanes/warp, 64 lanes/SM | attention | 2.772 [2.754, 2.778] | 2.821 / 2.829 | 0.97 | 2.8 / 3.4 | 1.29 |
| p2: 2 lanes/warp, 64 lanes/SM | gate-up GEMM | 3.425 [3.305, 3.488] | 3.794 / 3.880 | 1.20 | 3.2 / 4.0 | 1.59 |
| p2: 2 lanes/warp, 64 lanes/SM | whole layer | 2.799 [2.763, 3.135] | 3.462 / 3.466 | 0.98 | 2.9 / 4.0 | 1.30 |
| p2k3: 2 lanes/warp, 96 lanes/SM | attention | 3.160 [3.144, 3.168] | 3.205 / 3.209 | 0.99 | 2.9 / 3.1 | 1.47 |
| p2k3: 2 lanes/warp, 96 lanes/SM | gate-up GEMM | 3.736 [3.477, 3.800] | 3.956 / 3.967 | 1.17 | 3.2 / 4.2 | 1.73 |
| p2k3: 2 lanes/warp, 96 lanes/SM | whole layer | 3.232 [3.165, 3.659] | 3.920 / 3.943 | 1.01 | 3.0 / 3.9 | 1.50 |

### What the forward loses

Forward iteration time in ms on the whole board and on the rest of each partition (forward alone). Delay: the forward's time from the iteration before the challenge to its last iteration, minus the same without a challenge (median of those), in µs, for the challenge kernel stated.

| Forward | 132 SMs, ms | 100 SMs, ms | 68 SMs, ms | 36 SMs, ms |
| --- | --- | --- | --- | --- |
| attention | 19.196 | 23.313 | 32.864 | 60.425 |
| gate-up GEMM | 6.089 | 7.597 | 6.426 | 11.619 |
| whole layer | 34.163 | 42.662 | 49.628 | 83.531 |

| Forward | Challenge | delay with 32 SMs taken, µs | delay with 64 SMs taken, µs | delay with 96 SMs taken, µs |
| --- | --- | --- | --- | --- |
| attention | stock (chal.py) | 1834 [1208, 4211] | 358 [-352, 1331] | 410 [-77, 1225] |
| attention | s1: like stock | 2536 [972, 4838] | 1270 [600, 2458] | 293 [6, 1044] |
| attention | k3: K shared, 48 lanes/SM | 2265 [1225, 4324] | -200 [-333, 517] | 345 [-148, 789] |
| attention | k4: K shared, 64 lanes/SM | 1232 [421, 3860] | 623 [-300, 2076] | 134 [-98, 665] |
| attention | p2: 2 lanes/warp, 64 lanes/SM | 2373 [1556, 3858] | 1610 [54, 2805] | 214 [-179, 606] |
| attention | p2k3: 2 lanes/warp, 96 lanes/SM | 2679 [691, 5188] | 910 [228, 1992] | 254 [-452, 934] |
| gate-up GEMM | stock (chal.py) | 1312 [1001, 1701] | 2398 [2023, 3005] | 247 [-1348, 2019] |
| gate-up GEMM | s1: like stock | 1500 [1138, 1760] | 2308 [2097, 2644] | 410 [-1048, 2345] |
| gate-up GEMM | k3: K shared, 48 lanes/SM | 1242 [1021, 1861] | 2065 [1895, 2711] | -99 [-1407, 3219] |
| gate-up GEMM | k4: K shared, 64 lanes/SM | 1324 [1057, 1513] | 2345 [1993, 2476] | -16 [-1482, 677] |
| gate-up GEMM | p2: 2 lanes/warp, 64 lanes/SM | 1132 [840, 1483] | 1896 [1613, 2391] | -204 [-1659, 1445] |
| gate-up GEMM | p2k3: 2 lanes/warp, 96 lanes/SM | 1580 [1427, 2053] | 2201 [1887, 2862] | 25 [-1543, 3413] |
| whole layer | stock (chal.py) | 434 [-244, 1259] | 522 [-373, 1306] | 1014 [460, 1407] |
| whole layer | s1: like stock | 278 [-1225, 1410] | 527 [-221, 2374] | 636 [339, 1067] |
| whole layer | k3: K shared, 48 lanes/SM | 189 [-740, 553] | 1074 [156, 1981] | 1051 [630, 1467] |
| whole layer | k4: K shared, 64 lanes/SM | 13 [-658, 1211] | 1880 [471, 2628] | 651 [66, 1304] |
| whole layer | p2: 2 lanes/warp, 64 lanes/SM | 265 [-94, 1223] | 1489 [646, 2274] | 743 [397, 1378] |
| whole layer | p2k3: 2 lanes/warp, 96 lanes/SM | 320 [-728, 1295] | 1664 [293, 2875] | 1067 [484, 1469] |

### SM clock during the challenge

From clock64 and the global timer over the run of block 0's first warp, MHz.

| Challenge SMs | Forward on the rest | SM clock, MHz |
| --- | --- | --- |
| 32 | idle | 1535 [1356, 1744] |
| 32 | attention | 1267 [1259, 1283] |
| 32 | gate-up GEMM | 881 [702, 1109] |
| 32 | whole layer | 1251 [1176, 1264] |
| 64 | idle | 1556 [1414, 1658] |
| 64 | attention | 1138 [1115, 1214] |
| 64 | gate-up GEMM | 723 [694, 755] |
| 64 | whole layer | 1104 [852, 1170] |
| 96 | idle | 1418 [1342, 1543] |
| 96 | attention | 1289 [1262, 1317] |
| 96 | gate-up GEMM | 977 [939, 1027] |
| 96 | whole layer | 1264 [1107, 1295] |

The challenge alone on the whole board, by what the previous trial (shuffled order) ran beside or before it:

| Previous trial's forward | Runs | SM clock, MHz |
| --- | --- | --- |
| attention | 29 | 1339 [1259, 1426] |
| gate-up GEMM | 31 | 1221 [1185, 1315] |
| idle | 26 | 1246 [1216, 1322] |
| whole layer | 34 | 1320 [1246, 1376] |

### Checks

1872/1872 challenge runs matched chal.py's checkpoints byte for byte. 0 runs used an SM outside their partition. Forward outputs on each partition matched the whole board: 9/9.

<!-- end measured tables -->

## How it was measured

- **Partitions.** The board is split into two disjoint SM sets with CUDA green contexts (`chain.cu`, `split`):
  32 + 100, 64 + 68 and 96 + 36 SMs. The driver splits in steps of 8 SMs. Each set's SMs were read back with a
  kernel that records `%smid`, and the sets were checked to be disjoint. Every challenge run records the SMs its
  lanes ran on; none ran outside its set. Work is enqueued on a partition's stream with its green context current.
- **The challenge.** 4,224 lanes, 600 rounds, 16 slices, contiguous slices, a fixed 80 GiB random image behind a
  shuffled page table: the same geometry as the fast-start study. `chal` is `chal.py`'s own kernel. The other
  variants (`side_chain` in `chain.cu`) compute the same lanes with K in registers or shared memory and one or two
  lanes per warp. Every run's checkpoints were compared byte for byte with `chal.py`'s.
- **Timing.** A one-thread kernel writes the global timer just before and just after the challenge on the same
  stream. The challenge time is the difference: it includes the counter reset (`chal`) and the launch gaps of a
  few µs. The keyed root (BLAKE3 over the checkpoints) is not included; the fast-start study measured it.
- **The forward.** The pause lab's Qwen3-32B layer (`pause_lab/layer.py`) with synthetic FP8 weights, a 8,192-token
  prefill chunk after a 32,768-token prefix (40,960 keys), run eagerly, back to back, on the other partition:
  the whole layer's attention (FA3), the gate-up GEMM (vLLM's CUTLASS FP8), or the whole layer. These kernels size
  their grids for 132 SMs; on a partition their extra blocks run in later waves. Each load's output on every
  partition matched the whole board's byte for byte.
- **Start.** The challenge waits on its own partition until the forward has finished one iteration, then a random
  delay within the next. The forward keeps running for at least 8 ms after that.
- **Rounds.** Every combination (partition × challenge variant × forward load, the forward alone, the challenge on
  the whole board) once per round in a new random order, 24 rounds, after one warm-up run of each.

## What this means

- **The precondition fails for attention.** Side by side needs SMs free at the moment of a request. In the
  fast-start study's final attention piece at 40k, the last 10% of SMs freed within 1 µs of the first 90%: one
  wave of equal tiles ends together. Only GEMM pieces showed stragglers (90% of SMs by 75 µs, the last by 249 µs).
- **Reserving SMs costs in proportion.** Keeping 32 SMs free during attention would make it slower
  (19.2 to 23.3 ms above), and the challenge on those 32 SMs would still take 4.7 ms or more.
- **The clock is shared.** Prefill does not compete with the challenge for memory bandwidth, but it does for the
  board's power. Even alone on the whole board, the challenge's SMs ran at a median 1,221–1,339 MHz (by what the
  previous trial ran), below the 1,418–1,556 MHz of the challenge alone on part of the board: consistent with the
  challenge's own power draw at the cap. Not tested: whether the clock was the cause, rather than a correlate.
- **The lean kernel is worth keeping in mind.** It takes 0.92–0.95× the stock kernel's time on the whole board
  and needs fewer SMs. It computes the same reply.
- **Open:** a higher power cap, other boards, attention pieces split into two staggered halves so that half the
  SMs free early, and the partial-reply rule (a protocol choice, not made here).

## Running it

From `accounting_protocol/`, one board, through the job launcher (`POE_BOARD_LABEL` names the board in the rows):

```bash
export POE_BOARD_LABEL="board c"
live/job.sh 6 compute-sanitizer --tool memcheck python side_by_side/study.py --small --out <scratch>/small
live/job.sh 6 python side_by_side/study.py --out <scratch>/run
cp <scratch>/run/board.json results/side_by_side/board.json
python side_by_side/tables.py                      # CPU: prints the tables of this README
```

## Files

| File | What |
|---|---|
| `chain.cu` | the challenge variants, the green-context split, timing and forward-progress kernels |
| `side_ext.py` | builds `chain.cu` in scratch with `chal.py`'s own helpers |
| `study.py` | the GPU job: partitions, checks, shuffled rounds; writes `board.json` |
| `tables.py` | the tables of this README from the rows |
| `../results/side_by_side/board.json` | the rows: every trial's timestamps, SMs, clock and checks, with the run's metadata |

## Differences from the measured code

None.
