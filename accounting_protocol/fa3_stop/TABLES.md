# FA3 prefill stops · supporting microbenchmark tables

Read the [study](README.md) for the controls and limitations. All timings below use synthetic attention inputs and a synthetic image. Unless stated otherwise, tables show median [p25, p75]. Tails are empirical p99 and maximum. The job ledger at the end lists the hardware, power, interleaved round counts, job IDs and the exact code revisions.

## Final all-chunk validation

**NVIDIA H100 NVL, 400 W, board c** · job `local-20261217-023449-2578879`. 31 paired timing rounds and 384 scheduled requests per shape, variant and request source. Values are medians [25th, 75th percentiles]. Tail columns show the empirical p99 and maximum.

### Uninterrupted attention

At 40,960 keys, **the interruptible build ran faster than stock FA3**. Its median was 17.57 ms against 20.98 ms for uncut vLLM without a gate. In the separate direct comparison the fastest custom ungated schedule used 6.98 [6.69, 7.29]% less time than the interruptible build. Adding just the chunk gates to that ungated schedule cost 1.13 [0.46, 1.28]%. The full difference includes the stop checks, replay machinery and a different warp schedule.

Each graph covers 32 query chunks, except the single uncut call. Stock chunking has a gate after each chunk. The one-wave hook checks each key block, parks on request and replays interrupted tiles. Fast plain uses staggered consumers with the same chunking and no gate. Uncut has no gate either.

| Keys | Queries | Uncut stock, ms | Chunked stock, ms | Old hook, ms | One wave, ms | Fast plain, ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32,768 | 8,192 | 16.05 [15.85, 16.15] | 17.00 [16.80, 17.26] | 18.26 [18.09, 18.45] | 13.62 [13.45, 13.77] | 12.68 [12.56, 12.75] |
| 40,960 | 8,192 | 20.98 [20.85, 21.37] | 22.14 [21.75, 22.32] | 23.29 [23.05, 23.68] | 17.57 [17.46, 17.75] | 16.46 [16.27, 16.60] |
| 40,952 | 8,184 | 20.98 [20.78, 21.33] | 22.07 [21.73, 22.31] | 23.29 [23.11, 23.48] | 17.51 [17.38, 17.65] | 16.42 [16.12, 16.57] |

A negative change means the one-wave hook finished sooner. Chunked stock and fast plain are direct paired comparisons. Other comparisons divide the two timings after each has been normalized to its flanking stock pair in the same round.

| Keys | vs chunked stock, % | vs uncut stock, % | vs old hook, % | vs fast plain, % |
| --- | --- | --- | --- | --- |
| 32,768 | -19.86 [-20.14, -19.52] | -15.13 [-15.60, -14.64] | -26.48 [-27.20, -26.24] | 8.07 [7.85, 8.32] |
| 40,960 | -20.55 [-20.95, -20.20] | -16.95 [-17.23, -16.41] | -26.81 [-27.07, -26.60] | 7.51 [7.17, 7.86] |
| 40,952 | -20.91 [-21.06, -20.51] | -17.04 [-17.64, -16.48] | -27.33 [-27.44, -26.94] | 7.37 [7.03, 7.87] |

### Waiting for attention and getting the reply

The high-priority p2 graph uses 4,224 lanes, 600 rounds, 256 threads per block and an 80 GiB synthetic image. Park time runs from the GPU request to a chunk gate. Full replies run through keyed BLAKE3 root publication to host memory. All scheduled GPU trials count for replies. The idle control has no forward or gate.

| Keys | Variant | Parks | Park, µs | p99 / max, µs | Reply, ms | p99 / max, ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32,768 | Idle | — | — | — | 2.085 [2.075, 2.096] | 2.138 / 2.161 |
| 32,768 | Chunked stock | 371 | 251.2 [125.2, 378.6] | 530.5 / 566.8 | 2.319 [2.187, 2.445] | 2.601 / 2.652 |
| 32,768 | One wave, hook | 372 | 18.1 [17.6, 18.7] | 23.3 / 28.1 | 2.092 [2.085, 2.099] | 2.121 / 2.126 |
| 40,960 | Idle | — | — | — | 2.092 [2.083, 2.104] | 2.147 / 2.178 |
| 40,960 | Chunked stock | 376 | 339.4 [166.4, 494.2] | 688.1 / 746.2 | 2.411 [2.237, 2.574] | 2.781 / 2.841 |
| 40,960 | One wave, hook | 374 | 18.3 [17.8, 18.8] | 26.2 / 29.7 | 2.098 [2.090, 2.104] | 2.128 / 2.134 |
| 40,952 | Idle | — | — | — | 2.088 [2.079, 2.097] | 2.138 / 2.155 |
| 40,952 | Chunked stock | 373 | 345.3 [198.8, 518.1] | 694.1 / 725.7 | 2.428 [2.257, 2.594] | 2.779 / 2.808 |
| 40,952 | One wave, hook | 370 | 18.2 [17.7, 18.8] | 22.1 / 23.5 | 2.095 [2.088, 2.102] | 2.123 / 2.130 |

Across all shapes 1,116 of 1,152 requests to the one-wave hook parked at a chunk gate. The longest of those waits was 29.7 µs. Another 1 reached the final marker. Of 35 requests with no park, 35 arrived after the graph closed.

### Replay work and independent host requests

The first columns cover GPU requests that discarded a tile. Duplicated work counts discarded causal key-block iterations as a share of the entire graph. On separate trials, a native thread sets the flag and waits for acknowledgement. The host timing starts when the flag is set.

| Keys | Interruptions | Tiles replayed | Duplicated, % | Host parked / issued / scheduled | Host park, µs | p99 / max, µs |
| --- | --- | --- | --- | --- | --- | --- |
| 32,768 | 361 | 128 [128, 128] | 1.44 [0.65, 2.29] | 371 / 371 / 384 | 15.7 [15.2, 16.3] | 22.0 / 24.4 |
| 40,960 | 368 | 128 [128, 128] | 1.42 [0.66, 2.34] | 375 / 375 / 384 | 15.8 [15.4, 16.3] | 23.4 / 24.6 |
| 40,952 | 360 | 128 [128, 128] | 1.58 [0.72, 2.31] | 370 / 371 / 384 | 15.9 [15.4, 16.4] | 21.9 / 26.6 |

### Direct pairs with ungated attention

The new baseline for this comparison is the fastest plain schedule in the screening runs. It uses a single wave with staggered consumers, the same chunking, and no gate. Each other variant here has its own flanking measurements against this baseline. These timings come from a separate series in the same job.

| Keys | Variant | Attention, ms | Change, % |
| --- | --- | --- | --- |
| 32,768 | Staggered, no gate | 13.132 [13.034, 13.140] | reference |
| 32,768 | Staggered, plain | 13.242 [13.234, 13.247] | 0.83 [0.81, 1.05] |
| 32,768 | Uncut, no gate | 16.725 [16.713, 16.731] | 28.02 [27.72, 28.32] |
| 32,768 | Independent, hook | 14.611 [14.591, 14.634] | 11.51 [11.28, 11.74] |
| 32,768 | One wave, hook | 14.163 [14.125, 14.188] | 8.07 [7.85, 8.32] |
| 32,768 | Staggered, hook | 14.368 [14.334, 14.376] | 9.45 [9.39, 9.76] |
| 40,960 | Staggered, no gate | 16.803 [16.702, 16.991] | reference |
| 40,960 | Staggered, plain | 17.094 [17.013, 17.220] | 1.13 [0.46, 1.28] |
| 40,960 | Uncut, no gate | 21.675 [21.579, 21.828] | 29.53 [29.15, 30.01] |
| 40,960 | Independent, hook | 18.589 [18.470, 18.705] | 10.60 [10.32, 10.95] |
| 40,960 | One wave, hook | 18.152 [18.097, 18.230] | 7.51 [7.17, 7.86] |
| 40,960 | Staggered, hook | 18.331 [18.202, 18.421] | 8.97 [8.69, 9.34] |
| 40,952 | Staggered, no gate | 16.784 [16.683, 16.979] | reference |
| 40,952 | Staggered, plain | 17.063 [16.998, 17.098] | 0.83 [0.63, 1.16] |
| 40,952 | Uncut, no gate | 21.700 [21.557, 21.891] | 29.58 [29.26, 29.92] |
| 40,952 | Independent, hook | 18.619 [18.490, 18.682] | 10.57 [10.41, 10.86] |
| 40,952 | One wave, hook | 18.086 [17.935, 18.186] | 7.37 [7.03, 7.87] |
| 40,952 | Staggered, hook | 18.312 [18.187, 18.471] | 9.02 [8.84, 9.16] |

### 384 scheduled requests per variant, job `local-20261217-023449-2578879`

Host requests use a native thread, a mapped flag and an independent timed release. Unissued means the graph finished before the worker wrote the flag. A miss was issued but received no acknowledgement. A park can succeed after all the tiles have finished.

| Keys | Variant | Parked | Unissued | Missed | Gates seen | Interrupted | µs | p99 / max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32,768 | Stock | 365 | 17 | 2 | 32 | 0 | 248.7 [140.0, 370.7] | 535.6 / 550.2 |
| 32,768 | Every block | 369 | 13 | 2 | 32 | 359 | 17.9 [17.3, 18.5] | 22.9 / 27.4 |
| 32,768 | Independent, hook | 378 | 6 | 0 | 32 | 367 | 16.6 [16.0, 17.2] | 27.5 / 30.1 |
| 32,768 | One wave, hook | 371 | 13 | 0 | 32 | 357 | 15.7 [15.2, 16.3] | 22.0 / 24.4 |
| 32,768 | Staggered, hook | 370 | 13 | 1 | 32 | 352 | 15.7 [15.2, 16.4] | 23.8 / 35.0 |
| 40,960 | Stock | 373 | 11 | 0 | 32 | 0 | 317.8 [157.4, 487.5] | 696.1 / 732.4 |
| 40,960 | Every block | 364 | 20 | 0 | 32 | 352 | 18.0 [17.4, 18.6] | 27.1 / 54.2 |
| 40,960 | Independent, hook | 377 | 7 | 0 | 32 | 363 | 16.5 [16.0, 17.1] | 24.6 / 30.5 |
| 40,960 | One wave, hook | 375 | 9 | 0 | 32 | 363 | 15.8 [15.4, 16.3] | 23.4 / 24.6 |
| 40,960 | Staggered, hook | 370 | 14 | 0 | 32 | 360 | 16.0 [15.5, 16.6] | 20.3 / 21.1 |
| 40,952 | Stock | 372 | 12 | 0 | 32 | 0 | 318.8 [152.9, 472.6] | 687.7 / 713.3 |
| 40,952 | Every block | 363 | 21 | 0 | 32 | 356 | 18.1 [17.6, 18.7] | 23.1 / 27.2 |
| 40,952 | Independent, hook | 372 | 9 | 3 | 32 | 363 | 16.7 [16.0, 17.2] | 20.9 / 27.2 |
| 40,952 | One wave, hook | 370 | 13 | 1 | 32 | 362 | 15.9 [15.4, 16.4] | 21.9 / 26.6 |
| 40,952 | Staggered, hook | 372 | 10 | 2 | 32 | 363 | 15.9 [15.4, 16.4] | 20.3 / 24.1 |

GPU requests use an armed high-priority graph and a resident gate. The SM count is the range of distinct SMs which ran chain work. The last marker and misses are separate from chunk gates. All replies count.

| Keys | Threads | Variant | SMs | Gates seen | Park / last / miss | Interrupted | Root, ms | p99 / max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32,768 | 256 | Idle | 132 | — | — | 0 | 2.085 [2.075, 2.096] | 2.138 / 2.161 |
| 32,768 | 256 | Empty gate | 132 | — | — | 0 | 2.090 [2.083, 2.098] | 2.127 / 2.159 |
| 32,768 | 256 | Stock | 132 | 32 | 371 / 0 / 13 | 0 | 2.319 [2.187, 2.445] | 2.601 / 2.652 |
| 32,768 | 256 | Every block | 132 | 32 | 375 / 0 / 9 | 361 | 2.094 [2.088, 2.104] | 2.128 / 2.131 |
| 32,768 | 256 | Independent, hook | 132 | 32 | 374 / 0 / 10 | 363 | 2.094 [2.087, 2.103] | 2.129 / 2.140 |
| 32,768 | 256 | One wave, hook | 132 | 32 | 372 / 0 / 12 | 361 | 2.092 [2.085, 2.099] | 2.121 / 2.126 |
| 32,768 | 256 | Staggered, hook | 132 | 32 | 373 / 0 / 11 | 357 | 2.092 [2.086, 2.099] | 2.120 / 2.197 |
| 40,960 | 256 | Idle | 132 | — | — | 0 | 2.092 [2.083, 2.104] | 2.147 / 2.178 |
| 40,960 | 256 | Empty gate | 132 | — | — | 0 | 2.097 [2.089, 2.104] | 2.126 / 2.141 |
| 40,960 | 256 | Stock | 132 | 32 | 376 / 1 / 7 | 0 | 2.411 [2.237, 2.574] | 2.781 / 2.841 |
| 40,960 | 256 | Every block | 132 | 32 | 367 / 1 / 16 | 358 | 2.100 [2.093, 2.109] | 2.135 / 2.142 |
| 40,960 | 256 | Independent, hook | 132 | 32 | 379 / 0 / 5 | 365 | 2.099 [2.092, 2.107] | 2.130 / 2.135 |
| 40,960 | 256 | One wave, hook | 132 | 32 | 374 / 1 / 9 | 368 | 2.098 [2.090, 2.104] | 2.128 / 2.134 |
| 40,960 | 256 | Staggered, hook | 132 | 32 | 369 / 0 / 15 | 349 | 2.097 [2.090, 2.105] | 2.126 / 2.132 |
| 40,952 | 256 | Idle | 132 | — | — | 0 | 2.088 [2.079, 2.097] | 2.138 / 2.155 |
| 40,952 | 256 | Empty gate | 132 | — | — | 0 | 2.095 [2.088, 2.103] | 2.129 / 2.141 |
| 40,952 | 256 | Stock | 132 | 32 | 373 / 0 / 11 | 0 | 2.428 [2.257, 2.594] | 2.779 / 2.808 |
| 40,952 | 256 | Every block | 132 | 32 | 365 / 2 / 17 | 355 | 2.097 [2.090, 2.106] | 2.130 / 2.146 |
| 40,952 | 256 | Independent, hook | 132 | 32 | 371 / 0 / 13 | 362 | 2.097 [2.089, 2.104] | 2.128 / 2.135 |
| 40,952 | 256 | One wave, hook | 132 | 32 | 370 / 0 / 14 | 360 | 2.095 [2.088, 2.102] | 2.123 / 2.130 |
| 40,952 | 256 | Staggered, hook | 132 | 32 | 373 / 0 / 11 | 360 | 2.096 [2.089, 2.103] | 2.117 / 2.137 |

Clocked separately with the host gate. Changes are paired against stock chunked attention.

| Keys | Variant | Attention, ms | Change, % |
| --- | --- | --- | --- |
| 32,768 | Uncut | 16.07 [15.84, 16.26] | -5.29 [-5.70, -4.90] |
| 32,768 | Stock | 17.00 [16.80, 17.26] | reference |
| 32,768 | Every block | 18.26 [18.09, 18.45] | 9.42 [8.77, 9.72] |
| 32,768 | Independent, hook | 14.07 [13.92, 14.26] | -17.19 [-17.48, -16.86] |
| 32,768 | One wave, hook | 13.62 [13.45, 13.77] | -19.86 [-20.14, -19.52] |
| 32,768 | Staggered, hook | 13.89 [13.78, 13.98] | -18.75 [-19.04, -18.44] |
| 32,768 | Independent, plain | 13.43 [13.25, 13.58] | -21.08 [-21.68, -20.77] |
| 32,768 | One wave, plain | 14.77 [14.58, 14.93] | -12.50 [-12.80, -12.33] |
| 32,768 | Staggered, plain | 12.79 [12.66, 12.85] | -26.02 [-26.22, -25.64] |
| 40,960 | Uncut | 20.96 [20.77, 21.20] | -4.50 [-5.05, -4.12] |
| 40,960 | Stock | 22.14 [21.75, 22.32] | reference |
| 40,960 | Every block | 23.29 [23.05, 23.68] | 8.43 [8.06, 8.96] |
| 40,960 | Independent, hook | 18.03 [17.82, 18.19] | -18.40 [-18.65, -18.09] |
| 40,960 | One wave, hook | 17.57 [17.46, 17.75] | -20.55 [-20.95, -20.20] |
| 40,960 | Staggered, hook | 17.71 [17.50, 17.85] | -19.81 [-20.03, -19.45] |
| 40,960 | Independent, plain | 17.45 [17.25, 17.67] | -21.00 [-21.25, -20.51] |
| 40,960 | One wave, plain | 18.93 [18.81, 19.24] | -12.59 [-13.06, -12.36] |
| 40,960 | Staggered, plain | 16.47 [16.27, 16.70] | -25.81 [-26.29, -25.62] |
| 40,952 | Uncut | 20.95 [20.70, 21.09] | -4.68 [-4.85, -4.32] |
| 40,952 | Stock | 22.07 [21.73, 22.31] | reference |
| 40,952 | Every block | 23.29 [23.11, 23.48] | 8.84 [8.24, 9.07] |
| 40,952 | Independent, hook | 17.99 [17.81, 18.15] | -18.36 [-18.66, -18.00] |
| 40,952 | One wave, hook | 17.51 [17.38, 17.65] | -20.91 [-21.06, -20.51] |
| 40,952 | Staggered, hook | 17.64 [17.47, 17.83] | -19.79 [-20.31, -19.32] |
| 40,952 | Independent, plain | 17.47 [17.22, 17.64] | -20.81 [-21.08, -20.56] |
| 40,952 | One wave, plain | 18.92 [18.80, 19.28] | -12.64 [-13.11, -12.22] |
| 40,952 | Staggered, plain | 16.57 [16.40, 16.69] | -25.81 [-26.18, -25.48] |

### GPU request timing, including the late triggers

The park distribution uses successful chunk parks. A terminal marker is counted separately. The last columns count absent acknowledgements, including cases where the GPU had already closed the span at the time of the request. The idle controls have no attention span.

| Keys | Threads | Attention | Parks | Delay, µs | p99 / max, µs | Last | Missed | Already closed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32,768 | 256 | Stock | 371 | 251.2 [125.2, 378.6] | 530.5 / 566.8 | 0 | 13 | 13 |
| 32,768 | 256 | Every block | 375 | 20.4 [19.9, 21.1] | 24.8 / 31.3 | 0 | 9 | 9 |
| 32,768 | 256 | Independent, hook | 374 | 19.0 [18.4, 19.6] | 31.5 / 32.6 | 0 | 10 | 10 |
| 32,768 | 256 | One wave, hook | 372 | 18.1 [17.6, 18.7] | 23.3 / 28.1 | 0 | 12 | 12 |
| 32,768 | 256 | Staggered, hook | 373 | 18.1 [17.6, 18.7] | 22.9 / 28.7 | 0 | 11 | 10 |
| 40,960 | 256 | Stock | 376 | 339.4 [166.4, 494.2] | 688.1 / 746.2 | 1 | 7 | 7 |
| 40,960 | 256 | Every block | 367 | 20.6 [20.0, 21.2] | 26.7 / 33.3 | 1 | 16 | 16 |
| 40,960 | 256 | Independent, hook | 379 | 19.0 [18.6, 19.6] | 28.7 / 32.7 | 0 | 5 | 5 |
| 40,960 | 256 | One wave, hook | 374 | 18.3 [17.8, 18.8] | 26.2 / 29.7 | 1 | 9 | 9 |
| 40,960 | 256 | Staggered, hook | 369 | 18.2 [17.7, 18.8] | 22.7 / 28.6 | 0 | 15 | 15 |
| 40,952 | 256 | Stock | 373 | 345.3 [198.8, 518.1] | 694.1 / 725.7 | 0 | 11 | 11 |
| 40,952 | 256 | Every block | 365 | 20.4 [19.9, 21.2] | 27.6 / 32.7 | 2 | 17 | 17 |
| 40,952 | 256 | Independent, hook | 371 | 18.9 [18.4, 19.3] | 28.4 / 32.8 | 0 | 13 | 13 |
| 40,952 | 256 | One wave, hook | 370 | 18.2 [17.7, 18.8] | 22.1 / 23.5 | 0 | 14 | 14 |
| 40,952 | 256 | Staggered, hook | 373 | 18.2 [17.7, 18.8] | 22.7 / 24.0 | 0 | 11 | 11 |

### Paired full replies and p99 against idle

Each pair uses the same scheduled fraction of its own measured attention span. The paired savings use trials that both reached a chunk gate. The p99 difference uses all scheduled replies from each distribution, including requests that missed the span. The last column reports the observed maximum across both request sources, excluding misses.

| Keys | Variant | Pairs | Saved vs stock, µs | p99 minus idle, µs | Worst park, µs |
| --- | --- | --- | --- | --- | --- |
| 32,768 | Stock | — | — | +462.8 | 566.8 |
| 32,768 | Every block | 366 | 240.5 [113.8, 355.5] | -10.2 | 31.3 |
| 32,768 | Independent, hook | 369 | 231.0 [100.9, 358.8] | -9.9 | 32.6 |
| 32,768 | One wave, hook | 366 | 239.8 [108.8, 356.7] | -17.8 | 28.1 |
| 32,768 | Staggered, hook | 368 | 236.5 [108.9, 355.6] | -18.2 | 35.0 |
| 40,960 | Stock | — | — | +634.3 | 746.2 |
| 40,960 | Every block | 365 | 323.0 [161.6, 476.2] | -11.7 | 54.2 |
| 40,960 | Independent, hook | 374 | 319.5 [142.6, 477.3] | -16.3 | 32.7 |
| 40,960 | One wave, hook | 369 | 321.7 [152.9, 482.5] | -18.4 | 29.7 |
| 40,960 | Staggered, hook | 366 | 321.4 [144.5, 481.5] | -21.0 | 28.6 |
| 40,952 | Stock | — | — | +641.5 | 725.7 |
| 40,952 | Every block | 363 | 335.0 [179.2, 499.4] | -7.9 | 32.7 |
| 40,952 | Independent, hook | 368 | 339.7 [180.8, 504.6] | -9.6 | 32.8 |
| 40,952 | One wave, hook | 366 | 342.6 [180.5, 503.0] | -15.1 | 26.6 |
| 40,952 | Staggered, hook | 369 | 340.5 [179.4, 500.7] | -21.3 | 24.1 |

## First PV-first validation

### Paired change in uninterrupted attention

The same gated chunking is used unless the reference is uncut. Each variant is divided by its own two flanking stock timings, then the normalized values are compared within each round. Negative percentages mean the interruptible kernel took less time. The matched plain control uses the same arithmetic schedule without the stop hook or resume.

| Keys | vs stock, % | vs uncut, % | vs old hook, % | vs matched plain, % | vs PV first plain, % |
| --- | --- | --- | --- | --- | --- |
| 32,768 | -17.16 [-17.34, -16.71] | -12.19 [-12.91, -11.65] | -24.21 [-24.61, -23.83] | 5.57 [5.27, 6.26] | 7.45 [7.06, 8.91] |
| 40,960 | -18.12 [-18.73, -17.71] | -14.68 [-15.31, -14.04] | -25.03 [-25.45, -24.15] | 3.72 [2.89, 4.10] | 6.18 [5.25, 7.21] |
| 40,952 | -18.28 [-18.75, -17.90] | -14.58 [-15.39, -14.24] | -25.27 [-25.67, -24.60] | 3.00 [2.23, 3.58] | 6.41 [6.00, 6.97] |

### 192 scheduled requests per variant, job `local-20261217-022426-2566184`

Host requests use a native thread, a mapped flag and an independent timed release. Unissued means the graph finished before the worker wrote the flag. A miss was issued but received no acknowledgement. A park can succeed after all the tiles have finished.

| Keys | Variant | Parked | Unissued | Missed | Gates seen | Interrupted | µs | p99 / max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32,768 | Stock | 185 | 7 | 0 | 32 | 0 | 190.0 [82.7, 324.7] | 509.4 / 564.6 |
| 32,768 | Every block | 183 | 9 | 0 | 32 | 180 | 17.7 [17.1, 18.4] | 22.1 / 24.6 |
| 32,768 | PV first, hook | 188 | 4 | 0 | 32 | 182 | 16.6 [16.0, 17.3] | 23.9 / 28.6 |
| 32,768 | Independent, hook | 189 | 3 | 0 | 32 | 186 | 16.2 [15.7, 16.8] | 27.1 / 28.4 |
| 40,960 | Stock | 189 | 3 | 0 | 32 | 0 | 330.1 [180.4, 497.6] | 707.6 / 741.0 |
| 40,960 | Every block | 189 | 3 | 0 | 32 | 180 | 18.1 [17.5, 18.6] | 25.1 / 31.1 |
| 40,960 | PV first, hook | 187 | 4 | 1 | 32 | 183 | 16.8 [16.2, 17.5] | 24.5 / 29.2 |
| 40,960 | Independent, hook | 187 | 4 | 1 | 32 | 182 | 16.6 [16.0, 17.1] | 26.6 / 29.6 |
| 40,952 | Stock | 188 | 4 | 0 | 32 | 0 | 348.4 [176.2, 508.9] | 686.4 / 688.9 |
| 40,952 | Every block | 185 | 7 | 0 | 32 | 181 | 17.9 [17.4, 18.6] | 22.8 / 36.0 |
| 40,952 | PV first, hook | 184 | 7 | 1 | 32 | 179 | 16.7 [16.1, 17.3] | 21.3 / 29.2 |
| 40,952 | Independent, hook | 185 | 6 | 1 | 32 | 178 | 16.4 [15.9, 17.1] | 25.4 / 28.4 |

GPU requests use an armed high-priority graph and a resident gate. The SM count is the range of distinct SMs which ran chain work. The last marker and misses are separate from chunk gates. All replies count.

| Keys | Threads | Variant | SMs | Gates seen | Park / last / miss | Interrupted | Root, ms | p99 / max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32,768 | 256 | Idle | 132 | — | — | 0 | 2.064 [2.051, 2.075] | 2.122 / 2.141 |
| 32,768 | 256 | Empty gate | 132 | — | — | 0 | 2.078 [2.071, 2.084] | 2.106 / 2.106 |
| 32,768 | 256 | Stock | 132 | 32 | 184 / 0 / 8 | 0 | 2.323 [2.179, 2.442] | 2.626 / 2.648 |
| 32,768 | 256 | Every block | 132 | 32 | 185 / 0 / 7 | 180 | 2.085 [2.079, 2.092] | 2.109 / 2.115 |
| 32,768 | 256 | PV first, hook | 132 | 32 | 186 / 0 / 6 | 184 | 2.080 [2.074, 2.087] | 2.111 / 2.165 |
| 32,768 | 256 | Independent, hook | 132 | 32 | 186 / 0 / 6 | 178 | 2.081 [2.076, 2.088] | 2.109 / 2.114 |
| 40,960 | 256 | Idle | 132 | — | — | 0 | 2.087 [2.077, 2.097] | 2.145 / 2.154 |
| 40,960 | 256 | Empty gate | 132 | — | — | 0 | 2.095 [2.087, 2.102] | 2.122 / 2.133 |
| 40,960 | 256 | Stock | 132 | 32 | 184 / 0 / 8 | 0 | 2.415 [2.224, 2.590] | 2.734 / 2.764 |
| 40,960 | 256 | Every block | 132 | 32 | 187 / 0 / 5 | 184 | 2.100 [2.093, 2.107] | 2.126 / 2.137 |
| 40,960 | 256 | PV first, hook | 132 | 32 | 187 / 0 / 5 | 185 | 2.096 [2.088, 2.103] | 2.143 / 2.154 |
| 40,960 | 256 | Independent, hook | 132 | 32 | 187 / 0 / 5 | 181 | 2.092 [2.086, 2.101] | 2.131 / 2.140 |
| 40,952 | 256 | Idle | 132 | — | — | 0 | 2.090 [2.080, 2.099] | 2.143 / 2.151 |
| 40,952 | 256 | Empty gate | 132 | — | — | 0 | 2.097 [2.089, 2.106] | 2.126 / 2.133 |
| 40,952 | 256 | Stock | 132 | 32 | 184 / 0 / 8 | 0 | 2.407 [2.250, 2.584] | 2.761 / 2.774 |
| 40,952 | 256 | Every block | 132 | 32 | 180 / 1 / 11 | 177 | 2.098 [2.092, 2.109] | 2.130 / 2.141 |
| 40,952 | 256 | PV first, hook | 132 | 32 | 182 / 0 / 10 | 179 | 2.097 [2.088, 2.105] | 2.124 / 2.165 |
| 40,952 | 256 | Independent, hook | 132 | 32 | 189 / 0 / 3 | 178 | 2.096 [2.088, 2.105] | 2.128 / 2.130 |

Clocked separately with the host gate. Changes are paired against stock chunked attention.

| Keys | Variant | Attention, ms | Change, % |
| --- | --- | --- | --- |
| 32,768 | Uncut | 15.93 [15.71, 16.12] | -5.40 [-5.82, -5.10] |
| 32,768 | Stock | 16.94 [16.70, 17.14] | reference |
| 32,768 | Every block | 18.29 [18.08, 18.44] | 9.54 [9.14, 9.94] |
| 32,768 | PV first, hook | 14.65 [14.41, 14.81] | -13.28 [-13.59, -13.13] |
| 32,768 | Independent, hook | 14.08 [13.95, 14.14] | -17.16 [-17.34, -16.71] |
| 32,768 | PV first, plain | 13.07 [12.91, 13.25] | -22.92 [-23.55, -22.67] |
| 32,768 | Independent, plain | 13.35 [13.24, 13.55] | -21.35 [-22.11, -21.11] |
| 40,960 | Uncut | 21.13 [20.74, 21.25] | -4.10 [-4.66, -3.63] |
| 40,960 | Stock | 21.96 [21.46, 22.20] | reference |
| 40,960 | Every block | 23.30 [23.10, 23.51] | 8.96 [8.19, 9.24] |
| 40,960 | PV first, hook | 18.57 [18.50, 18.70] | -14.32 [-14.60, -13.94] |
| 40,960 | Independent, hook | 17.85 [17.69, 18.09] | -18.12 [-18.73, -17.71] |
| 40,960 | PV first, plain | 16.84 [16.66, 17.09] | -22.97 [-23.38, -22.68] |
| 40,960 | Independent, plain | 17.46 [17.22, 17.61] | -20.95 [-21.17, -20.64] |
| 40,952 | Uncut | 21.14 [20.74, 21.35] | -4.15 [-4.61, -3.81] |
| 40,952 | Stock | 22.09 [21.64, 22.21] | reference |
| 40,952 | Every block | 23.44 [23.22, 23.73] | 9.10 [8.69, 9.44] |
| 40,952 | PV first, hook | 18.76 [18.38, 18.95] | -14.68 [-15.05, -14.40] |
| 40,952 | Independent, hook | 18.01 [17.81, 18.19] | -18.28 [-18.75, -17.90] |
| 40,952 | PV first, plain | 17.03 [16.73, 17.20] | -23.09 [-23.59, -22.84] |
| 40,952 | Independent, plain | 17.61 [17.39, 17.71] | -20.54 [-20.99, -20.35] |

### GPU request timing, including the late triggers

The park distribution uses successful chunk parks. A terminal marker is counted separately. The last columns count absent acknowledgements, including cases where the GPU had already closed the span at the time of the request. The idle controls have no attention span.

| Keys | Threads | Attention | Parks | Delay, µs | p99 / max, µs | Last | Missed | Already closed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32,768 | 256 | Stock | 184 | 265.0 [128.6, 381.9] | 550.4 / 574.4 | 0 | 8 | 8 |
| 32,768 | 256 | Every block | 185 | 20.1 [19.5, 20.6] | 23.0 / 24.2 | 0 | 7 | 7 |
| 32,768 | 256 | PV first, hook | 186 | 18.8 [18.3, 19.3] | 22.9 / 28.6 | 0 | 6 | 6 |
| 32,768 | 256 | Independent, hook | 186 | 18.7 [18.1, 19.2] | 25.4 / 33.7 | 0 | 6 | 6 |
| 40,960 | 256 | Stock | 184 | 350.6 [168.0, 514.3] | 655.7 / 672.4 | 0 | 8 | 8 |
| 40,960 | 256 | Every block | 187 | 20.5 [19.8, 21.1] | 27.1 / 31.4 | 0 | 5 | 5 |
| 40,960 | 256 | PV first, hook | 187 | 19.0 [18.4, 19.8] | 29.8 / 33.2 | 0 | 5 | 5 |
| 40,960 | 256 | Independent, hook | 187 | 18.8 [18.2, 19.4] | 22.8 / 23.4 | 0 | 5 | 5 |
| 40,952 | 256 | Stock | 184 | 349.4 [203.1, 509.6] | 682.7 / 698.6 | 0 | 8 | 8 |
| 40,952 | 256 | Every block | 180 | 20.6 [20.0, 21.1] | 27.9 / 30.4 | 1 | 11 | 11 |
| 40,952 | 256 | PV first, hook | 182 | 19.3 [18.7, 19.9] | 27.2 / 32.9 | 0 | 10 | 10 |
| 40,952 | 256 | Independent, hook | 189 | 18.8 [18.3, 19.3] | 23.4 / 30.4 | 0 | 3 | 3 |

### Paired full replies and p99 against idle

Each pair uses the same scheduled fraction of its own measured attention span. The paired savings use trials that both reached a chunk gate. The p99 difference uses all scheduled replies from each distribution, including requests that missed the span. The last column reports the observed maximum across both request sources, excluding misses.

| Keys | Variant | Pairs | Saved vs stock, µs | p99 minus idle, µs | Worst park, µs |
| --- | --- | --- | --- | --- | --- |
| 32,768 | Stock | — | — | +503.5 | 574.4 |
| 32,768 | Every block | 182 | 242.8 [108.6, 355.8] | -12.6 | 24.6 |
| 32,768 | PV first, hook | 183 | 240.3 [114.4, 363.4] | -10.8 | 28.6 |
| 32,768 | Independent, hook | 182 | 247.5 [114.1, 363.9] | -12.7 | 33.7 |
| 40,960 | Stock | — | — | +589.3 | 741.0 |
| 40,960 | Every block | 184 | 328.8 [145.3, 486.2] | -19.0 | 31.4 |
| 40,960 | PV first, hook | 183 | 327.4 [147.6, 485.7] | -2.2 | 33.2 |
| 40,960 | Independent, hook | 183 | 341.6 [150.8, 480.4] | -14.2 | 29.6 |
| 40,952 | Stock | — | — | +617.8 | 698.6 |
| 40,952 | Every block | 179 | 323.2 [184.8, 490.0] | -13.6 | 36.0 |
| 40,952 | PV first, hook | 180 | 323.4 [180.1, 497.1] | -19.3 | 32.9 |
| 40,952 | Independent, hook | 183 | 320.7 [192.0, 497.5] | -15.8 | 30.4 |

## Original hook and p2 launch sizes

Measured on board c, NVIDIA H100 NVL, 400 W. Job `local-20261217-020524-2553752`. The p2 challenge used 4,224 lanes, 600 rounds, 80 GiB of synthetic memory and a keyed BLAKE3 root. Each timing shows the median [25th, 75th percentiles]. Tail columns give the empirical p99 and maximum.

### Uninterrupted attention

31 interleaved rounds per comparison. Each cell covers all 32 query chunks in a CUDA graph with the host gate. The change is the paired percentage against stock chunked attention. The uncut call has just a final gate.

| Keys | New queries | Uncut, ms | Stock, ms | Every block, % | Every fourth, % |
| --- | --- | --- | --- | --- | --- |
| 32,768 | 8,192 | 15.94 [15.65, 16.15] | 16.53 [16.08, 16.86] | 9.77 [9.45, 10.36] | 9.39 [9.17, 10.63] |
| 40,960 | 8,192 | 20.74 [20.61, 21.04] | 21.44 [21.15, 21.88] | 9.25 [8.70, 9.75] | 8.92 [8.28, 9.55] |
| 40,952 | 8,184 | 20.95 [20.61, 21.17] | 21.43 [21.16, 21.84] | 9.05 [8.73, 9.58] | 8.93 [8.35, 9.28] |

### Request to park and full reply

192 scheduled requests per row, interleaved. The resident gate stays on the GPU. The challenge uses 256 threads per block. Park timing includes requests that reached a chunk gate. Full reply timing includes every scheduled request, through the root copy to host memory. Idle has no attention or gate.

| Keys | Variant | Parks | Park, µs | p99 / max, µs | Reply, ms | p99 / max, ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32,768 | Idle | — | — | — | 2.063 [2.050, 2.080] | 2.128 / 2.146 |
| 32,768 | Stock | 186 | 239.9 [137.9, 371.2] | 520.5 / 540.4 | 2.303 [2.200, 2.435] | 2.587 / 2.614 |
| 32,768 | Every block | 185 | 20.0 [19.4, 20.6] | 27.6 / 32.8 | 2.086 [2.079, 2.093] | 2.109 / 2.115 |
| 32,768 | Every fourth | 185 | 27.7 [23.6, 29.7] | 32.2 / 35.0 | 2.092 [2.084, 2.099] | 2.123 / 2.138 |
| 40,960 | Idle | — | — | — | 2.091 [2.081, 2.102] | 2.143 / 2.148 |
| 40,960 | Stock | 187 | 291.4 [149.0, 449.8] | 663.1 / 719.5 | 2.365 [2.210, 2.523] | 2.747 / 2.800 |
| 40,960 | Every block | 188 | 20.4 [20.0, 21.2] | 24.4 / 26.9 | 2.098 [2.092, 2.104] | 2.129 / 2.140 |
| 40,960 | Every fourth | 186 | 29.3 [25.9, 30.5] | 32.6 / 33.6 | 2.106 [2.100, 2.114] | 2.138 / 2.149 |
| 40,952 | Idle | — | — | — | 2.089 [2.081, 2.099] | 2.137 / 2.150 |
| 40,952 | Stock | 188 | 341.5 [150.2, 480.4] | 642.4 / 681.8 | 2.403 [2.218, 2.558] | 2.732 / 2.771 |
| 40,952 | Every block | 187 | 20.4 [19.9, 21.1] | 32.0 / 33.1 | 2.101 [2.092, 2.109] | 2.131 / 2.148 |
| 40,952 | Every fourth | 185 | 27.2 [24.7, 30.1] | 34.8 / 44.6 | 2.107 [2.098, 2.115] | 2.135 / 2.141 |

### What was replayed

A stopped tile recomputes its whole contribution. Only its discarded prefix is duplicated work. The denominator counts causal key blocks across all chunks. These are counts of block iterations, not elapsed time. The table covers requests that actually interrupted a tile.

| Keys | Variant | Interruptions | Tiles replayed | Duplicated work, % | Most, % |
| --- | --- | --- | --- | --- | --- |
| 32,768 | Every block | 183 | 128 [128, 128] | 1.44 [0.65, 2.24] | 3.40 |
| 32,768 | Every fourth | 175 | 128 [128, 128] | 1.75 [0.92, 2.51] | 3.42 |
| 40,960 | Every block | 183 | 128 [128, 128] | 1.45 [0.73, 2.23] | 3.29 |
| 40,960 | Every fourth | 179 | 128 [128, 128] | 1.70 [0.85, 2.32] | 3.18 |
| 40,952 | Every block | 184 | 128 [128, 128] | 1.38 [0.63, 2.08] | 3.28 |
| 40,952 | Every fourth | 174 | 128 [128, 128] | 1.36 [0.71, 2.11] | 3.29 |

### 192 scheduled requests per variant, job `local-20261217-020524-2553752`

Host requests use a native thread, a mapped flag and an independent timed release. Unissued means the graph finished before the worker wrote the flag. A miss was issued but received no acknowledgement. A park can succeed after all the tiles have finished.

| Keys | Variant | Parked | Unissued | Missed | Gates seen | Interrupted | µs | p99 / max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32,768 | Stock | 187 | 5 | 0 | 32 | 0 | 233.5 [108.3, 365.6] | 536.3 / 575.0 |
| 32,768 | Every block | 183 | 9 | 0 | 32 | 174 | 17.9 [17.3, 18.5] | 27.4 / 35.1 |
| 32,768 | Every fourth | 189 | 3 | 0 | 32 | 179 | 24.6 [21.9, 27.4] | 39.8 / 41.6 |
| 40,960 | Stock | 189 | 3 | 0 | 32 | 0 | 324.0 [170.3, 487.6] | 690.3 / 738.8 |
| 40,960 | Every block | 189 | 3 | 0 | 32 | 184 | 18.1 [17.4, 18.6] | 30.3 / 39.3 |
| 40,960 | Every fourth | 191 | 1 | 0 | 32 | 183 | 26.2 [22.0, 28.5] | 39.0 / 43.0 |
| 40,952 | Stock | 187 | 5 | 0 | 32 | 0 | 331.9 [160.8, 500.7] | 668.7 / 706.3 |
| 40,952 | Every block | 187 | 5 | 0 | 32 | 179 | 17.9 [17.4, 18.6] | 22.3 / 26.9 |
| 40,952 | Every fourth | 190 | 2 | 0 | 32 | 180 | 26.2 [21.8, 28.1] | 39.0 / 41.1 |

GPU requests use an armed high-priority graph and a resident gate. The SM count is the range of distinct SMs which ran chain work. The last marker and misses are separate from chunk gates. All replies count.

| Keys | Threads | Variant | SMs | Gates seen | Park / last / miss | Interrupted | Root, ms | p99 / max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32,768 | 512 | Idle | 132 | — | — | 0 | 2.059 [2.047, 2.073] | 2.120 / 2.127 |
| 32,768 | 512 | Empty gate | 131 | — | — | 0 | 2.329 [2.283, 2.361] | 2.422 / 2.429 |
| 32,768 | 512 | Stock | 131–132 | 32 | 186 / 0 / 6 | 0 | 2.536 [2.417, 2.660] | 2.827 / 2.893 |
| 32,768 | 512 | Every block | 131–132 | 32 | 186 / 0 / 6 | 179 | 2.326 [2.273, 2.365] | 2.425 / 2.439 |
| 32,768 | 512 | Every fourth | 131–132 | 32 | 184 / 0 / 8 | 173 | 2.334 [2.274, 2.379] | 2.437 / 2.449 |
| 32,768 | 256 | Idle | 132 | — | — | 0 | 2.063 [2.050, 2.080] | 2.128 / 2.146 |
| 32,768 | 256 | Empty gate | 132 | — | — | 0 | 2.077 [2.070, 2.085] | 2.101 / 2.111 |
| 32,768 | 256 | Stock | 132 | 32 | 186 / 0 / 6 | 0 | 2.303 [2.200, 2.435] | 2.587 / 2.614 |
| 32,768 | 256 | Every block | 132 | 32 | 185 / 0 / 7 | 183 | 2.086 [2.079, 2.093] | 2.109 / 2.115 |
| 32,768 | 256 | Every fourth | 132 | 32 | 185 / 0 / 7 | 175 | 2.092 [2.084, 2.099] | 2.123 / 2.138 |
| 40,960 | 512 | Idle | 132 | — | — | 0 | 2.086 [2.078, 2.098] | 2.138 / 2.146 |
| 40,960 | 512 | Empty gate | 131 | — | — | 0 | 2.414 [2.396, 2.429] | 2.469 / 2.478 |
| 40,960 | 512 | Stock | 131–132 | 32 | 186 / 0 / 6 | 0 | 2.710 [2.568, 2.890] | 3.119 / 3.158 |
| 40,960 | 512 | Every block | 131–132 | 32 | 187 / 0 / 5 | 183 | 2.408 [2.385, 2.434] | 2.466 / 2.473 |
| 40,960 | 512 | Every fourth | 131–132 | 32 | 187 / 0 / 5 | 180 | 2.423 [2.391, 2.443] | 2.481 / 2.497 |
| 40,960 | 256 | Idle | 132 | — | — | 0 | 2.091 [2.081, 2.102] | 2.143 / 2.148 |
| 40,960 | 256 | Empty gate | 132 | — | — | 0 | 2.094 [2.087, 2.100] | 2.127 / 2.184 |
| 40,960 | 256 | Stock | 132 | 32 | 187 / 0 / 5 | 0 | 2.365 [2.210, 2.523] | 2.747 / 2.800 |
| 40,960 | 256 | Every block | 132 | 32 | 188 / 0 / 4 | 183 | 2.098 [2.092, 2.104] | 2.129 / 2.140 |
| 40,960 | 256 | Every fourth | 132 | 32 | 186 / 0 / 6 | 179 | 2.106 [2.100, 2.114] | 2.138 / 2.149 |
| 40,952 | 512 | Idle | 132 | — | — | 0 | 2.085 [2.077, 2.096] | 2.135 / 2.146 |
| 40,952 | 512 | Empty gate | 131 | — | — | 0 | 2.417 [2.399, 2.433] | 2.469 / 2.473 |
| 40,952 | 512 | Stock | 131–132 | 32 | 188 / 0 / 4 | 0 | 2.717 [2.538, 2.907] | 3.100 / 3.109 |
| 40,952 | 512 | Every block | 131–132 | 32 | 191 / 0 / 1 | 188 | 2.421 [2.396, 2.440] | 2.479 / 2.483 |
| 40,952 | 512 | Every fourth | 131–132 | 32 | 186 / 0 / 6 | 180 | 2.425 [2.399, 2.445] | 2.485 / 2.490 |
| 40,952 | 256 | Idle | 132 | — | — | 0 | 2.089 [2.081, 2.099] | 2.137 / 2.150 |
| 40,952 | 256 | Empty gate | 132 | — | — | 0 | 2.095 [2.087, 2.102] | 2.123 / 2.129 |
| 40,952 | 256 | Stock | 132 | 32 | 188 / 0 / 4 | 0 | 2.403 [2.218, 2.558] | 2.732 / 2.771 |
| 40,952 | 256 | Every block | 132 | 32 | 187 / 0 / 5 | 184 | 2.101 [2.092, 2.109] | 2.131 / 2.148 |
| 40,952 | 256 | Every fourth | 132 | 32 | 185 / 0 / 7 | 174 | 2.107 [2.098, 2.115] | 2.135 / 2.141 |

Clocked separately with the host gate. Changes are paired against stock chunked attention.

| Keys | Variant | Attention, ms | Change, % |
| --- | --- | --- | --- |
| 32,768 | Uncut | 15.94 [15.65, 16.15] | -5.10 [-5.52, -4.41] |
| 32,768 | Stock | 16.53 [16.08, 16.86] | reference |
| 32,768 | Every block | 18.07 [17.77, 18.20] | 9.77 [9.45, 10.36] |
| 32,768 | Every fourth | 18.03 [17.84, 18.27] | 9.39 [9.17, 10.63] |
| 40,960 | Uncut | 20.74 [20.61, 21.04] | -4.32 [-4.75, -3.77] |
| 40,960 | Stock | 21.44 [21.15, 21.88] | reference |
| 40,960 | Every block | 23.23 [23.07, 23.69] | 9.25 [8.70, 9.75] |
| 40,960 | Every fourth | 23.26 [23.02, 23.41] | 8.92 [8.28, 9.55] |
| 40,952 | Uncut | 20.95 [20.61, 21.17] | -3.96 [-4.37, -3.53] |
| 40,952 | Stock | 21.43 [21.16, 21.84] | reference |
| 40,952 | Every block | 23.28 [23.10, 23.45] | 9.05 [8.73, 9.58] |
| 40,952 | Every fourth | 23.23 [23.11, 23.44] | 8.93 [8.35, 9.28] |

### GPU request timing, including the late triggers

The park distribution uses successful chunk parks. A terminal marker is counted separately. The last columns count absent acknowledgements, including cases where the GPU had already closed the span at the time of the request. The idle controls have no attention span.

| Keys | Threads | Attention | Parks | Delay, µs | p99 / max, µs | Last | Missed | Already closed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32,768 | 512 | Stock | 186 | 249.2 [120.6, 364.9] | 520.3 / 535.5 | 0 | 6 | 6 |
| 32,768 | 512 | Every block | 186 | 19.9 [19.4, 20.7] | 31.1 / 33.1 | 0 | 6 | 5 |
| 32,768 | 512 | Every fourth | 184 | 27.3 [23.4, 29.9] | 41.1 / 45.6 | 0 | 8 | 8 |
| 32,768 | 256 | Stock | 186 | 239.9 [137.9, 371.2] | 520.5 / 540.4 | 0 | 6 | 6 |
| 32,768 | 256 | Every block | 185 | 20.0 [19.4, 20.6] | 27.6 / 32.8 | 0 | 7 | 7 |
| 32,768 | 256 | Every fourth | 185 | 27.7 [23.6, 29.7] | 32.2 / 35.0 | 0 | 7 | 7 |
| 40,960 | 512 | Stock | 186 | 330.8 [199.6, 511.0] | 718.6 / 730.4 | 0 | 6 | 6 |
| 40,960 | 512 | Every block | 187 | 20.5 [19.9, 21.0] | 24.9 / 32.2 | 0 | 5 | 5 |
| 40,960 | 512 | Every fourth | 187 | 28.6 [24.6, 30.5] | 33.5 / 34.5 | 0 | 5 | 5 |
| 40,960 | 256 | Stock | 187 | 291.4 [149.0, 449.8] | 663.1 / 719.5 | 0 | 5 | 5 |
| 40,960 | 256 | Every block | 188 | 20.4 [20.0, 21.2] | 24.4 / 26.9 | 0 | 4 | 4 |
| 40,960 | 256 | Every fourth | 186 | 29.3 [25.9, 30.5] | 32.6 / 33.6 | 0 | 6 | 6 |
| 40,952 | 512 | Stock | 188 | 320.4 [151.5, 502.5] | 677.5 / 706.1 | 0 | 4 | 4 |
| 40,952 | 512 | Every block | 191 | 20.4 [19.8, 20.8] | 23.1 / 25.7 | 0 | 1 | 1 |
| 40,952 | 512 | Every fourth | 186 | 28.6 [25.6, 30.2] | 38.7 / 47.6 | 0 | 6 | 6 |
| 40,952 | 256 | Stock | 188 | 341.5 [150.2, 480.4] | 642.4 / 681.8 | 0 | 4 | 4 |
| 40,952 | 256 | Every block | 187 | 20.4 [19.9, 21.1] | 32.0 / 33.1 | 0 | 5 | 5 |
| 40,952 | 256 | Every fourth | 185 | 27.2 [24.7, 30.1] | 34.8 / 44.6 | 0 | 7 | 7 |

### Paired full replies

Only pairs where both requests reached a chunk gate count here. Positive time saved means the second variant replied sooner. The two block sizes are tested at exactly the same scheduled delay for a given variant. Across attention variants the delay is the same fraction of each variant's own calibration.

| Keys | First | Second | Pairs | Saved, µs | Second faster |
| --- | --- | --- | --- | --- | --- |
| 32,768 | Stock 512 | Stock 256 | 185 | 228.6 [115.9, 359.8] | 163 |
| 32,768 | Every block 512 | Every block 256 | 184 | 238.7 [194.6, 274.8] | 184 |
| 32,768 | Stock 256 | Every block 256 | 184 | 222.9 [115.7, 346.6] | 178 |
| 32,768 | Stock 256 | Every fourth 256 | 182 | 215.3 [118.8, 343.1] | 173 |
| 32,768 | Stock 512 | Every block 256 | 184 | 457.9 [338.8, 581.6] | 184 |
| 40,960 | Stock 512 | Stock 256 | 184 | 317.4 [199.4, 491.6] | 171 |
| 40,960 | Every block 512 | Every block 256 | 186 | 308.4 [288.2, 334.7] | 186 |
| 40,960 | Stock 256 | Every block 256 | 185 | 276.5 [129.4, 428.8] | 179 |
| 40,960 | Stock 256 | Every fourth 256 | 184 | 261.7 [121.3, 414.0] | 180 |
| 40,960 | Stock 512 | Every block 256 | 184 | 625.3 [489.7, 788.4] | 184 |
| 40,952 | Stock 512 | Stock 256 | 186 | 329.4 [154.0, 499.1] | 159 |
| 40,952 | Every block 512 | Every block 256 | 187 | 317.2 [292.2, 339.4] | 187 |
| 40,952 | Stock 256 | Every block 256 | 185 | 321.4 [130.3, 452.4] | 176 |
| 40,952 | Stock 256 | Every fourth 256 | 185 | 303.8 [123.8, 446.8] | 174 |
| 40,952 | Stock 512 | Every block 256 | 186 | 622.6 [447.8, 798.8] | 186 |

## First all-chunk run, interior offsets only

### 96 scheduled requests per variant, job `local-20261217-015831-2550049`

Host requests use a native thread, a mapped flag and an independent timed release. Unissued means the graph finished before the worker wrote the flag. A miss was issued but received no acknowledgement. A park can succeed after all the tiles have finished.

| Keys | Variant | Parked | Unissued | Missed | Gates seen | Interrupted | µs | p99 / max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32,768 | Stock | 96 | 0 | 0 | 30 | 0 | 235.7 [144.8, 353.8] | 522.4 / 560.8 |
| 32,768 | Every block | 96 | 0 | 0 | 30 | 96 | 17.5 [16.9, 18.0] | 20.7 / 22.4 |
| 32,768 | Every fourth | 96 | 0 | 0 | 31 | 92 | 25.2 [22.2, 27.6] | 30.3 / 40.3 |
| 40,960 | Stock | 96 | 0 | 0 | 31 | 0 | 361.8 [154.0, 507.6] | 687.8 / 694.2 |
| 40,960 | Every block | 95 | 1 | 0 | 30 | 94 | 17.9 [17.3, 18.4] | 20.6 / 21.6 |
| 40,960 | Every fourth | 96 | 0 | 0 | 30 | 94 | 26.2 [23.3, 27.9] | 30.0 / 35.7 |
| 40,952 | Stock | 96 | 0 | 0 | 30 | 0 | 332.8 [192.1, 435.9] | 619.8 / 632.1 |
| 40,952 | Every block | 96 | 0 | 0 | 30 | 92 | 17.8 [17.3, 18.3] | 21.1 / 21.2 |
| 40,952 | Every fourth | 96 | 0 | 0 | 30 | 92 | 26.0 [21.9, 28.0] | 42.3 / 43.1 |

GPU requests use an armed high-priority graph and a resident gate. The SM count is the range of distinct SMs which ran chain work. The last marker and misses are separate from chunk gates. All replies count.

| Keys | Threads | Variant | SMs | Gates seen | Park / last / miss | Interrupted | Root, ms | p99 / max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32,768 | 512 | Idle | 132 | — | — | 0 | 2.041 [2.029, 2.054] | 2.094 / 2.100 |
| 32,768 | 512 | Empty gate | 131 | — | — | 0 | 2.263 [2.235, 2.300] | 2.364 / 2.365 |
| 32,768 | 512 | Stock | 131 | 31 | 96 / 0 / 0 | 0 | 2.473 [2.363, 2.615] | 2.791 / 2.802 |
| 32,768 | 512 | Every block | 131 | 30 | 96 / 0 / 0 | 95 | 2.255 [2.231, 2.289] | 2.364 / 2.368 |
| 32,768 | 512 | Every fourth | 131 | 31 | 96 / 0 / 0 | 92 | 2.269 [2.233, 2.297] | 2.357 / 2.367 |
| 40,960 | 512 | Idle | 132 | — | — | 0 | 2.065 [2.059, 2.076] | 2.114 / 2.116 |
| 40,960 | 512 | Empty gate | 131 | — | — | 0 | 2.352 [2.333, 2.373] | 2.402 / 2.404 |
| 40,960 | 512 | Stock | 131 | 29 | 96 / 0 / 0 | 0 | 2.637 [2.495, 2.793] | 2.984 / 2.994 |
| 40,960 | 512 | Every block | 131 | 31 | 96 / 0 / 0 | 93 | 2.343 [2.322, 2.363] | 2.402 / 2.431 |
| 40,960 | 512 | Every fourth | 131 | 31 | 96 / 0 / 0 | 94 | 2.350 [2.333, 2.373] | 2.429 / 2.447 |
| 40,952 | 512 | Idle | 132 | — | — | 0 | 2.077 [2.069, 2.086] | 2.119 / 2.119 |
| 40,952 | 512 | Empty gate | 131 | — | — | 0 | 2.388 [2.372, 2.401] | 2.433 / 2.440 |
| 40,952 | 512 | Stock | 131 | 31 | 96 / 0 / 0 | 0 | 2.681 [2.511, 2.790] | 3.045 / 3.054 |
| 40,952 | 512 | Every block | 131 | 30 | 96 / 0 / 0 | 93 | 2.374 [2.360, 2.398] | 2.440 / 2.445 |
| 40,952 | 512 | Every fourth | 131 | 31 | 96 / 0 / 0 | 91 | 2.387 [2.369, 2.407] | 2.455 / 2.464 |

Clocked separately with the host gate. Changes are paired against stock chunked attention.

| Keys | Variant | Attention, ms | Change, % |
| --- | --- | --- | --- |
| 32,768 | Uncut | 15.80 [15.51, 16.03] | -5.34 [-5.95, -4.55] |
| 32,768 | Stock | 16.36 [16.05, 16.74] | reference |
| 32,768 | Every block | 17.87 [17.62, 18.12] | 10.02 [9.71, 10.71] |
| 32,768 | Every fourth | 17.94 [17.55, 18.24] | 9.40 [9.28, 9.80] |
| 40,960 | Uncut | 20.72 [20.44, 20.94] | -3.79 [-4.38, -3.50] |
| 40,960 | Stock | 21.16 [20.89, 21.61] | reference |
| 40,960 | Every block | 23.13 [22.94, 23.41] | 9.44 [9.14, 10.26] |
| 40,960 | Every fourth | 22.97 [22.76, 23.36] | 9.17 [8.71, 9.75] |
| 40,952 | Uncut | 20.71 [20.55, 20.96] | -4.00 [-4.27, -3.66] |
| 40,952 | Stock | 21.39 [21.07, 21.80] | reference |
| 40,952 | Every block | 23.29 [23.08, 23.46] | 9.23 [8.61, 9.91] |
| 40,952 | Every fourth | 23.22 [23.01, 23.38] | 9.17 [8.50, 9.44] |

### GPU request timing, including the late triggers

The park distribution uses successful chunk parks. A terminal marker is counted separately. The last columns count absent acknowledgements, including cases where the GPU had already closed the span at the time of the request. The idle controls have no attention span.

| Keys | Threads | Attention | Parks | Delay, µs | p99 / max, µs | Last | Missed | Already closed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32,768 | 512 | Stock | 96 | 238.0 [134.4, 386.3] | 506.5 / 547.8 | 0 | 0 | 0 |
| 32,768 | 512 | Every block | 96 | 19.7 [19.1, 20.4] | 24.1 / 32.5 | 0 | 0 | 0 |
| 32,768 | 512 | Every fourth | 96 | 25.3 [22.6, 28.6] | 42.7 / 45.0 | 0 | 0 | 0 |
| 40,960 | 512 | Stock | 96 | 317.8 [176.6, 468.4] | 653.0 / 665.6 | 0 | 0 | 0 |
| 40,960 | 512 | Every block | 96 | 20.3 [19.7, 20.8] | 29.0 / 29.2 | 0 | 0 | 0 |
| 40,960 | 512 | Every fourth | 96 | 28.6 [25.1, 29.9] | 41.1 / 45.9 | 0 | 0 | 0 |
| 40,952 | 512 | Stock | 96 | 329.9 [154.5, 428.2] | 639.4 / 646.2 | 0 | 0 | 0 |
| 40,952 | 512 | Every block | 96 | 19.9 [19.5, 20.6] | 23.2 / 23.5 | 0 | 0 | 0 |
| 40,952 | 512 | Every fourth | 96 | 29.0 [23.8, 30.1] | 33.4 / 34.2 | 0 | 0 | 0 |

## What costs time without a stop?

These screens use the last chunk and a resident challenge image but issue no challenges. Bare is stock without a gate. Rebuilt is the ordinary persistent schedule with the gate. Empty adds a reset and a resume that skips every tile. First omits the resume from the original hook. Changes are relative to gated stock except for the last column, which compares the old per-block hook to the first pass with the same gate.

| Job | Keys | Bare, % | Rebuilt, % | Empty, % | First, % | Every block, % | Every fourth, % | Add resume, % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tune01 | 32,768 | -0.72 [-0.83, -0.68] | 0.29 [0.06, 0.43] | 2.62 [2.49, 2.74] | 7.01 [6.94, 7.09] | 8.70 [8.44, 8.86] | 8.16 [7.88, 8.25] | 1.57 [1.32, 1.76] |
| tune01 | 40,960 | -0.64 [-0.85, -0.61] | 0.32 [0.21, 0.40] | 2.16 [2.04, 2.26] | 6.88 [6.84, 7.01] | 8.28 [8.00, 8.52] | 7.99 [7.88, 8.14] | 1.23 [0.96, 1.61] |
| tune01 | 40,952 | -0.54 [-1.13, -0.47] | 0.18 [-0.39, 0.25] | 1.98 [1.89, 2.07] | 6.92 [6.85, 6.98] | 8.18 [8.09, 8.52] | 7.86 [7.73, 7.94] | 1.32 [0.89, 1.95] |
| tune02 | 32,768 | -0.76 [-0.83, -0.69] | 0.26 [0.21, 0.32] | 2.48 [2.39, 2.61] | 6.80 [6.62, 6.94] | 8.57 [8.39, 8.68] | 8.00 [7.85, 8.17] | 1.61 [1.55, 2.19] |
| tune02 | 40,960 | -0.69 [-0.73, -0.63] | 0.27 [0.21, 0.36] | 1.91 [1.74, 1.97] | 6.80 [6.74, 6.85] | 7.98 [7.93, 8.12] | 7.72 [7.64, 7.85] | 1.11 [1.02, 1.25] |
| tune02 | 40,952 | -0.53 [-0.55, -0.49] | 0.26 [0.20, 0.29] | 1.95 [1.89, 2.00] | 6.92 [6.88, 6.99] | 8.11 [7.94, 8.22] | 7.68 [7.59, 7.78] | 1.13 [0.87, 1.24] |
| tune03 | 32,768 | -0.73 [-0.83, -0.67] | 0.28 [0.20, 0.32] | 2.40 [2.31, 2.48] | 6.85 [6.75, 6.94] | 8.50 [8.37, 8.61] | 7.94 [7.85, 8.10] | 1.52 [1.39, 1.73] |
| tune03 | 40,960 | -0.64 [-0.71, -0.58] | 0.20 [0.17, 0.30] | 1.91 [1.85, 2.02] | 6.70 [6.64, 6.81] | 7.94 [7.90, 8.01] | 7.69 [7.63, 7.73] | 1.18 [0.97, 1.27] |
| tune03 | 40,952 | -0.53 [-0.58, -0.28] | 0.38 [0.32, 0.48] | 1.91 [1.85, 2.11] | 6.96 [6.86, 7.27] | 8.04 [7.88, 8.17] | 7.84 [7.77, 7.92] | 0.96 [0.43, 1.23] |
| tune04 | 32,768 | -0.65 [-0.75, -0.60] | 0.32 [0.18, 0.47] | 2.46 [2.38, 2.52] | 6.98 [6.89, 7.07] | 8.57 [8.48, 8.62] | 8.05 [7.96, 8.12] | 1.46 [1.37, 1.55] |
| tune04 | 40,960 | -0.57 [-0.62, -0.52] | 0.35 [0.31, 0.40] | 1.97 [1.91, 2.04] | 6.98 [6.92, 7.04] | 8.13 [8.00, 8.19] | 7.81 [7.72, 7.87] | 1.04 [0.83, 1.19] |
| tune04 | 40,952 | -0.54 [-0.62, -0.43] | 0.24 [0.02, 0.32] | 1.87 [1.78, 1.93] | 6.90 [6.86, 6.96] | 8.20 [8.10, 8.33] | 7.76 [7.62, 7.84] | 1.22 [1.10, 1.38] |
| tune05 | 32,768 | -0.67 [-0.73, -0.62] | 0.37 [0.29, 0.43] | 2.41 [2.32, 2.49] | 6.91 [6.85, 7.10] | 8.45 [8.38, 8.56] | 8.07 [8.00, 8.21] | 1.44 [1.22, 1.59] |
| tune05 | 40,960 | -0.52 [-0.57, -0.48] | 0.34 [0.29, 0.43] | 1.86 [1.78, 2.13] | 6.94 [6.80, 7.02] | 8.01 [7.96, 8.08] | 7.87 [7.75, 8.00] | 1.02 [0.89, 1.54] |
| tune05 | 40,952 | -0.53 [-0.57, -0.43] | 0.31 [0.26, 0.45] | 2.08 [2.01, 2.25] | 6.92 [6.87, 7.05] | 8.21 [8.10, 8.29] | 7.87 [7.77, 7.93] | 1.14 [0.88, 1.27] |

### FP32 backups

Each entry uses the original interrupt mechanism. Percent changes are against gated stock. The compiler control uses register usage level 3. The other columns give the number of FP32 output values backed up in shared memory per consumer thread. The zero-width version also changes wait placement. The first job waits inside the inner PV call and the second waits inside both PV calls and uses separate loops. Both keep two-level accumulation.

| Job | Keys | Compiler | 0 | 16 | 24 | 32 | 40 | 48 | 56 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tune01 | 32,768 | 10.27 [9.91, 10.48] | 42.37 [42.20, 42.48] | 30.15 [29.90, 30.26] | 30.57 [30.04, 30.72] | 21.98 [21.88, 22.17] | 21.20 [20.90, 21.31] | 27.51 [27.35, 27.66] | 35.93 [35.74, 36.09] |
| tune01 | 40,960 | 9.99 [9.90, 10.08] | 42.73 [42.57, 42.85] | 29.96 [29.85, 30.09] | 30.47 [30.33, 30.60] | 21.68 [21.48, 21.78] | 21.10 [20.99, 21.18] | 27.82 [27.58, 28.14] | 36.45 [36.09, 36.69] |
| tune01 | 40,952 | 9.96 [9.84, 10.11] | 42.44 [42.33, 43.13] | 29.94 [29.61, 30.14] | 30.40 [30.28, 30.53] | 21.62 [21.41, 21.72] | 21.11 [20.99, 21.64] | 27.39 [27.27, 27.59] | 35.86 [35.66, 36.46] |
| tune02 | 32,768 | 10.35 [10.14, 10.47] | 36.97 [36.78, 37.18] | 34.79 [34.62, 35.01] | 38.55 [38.35, 38.80] | 36.03 [35.81, 36.34] | 45.80 [45.40, 46.24] | 55.29 [55.07, 55.45] | 47.49 [47.25, 47.77] |
| tune02 | 40,960 | 9.88 [9.78, 9.95] | 36.83 [36.52, 37.06] | 34.62 [34.30, 34.94] | 38.46 [38.24, 38.66] | 35.77 [35.61, 36.28] | 45.06 [44.90, 45.27] | 55.05 [54.81, 55.26] | 47.33 [47.15, 47.45] |
| tune02 | 40,952 | 9.84 [9.75, 9.92] | 37.03 [36.73, 37.22] | 34.76 [34.34, 34.94] | 38.77 [38.61, 38.84] | 36.56 [36.29, 36.67] | 45.27 [44.99, 45.57] | 55.34 [55.08, 55.60] | 47.17 [47.04, 47.43] |

### FA3 schedules and synchronization

Each schedule gets a plain version with the same gate, and a version with checks, gate and masked resume. Each uses the same FP8 products and FP32 accumulation order within each output. Plain and hook are changes against stock. The last column compares the two normalized timings within each round. The compiler can change other instructions between builds, so this is a whole-implementation comparison. Cut tests include the no-stop control.

| Job | Keys | Schedule | Cut tests | Plain, % | Hook, % | Hook vs plain, % |
| --- | --- | --- | --- | --- | --- | --- |
| tune03 | 32,768 | `pv_first` | 5 | -22.34 [-22.41, -22.21] | -13.95 [-14.14, -13.62] | 10.69 [10.32, 11.13] |
| tune03 | 32,768 | `no_turns` | 5 | -6.07 [-6.17, -5.91] | 0.38 [0.31, 0.56] | 6.87 [6.70, 7.10] |
| tune03 | 32,768 | `both` | 5 | -20.61 [-21.04, -19.99] | -17.55 [-17.72, -17.38] | 3.89 [3.19, 4.47] |
| tune03 | 40,960 | `pv_first` | 5 | -22.67 [-22.79, -22.59] | -15.31 [-15.39, -15.16] | 9.58 [9.39, 9.73] |
| tune03 | 40,960 | `no_turns` | 5 | -6.62 [-6.75, -6.42] | -0.32 [-0.43, -0.23] | 6.81 [6.52, 6.95] |
| tune03 | 40,960 | `both` | 5 | -20.62 [-21.60, -19.77] | -18.19 [-18.34, -18.12] | 2.91 [1.87, 4.27] |
| tune03 | 40,952 | `pv_first` | 5 | -22.55 [-22.62, -22.47] | -15.02 [-15.27, -14.86] | 9.61 [9.36, 10.04] |
| tune03 | 40,952 | `no_turns` | 5 | -6.39 [-6.58, -6.24] | -0.33 [-0.56, -0.16] | 6.52 [6.18, 6.73] |
| tune03 | 40,952 | `both` | 5 | -20.48 [-21.31, -19.72] | -18.06 [-18.28, -17.92] | 2.83 [1.95, 4.22] |
| tune04 | 32,768 | `both` | 5 | -21.17 [-21.44, -20.72] | -17.74 [-17.82, -17.58] | 4.34 [3.79, 4.70] |
| tune04 | 32,768 | `single` | 5 | -12.43 [-12.53, -12.36] | -17.20 [-17.33, -17.08] | -5.47 [-5.64, -5.17] |
| tune04 | 32,768 | `early` | 5 | -20.76 [-21.54, -20.05] | -18.94 [-19.02, -18.83] | 2.62 [1.67, 3.34] |
| tune04 | 32,768 | `combined` | 5 | -12.46 [-12.51, -12.34] | -19.83 [-19.92, -19.76] | -8.40 [-8.63, -8.30] |
| tune04 | 32,768 | `stagger` | 5 | -24.74 [-24.79, -24.69] | -18.87 [-19.02, -18.76] | 7.84 [7.63, 7.94] |
| tune04 | 40,960 | `both` | 5 | -20.63 [-21.20, -20.04] | -18.33 [-18.41, -18.12] | 3.05 [2.05, 3.76] |
| tune04 | 40,960 | `single` | 5 | -12.41 [-12.46, -12.30] | -18.05 [-18.23, -17.92] | -6.53 [-6.66, -6.29] |
| tune04 | 40,960 | `early` | 5 | -20.43 [-20.91, -19.95] | -19.62 [-19.75, -19.38] | 1.18 [0.46, 2.11] |
| tune04 | 40,960 | `combined` | 5 | -12.45 [-12.60, -12.36] | -20.45 [-20.50, -20.34] | -9.09 [-9.40, -8.93] |
| tune04 | 40,960 | `stagger` | 5 | -24.96 [-25.00, -24.88] | -19.47 [-19.54, -19.42] | 7.27 [7.08, 7.61] |
| tune04 | 40,952 | `both` | 5 | -20.62 [-21.45, -20.08] | -18.16 [-18.29, -18.04] | 2.86 [2.24, 4.28] |
| tune04 | 40,952 | `single` | 5 | -12.47 [-12.56, -12.41] | -18.03 [-18.11, -17.89] | -6.35 [-6.46, -6.17] |
| tune04 | 40,952 | `early` | 5 | -20.71 [-21.09, -20.12] | -19.69 [-19.84, -19.59] | 1.39 [0.44, 1.90] |
| tune04 | 40,952 | `combined` | 5 | -12.51 [-12.57, -12.42] | -20.41 [-20.45, -20.33] | -9.03 [-9.17, -8.88] |
| tune04 | 40,952 | `stagger` | 5 | -25.00 [-25.04, -24.93] | -19.49 [-19.57, -19.41] | 7.35 [7.16, 7.54] |
| tune05 | 32,768 | `combined` | 5 | -12.45 [-12.56, -12.37] | -19.74 [-19.82, -19.65] | -8.34 [-8.44, -8.10] |
| tune05 | 32,768 | `stagger` | 5 | -24.73 [-24.80, -24.69] | -18.91 [-19.02, -18.82] | 7.72 [7.50, 7.87] |
| tune05 | 32,768 | `limit` | 5 | -12.36 [-12.45, -12.27] | -18.03 [-18.16, -17.92] | -6.49 [-6.66, -6.20] |
| tune05 | 32,768 | `limit_turns` | 5 | -24.71 [-24.77, -24.61] | -7.70 [-8.08, -7.52] | 22.65 [22.00, 22.96] |
| tune05 | 32,768 | `ahead` | 5 | -15.04 [-15.38, -14.70] | -14.94 [-15.07, -14.84] | 0.10 [-0.34, 0.55] |
| tune05 | 32,768 | `limit_ahead` | 5 | -14.96 [-15.25, -14.60] | -0.83 [-0.94, -0.69] | 16.64 [16.07, 17.10] |
| tune05 | 32,768 | `late_k` | 5 | -22.91 [-23.02, -22.81] | -19.05 [-19.10, -18.96] | 4.99 [4.78, 5.26] |
| tune05 | 40,960 | `combined` | 5 | -12.42 [-12.53, -12.34] | -20.40 [-20.48, -20.36] | -9.07 [-9.29, -8.96] |
| tune05 | 40,960 | `stagger` | 5 | -24.89 [-24.94, -24.81] | -19.47 [-19.59, -19.35] | 7.22 [7.00, 7.42] |
| tune05 | 40,960 | `limit` | 5 | -12.48 [-12.64, -12.38] | -18.53 [-18.71, -18.31] | -6.94 [-7.23, -6.53] |
| tune05 | 40,960 | `limit_turns` | 5 | -24.93 [-24.99, -24.87] | -8.69 [-9.00, -8.54] | 21.55 [21.16, 21.92] |
| tune05 | 40,960 | `ahead` | 5 | -15.90 [-16.15, -15.43] | -15.84 [-15.91, -15.75] | 0.03 [-0.54, 0.49] |
| tune05 | 40,960 | `limit_ahead` | 5 | -16.00 [-16.37, -15.73] | -0.83 [-1.10, -0.63] | 18.02 [17.86, 18.38] |
| tune05 | 40,960 | `late_k` | 5 | -23.05 [-23.13, -22.82] | -19.43 [-19.56, -19.29] | 4.77 [4.39, 5.03] |
| tune05 | 40,952 | `combined` | 5 | -12.43 [-12.56, -12.30] | -20.28 [-20.43, -20.23] | -8.91 [-9.11, -8.75] |
| tune05 | 40,952 | `stagger` | 5 | -24.78 [-24.83, -24.74] | -19.40 [-19.49, -19.29] | 7.18 [7.00, 7.36] |
| tune05 | 40,952 | `limit` | 5 | -12.39 [-12.50, -12.28] | -18.49 [-18.62, -18.41] | -7.02 [-7.20, -6.68] |
| tune05 | 40,952 | `limit_turns` | 5 | -24.72 [-24.75, -24.64] | -7.91 [-8.16, -7.67] | 22.27 [21.98, 22.70] |
| tune05 | 40,952 | `ahead` | 5 | -16.34 [-16.65, -16.00] | -15.60 [-15.79, -15.36] | 0.85 [0.34, 1.24] |
| tune05 | 40,952 | `limit_ahead` | 5 | -16.28 [-16.56, -16.05] | -0.59 [-0.72, -0.31] | 18.77 [18.31, 19.52] |
| tune05 | 40,952 | `late_k` | 5 | -22.85 [-23.00, -22.61] | -19.45 [-19.48, -19.35] | 4.37 [4.09, 4.65] |

## Last chunk of attention

Each job timed the same final query strip, with freshly generated inputs from the same seed. The change in uninterrupted time is paired with the installed kernel and the same host gate. The rebuilt control keeps the original persistent scheduler. The static control uses one block per tile. The first job uses that schedule on the interruptible path too.

| Build | Keys | Queries | Rebuilt, % | Static, % | Every block, % | Every fourth, % |
| --- | --- | --- | --- | --- | --- | --- |
| Static schedule | 32,768 | 256 | 0.41 [0.27, 0.48] | 24.23 [24.14, 24.33] | 23.35 [23.16, 23.45] | 21.57 [21.42, 21.61] |
| Static schedule | 40,960 | 256 | 0.32 [0.23, 0.42] | 24.74 [24.63, 24.95] | 23.47 [23.32, 23.69] | 21.37 [21.08, 21.58] |
| Static schedule | 40,952 | 248 | 0.28 [0.11, 0.31] | 24.77 [24.43, 24.87] | 23.55 [23.42, 23.73] | 21.59 [21.25, 21.72] |
| Persistent first pass | 32,768 | 256 | 0.50 [0.40, 0.58] | 24.13 [24.03, 24.28] | 8.96 [8.72, 9.08] | 8.23 [7.97, 8.35] |
| Persistent first pass | 40,960 | 256 | 0.43 [0.37, 0.47] | 24.95 [24.77, 25.15] | 8.66 [8.52, 8.74] | 7.84 [7.70, 7.95] |
| Persistent first pass | 40,952 | 248 | 0.49 [0.38, 0.53] | 24.83 [24.69, 24.98] | 8.70 [8.59, 8.79] | 7.85 [7.73, 7.96] |
| Earlier decision | 32,768 | 256 | 0.52 [0.38, 0.61] | 24.29 [24.07, 24.33] | 37.87 [37.77, 37.98] | 35.19 [35.05, 35.31] |
| Earlier decision | 40,960 | 256 | 0.46 [0.39, 0.58] | 24.92 [24.73, 25.13] | 38.76 [38.38, 38.99] | 34.88 [34.68, 35.14] |
| Earlier decision | 40,952 | 248 | 0.45 [0.13, 0.51] | 24.81 [24.58, 24.87] | 42.72 [41.53, 44.40] | 35.13 [34.82, 35.35] |
| Persistent resume | 32,768 | 256 | 0.29 [0.11, 0.39] | 24.00 [23.91, 24.10] | 8.59 [8.47, 8.65] | 8.19 [8.10, 8.32] |
| Persistent resume | 40,960 | 256 | 0.37 [0.26, 0.42] | 24.68 [24.64, 24.87] | 8.24 [8.07, 8.33] | 7.75 [7.50, 7.93] |
| Persistent resume | 40,952 | 248 | 0.21 [0.11, 0.31] | 24.73 [24.67, 25.13] | 8.13 [8.06, 8.28] | 7.87 [7.78, 8.03] |
| Descending key index | 32,768 | 256 | 0.24 [0.05, 0.31] | 24.10 [24.04, 24.18] | 8.58 [8.47, 8.63] | 8.09 [7.97, 8.24] |
| Descending key index | 40,960 | 256 | 0.38 [0.31, 0.47] | 24.68 [24.60, 24.84] | 8.18 [7.95, 8.28] | 7.80 [7.67, 7.99] |
| Descending key index | 40,952 | 248 | 0.14 [0.06, 0.20] | 24.56 [24.43, 24.66] | 8.09 [7.98, 8.22] | 7.78 [7.66, 7.92] |

### Checks and pauses by build

Forced checks include completed tiles, unfinished tiles and a mixed case with canaries on the completed tiles during resume. A successful park need not discard any tiles. Host counts cover all tested stop variants. Final chunk times after the root include the gate release and last marker. These separate jobs used the original p2 launch.

| Build | Keys | Steps | Cut tests | Mixed | Parks | Issued | Every block park, µs | After root, µs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Static schedule | 32,768 | 21824 | 14 | 1 | 457/480 | 470 | 18.6 [18.0, 19.3] | 709.6 [692.9, 769.6] |
| Static schedule | 40,960 | 27296 | 14 | 1 | 453/480 | 462 | 18.7 [18.0, 19.7] | 882.0 [856.4, 948.1] |
| Static schedule | 40,952 | 27296 | 14 | 1 | 446/480 | 457 | 18.7 [18.2, 19.8] | 888.3 [868.1, 962.8] |
| Persistent first pass | 32,768 | 21824 | 14 | 1 | 480/480 | 480 | 20.6 [20.0, 21.2] | 717.6 [698.1, 766.7] |
| Persistent first pass | 40,960 | 27296 | 14 | 1 | 480/480 | 480 | 21.0 [20.5, 21.6] | 892.4 [872.0, 937.3] |
| Persistent first pass | 40,952 | 27296 | 14 | 1 | 480/480 | 480 | 20.3 [19.8, 20.9] | 885.2 [869.8, 937.4] |
| Earlier decision | 32,768 | 21824 | 14 | 1 | 480/480 | 480 | 23.8 [23.2, 24.8] | 699.3 [691.9, 747.6] |
| Earlier decision | 40,960 | 27296 | 14 | 1 | 480/480 | 480 | 24.3 [23.7, 25.1] | 881.0 [863.8, 936.3] |
| Earlier decision | 40,952 | 27296 | 14 | 1 | 480/480 | 480 | 23.7 [23.1, 24.6] | 884.5 [860.5, 916.4] |
| Persistent resume | 32,768 | 21824 | 14 | 1 | 480/480 | 480 | 20.3 [19.7, 20.9] | 584.3 [566.9, 626.2] |
| Persistent resume | 40,960 | 27296 | 14 | 1 | 480/480 | 480 | 20.6 [20.0, 21.4] | 737.5 [711.2, 775.2] |
| Persistent resume | 40,952 | 27296 | 14 | 1 | 479/480 | 479 | 19.6 [19.1, 20.3] | 730.0 [710.5, 781.5] |
| Descending key index | 32,768 | 21824 | 14 | 1 | 480/480 | 480 | 20.1 [19.7, 21.0] | 578.8 [567.0, 629.3] |
| Descending key index | 40,960 | 27296 | 14 | 1 | 480/480 | 480 | 20.4 [19.8, 21.2] | 723.9 [711.4, 775.7] |
| Descending key index | 40,952 | 27296 | 14 | 1 | 480/480 | 480 | 19.7 [19.1, 20.3] | 719.0 [710.5, 781.2] |

### Final isolated polling sweep

This build uses a descending key index for checks on every block, specializes every fourth and takes the remaining intervals at runtime. All resumption uses the persistent schedule. Only uninterrupted time was measured for the intervals without a pause sample.

| Keys | Interval | Change, % | Stops tested | Host, µs | p99 / max | GPU, µs | p99 / max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32,768 | 1 | 8.58 [8.47, 8.63] | 96 | 16.6 [16.1, 17.0] | 18.2 / 19.6 | 20.1 [19.7, 21.0] | 22.3 / 22.3 |
| 32,768 | 2 | 8.67 [8.51, 8.76] | 0 | — | — | — | — |
| 32,768 | 4 | 8.09 [7.97, 8.24] | 96 | 22.8 [19.9, 24.3] | 27.2 / 43.1 | 27.9 [24.1, 30.1] | 33.9 / 36.2 |
| 32,768 | 8 | 8.19 [8.05, 8.26] | 96 | 28.8 [24.0, 35.0] | 41.3 / 53.2 | 34.6 [27.0, 40.8] | 47.6 / 47.8 |
| 32,768 | 16 | 8.30 [8.09, 8.37] | 0 | — | — | — | — |
| 40,960 | 1 | 8.18 [7.95, 8.28] | 96 | 15.9 [15.5, 16.2] | 18.2 / 18.3 | 20.4 [19.8, 21.2] | 23.2 / 23.5 |
| 40,960 | 2 | 8.38 [8.16, 8.49] | 0 | — | — | — | — |
| 40,960 | 4 | 7.80 [7.67, 7.99] | 96 | 24.3 [20.8, 25.1] | 26.2 / 28.2 | 27.6 [23.8, 29.7] | 32.7 / 32.9 |
| 40,960 | 8 | 7.91 [7.78, 8.05] | 96 | 30.0 [22.9, 34.4] | 37.0 / 37.4 | 34.5 [27.0, 40.2] | 46.3 / 48.0 |
| 40,960 | 16 | 7.76 [7.60, 7.98] | 0 | — | — | — | — |
| 40,952 | 1 | 8.09 [7.98, 8.22] | 96 | 15.9 [15.5, 16.3] | 18.3 / 22.4 | 19.7 [19.1, 20.3] | 22.1 / 22.3 |
| 40,952 | 2 | 7.98 [7.90, 8.11] | 0 | — | — | — | — |
| 40,952 | 4 | 7.78 [7.66, 7.92] | 96 | 24.3 [22.0, 25.1] | 29.4 / 49.5 | 27.9 [24.4, 30.1] | 34.0 / 34.2 |
| 40,952 | 8 | 8.06 [7.88, 8.15] | 96 | 32.0 [26.2, 36.0] | 38.1 / 42.2 | 35.6 [29.1, 41.6] | 48.0 / 48.2 |
| 40,952 | 16 | 7.79 [7.62, 7.98] | 0 | — | — | — | — |

## Isolated challenge handoff

The resident gate stays on an SM. Event release splits attention into prearranged graphs, with a stream dependency on the challenge before resumption. It only handles a known boundary. The reservation control asks for extra shared memory per challenge block. SMs is the range of distinct SMs visited by the memory chain. Drain is request to park or to the closing marker. After root measures the rest of the isolated graph.

| Job | Keys | Threads | Mode | Attention | N | SMs | Drain, µs | Reply, ms | p99 / max, ms | After root, µs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| handoff01 | 32,768 | 512 | Event | Stock | 128 | 132 | 339.0 [224.7, 457.9] | 2.376 [2.250, 2.490] | 2.708 / 2.720 | 6.6 [6.5, 6.7] |
| handoff01 | 32,768 | 512 | Event | Every fourth | 128 | 132 | 28.4 [25.0, 30.3] | 2.062 [2.045, 2.092] | 2.150 / 2.211 | 744.5 [706.9, 776.5] |
| handoff01 | 32,768 | 512 | Event | Every block | 128 | 132 | 20.4 [19.6, 21.2] | 2.055 [2.039, 2.078] | 2.183 / 2.188 | 745.8 [706.9, 776.8] |
| handoff01 | 32,768 | 512 | Event | Empty | 128 | 132 | 2.7 [2.6, 2.8] | 2.044 [2.024, 2.066] | 2.137 / 2.152 | 6.7 [6.6, 6.8] |
| handoff01 | 32,768 | 512 | Resident | Stock | 128 | 131 | 337.5 [223.1, 455.7] | 2.560 [2.419, 2.670] | 2.880 / 2.900 | 5.5 [5.4, 5.7] |
| handoff01 | 32,768 | 512 | Resident | Every fourth | 128 | 131 | 29.4 [27.2, 31.5] | 2.239 [2.208, 2.262] | 2.346 / 2.348 | 757.6 [723.1, 786.9] |
| handoff01 | 32,768 | 512 | Resident | Every block | 128 | 131 | 21.4 [20.6, 22.1] | 2.226 [2.196, 2.250] | 2.359 / 2.451 | 757.4 [723.7, 783.4] |
| handoff01 | 32,768 | 512 | Idle | Idle | 128 | 132 | — | 2.045 [2.031, 2.070] | 2.144 / 2.160 | — |
| handoff01 | 32,768 | 512 | Resident | Empty | 128 | 131 | 5.2 [5.2, 5.4] | 2.231 [2.205, 2.255] | 2.366 / 2.451 | — |
| handoff01 | 40,960 | 512 | Event | Stock | 128 | 132 | 432.5 [271.5, 562.6] | 2.461 [2.306, 2.601] | 2.789 / 2.798 | 6.7 [6.6, 6.8] |
| handoff01 | 40,960 | 512 | Event | Every fourth | 128 | 132 | 28.3 [24.8, 30.5] | 2.067 [2.053, 2.083] | 2.134 / 2.191 | 924.5 [883.4, 960.0] |
| handoff01 | 40,960 | 512 | Event | Every block | 128 | 132 | 20.4 [19.6, 21.1] | 2.059 [2.046, 2.077] | 2.155 / 2.180 | 932.9 [891.9, 959.9] |
| handoff01 | 40,960 | 512 | Event | Empty | 128 | 132 | 2.6 [2.5, 2.7] | 2.045 [2.036, 2.064] | 2.109 / 2.140 | 6.5 [6.4, 6.7] |
| handoff01 | 40,960 | 512 | Resident | Stock | 128 | 131 | 426.5 [279.3, 560.8] | 2.631 [2.495, 2.811] | 2.989 / 3.014 | 5.5 [5.3, 5.7] |
| handoff01 | 40,960 | 512 | Resident | Every fourth | 128 | 131 | 29.7 [25.5, 31.6] | 2.249 [2.226, 2.281] | 2.384 / 2.415 | 936.4 [902.4, 972.3] |
| handoff01 | 40,960 | 512 | Resident | Every block | 128 | 131 | 21.4 [20.8, 22.2] | 2.245 [2.218, 2.269] | 2.340 / 2.404 | 946.0 [901.8, 974.4] |
| handoff01 | 40,960 | 512 | Idle | Idle | 128 | 132 | — | 2.051 [2.034, 2.071] | 2.146 / 2.172 | — |
| handoff01 | 40,960 | 512 | Resident | Empty | 128 | 131 | 5.2 [5.2, 5.4] | 2.243 [2.225, 2.271] | 2.348 / 2.387 | — |
| handoff01 | 40,952 | 512 | Event | Stock | 128 | 132 | 451.7 [287.0, 537.4] | 2.490 [2.337, 2.580] | 2.794 / 2.836 | 6.7 [6.6, 6.8] |
| handoff01 | 40,952 | 512 | Event | Every fourth | 128 | 132 | 29.0 [24.9, 31.0] | 2.075 [2.058, 2.089] | 2.145 / 2.190 | 922.4 [885.5, 953.6] |
| handoff01 | 40,952 | 512 | Event | Every block | 128 | 132 | 20.6 [20.0, 21.2] | 2.062 [2.052, 2.082] | 2.168 / 2.186 | 921.7 [886.3, 953.7] |
| handoff01 | 40,952 | 512 | Event | Empty | 128 | 132 | 2.7 [2.6, 2.8] | 2.056 [2.039, 2.076] | 2.129 / 2.160 | 6.5 [6.4, 6.7] |
| handoff01 | 40,952 | 512 | Resident | Stock | 128 | 131 | 454.9 [287.3, 545.1] | 2.682 [2.541, 2.797] | 3.016 / 3.025 | 5.6 [5.5, 5.8] |
| handoff01 | 40,952 | 512 | Resident | Every fourth | 128 | 131 | 29.9 [26.6, 31.6] | 2.273 [2.253, 2.295] | 2.388 / 2.405 | 933.9 [906.4, 970.3] |
| handoff01 | 40,952 | 512 | Resident | Every block | 128 | 131 | 21.5 [20.9, 22.2] | 2.265 [2.238, 2.292] | 2.373 / 2.388 | 933.8 [904.4, 967.3] |
| handoff01 | 40,952 | 512 | Idle | Idle | 128 | 132 | — | 2.056 [2.043, 2.081] | 2.167 / 2.183 | — |
| handoff01 | 40,952 | 512 | Resident | Empty | 128 | 131 | 5.2 [5.2, 5.4] | 2.267 [2.251, 2.287] | 2.386 / 2.422 | — |
| handoff02 | 32,768 | 512 | Event | Stock | 128 | 132 | 306.8 [187.2, 435.2] | 2.322 [2.208, 2.467] | 2.616 / 2.650 | 6.4 [6.3, 6.5] |
| handoff02 | 32,768 | 512 | Event | Every fourth | 128 | 132 | 27.5 [24.6, 29.1] | 2.051 [2.039, 2.062] | 2.101 / 2.108 | 566.9 [552.4, 581.3] |
| handoff02 | 32,768 | 512 | Event | Every block | 128 | 132 | 19.3 [18.8, 20.0] | 2.043 [2.031, 2.053] | 2.104 / 2.121 | 564.6 [552.3, 578.4] |
| handoff02 | 32,768 | 512 | Event | Empty | 128 | 132 | 2.5 [2.5, 2.6] | 2.030 [2.015, 2.042] | 2.075 / 2.078 | 6.5 [6.5, 6.6] |
| handoff02 | 32,768 | 512 | Reserved | Stock | 128 | 131 | 311.0 [171.7, 423.4] | 3.321 [3.186, 3.451] | 3.690 / 3.708 | 5.3 [5.2, 5.6] |
| handoff02 | 32,768 | 512 | Reserved | Every fourth | 128 | 131 | 27.1 [24.7, 28.6] | 3.029 [2.996, 3.061] | 3.133 / 3.162 | 573.0 [556.0, 589.3] |
| handoff02 | 32,768 | 512 | Reserved | Every block | 128 | 131 | 20.2 [19.8, 21.0] | 3.021 [2.988, 3.055] | 3.147 / 3.175 | 572.4 [554.3, 589.0] |
| handoff02 | 32,768 | 512 | Reserved | Idle | 128 | 132 | — | 2.169 [2.147, 2.188] | 2.233 / 2.238 | — |
| handoff02 | 32,768 | 512 | Reserved | Empty | 128 | 131 | 5.1 [5.1, 5.1] | 3.008 [2.985, 3.038] | 3.121 / 3.167 | — |
| handoff02 | 32,768 | 512 | Resident | Stock | 128 | 131 | 309.2 [181.3, 434.6] | 2.487 [2.359, 2.629] | 2.781 / 2.889 | 5.3 [5.2, 5.4] |
| handoff02 | 32,768 | 512 | Resident | Every fourth | 128 | 131 | 27.7 [24.0, 29.2] | 2.214 [2.175, 2.249] | 2.315 / 2.328 | 566.3 [551.6, 582.1] |
| handoff02 | 32,768 | 512 | Resident | Every block | 128 | 131 | 20.3 [19.6, 20.8] | 2.206 [2.172, 2.233] | 2.314 / 2.327 | 564.8 [552.1, 580.9] |
| handoff02 | 32,768 | 512 | Idle | Idle | 128 | 132 | — | 2.036 [2.022, 2.049] | 2.098 / 2.117 | — |
| handoff02 | 32,768 | 512 | Resident | Empty | 128 | 131 | 5.1 [5.1, 5.1] | 2.220 [2.183, 2.240] | 2.330 / 2.341 | — |
| handoff02 | 40,960 | 512 | Event | Stock | 128 | 132 | 398.7 [241.8, 536.2] | 2.442 [2.265, 2.577] | 2.740 / 2.805 | 6.6 [6.5, 6.6] |
| handoff02 | 40,960 | 512 | Event | Every fourth | 128 | 132 | 26.6 [24.0, 29.3] | 2.071 [2.057, 2.080] | 2.114 / 2.116 | 711.8 [694.4, 726.2] |
| handoff02 | 40,960 | 512 | Event | Every block | 128 | 132 | 19.7 [19.1, 20.4] | 2.061 [2.051, 2.072] | 2.124 / 2.129 | 710.6 [693.9, 720.7] |
| handoff02 | 40,960 | 512 | Event | Empty | 128 | 132 | 2.6 [2.5, 2.6] | 2.050 [2.033, 2.064] | 2.096 / 2.125 | 6.4 [6.3, 6.5] |
| handoff02 | 40,960 | 512 | Reserved | Stock | 128 | 131 | 404.9 [238.5, 545.3] | 3.414 [3.269, 3.570] | 3.774 / 3.826 | 5.3 [5.2, 5.5] |
| handoff02 | 40,960 | 512 | Reserved | Every fourth | 128 | 131 | 27.0 [23.5, 29.0] | 3.054 [3.026, 3.084] | 3.155 / 3.163 | 716.1 [699.2, 738.1] |
| handoff02 | 40,960 | 512 | Reserved | Every block | 128 | 131 | 20.1 [19.5, 20.7] | 3.048 [3.025, 3.078] | 3.154 / 3.156 | 717.8 [696.9, 737.4] |
| handoff02 | 40,960 | 512 | Reserved | Idle | 128 | 132 | — | 2.185 [2.163, 2.209] | 2.244 / 2.254 | — |
| handoff02 | 40,960 | 512 | Reserved | Empty | 128 | 131 | 5.1 [5.1, 5.1] | 3.037 [3.005, 3.064] | 3.143 / 3.145 | — |
| handoff02 | 40,960 | 512 | Resident | Stock | 128 | 131 | 390.8 [234.7, 541.7] | 2.656 [2.473, 2.791] | 3.031 / 3.065 | 5.3 [5.2, 6.3] |
| handoff02 | 40,960 | 512 | Resident | Every fourth | 128 | 131 | 26.5 [23.3, 29.0] | 2.284 [2.250, 2.307] | 2.365 / 2.388 | 712.4 [695.4, 729.2] |
| handoff02 | 40,960 | 512 | Resident | Every block | 128 | 131 | 20.3 [19.9, 21.1] | 2.278 [2.247, 2.298] | 2.373 / 2.390 | 713.2 [698.1, 731.2] |
| handoff02 | 40,960 | 512 | Idle | Idle | 128 | 132 | — | 2.055 [2.042, 2.067] | 2.117 / 2.141 | — |
| handoff02 | 40,960 | 512 | Resident | Empty | 128 | 131 | 5.1 [5.1, 5.1] | 2.286 [2.249, 2.304] | 2.363 / 2.384 | — |
| handoff02 | 40,952 | 512 | Event | Stock | 128 | 132 | 403.9 [234.2, 552.7] | 2.454 [2.275, 2.597] | 2.775 / 2.812 | 6.6 [6.5, 6.7] |
| handoff02 | 40,952 | 512 | Event | Every fourth | 128 | 132 | 27.4 [24.5, 29.2] | 2.083 [2.073, 2.093] | 2.113 / 2.126 | 717.1 [701.5, 734.4] |
| handoff02 | 40,952 | 512 | Event | Every block | 128 | 132 | 19.9 [19.4, 20.4] | 2.078 [2.068, 2.087] | 2.131 / 2.142 | 718.2 [704.9, 735.7] |
| handoff02 | 40,952 | 512 | Event | Empty | 128 | 132 | 2.6 [2.5, 2.7] | 2.064 [2.050, 2.074] | 2.097 / 2.099 | 6.3 [6.2, 6.4] |
| handoff02 | 40,952 | 512 | Reserved | Stock | 128 | 131 | 390.0 [232.9, 554.2] | 3.429 [3.292, 3.594] | 3.817 / 3.830 | 5.4 [5.4, 5.6] |
| handoff02 | 40,952 | 512 | Reserved | Every fourth | 128 | 131 | 27.5 [24.2, 29.3] | 3.067 [3.043, 3.099] | 3.168 / 3.173 | 724.3 [705.5, 739.1] |
| handoff02 | 40,952 | 512 | Reserved | Every block | 128 | 131 | 19.5 [19.0, 20.1] | 3.063 [3.038, 3.089] | 3.164 / 3.215 | 725.2 [706.2, 745.7] |
| handoff02 | 40,952 | 512 | Reserved | Idle | 128 | 132 | — | 2.190 [2.173, 2.212] | 2.263 / 2.269 | — |
| handoff02 | 40,952 | 512 | Reserved | Empty | 128 | 131 | 5.1 [5.1, 5.1] | 3.060 [3.034, 3.083] | 3.156 / 3.203 | — |
| handoff02 | 40,952 | 512 | Resident | Stock | 128 | 131 | 401.5 [234.2, 552.9] | 2.695 [2.525, 2.855] | 3.069 / 3.076 | 5.4 [5.3, 5.6] |
| handoff02 | 40,952 | 512 | Resident | Every fourth | 128 | 131 | 29.0 [25.4, 30.0] | 2.329 [2.291, 2.357] | 2.414 / 2.422 | 718.6 [697.8, 735.1] |
| handoff02 | 40,952 | 512 | Resident | Every block | 128 | 131 | 19.7 [19.2, 20.4] | 2.322 [2.288, 2.347] | 2.405 / 2.417 | 718.9 [704.4, 736.8] |
| handoff02 | 40,952 | 512 | Idle | Idle | 128 | 132 | — | 2.067 [2.056, 2.076] | 2.121 / 2.122 | — |
| handoff02 | 40,952 | 512 | Resident | Empty | 128 | 131 | 5.1 [5.1, 5.1] | 2.329 [2.305, 2.360] | 2.411 / 2.425 | — |
| handoff03 | 40,960 | 512 | Event | Stock | 128 | 132 | 435.9 [298.5, 609.6] | 2.532 [2.357, 2.713] | 2.871 / 2.919 | 6.7 [6.6, 6.8] |
| handoff03 | 40,960 | 512 | Event | Every block | 128 | 132 | 20.7 [20.1, 21.2] | 2.097 [2.066, 2.118] | 2.199 / 2.203 | 791.3 [775.3, 802.8] |
| handoff03 | 40,960 | 512 | Event | Empty | 128 | 132 | 2.6 [2.4, 2.7] | 2.083 [2.057, 2.108] | 2.183 / 2.193 | 6.7 [6.6, 6.8] |
| handoff03 | 40,960 | 512 | Resident | Stock | 128 | 131 | 436.6 [295.4, 607.1] | 2.704 [2.554, 2.910] | 3.140 / 3.174 | 5.6 [5.6, 6.5] |
| handoff03 | 40,960 | 512 | Resident | Every block | 128 | 131 | 20.8 [20.2, 21.4] | 2.288 [2.246, 2.324] | 2.454 / 2.466 | 795.8 [775.4, 804.6] |
| handoff03 | 40,960 | 512 | Idle | Idle | 128 | 132 | — | 2.098 [2.068, 2.126] | 2.204 / 2.208 | — |
| handoff03 | 40,960 | 512 | Resident | Empty | 128 | 131 | 5.1 [5.1, 5.3] | 2.304 [2.252, 2.327] | 2.449 / 2.475 | — |
| handoff03 | 40,960 | 256 | Resident | Stock | 128 | 132 | 440.3 [293.9, 607.5] | 2.525 [2.376, 2.725] | 2.919 / 2.936 | 5.7 [5.6, 5.7] |
| handoff03 | 40,960 | 256 | Resident | Every block | 128 | 132 | 21.0 [20.4, 21.5] | 2.107 [2.095, 2.135] | 2.203 / 2.205 | 801.8 [776.0, 803.8] |
| handoff03 | 40,960 | 256 | Idle | Idle | 128 | 132 | — | 2.100 [2.073, 2.123] | 2.187 / 2.193 | — |
| handoff03 | 40,960 | 256 | Resident | Empty | 128 | 132 | 5.1 [5.1, 5.3] | 2.100 [2.088, 2.126] | 2.195 / 2.216 | — |
| handoff03 | 40,960 | 128 | Resident | Stock | 128 | 132 | 436.4 [295.3, 610.7] | 2.564 [2.413, 2.753] | 2.933 / 2.972 | 5.6 [5.6, 5.7] |
| handoff03 | 40,960 | 128 | Resident | Every block | 128 | 132 | 21.1 [20.6, 21.6] | 2.150 [2.110, 2.175] | 2.259 / 2.264 | 802.6 [775.9, 804.2] |
| handoff03 | 40,960 | 128 | Idle | Idle | 128 | 132 | — | 2.118 [2.083, 2.151] | 2.228 / 2.272 | — |
| handoff03 | 40,960 | 128 | Resident | Empty | 128 | 132 | 5.1 [5.1, 5.2] | 2.128 [2.090, 2.160] | 2.233 / 2.255 | — |
| handoff03 | 40,960 | 64 | Resident | Stock | 128 | 131 | 436.1 [301.7, 608.4] | 2.644 [2.478, 2.804] | 3.010 / 3.020 | 5.6 [5.5, 5.9] |
| handoff03 | 40,960 | 64 | Resident | Every block | 128 | 131 | 20.8 [20.3, 21.5] | 2.211 [2.172, 2.239] | 2.322 / 2.349 | 802.9 [777.9, 805.4] |
| handoff03 | 40,960 | 64 | Idle | Idle | 128 | 132 | — | 2.161 [2.129, 2.208] | 2.300 / 2.322 | — |
| handoff03 | 40,960 | 64 | Resident | Empty | 128 | 131 | 5.1 [5.1, 5.3] | 2.196 [2.169, 2.234] | 2.296 / 2.308 | — |
| handoff03 | 40,960 | 32 | Resident | Stock | 128 | 131 | 435.7 [302.0, 613.3] | 2.623 [2.476, 2.835] | 2.992 / 3.004 | 5.6 [5.5, 5.9] |
| handoff03 | 40,960 | 32 | Resident | Every block | 128 | 131 | 21.1 [20.5, 21.7] | 2.207 [2.169, 2.239] | 2.311 / 2.320 | 791.2 [776.4, 804.1] |
| handoff03 | 40,960 | 32 | Idle | Idle | 128 | 132 | — | 2.196 [2.149, 2.233] | 2.287 / 2.293 | — |
| handoff03 | 40,960 | 32 | Resident | Empty | 128 | 131 | 5.1 [5.1, 5.3] | 2.199 [2.174, 2.236] | 2.280 / 2.289 | — |

The reservation was 120 KiB per block. The occupancy calculation gave a maximum of 1 challenge block per SM.

## Reproduction ledger

The first reduced run, `local-20261217-014025-2535790` in `check01.json`, failed while viewing a non-contiguous LSE slice as bytes in Python. Its sanitizer log reported 0 memory errors. All subsequent reduced runs completed. Each is paired with the full job made from the same measured files. Use the listed revision for historic builds. The row name links to the full record. Checks are numbered in execution order.

| Row | Git | Experiment | Check | Reduced job | Measured job | Timing rounds | Replays | Host trials | p2 trials |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [timing01](../results/fa3_stop/timing01.json) | `9006b54` | Static schedule | check02 | `local-20261217-014047-2535974` | `local-20261217-014111-2536169` | 31 | 5 | 96 | 96 |
| [timing02](../results/fa3_stop/timing02.json) | `459950d` | Persistent first pass | check03 | `local-20261217-014355-2538597` | `local-20261217-014411-2538765` | 31 | 5 | 96 | 96 |
| [timing03](../results/fa3_stop/timing03.json) | `ae8aeb4` | Earlier decision | check04 | `local-20261217-014838-2541543` | `local-20261217-014855-2541737` | 31 | 5 | 96 | 96 |
| [handoff01](../results/fa3_stop/handoff01.json) | `16ee19c` | Event and resident gate | check05 | `local-20261217-014956-2543560` | `local-20261217-015010-2543733` | — | — | — | 128 |
| [timing04](../results/fa3_stop/timing04.json) | `5147921` | Persistent resume | check06 | `local-20261217-015322-2544713` | `local-20261217-015339-2544883` | 31 | 5 | 96 | 96 |
| [timing05](../results/fa3_stop/timing05.json) | `039b5f9` | Descending key index | check07 | `local-20261217-015628-2547414` | `local-20261217-015650-2547608` | 31 | 5 | 96 | 96 |
| [q32a](../results/fa3_stop/q32a.json) | `4e56b36` | All chunks, interior timings | check08 | `local-20261217-015809-2549827` | `local-20261217-015831-2550049` | 25 | 1 | 96 | 96 |
| [handoff02](../results/fa3_stop/handoff02.json) | `bc10fe9` | Shared memory reservation | check09 | `local-20261217-020142-2551850` | `local-20261217-020201-2552018` | — | — | — | 128 |
| [handoff03](../results/fa3_stop/handoff03.json) | `741ea29` | Challenge block sizes | check10 | `local-20261217-020406-2552649` | `local-20261217-020424-2552834` | — | — | — | 128 |
| [q32b](../results/fa3_stop/q32b.json) | `944ea64` | All chunks, full span | check11 | `local-20261217-020506-2553170` | `local-20261217-020524-2553752` | 31 | 1 | 192 | 192 |
| [tune01](../results/fa3_stop/tune01.json) | `a63dead` | FP32 backup in shared memory | check12 | `local-20261217-021509-2558458` | `local-20261217-021542-2558903` | 31 | 5 | — | — |
| [tune02](../results/fa3_stop/tune02.json) | `047e71e` | Separate backups and waits | check13 | `local-20261217-021959-2562059` | `local-20261217-022018-2562375` | 31 | 5 | — | — |
| [tune03](../results/fa3_stop/tune03.json) | `e19d30a` | Reorder the products | check14 | `local-20261217-022226-2563963` | `local-20261217-022248-2564310` | 31 | 5 | — | — |
| [q32c](../results/fa3_stop/q32c.json) | `7489bd2` | Full PV-first schedules | check15 | `local-20261217-022405-2565131` | `local-20261217-022426-2566184` | 31 | 1 | 192 | 192 |
| [tune04](../results/fa3_stop/tune04.json) | `86b25b3` | One wave and earlier polling | check16 | `local-20261217-022828-2573294` | `local-20261217-022900-2573715` | 31 | 5 | — | — |
| [tune05](../results/fa3_stop/tune05.json) | `bac8c24` | Single cutoff and synchronization | check17 | `local-20261217-023232-2577366` | `local-20261217-023257-2577844` | 31 | 5 | — | — |
| [q32d](../results/fa3_stop/q32d.json) | `a6e123d` | Full one-wave comparison | check18 | `local-20261217-023417-2578493` | `local-20261217-023449-2578879` | 31 | 1 | 384 | 384 |

Trial counts are per shape and variant, including each applicable launch size. The reduced jobs test code paths, not speed. All jobs use the same GPU model and cap. Clock and power columns give the sampled median [p5, p95] during measurement.

| Row | Board | GPU | Cap, W | Samples | Clock, MHz | Power, W |
| --- | --- | --- | --- | --- | --- | --- |
| timing01 | board c | NVIDIA H100 NVL | 400 | 401 | 1545 [1380, 1785] | 394 [213, 398] |
| timing02 | board c | NVIDIA H100 NVL | 400 | 404 | 1515 [1380, 1785] | 394 [210, 397] |
| timing03 | board c | NVIDIA H100 NVL | 400 | 412 | 1575 [1433, 1785] | 394 [210, 397] |
| handoff01 | board c | NVIDIA H100 NVL | 400 | 212 | 1440 [1350, 1560] | 396 [282, 400] |
| timing04 | board c | NVIDIA H100 NVL | 400 | 395 | 1515 [1365, 1785] | 394 [209, 400] |
| timing05 | board c | NVIDIA H100 NVL | 400 | 398 | 1515 [1365, 1785] | 394 [207, 399] |
| q32a | board c | NVIDIA H100 NVL | 400 | 1207 | 1500 [1380, 1605] | 394 [392, 397] |
| handoff02 | board c | NVIDIA H100 NVL | 400 | 344 | 1545 [1425, 1665] | 394 [340, 398] |
| handoff03 | board c | NVIDIA H100 NVL | 400 | 169 | 1350 [1320, 1530] | 397 [263, 400] |
| q32b | board c | NVIDIA H100 NVL | 400 | 3052 | 1485 [1380, 1575] | 394 [391, 397] |
| tune01 | board c | NVIDIA H100 NVL | 400 | 377 | 1500 [1455, 1545] | 394 [393, 396] |
| tune02 | board c | NVIDIA H100 NVL | 400 | 398 | 1455 [1395, 1500] | 395 [393, 396] |
| tune03 | board c | NVIDIA H100 NVL | 400 | 301 | 1440 [1365, 1485] | 394 [393, 396] |
| q32c | board c | NVIDIA H100 NVL | 400 | 2920 | 1455 [1365, 1575] | 394 [390, 396] |
| tune04 | board c | NVIDIA H100 NVL | 400 | 396 | 1425 [1380, 1470] | 394 [393, 396] |
| tune05 | board c | NVIDIA H100 NVL | 400 | 490 | 1425 [1380, 1470] | 394 [393, 395] |
| q32d | board c | NVIDIA H100 NVL | 400 | 7044 | 1440 [1335, 1545] | 394 [391, 397] |

Last job software. vLLM `0.28.1rc1.dev472+gd9105ea80`, torch `2.13.0+cu129`, CUDA runtime `12.9`, driver `595.112.07`, compiler `Build cuda_13.4.r13.4/compiler.38855100_0`. FA3 `506341a143fcabd4bb79052a7605ada727d6b3f5` with CUTLASS `62750a2b75c802660e4894434dc55e839f322277`.
