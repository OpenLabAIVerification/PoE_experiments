# Where inference can delay a challenge

Qwen3-32B · H100 NVL · 8,192-token prefill budget · batches of 1–27 in decode. Live includes the original pause gates. Projected substitutes the newer kernels only where measured. Negative time changes are faster. A launch duration describes work that could be in flight. Only a request-to-park observation directly measures how long a challenge waited.

A local change of h on a previously unchanged stage taking s percent of the trace changes total time by s × h percentage points, with h expressed as a fraction. If the demo already used a different kernel, the multiplier is the candidate-to-demo ratio. Projected share divides the resulting stage time by the revised total. All other operations, gaps, publication work, arrival rates and scheduling are held fixed. No saving is credited for the 4,831-row partial prefill step except for imports. Percentages for direct comparisons against stock use the matched operation as the reference. Time in the original protocol has no stock-vLLM counterpart. The quiet trace is a single diagnostic run per role. Instrumentation affects clocks and graph timing. The two roles ran separately. No end-to-end response deadline follows from these estimates.

## Overview

### Serving time and the proposed changes

Qwen3-32B FP8 on a 400 W NVIDIA H100 NVL. Serving times are medians / min / max over two demo rounds. The separate quiet traces contained the first generation of pauses, resets and commitments. The last two columns model only the later changes on the quiet clock. Negative means less time. No serving job has run this entire set of replacements.

| Role | Stock vLLM s | Live demo s | Live time vs stock % | Quiet trace s | Est. change vs quiet % | Est. change s |
|---|---:|---:|---:|---:|---:|---:|
| Prefill | 80.358 / 80.298 / 80.419 | 75.612 / 75.581 / 75.643 | -5.907 | 75.374 | -4.140 | -3.120 |
| Decode | 104.642 / 104.608 / 104.676 | 112.752 / 112.574 / 112.931 | +7.751 | 120.278 | +0.068 | +0.081 |

## Prefill

### Delay and cost by operation

All delays in µs. Run is the longest single quiet-trace launch. Group is the longest interval from first copy to gate. Reset excess is the median added wait behind 64 slots. Park is a measured request to acknowledgment. These clocks differ. Micro Δ uses installed inference kernels or the old protocol implementation where appropriate. Live and projected shares include attached gates. Change is the estimated difference versus live in percentage points of the original role time. A dash means no comparable test or no new swap. GEMM baselines show old first-park maximum / longest live resume. The new QKV and gate-up prioritize throughput. FA3 uses a separate 32,768-key example. Full-step swaps leave the partial step unchanged.

| Operation | Baseline µs | Latest p99 / max µs | Micro Δ % | Live % | Projected % | Change pp |
|---|---:|---:|---:|---:|---:|---:|
| Reset metadata | 49.6 run | Same path | — | 0.001 | 0.001 | — |
| KV reset | 191.8 host excess | 67.5 GPU excess | -63.784 vs host | 0.632 | 0.659 | — |
| Incoming KV transfer | 1339.1 group | Same groups | — | 2.359 | 2.461 | — |
| QKV | 20.8 park / 1083.6 resume | 126.4 / 164.8 | +0.132 | 5.355 | 5.228 | -0.344 |
| KV cache writes | 165.7 run | Same path | — | 0.629 | 0.656 | — |
| FA3 attention | 16,053 stock median | 22.0 / 24.4 | -15.130 at 32k | 34.040 | 35.510 | — |
| Attention output GEMM | 19.3 park / 866.3 resume | 23.3 / 25.2 | +0.985 | 4.281 | 4.480 | +0.014 |
| MLP gate-up | 30.8 park / 5623.7 resume | 132.9 / 158.7 | -0.705 | 26.159 | 25.540 | -1.677 |
| SiLU × gate and FP8 quantization | 1419.3 run | 121.0 / 121.4 | -41.098 | 5.060 | 3.130 | -2.060 |
| MLP down | 19.5 park / 2705.6 resume | 20.1 / 22.0 | +0.364 | 13.350 | 13.939 | +0.011 |
| Embedding, norms and other fused ops | 530.8 run | Same path | — | 5.206 | 5.430 | — |
| Output to vocabulary | 482.0 run | Same path | — | 0.036 | 0.038 | — |
| Final commit gate | 5.1 run | Same path | — | 0.000 | 0.000 | — |
| Commit headers and copies | 30.5 run | Same path | — | 0.003 | 0.003 | — |
| Hash imported records | 10898.9 run | 304.2 / 306.0 | -26.128 | 0.220 | 0.170 | -0.057 |
| Hash new records | 2507.5 run | 311.0 / 392.2 | -15.516 | 0.174 | 0.153 | -0.027 |
| Ledger hashing and reductions | 34.5 run | Same path | — | 0.005 | 0.005 | — |
| Other transfers and memsets | 8.6 run | Same path | — | 0.171 | 0.179 | — |
| Other kernels incl. sampling and metadata | 24.7 run | Same path | — | 0.006 | 0.006 | — |
| Gaps inside forward | 6.3 gap | Held fixed | — | 1.418 | 1.480 | — |
| Gaps in commit | 15.8 gap | Held fixed | — | 0.005 | 0.005 | — |
| All other gaps | 9985.7 gap | Held fixed | — | 0.800 | 0.835 | — |
| Outside trace edges | — | Held fixed | — | 0.089 | 0.093 | — |
| Total | — | — | — | 100.000 | 100.000 | -4.140 |

### New kernels and their projected cost

The first two times are whole-operation medians without a request. Waits are request to park among hits. The micro column is paired time change, median [quartiles]. The reference for records is the original accounting kernel. Stock vLLM has no protocol records. Covered share includes matched gates. The last columns express estimated time differences in percentage points of the traced role. The local baseline and the live demo coincide for previously unchanged operations. Full means the 8,192-row steps only. The partial step retains the current path.

| Operation | Reference ms | Candidate ms | Wait p99 / max µs | Micro Δ % | Covered % | vs local ref pp | vs live pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| QKV · full | 1.559 | 1.562 | 126.4 / 164.8 | 0.132 [0.108, 0.156] | 5.302 | +0.007 | -0.344 |
| Attention output GEMM · full | 1.001 | 1.012 | 23.3 / 25.2 | 0.985 [0.844, 1.173] | 4.236 | +0.041 | +0.014 |
| MLP gate-up · full | 7.690 | 7.636 | 132.9 / 158.7 | -0.705 [-0.718, -0.693] | 25.912 | -0.172 | -1.677 |
| MLP down · full | 3.046 | 3.075 | 20.1 / 22.0 | 0.364 [0.310, 0.416] | 13.212 | +0.048 | +0.011 |
| SiLU × gate and FP8 quantization · full | 0.744 | 0.440 | 121.0 / 121.4 | -41.098 [-42.045, -40.094] | 5.012 | -2.060 | -2.060 |
| Hash imported records | 4.953 | 3.659 | 304.2 / 306.0 | -26.128 [-26.799, -25.336] | 0.220 | -0.057 | -0.057 |
| Hash new records · full | 1.469 | 1.240 | 311.0 / 392.2 | -15.516 [-15.687, -15.373] | 0.172 | -0.027 | -0.027 |

### Where all the serving time goes

Shares are fractions of elapsed time with no challenges. The gate column is already inside the measured share. Counts exclude those attached gates. Peak is one launch or one gap, including any interruptible work. A dash holds the time fixed. The projected column uses the revised total as its denominator. The trace attributed 0.000 ms of overlapping timestamps to the earlier operation only. Other gaps include scheduling and step boundaries when the responder may already be free.

| Stage | Count | Peak µs | Of which gates % | Measured % | Change pp | Projected % |
|---|---:|---:|---:|---:|---:|---:|
| Reset metadata | 24 | 49.6 | 0.0000 | 0.0014 | — | 0.0015 |
| KV reset | 5,682 | 101.8 | 0.0182 | 0.6321 | — | 0.6594 |
| Incoming KV transfer | 18,413 | 640.5 | 0.0067 | 2.3587 | — | 2.4606 |
| QKV | 7,680 | 1125.8 | 0.0133 | 5.3553 | -0.344 | 5.2277 |
| KV cache writes | 3,840 | 165.7 | 0.0000 | 0.6288 | — | 0.6559 |
| FA3 attention | 250,112 | 574.7 | 0.4412 | 34.0403 | — | 35.5103 |
| Attention output GEMM | 7,680 | 932.0 | 0.0133 | 4.2806 | +0.014 | 4.4802 |
| MLP gate-up | 7,680 | 5780.6 | 0.0133 | 26.1595 | -1.677 | 25.5396 |
| SiLU × gate and FP8 quantization | 3,840 | 1419.3 | 0.0000 | 5.0598 | -2.060 | 3.1296 |
| MLP down | 7,680 | 2814.0 | 0.0133 | 13.3502 | +0.011 | 13.9387 |
| Embedding, norms and other fused ops | 15,420 | 530.8 | 0.0000 | 5.2055 | — | 5.4303 |
| Output to vocabulary | 60 | 482.0 | 0.0000 | 0.0362 | — | 0.0377 |
| Final commit gate | 60 | 5.1 | 0.0000 | 0.0004 | — | 0.0004 |
| Commit headers and copies | 535 | 30.5 | 0.0000 | 0.0033 | — | 0.0035 |
| Hash imported records | 24 | 10898.9 | 0.0000 | 0.2200 | -0.057 | 0.1695 |
| Hash new records | 60 | 2507.5 | 0.0000 | 0.1736 | -0.027 | 0.1533 |
| Ledger hashing and reductions | 180 | 34.5 | 0.0000 | 0.0048 | — | 0.0050 |
| Other transfers and memsets | 125,980 | 8.6 | 0.0000 | 0.1712 | — | 0.1786 |
| Other kernels incl. sampling and metadata | 960 | 24.7 | 0.0000 | 0.0056 | — | 0.0058 |
| Gaps inside forward | 573,484 | 6.3 | — | 1.4183 | — | 1.4795 |
| Gaps in commit | 823 | 15.8 | — | 0.0052 | — | 0.0054 |
| All other gaps | 33,732 | 9985.7 | — | 0.8001 | — | 0.8346 |
| Outside first and last activity | — | — | — | 0.0889 | — | 0.0927 |
| Total | — | — | 0.5192 | 100.0000 | -4.140 | 100.0000 |

### Time between pause opportunities in the original demo trace

Forward windows start at the previous gate’s end or at the first embedding, and end when the named operation’s gate launches. They include intervening work and submission gaps. The prefix ends at the start of the named operation. A cooperative kernel can cut a window short. A whole window is not a measured wait. Transfer and reset windows start at the first copy or fill of the group. No window crosses a step boundary.

| Ends after | Windows | Median / p99 / max µs | ≥1 ms | Prefix median / p99 / max µs |
|---|---:|---:|---:|---:|
| KV reset | 5,682 | 78.2 / 102.7 / 103.7 | 0 | — |
| Incoming KV transfer | 2,192 | 763.2 / 1264.9 / 1339.1 | 873 | — |
| QKV | 3,840 | 1299.4 / 1355.1 / 1450.0 | 3776 | 244.2 / 279.3 / 325.2 |
| FA3 attention | 128,896 | 198.6 / 751.5 / 1188.5 | 72 | 9.2 / 539.5 / 713.9 |
| Attention output GEMM | 3,840 | 1048.6 / 1085.8 / 1180.9 | 3519 | 201.7 / 235.9 / 284.3 |
| MLP gate-up | 3,840 | 5357.8 / 5812.0 / 5948.4 | 3840 | 216.3 / 253.6 / 303.6 |
| MLP down | 3,840 | 3649.9 / 3757.7 / 4036.2 | 3840 | 1009.4 / 1183.0 / 1432.4 |
| Output to vocabulary | 60 | 595.9 / 638.3 / 640.3 | 0 | 147.8 / 158.6 / 160.0 |

### First interruption versus interrupting a resume

The original cooperative first pass could stop quickly. Its continuation ran to completion. The old resume column is the longest actual continuation after a park in the 4 Hz serving trace. The other wait columns use separate native microbenchmarks. QKV and gate-up use the direct schedule, output and down the cooperative loop.

| GEMM | Old first p99 / max µs | Old resume max µs | New all p99 / max µs | New resume p99 / max µs | Old vs stock % | New vs stock % |
|---|---:|---:|---:|---:|---:|---:|
| QKV | 20.1 / 20.8 | 1083.6 | 126.4 / 164.8 | 128.7 / 164.8 | 9.849 [7.940, 10.507] | 0.132 [0.108, 0.156] |
| Attention output GEMM | 19.2 / 19.3 | 866.3 | 23.3 / 25.2 | 22.9 / 23.7 | 1.090 [0.757, 1.181] | 0.985 [0.844, 1.173] |
| MLP gate-up | 21.8 / 30.8 | 5623.7 | 132.9 / 158.7 | 138.6 / 158.7 | 16.147 [10.704, 22.087] | -0.705 [-0.718, -0.693] |
| MLP down | 19.4 / 19.5 | 2705.6 | 20.1 / 22.0 | 19.5 / 20.2 | 0.389 [0.273, 0.488] | 0.364 [0.310, 0.416] |

### An alternative when short stops matter most

The cooperative loop can be used for all four projections. The main estimate infers the demo cost by dividing the cooperative loop’s stock-relative ratio by its ratio to the older cooperative kernel in the same experiment. Substituting the separate direct baseline for QKV and gate-up changes the estimated prefill time difference from -4.140% to -6.347%. These are sensitivity scenarios, not a confidence interval.

| GEMM | Coop loop vs stock % | Coop wait p99 / max µs | Loop vs live % | Implied live vs stock % | Separate live vs stock % |
|---|---:|---:|---:|---:|---:|
| QKV | 7.219 [1.529, 8.373] | 22.9 / 23.0 | 0.13 [0.08, 0.17] | +7.079 | +9.849 |
| Attention output GEMM | 0.985 [0.844, 1.173] | 23.3 / 25.2 | 0.33 [0.21, 0.40] | +0.650 | +1.090 |
| MLP gate-up | 6.161 [4.515, 8.126] | 23.9 / 24.9 | -0.01 [-0.77, 0.71] | +6.167 | +16.147 |
| MLP down | 0.364 [0.310, 0.416] | 20.1 / 22.0 | 0.09 [-0.00, 0.15] | +0.277 | +0.389 |

### Attention already in the demo

One-wave FA3 took 34.040% of the quiet trace including gates. The long contexts tested separately exceed the demo’s maximum of 30,721 tokens. The final column is a hypothetical scale only, if all traced attention had the measured ratio. It is excluded from the new changes. The longest FA3 continuation following a park ran for 582.4 µs in the 4 Hz trace.

| Keys | Uncut FA3 ms | One wave ms | vs uncut % | Host p99 / max µs | GPU p99 / max µs | Illustrative pp |
|---|---:|---:|---:|---:|---:|---:|
| 32,768 | 16.053 | 13.619 | -15.130 [-15.604, -14.643] | 22.0 / 24.4 | 23.3 / 28.1 | -6.068 |
| 40,960 | 20.976 | 17.567 | -16.947 [-17.230, -16.410] | 23.4 / 24.6 | 26.2 / 29.7 | -6.946 |
| 40,952 | 20.976 | 17.507 | -17.042 [-17.641, -16.483] | 21.9 / 26.6 | 22.1 / 23.5 | -6.993 |

## Decode

### Delay and cost by operation

All delays in µs. Run is the longest single quiet-trace launch. Group is the longest interval from first copy to gate. Reset excess is the median added wait behind 64 slots. Park is a measured request to acknowledgment. These clocks differ. Micro Δ uses installed inference kernels or the old protocol implementation where appropriate. Live and projected shares include attached gates. Change is the estimated difference versus live in percentage points of the original role time. A dash means no comparable test or no new swap. The projection uses sustained vocabulary timing. The earlier outlier remains visible. The live attention and four projection gates were compared jointly at layer scope.

| Operation | Baseline µs | Latest p99 / max µs | Micro Δ % | Live % | Projected % | Change pp |
|---|---:|---:|---:|---:|---:|---:|
| Reset metadata | 58.8 run | Same path | — | 0.001 | 0.001 | — |
| KV reset | 191.8 host excess | 67.5 GPU excess | -77.103 vs host | 0.289 | 0.288 | — |
| Incoming KV transfer | 1253.9 group | Same groups | — | 1.765 | 1.764 | — |
| QKV | 31.0 run | Gates between calls | Layer test | 3.560 | 3.557 | — |
| KV cache writes | 6.1 run | Same path | — | 0.701 | 0.700 | — |
| FA3 attention | 94.5 run | Gates between calls | Layer test | 45.735 | 45.705 | — |
| Attention output GEMM | 23.5 run | Gates between calls | Layer test | 3.094 | 3.092 | — |
| MLP gate-up | 108.9 run | Gates between calls | Layer test | 13.624 | 13.615 | — |
| SiLU × gate and FP8 quantization | 14.6 run | Same path | — | 1.874 | 1.873 | — |
| MLP down | 63.2 run | Gates between calls | Layer test | 7.624 | 7.619 | — |
| Embedding, norms and other fused ops | 8.6 run | Same path | — | 3.055 | 3.053 | — |
| Output to vocabulary | 456.4 run | 66.3 / 111.4 · 513.0 prior max | +8.600 | 1.046 | 1.135 | +0.090 |
| Final commit gate | 4.8 run | Same path | — | 0.009 | 0.009 | — |
| Commit headers and copies | 18.7 run | Same path | — | 0.024 | 0.024 | — |
| Hash imported records | 5067.9 run | 307.2 / 314.7 | -21.522 | 0.104 | 0.082 | -0.022 |
| Hash new records | 48.1 run | Same path | — | 0.107 | 0.107 | — |
| Ledger hashing and reductions | 25.2 run | Same path | — | 0.100 | 0.100 | — |
| Other transfers and memsets | 7.3 run | Same path | — | 0.063 | 0.063 | — |
| Other kernels incl. sampling and metadata | 16.7 run | Same path | — | 0.166 | 0.166 | — |
| Gaps inside forward | 2842.8 gap | Held fixed | — | 1.878 | 1.877 | — |
| Gaps in commit | 15.0 gap | Held fixed | — | 0.112 | 0.112 | — |
| All other gaps | 9142.9 gap | Held fixed | — | 15.066 | 15.056 | — |
| Outside trace edges | — | Held fixed | — | 0.003 | 0.003 | — |
| Total | — | — | — | 100.000 | 100.000 | +0.068 |

### New kernels and their projected cost

The first two times are whole-operation medians without a request. Waits are request to park among hits. The micro column is paired time change, median [quartiles]. The reference for records is the original accounting kernel. Stock vLLM has no protocol records. Covered share includes matched gates. The last columns express estimated time differences in percentage points of the traced role. The local baseline and the live demo coincide for previously unchanged operations. Vocabulary uses the sustained, batch-weighted comparison. Its waits pool requests without weighting.

| Operation | Reference ms | Candidate ms | Wait p99 / max µs | Micro Δ % | Covered % | vs local ref pp | vs live pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| Output to vocabulary | 0.505 | 0.547 | 66.3 / 111.4 | 8.600 [1.420, 10.357] | 1.046 | +0.090 | +0.090 |
| Hash imported records | 2.351 | 1.846 | 307.2 / 314.7 | -21.522 [-23.719, -18.459] | 0.104 | -0.022 | -0.022 |

### Where all the serving time goes

Shares are fractions of elapsed time with no challenges. The gate column is already inside the measured share. Counts exclude those attached gates. Peak is one launch or one gap, including any interruptible work. A dash holds the time fixed. The projected column uses the revised total as its denominator. The trace attributed 607.124 ms of overlapping timestamps to the earlier operation only. Other gaps include scheduling and step boundaries when the responder may already be free.

| Stage | Count | Peak µs | Of which gates % | Measured % | Change pp | Projected % |
|---|---:|---:|---:|---:|---:|---:|
| Reset metadata | 27 | 58.8 | 0.0000 | 0.0008 | — | 0.0008 |
| KV reset | 5,453 | 67.8 | 0.0097 | 0.2885 | — | 0.2883 |
| Incoming KV transfer | 24,548 | 598.1 | 0.0046 | 1.7654 | — | 1.7642 |
| QKV | 179,904 | 31.0 | 0.2852 | 3.5599 | — | 3.5575 |
| KV cache writes | 179,904 | 6.1 | 0.0000 | 0.7009 | — | 0.7004 |
| FA3 attention | 2,014,976 | 94.5 | 1.6454 | 45.7354 | — | 45.7045 |
| Attention output GEMM | 179,904 | 23.5 | 0.2837 | 3.0937 | — | 3.0917 |
| MLP gate-up | 179,904 | 108.9 | 0.2932 | 13.6238 | — | 13.6147 |
| SiLU × gate and FP8 quantization | 179,904 | 14.6 | 0.0000 | 1.8739 | — | 1.8727 |
| MLP down | 179,904 | 63.2 | 0.2909 | 7.6242 | — | 7.6191 |
| Embedding, norms and other fused ops | 722,427 | 8.6 | 0.0000 | 3.0551 | — | 3.0530 |
| Output to vocabulary | 2,811 | 456.4 | 0.0000 | 1.0456 | +0.090 | 1.1347 |
| Final commit gate | 2,811 | 4.8 | 0.0000 | 0.0092 | — | 0.0092 |
| Commit headers and copies | 18,899 | 18.7 | 0.0000 | 0.0237 | — | 0.0237 |
| Hash imported records | 48 | 5067.9 | 0.0000 | 0.1041 | -0.022 | 0.0816 |
| Hash new records | 2,811 | 48.1 | 0.0000 | 0.1067 | — | 0.1066 |
| Ledger hashing and reductions | 8,433 | 25.2 | 0.0000 | 0.1001 | — | 0.1001 |
| Other transfers and memsets | 57,934 | 7.3 | 0.0000 | 0.0631 | — | 0.0631 |
| Other kernels incl. sampling and metadata | 83,612 | 16.7 | 0.0000 | 0.1659 | — | 0.1658 |
| Gaps inside forward | 4,668,765 | 2842.8 | — | 1.8782 | — | 1.8769 |
| Gaps in commit | 30,218 | 15.0 | — | 0.1119 | — | 0.1118 |
| All other gaps | 173,873 | 9142.9 | — | 15.0664 | — | 15.0562 |
| Outside first and last activity | — | — | — | 0.0034 | — | 0.0034 |
| Total | — | — | 2.8127 | 100.0000 | +0.068 | 100.0000 |

### Time between pause opportunities in the original demo trace

Forward windows start at the previous gate’s end or at the first embedding, and end when the named operation’s gate launches. They include intervening work and submission gaps. The prefix ends at the start of the named operation. A cooperative kernel can cut a window short. A whole window is not a measured wait. Transfer and reset windows start at the first copy or fill of the group. No window crosses a step boundary.

| Ends after | Windows | Median / p99 / max µs | ≥1 ms | Prefix median / p99 / max µs |
|---|---:|---:|---:|---:|
| KV reset | 5,453 | 63.1 / 65.3 / 69.2 | 0 | — |
| Incoming KV transfer | 2,496 | 1004.4 / 1145.4 / 1253.9 | 1272 | — |
| QKV | 179,904 | 30.8 / 32.6 / 37.8 | 0 | 7.6 / 8.2 / 9.5 |
| FA3 attention | 1,007,488 | 65.7 / 90.7 / 2898.3 | 1 | 0.4 / 11.5 / 13.4 |
| Attention output GEMM | 179,904 | 24.9 / 27.6 / 2509.9 | 1 | 4.5 / 4.9 / 5.3 |
| MLP gate-up | 179,904 | 100.6 / 113.1 / 116.2 | 0 | 6.6 / 7.1 / 8.0 |
| MLP down | 179,904 | 66.4 / 70.8 / 76.5 | 0 | 13.7 / 14.8 / 16.7 |
| Output to vocabulary | 2,811 | 467.0 / 472.2 / 474.9 | 0 | 16.0 / 18.0 / 18.8 |

### Grouped attention and four projection gates

Each batch used 20 paired rounds on board b. The earlier baseline only gates after attention. Costs use uncut layers as reference. The live plan also gates the four FP8 GEMMs. Those kernels have no internal stop. The last columns map the probe to matching padded sizes on board c, omitting sizes 1 and 2. Applying those synthetic layer ratios gives +2.979 pp, a scenario already inside live. Actual accounting-disabled V1 controls took 106.339 s and 106.950 s (+0.575% for grouping and the cap together, one run each, without GEMM gates). The grouping changed generated sequences. Context mix, reference and software path matter.

| Batch → padded | Layer gate ms | Old p99 / max µs | Live plan p99 / max µs | Gates only Δ % | Groups only Δ % | Both Δ % | Layer share % | Illustrative pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 → 4 | 0.262 | 258.5 / 259.6 | 84.9 / 86.5 | +3.728 | +0.079 | 3.67 [3.57, 3.73] | 0.720 | +0.025 |
| 6 → 8 | 0.354 | 348.6 / 354.8 | 94.5 / 96.5 | +2.675 | -6.955 | -4.27 [-4.35, -4.21] | 3.865 | -0.173 |
| 12 → 16 | 0.477 | 467.6 / 475.4 | 100.3 / 106.0 | +2.006 | -3.173 | -1.16 [-1.22, -1.06] | 11.807 | -0.139 |
| 20 → 24 | 0.679 | 674.1 / 679.0 | 113.9 / 117.3 | +1.551 | +4.069 | 5.58 [5.46, 5.67] | 9.544 | +0.505 |
| 28 → 32 | 0.710 | 694.7 / 734.8 | 99.7 / 106.0 | +1.415 | +4.469 | 5.94 [5.63, 6.24] | 49.224 | +2.760 |

### The final vocabulary projection

The sustained result drives the estimate. The short run’s outlier is retained. The weights come from the serving batch histogram. Only issued requests with a park have a measured wait. The projection produces all logits before sampling.

| Coverage | Stock µs | Gated µs | Micro Δ % | Parks / issued | p99 / max µs | ≥100 µs |
|---|---:|---:|---:|---:|---:|---:|
| 31 rounds, all | 463.48 | 462.99 | -0.033 [-0.153, 9.025] | 4,543 / 4,603 | 79.6 / 513.0 | 13 |
| 241 rounds, all | 504.64 | 547.42 | 8.600 [1.420, 10.357] | 5,906 / 6,027 | 66.3 / 111.4 | 2 |
| 241 rounds, 1–16 | 486.07 | 489.25 | 0.629 [-0.463, 1.448] | 3,636 / 3,716 | 62.5 / 82.0 | 0 |
| 241 rounds, 17–27 | 517.87 | 587.18 | 13.046 [2.539, 16.140] | 2,270 / 2,311 | 73.1 / 111.4 | 2 |

## Replies

### Witness latency before and after host warmup and memory placement

Milliseconds, median / p99 / maximum. The original demonstration pooled two runs per role. One confirmation per role used commit and batch warmup plus GPU-local host memory, with the original kernels and fresh arrivals at 4 Hz. Last column sums the confirmation intervals over serving time. They can overlap inference and are not additive overhead. Only pickup through shared uncertainty partition a reply. Explicit commit waits include zeros. The local witness has no network hop. Sending releases the worker without waiting for verifier replay.

| Role | Clock | Original n | Original ms | Warm n | Warm ms | Warm time % |
|---|---:|---:|---:|---:|---:|---:|
| Prefill | Total at witness | 569 | 2.056 / 6.792 / 43.231 | 279 | 2.054 / 4.165 / 10.757 | 0.8021 |
| Prefill | Pickup, lower limit | 569 | 0.026 / 0.046 / 14.732 | 279 | 0.027 / 0.043 / 0.048 | 0.0095 |
| Prefill | State lock | 569 | 0.000 / 0.001 / 0.001 | 279 | 0.000 / 0.001 / 0.001 | 0.0001 |
| Prefill | Launch, arm, park and retries | 569 | 0.036 / 1.110 / 35.015 | 279 | 0.034 / 0.831 / 2.530 | 0.0304 |
| Prefill | Explicit commit wait | 569 | 0.000 / 0.170 / 7.358 | 279 | 0.000 / 0.000 / 8.616 | 0.0174 |
| Prefill | Answer and completion poll | 569 | 1.879 / 2.268 / 2.456 | 279 | 1.879 / 2.290 / 2.545 | 0.7057 |
| Prefill | Return, lower limit | 569 | 0.048 / 0.134 / 0.163 | 279 | 0.053 / 0.142 / 0.157 | 0.0248 |
| Prefill | Shared endpoint uncertainty | 569 | 0.043 / 0.046 / 0.046 | 279 | 0.039 / 0.039 / 0.039 | 0.0143 |
| Prefill | GPU answer inside answer interval | 569 | 1.872 / 2.261 / 2.449 | 279 | 1.871 / 2.283 / 2.538 | 0.7030 |
| Prefill | Final launch return to park, hits | 555 | 0.019 / 1.022 / 5.066 | 275 | 0.019 / 0.820 / 2.528 | 0.0248 |
| Decode | Total at witness | 911 | 2.090 / 3.218 / 15.181 | 449 | 2.111 / 3.078 / 3.456 | 0.8548 |
| Decode | Pickup, lower limit | 911 | 0.012 / 0.028 / 13.006 | 449 | 0.016 / 0.033 / 0.044 | 0.0062 |
| Decode | State lock | 911 | 0.000 / 0.001 / 0.021 | 449 | 0.001 / 0.001 / 0.001 | 0.0002 |
| Decode | Launch, arm, park and retries | 911 | 0.055 / 0.850 / 9.358 | 449 | 0.046 / 0.886 / 1.263 | 0.0271 |
| Decode | Explicit commit wait | 911 | 0.000 / 0.000 / 1.130 | 449 | 0.000 / 0.000 / 0.228 | 0.0006 |
| Decode | Answer and completion poll | 911 | 1.871 / 2.082 / 2.132 | 449 | 1.874 / 2.079 / 2.132 | 0.7585 |
| Decode | Return, lower limit | 911 | 0.091 / 0.120 / 0.174 | 449 | 0.119 / 0.180 / 0.240 | 0.0448 |
| Decode | Shared endpoint uncertainty | 911 | 0.049 / 0.056 / 0.056 | 449 | 0.044 / 0.044 / 0.044 | 0.0174 |
| Decode | GPU answer inside answer interval | 911 | 1.864 / 2.075 / 2.126 | 449 | 1.867 / 2.070 / 2.126 | 0.7554 |
| Decode | Final launch return to park, hits | 861 | 0.034 / 0.816 / 1.230 | 418 | 0.033 / 0.873 / 1.249 | 0.0214 |

### Commitment after the final gate

Separate 4 Hz jobs with CUDA events, two rounds per role. Call statistics pool positive calls. The stream row includes the six preceding entries and excludes the final root readback, synchronization and CPU chain. Stock vLLM does not commit. The live responder still waits for the step after it passes the final gate. The staged record kernels need integration with publication and replay before their sub-millisecond stops can help that path.

| Role | Stage | Calls | Median / p99 / max ms | Time % median / min / max |
|---|---:|---:|---:|---:|
| Prefill | Reset metadata | 120 | 0.003 / 0.103 / 0.106 | 0.0024 / 0.0024 / 0.0024 |
| Prefill | Headers and launch gaps | 120 | 0.025 / 0.042 / 0.043 | 0.0022 / 0.0022 / 0.0022 |
| Prefill | Imported records | 48 | 7.108 / 10.947 / 10.952 | 0.2216 / 0.2213 / 0.2218 |
| Prefill | Between record calls | 48 | 0.003 / 0.003 / 0.003 | 0.0001 / 0.0001 / 0.0001 |
| Prefill | New records | 120 | 2.185 / 2.585 / 2.621 | 0.1754 / 0.1746 / 0.1761 |
| Prefill | Record copy and gaps | 120 | 0.018 / 0.040 / 0.040 | 0.0017 / 0.0017 / 0.0017 |
| Prefill | Final ledger hash | 120 | 0.074 / 0.085 / 0.085 | 0.0059 / 0.0058 / 0.0059 |
| Prefill | Entire measured stream | 120 | 2.533 / 13.164 / 13.211 | 0.4091 / 0.4087 / 0.4096 |
| Prefill | CPU commitment chain | 120 | 0.333 / 0.506 / 0.518 | 0.0256 / 0.0248 / 0.0265 |
| Decode | Reset metadata | 5622 | 0.003 / 0.003 / 0.403 | 0.0119 / 0.0118 / 0.0120 |
| Decode | Headers and launch gaps | 5622 | 0.012 / 0.022 / 0.030 | 0.0307 / 0.0306 / 0.0308 |
| Decode | Imported records | 96 | 2.356 / 5.032 / 5.053 | 0.1102 / 0.1095 / 0.1110 |
| Decode | Between record calls | 96 | 0.003 / 0.003 / 0.003 | 0.0001 / 0.0001 / 0.0001 |
| Decode | New records | 5622 | 0.051 / 0.055 / 0.058 | 0.1256 / 0.1244 / 0.1268 |
| Decode | Record copy and gaps | 5622 | 0.009 / 0.018 / 0.029 | 0.0235 / 0.0235 / 0.0236 |
| Decode | Final ledger hash | 5622 | 0.055 / 0.062 / 0.068 | 0.1367 / 0.1356 / 0.1379 |
| Decode | Entire measured stream | 5622 | 0.130 / 2.482 / 5.206 | 0.4389 / 0.4357 / 0.4420 |
| Decode | CPU commitment chain | 5622 | 0.068 / 0.289 / 0.706 | 0.1777 / 0.1550 / 0.2003 |

### GPU work during a reply

An idle-board comparison over 24 rounds measured the original challenge kernel at 2.156 [2.137, 2.188] ms and two lanes per warp at 1.976 [1.962, 2.015] ms (-8.355% by median). The idle comparison excludes hashing checkpoints into the root. The demo already uses the two-lane variant. The table measures actual responder launches in separate traced 4 Hz runs. Waiting can overlap a working GPU. These percentages must not be added to the quiet ledger. Hashing challenge checkpoints is distinct from hashing the step’s token records and ledger.

| Role | Responder kernel | Launches | Median / p99 / max µs | Trace time % |
|---|---:|---:|---:|---:|
| Prefill | Awaiting go | 315 | 22.40 / 1008.80 / 2778.77 | 0.0378 |
| Prefill | Memory challenge | 315 | 1785.32 / 2099.29 / 2202.54 | 0.7497 |
| Prefill | Hash checkpoints | 315 | 46.59 / 50.62 / 52.90 | 0.0191 |
| Prefill | Reduce challenge root | 630 | 12.75 / 23.06 / 25.06 | 0.0121 |
| Prefill | Publish and signal | 315 | 7.33 / 8.42 / 8.64 | 0.0031 |
| Decode | Awaiting go | 448 | 34.45 / 4637.97 / 5500.13 | 0.0649 |
| Decode | Memory challenge | 448 | 1795.31 / 1959.00 / 1969.10 | 0.6728 |
| Decode | Hash checkpoints | 448 | 32.86 / 35.28 / 36.45 | 0.0122 |
| Decode | Reduce challenge root | 896 | 11.01 / 16.45 / 18.24 | 0.0081 |
| Decode | Publish and signal | 448 | 6.27 / 7.14 / 7.36 | 0.0023 |

### Reset generation versus host refill

Six reset-lab rounds on two H100 NVL boards. One board was unlabeled. Fixed bytes divided by the median rates give a time comparison against the former pinned-host reset. Ordinary vLLM has no verifier filler. Delay is the round median excess of a queued reply behind one 64-slot reset, reported as median / minimum / maximum over rounds. The trace already uses this reset and gates.

| Role | Host GB/s | bf512 GB/s | Time Δ % | Host excess µs | bf512 excess µs | Quiet reset % |
|---|---:|---:|---:|---:|---:|---:|
| Prefill | 55.54 [55.50, 55.63] | 153.36 [153.00, 153.58] | -63.784 | 191.8 / 184.2 / 201.5 | 67.5 / 62.4 / 70.0 | 0.632 |
| Decode | 34.07 [33.87, 34.20] | 148.82 [148.64, 149.10] | -77.103 | 191.8 / 184.2 / 201.5 | 67.5 / 62.4 / 70.0 | 0.289 |

### Delays outside an individual inference kernel

Separate 48 Hz stress diagnostics varied the host memory policy, commit warmup and largest warmed batch. The last four columns classify replies above 10 ms. The listener’s long system calls are consistent with NUMA balancing. Launch stalls included contention during first use of a batch size. Early releases required another attempt. In the separate 4 Hz decode trace, 16 of 18 GPU waits of at least 1 ms included a gap of at least 1 ms ending at a graph node. The largest such gap was 4.533 ms. Profiling can affect graph timing. Idle intervals alone do not identify their cause. In separate prefill diagnostics, limiting submission to two checkpoints changed witness p95 from 7.258 to 2.804 ms and serving time from 75.393 to 75.608 s.

| Role | Replies | Peak ms | >10 ms | System CPU | Commit | Launch | Early release |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefill | 20,095 | 43.774 | 30 | 17 | 11 | 0 | 2 |
| Decode | 24,219 | 49.127 | 15 | 9 | 0 | 5 | 1 |

## Evidence

### Microbenchmark coverage

Time changes are medians [quartiles] over paired rounds. Record costs use the median change at each held-out placement and give each placement equal weight. Its count is placements × rounds. Native parks include terminal gates. The denominator counts issued requests, or scheduled attempts for the original cooperative and activation tests. A late request may miss the last gate and require the caller’s next gate. No measured maximum is a bound.

| Experiment | Rounds | Reference µs | Candidate µs | Paired Δ % | Parks | Median / p99 / max µs |
|---|---:|---:|---:|---:|---:|---:|
| Original cooperative · QKV | 31 | 1338.76 | 1474.50 | 9.849 [7.940, 10.507] | 88 / 128 | 11.68 / 20.08 / 20.77 |
| Original cooperative · Attention output GEMM | 31 | 976.22 | 986.32 | 1.090 [0.757, 1.181] | 102 / 128 | 11.39 / 19.18 / 19.31 |
| Original cooperative · MLP gate-up | 31 | 6494.31 | 7752.26 | 16.147 [10.704, 22.087] | 85 / 128 | 12.28 / 21.77 / 30.81 |
| Original cooperative · MLP down | 31 | 3104.42 | 3050.32 | 0.389 [0.273, 0.488] | 111 / 128 | 11.11 / 19.38 / 19.49 |
| Cooperative loop · QKV | 31 | 1219.73 | 1296.08 | 7.219 [1.529, 8.373] | 141 / 142 | 15.02 / 22.90 / 22.98 |
| Cooperative loop · Attention output GEMM | 31 | 1000.72 | 1012.34 | 0.985 [0.844, 1.173] | 146 / 146 | 12.84 / 23.35 / 25.19 |
| Cooperative loop · MLP gate-up | 31 | 6403.98 | 6587.38 | 6.161 [4.515, 8.126] | 162 / 162 | 15.37 / 23.90 / 24.94 |
| Cooperative loop · MLP down | 31 | 3046.37 | 3074.69 | 0.364 [0.310, 0.416] | 166 / 166 | 14.47 / 20.09 / 22.04 |
| Direct mapping · QKV | 61 | 1559.46 | 1561.76 | 0.132 [0.108, 0.156] | 888 / 896 | 91.15 / 126.40 / 164.84 |
| Direct mapping · MLP gate-up | 61 | 7689.70 | 7635.61 | -0.705 [-0.718, -0.693] | 1,046 / 1,047 | 95.47 / 132.86 / 158.70 |
| FA3 · 32,768 keys | 31 | 16053.10 | 13618.77 | -15.130 [-15.604, -14.643] | 371 / 371 | 15.72 / 22.00 / 24.37 |
| FA3 · 40,960 keys | 31 | 20975.65 | 17566.51 | -16.947 [-17.230, -16.410] | 375 / 375 | 15.85 / 23.36 / 24.57 |
| FA3 · 40,952 keys | 31 | 20976.03 | 17507.15 | -17.042 [-17.641, -16.483] | 370 / 371 | 15.87 / 21.93 / 26.56 |
| Activation · 8,192 rows | 31 | 744.17 | 440.40 | -41.098 [-42.045, -40.094] | 47 / 49 | 58.57 / 120.96 / 121.35 |
| Activation · 4,831 rows | 31 | 436.42 | 272.04 | -37.664 [-38.858, -36.090] | 47 / 49 | 38.51 / 85.71 / 88.19 |
| Prefill imported | 21 × 9 | 4953.42 | 3658.53 | -26.128 [-26.799, -25.336] | 126 / 126 | 137.46 / 304.24 / 305.96 |
| Prefill new | 58 × 9 | 1469.09 | 1240.13 | -15.516 [-15.687, -15.373] | 348 / 348 | 171.21 / 311.02 / 392.15 |
| Decode imported | 44 × 9 | 2350.61 | 1845.77 | -21.522 [-23.719, -18.459] | 264 / 264 | 169.03 / 307.17 / 314.65 |
| Vocabulary · short | 31 | 463.48 | 462.99 | -0.033 [-0.153, 9.025] | 4,543 / 4,603 | 45.58 / 79.61 / 513.03 |
| Vocabulary · sustained | 241 | 504.64 | 547.42 | 8.600 [1.420, 10.357] | 5,906 / 6,027 | 44.64 / 66.35 / 111.36 |

### Input jobs

Paths relative to accounting_protocol/results, with the .json extension omitted. Endpoint and detail files share the corresponding job ID. Hardware and library versions appear in the recorded metadata.

| Row | Job | Board |
|---|---:|---:|
| combined/reference/pc01 | local-20261217-042536-2756041 | board c |
| combined/reference/pc02 | local-20261217-043452-2760240 | board c |
| combined/rounds/db1 | local-20261217-045809-2770987 | board c |
| combined/rounds/db2 | local-20261217-050133-2772030 | board c |
| combined/rounds/dl1 | local-20261217-045421-2769534 | board c |
| combined/rounds/dl2 | local-20261217-050458-2773065 | board c |
| combined/rounds/pb1 | local-20261217-044157-2762923 | board c |
| combined/rounds/pb2 | local-20261217-045119-2768356 | board c |
| combined/rounds/pl1 | local-20261217-044458-2766099 | board c |
| combined/rounds/pl2 | local-20261217-044809-2767586 | board c |
| combined/validation/v1-grouped | local-20261217-050846-2774567 | board c |
| combined/validation/v1-standard | local-20261217-051217-2775514 | board c |
| commit_time/d1 | local-20261217-120427-2858770 | board c |
| commit_time/d2 | local-20261217-121332-2861807 | board c |
| commit_time/dq2 | local-20261217-122114-2864906 | board c |
| commit_time/dt1 | local-20261217-122844-2870955 | board c |
| commit_time/p1 | local-20261217-120059-2857538 | board c |
| commit_time/p2 | local-20261217-120935-2860070 | board c |
| commit_time/pq2 | local-20261217-121753-2863567 | board c |
| commit_time/pt1 | local-20261217-122523-2866351 | board c |
| fa3_stop/q32d | local-20261217-023449-2578879 | board c |
| gemm_schedules/timing01 | local-20261217-025700-2590724 | board c |
| interrupt_lab/aopt01 | local-20261217-125934-2888785 | board c |
| interrupt_lab/dh01 | local-20261217-125156-2881726 | board c |
| interrupt_lab/g01 | local-20261217-125046-2880638 | board c |
| interrupt_lab/interval/it02 | local-20261217-135253-2924708 | board c |
| interrupt_lab/nh01 | local-20261217-125223-2882541 | board c |
| interrupt_lab/ph01 | local-20261217-125208-2882153 | board c |
| interrupt_lab/vocab/vall01 | local-20261217-135821-2935446 | board c |
| interrupt_lab/vocab/vlong01 | local-20261217-140601-2948216 | board c |
| pause_lab/sweep_decode_cut_d12 | local-20261216-160602-2218828 | board b |
| pause_lab/sweep_decode_cut_d20 | local-20261216-160524-2218537 | board b |
| pause_lab/sweep_decode_cut_d28 | local-20261216-160407-2217825 | board b |
| pause_lab/sweep_decode_cut_d3 | local-20261216-160702-2219294 | board b |
| pause_lab/sweep_decode_cut_d6 | local-20261216-160634-2219051 | board b |
| reset_lab/bulk-local-20261216-134514-2141348 | local-20261216-134514-2141348 | — |
| reset_lab/bulk-local-20261216-134835-2143831 | local-20261216-134835-2143831 | — |
| reset_lab/bulk-local-20261216-135356-2152423 | local-20261216-135356-2152423 | — |
| reset_lab/bulk-local-20261216-135940-2154611 | local-20261216-135940-2154611 | board c |
| reset_lab/bulk-local-20261216-140300-2155275 | local-20261216-140300-2155275 | board c |
| reset_lab/bulk-local-20261216-140620-2156069 | local-20261216-140620-2156069 | board c |
| reset_lab/chunk-local-20261216-134359-2140654 | local-20261216-134359-2140654 | — |
| reset_lab/chunk-local-20261216-135825-2154325 | local-20261216-135825-2154325 | board c |
| side_by_side/board | local-20261217-010429-2528093 | board c |
| tails/confirm/df1 | local-20261217-111433-2847245 | board c |
| tails/confirm/pf1 | local-20261217-111108-2845938 | board c |
| tails/runs/da1 | local-20261217-105435-2838162 | board c |
| tails/runs/db1 | local-20261217-105839-2839966 | board c |
| tails/runs/dc1 | local-20261217-110257-2841588 | board c |
| tails/runs/dd1 | local-20261217-110701-2844182 | board c |
| tails/runs/pa1 | local-20261217-103707-2829087 | board c |
| tails/runs/pb1 | local-20261217-104035-2831241 | board c |
| tails/runs/pc1 | local-20261217-104408-2832720 | board c |
| tails/runs/pd1 | local-20261217-104737-2834420 | board c |
| tails/runs/pe1 | local-20261217-105111-2836260 | board c |
