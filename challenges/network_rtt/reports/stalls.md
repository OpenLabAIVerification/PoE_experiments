# Where did the round trip stall?

**The responder sometimes waited milliseconds to collect a queued request.** We saw recurring kernel work on the polling CPU and, in separate trials, gaps overlapping NUMA scans. The [listener experiment](listeners.md) tests how much a second reader can cover.

[Hardware RTT](../README.md#what-the-witness-nic-measured) · [Source](../measurements/worker_windows.py) · [Rows](../measurements/results/workers.csv) · [Run the experiment](../measurements/RUNNING.md#run-new-experiments)

UDP RTT runs from the witness's software transmit timestamp to its software receive timestamp. Adjusted RTT subtracts the responder's host-timed call. Polling gaps can occur between packets. Times are **µs** unless marked otherwise. Brackets give the range of block medians. Run `python3 tables.py --check` from the [RTT directory](../README.md) to verify the tables.

## First locate the delay

On a different management Ethernet route, the witness alternated a CPU control and an H200 response on the same flow (`route`, 700 W GPU limit). Each arm had 16 blocks of six requests at a target of three per second. The CPU control computed the expected bytes locally. Each row pairs the slowest measured RTT with service on **that exchange**.

<!-- route -->

| Reply | Count | Median [range] | Max RTT | Service at max | Outside service at max |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU control | 96 | 29.747 [28.333–14,365.658] | 14,667.841 | 5.465 | 14,662.376 |
| GPU read | 96 | 32.598 [30.802–14,343.740] | 14,725.038 | 9.141 | 14,715.897 |

<!-- /route -->

The CPU control also saw millisecond delays. Subtracting service leaves the two network traversals, queues, NICs and host work outside the software timestamps. These data cannot identify the responsible component. Delays covered entire blocks, so the two medians alone are poor estimates of GPU cost.

## Recurring CPU work

<!-- workers -->

In the earlier UDP runs, 89 of 90 first attempts over 1 ms spent most of the interval waiting for the responder to collect the request.

A separate survey found 26 worker bursts in 26 predicted windows spaced 10.24 s apart and 0 in 52 adjacent controls. Each window was approximately 60 ms. The candidate range was 1.75–3.30 ms of worker CPU time. In 8 of 8 affected CPU-only windows, the recorded scheduler wait equalled the worker runtime.

| Worker placement in live tests | Windows | Adjusted RTT >1 ms | Largest adjusted RTT |
| --- | ---: | ---: | ---: |
| same | 4 | 4 | 2,476.896 |
| elsewhere | 9 | 0 | 49.630 |
| unresolved | 1 | 1 | 2,510.876 |

<!-- /workers -->

The placement table uses the largest software RTT minus the host-timed call in each prediction window. A per-CPU worker sometimes moved between cores. Its exact callback remains unknown. The unresolved row retains a pause for which the external worker survey found no matching candidate.

<!-- affinity -->

| Sparse leg | Seconds | Pings | Worker here / windows | Gaps >1 ms in predicted windows | Max gap | Max adjusted service |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 39.85 | 126 | 4 / 4 | 4 | 2596.985 | 51.56 |
| a1 | 60.16 | 180 | 0 / 6 | 0 | 390.953 | 47.41 |
| b1 | 61.40 | 180 | 0 / 6 | 0 | 349.113 | 53.681 |
| b2 | 55.27 | 180 | 0 / 5 | 0 | 366.383 | 65.001 |
| a2 | 63.13 | 180 | 0 / 6 | 0 | 347.863 | 40.521 |

| CPU-only placement | Windows | Worker on prior CPU | Windows with gap >1 ms | Longest gap |
| --- | ---: | ---: | ---: | ---: |
| fixed | 14 | 0 | 0 | 230.362 |
| fixed | 6 | 5 | 5 | 2575.475 |
| pair | 8 | 5 | 5 | 2569.475 |

<!-- /affinity -->

In the sparse control leg, packet times missed pauses that were visible to the continuously polled clock. The other legs repeated the measurement on alternative cores. In the CPU-only comparison, `pair` allowed **one** thread to move between cores. It still lost time. The [parallel listener implementation](../src/dual.cpp) keeps **two independently runnable threads** with private receive buffers on distinct physical cores. The kernel delivers each datagram to one reader.

Both readers can pause together. Once one has dequeued a packet, the other cannot recover it. The shared GPU mailbox assumes a serial protocol. An extra polling core on the witness buys protection for verification time. It cannot change a reply's arrival timestamp.

## Memory placement and scan timing

The CPU-only control used the same authenticated packet sizes and a synthetic CPU response. We changed only the responder process's memory policy. **bind** used memory local to its CPU and NIC. **balanced** explicitly re-enabled automatic balancing with the same binding. The last three columns refer to the longest poll gap.

<!-- policy -->

| CPU-only job | Attempts | p99 | Max RTT | Longest poll gap | Scan overlap | Minor faults | Wait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu-balanced-1 | 200000 | 29.19 | 1823.435 | 1866.437 | 1 | 4 | 0.0 |
| cpu-balanced-2 | 200000 | 30.18 | 2050.705 | 2016.708 | 1 | 4 | 0.0 |
| cpu-bind-1 | 200000 | 28.81 | 186.231 | 189.142 | 0 | 0 | 161.11 |
| cpu-bind-2 | 200000 | 28.12 | 202.942 | 200.971 | 0 | 0 | 148.4 |
| cpu-default-1 | 200000 | 288.292 | 1833.975 | 1881.677 | 1 | 4 | 2.59 |
| cpu-default-2 | 200000 | 29.02 | 1898.099 | 1862.503 | 1 | 4 | 0.0 |

<!-- /policy -->

Binding helped in these controls. A process could still undergo NUMA scans with local binding. In the following tests all jobs ran the GPU probe under inference. The physical runs used both servers. Loopback omitted the link. The blocking variant waited for a blocking CUDA event before synchronizing the inference stream. The original variant used stream synchronization alone.

<!-- scan -->

The observer compared scan brackets with polling gaps of at least 80 µs, then shifted each bracket by ±100 ms for the controls. Counts include gaps between challenges.

| Job | Pings | Blocks | Median [range] | p99 | Max RTT | Max service | Scans with gap | Shifted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| physical-standard | 1,000,000 | 40 | 17.500 [17.440–17.610] | 23.031 | 142.881 | 84.550 | 0 / 76 | 0 / 152 |
| physical-baseline | 1,000,000 | 40 | 17.600 [17.550–17.670] | 23.151 | 294.972 | 284.562 | 76 / 76 | 0 / 151 |
| loop-block | 1,000,000 | 40 | 8.771 [8.710–8.890] | 13.640 | 314.752 | 313.942 | 65 / 65 | 0 / 130 |
| loop-tap | 2,500,000 | 100 | 8.850 [8.760–8.940] | 13.630 | 283.922 | 283.292 | 164 / 164 | 0 / 328 |
| loop-normal | 2,000,000 | 80 | 8.780 [8.700–9.390] | 13.730 | 1,193.269 | 1,192.279 | 0 / 132 | 0 / 264 |
| loop-tap-original | 2,000,000 | 80 | 8.860 [8.770–8.970] | 13.660 | 46.960 | 46.160 | 12 / 132 | 0 / 264 |

| Long calls in loop-tap | Answer visible by | Minimum time left in call |
| --- | ---: | ---: |
| 200.461 | 7.82 | 192.641 |
| 182.041 | 5.1 | 176.941 |

<!-- /scan -->

**physical-baseline**, **loop-block** and **loop-tap** used the blocking wait. The others used the original wait. The process-wide scan counter cannot identify which thread did the scan. Both physical jobs retained the same allowed memory nodes. A restriction to a single memory node remains untested.

The independent mailbox observer saw complete GPU answers while the submitting CPU was still inside the timed call. The longest loop-normal call has no such observation and remains unexplained.

### Does memory binding help on other machines?

We repeated a local synchronous 32-byte GPU read to pinned host memory on an A100 (`bind-a`, 400 W) and H200 (`bind-h`, 700 W). No packets or inference were involved. Each job ran all six orders of three policies with fixed CPU affinity. Each leg started a fresh process. A hit means a call or gap of at least 80 µs overlapped a change in the process NUMA scan counter. Controls shift the same windows by ±100 ms.

<!-- binding -->

| Job | Policy | Reads | Scan windows with pauses | Shifted controls | Max call (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| bind-a | default | 2,880,000 | 12/12 | 0/24 | 1,937.412 |
| bind-a | bind | 2,880,000 | 3/36 | 1/72 | 1,878.971 |
| bind-a | rebalance | 2,880,000 | 12/12 | 0/24 | 1,946.402 |
| bind-h | default | 2,880,000 | 6/6 | 0/12 | 732.757 |
| bind-h | bind | 2,880,000 | 0/24 | 0/48 | 577.259 |
| bind-h | rebalance | 2,880,000 | 6/6 | 0/12 | 793.622 |

<!-- /binding -->

Binding memory to the local NUMA node reduced overlap on both systems. Enabling balancing with the same binding restored it. The A100 still had long calls with binding. Check local capacity and CPU/GPU placement before trying process-local `numactl --membind`. A counter change alone cannot establish page migration. [Per-process counts](../measurements/results/binding.csv)

## Which socket settings were worth keeping?

On the H200 pair in the [path diagram](../README.md), both readers at each endpoint already spun on the socket. We varied `SO_BUSY_POLL` between off and 25 µs, checking the effective value at each switch. The GPU ran the probe alone. Each rate had its own flow with eight blocks per setting. At a target of 3/s there were 96 replies per setting (`poll3`). At 80/s there were 1,024 (`poll80`).

<!-- poll -->

| Busy polling | 3/s median [range] | 80/s median [range] | 80/s p99 |
| --- | ---: | ---: | ---: |
| off | 35.279 [34.538–38.179] | 30.396 [30.011–31.108] | 36.009 |
| witness | 31.052 [30.050–35.211] | 26.336 [25.967–26.769] | 31.162 |
| responder | 27.823 [26.880–28.384] | 24.803 [24.494–24.963] | 28.985 |
| both | 23.660 [23.182–25.042] | 21.045 [20.763–21.381] | 25.102 |

<!-- /poll -->

Try the setting at both ends if the application already polls and the driver supports it. The gain varied with endpoint and rate. Continuous polling occupies cores even between challenges. The 25 µs setting specifies a polling budget. Actual read times vary.

### How many readers?

In another comparison on the same pair (`readers`), both sockets had busy polling enabled. The flow cycled through all four reader counts at 80/s, with eight blocks and 1,024 replies per configuration. An inactive reader spun away from the socket to hold CPU occupancy fixed.

<!-- readers -->

| Witness × responder | Median [range] | p99 | Max |
| --- | ---: | ---: | ---: |
| 1x1 | 21.053 [20.838–21.555] | 25.213 | 30.158 |
| 1x2 | 22.271 [22.162–22.507] | 26.171 | 33.714 |
| 2x1 | 21.295 [21.191–21.350] | 23.793 | 26.955 |
| 2x2 | 22.504 [22.279–22.995] | 26.949 | 30.434 |

<!-- /readers -->

Two readers at both ends offered no p99 advantage here. These blocks are too short to characterize rare scheduler interruptions. The [deliberate contention test](listeners.md#deliberate-cpu-contention) exposed enough long gaps to test backup coverage directly. [Paired rows](../measurements/results/ethernet.csv.gz)

### Other socket and placement changes

Within each job the order was randomized across repeated blocks. “Witness timing” disabled responder timestamp notifications. “Also nearby core” moved each poller to a separate core sharing the receive CPU's last-level cache. “Also blocking” added a blocking responder receive with a long busy-poll budget. The polling job had an otherwise idle GPU. The others ran inference.

<!-- settings -->

| Job | Target/s | Setting | Measured | Blocks | Median [range] | p99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| settings-sparse | 250 | Baseline | 3500 | 5 | 21.710 [21.620–21.910] | 38.610 | 110.061 |
| settings-sparse | 250 | Witness timing | 3500 | 5 | 20.981 [20.660–21.141] | 37.220 | 489.783 |
| settings-sparse | 250 | Also nearby core | 3500 | 5 | 21.060 [20.790–21.410] | 34.680 | 60.280 |
| settings-sparse-b | 250 | Baseline | 4000 | 5 | 21.670 [21.470–22.050] | 37.130 | 79.330 |
| settings-sparse-b | 250 | Witness timing | 4000 | 5 | 21.201 [20.911–21.430] | 35.380 | 94.731 |
| settings-sparse-b | 250 | Also nearby core | 4000 | 5 | 21.110 [20.920–21.260] | 34.430 | 99.661 |
| settings-sparse-b | 250 | Also blocking | 4000 | 5 | 21.050 [20.750–21.250] | 45.100 | 122.801 |
| settings-polling | 5000 | Baseline | 17500 | 5 | 18.531 [18.450–18.660] | 30.021 | 194.791 |
| settings-polling | 5000 | Witness timing | 17500 | 5 | 18.090 [18.030–18.111] | 28.121 | 210.951 |
| settings-polling | 5000 | Also nearby core | 17500 | 5 | 17.900 [17.640–18.110] | 26.780 | 149.492 |
| settings-polling | 5000 | Also blocking | 17500 | 5 | 17.100 [16.980–17.400] | 26.330 | 155.661 |
| settings-stress | 20000 | Baseline | 150000 | 6 | 18.840 [18.810–18.871] | 35.900 | 203.081 |
| settings-stress | 20000 | Witness timing | 150000 | 6 | 18.180 [18.120–18.290] | 32.470 | 189.611 |
| settings-stress | 20000 | Also nearby core | 150000 | 6 | 17.950 [17.880–18.040] | 31.141 | 384.813 |
| settings-stress | 20000 | Also blocking | 150000 | 6 | 17.441 [17.390–17.540] | 30.761 | 116.321 |

<!-- /settings -->

The savings depended on the flow and rate. A longer blocking wait worsened the sparse comparison's tail. For infrequent work, keep sockets, CUDA streams and buffers ready, choose local memory and check current CPU availability. Reserving extra polling cores trades CPU capacity for protection against pauses.

[Observe scans](../measurements/RUNNING.md#observe-scans) · [Scan rows](../measurements/results/scan.csv) · [Socket settings](../measurements/src/settings.hpp) · [Settings rows](../measurements/results/settings.csv)
