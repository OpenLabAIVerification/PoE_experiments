# What delayed the GPU reply?

**Of the two paths timed on the witness NIC, concurrent CPU listeners and a resident GPU read gave the shortest round trips.** A second listener could pick up a queued request while the first lost its CPU. The witness NIC could finish timing while the witness application was still waiting to run. Which interval matters depends on whether the deadline ends on arrival or after verification.

[Reproduce the tables and live trials](RUNNING.md) · [Measured rows](results/) · [Parallel listener experiment](../README.md) · [Original GPU-controlled paths](../direct/README.md)

Run these commands in this directory with the Python standard library.

```sh
python3 tables.py
python3 tables.py --check
```

All times in the tables are **µs** unless marked otherwise. Brackets give the minimum and maximum of block medians. Medians and p99 use the pooled nearest ranks. A dash denotes an unavailable observation or a sample too small for p99. Maxima describe these runs. None establishes a deadline for future traffic.

## Two hosts, one witness clock

The CPU witness sent a fresh authenticated challenge and checked the nonce, sequence and returned bytes. Its NIC timestamped both transmission and reception with the same hardware clock. The interval includes both link traversals and all responder work, including the GPU read. It excludes witness preparation and pickup after reception. No clock synchronization between servers was needed.

The **nic** jobs used two independent readers on one UDP socket on each host. Whichever responder thread took the request could submit the GPU read and send the reply. In **nic-gpu**, a persistent GPU warp controlled the UDP queue. A Linux kernel thread still handled socket I/O. Both paths served one challenge at a time under inference.

<!-- nic -->

The witness sent a 40-byte request over 100 GbE and verified a 72-byte reply. Each challenge selected 32 bytes from a synthetic 1 GiB GPU allocation. The H100 NVL ran Qwen3-4B BF16 inference with 4 sequences, 256 prefill positions and 16 decode steps. The power limit recorded for these NIC runs was 400 W.

The dense schedule waited an average of 50 µs after a verified reply. Sparse runs targeted 3 challenges/s. Both excluded 128 initial exchanges and 16 transitions per block.

| Job | Measured | Blocks | Median [range] | p99 | Maximum | >100 µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nic-dense | 1,000,000 | 40 | 14.210 [14.186–14.298] | 19.646 | 124.258 | 5 |
| nic-gpu-dense | 1,000,000 | 40 | 38.850 [38.566–39.046] | 70.094 | 880.386 | 3677 |
| nic-sparse | 96 | 4 | 43.642 [41.262–44.582] | — | 56.738 | 0 |
| nic-gpu-sparse | 96 | 4 | 118.590 [116.614–119.218] | — | 148.618 | 84 |

<!-- /nic -->

For occasional challenges, use the sparse rows to estimate typical latency. The dense runs give more chances to encounter interruptions. They also keep the system busier between challenges. The largest warmed-up hardware interval on the listener path remains unexplained. A separate [local experiment](#when-the-witness-itself-paused) found witness preemption, which cannot explain a delay after hardware transmission and before hardware reception on this path.

### Startup

<!-- starts -->

| Job | Excluded | First request | Max excluded | Max including startup |
| --- | ---: | ---: | ---: | ---: |
| nic-dense | 768 | 2,842.842 | 2,842.842 | 2,842.842 |
| nic-gpu-dense | 768 | 163.674 | 163.674 | 880.386 |
| nic-sparse | 192 | 2,165.126 | 2,165.126 | 2,165.126 |
| nic-gpu-sparse | 192 | 158.758 | 158.758 | 158.758 |

<!-- /starts -->

A warmup policy matters if the first request counts. The sparse listener launcher reported termination after recording completion. The entire sequence of hardware pairs, including warmup, and overlap with inference passed separate checks. The reason for the final process status remains unknown.

## What synthetic PCIe traffic cost

These trials used **software** TX and RX timestamps at the witness. The same GPU ran inference, the persistent read and synthetic transfers between pinned host RAM and device memory. This approximates the traffic of KV-cache offload. It leaves out dependencies on live KV tensors. The copy conditions were shuffled within each round on the same UDP flow. Compare conditions within a job.

<!-- copy -->

The copy streams transferred 8 MiB slices. In the full run, continuous copies both ways added **2.86 µs** at the median and **3.16 µs** at p99. Transfer rates are decimal GB/s into and out of the GPU.

| Job | Copies | Pings | Blocks | In | Out | Median [range] | p99 | Max | Call median | Adjusted median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| copy-full | None | 1,000,000 | 40 | 0.00 | 0.00 | 17.630 [17.570–17.710] | 23.470 | 218.982 | 2.480 | 15.060 |
| copy-full | To GPU | 1,000,000 | 40 | 55.98 | 0.00 | 19.360 [19.320–19.440] | 25.440 | 283.522 | 4.170 | 15.121 |
| copy-full | From GPU | 1,000,000 | 40 | 0.00 | 54.27 | 18.640 [18.561–18.710] | 24.480 | 270.472 | 3.420 | 15.120 |
| copy-full | Both continuous | 1,000,000 | 40 | 54.38 | 47.42 | 20.490 [20.430–20.590] | 26.630 | 266.932 | 5.250 | 15.170 |
| copy-paced | None | 80,000 | 8 | 0.00 | 0.00 | 17.680 [17.640–17.710] | 23.540 | 88.561 | 2.481 | 15.081 |
| copy-paced | Both continuous | 80,000 | 8 | 54.42 | 47.42 | 20.531 [20.470–20.571] | 26.680 | 123.771 | 5.270 | 15.190 |
| copy-paced | Both every 1000 µs | 80,000 | 8 | 8.39 | 8.39 | 17.960 [17.870–18.130] | 24.740 | 121.231 | 2.640 | 15.130 |
| copy-paced | Both every 500 µs | 80,000 | 8 | 16.78 | 16.78 | 18.420 [18.370–18.460] | 25.620 | 119.951 | 2.870 | 15.150 |
| copy-sparse | None | 96 | 4 | 0.00 | 0.00 | 54.851 [52.960–56.150] | — | 73.261 | 2.850 | 51.871 |
| copy-sparse | Both continuous | 96 | 4 | 54.40 | 47.41 | 60.810 [59.451–61.651] | — | 79.360 | 5.720 | 55.311 |
| copy-sparse | Both every 1000 µs | 96 | 4 | 8.39 | 8.39 | 57.291 [56.271–57.341] | — | 65.211 | 3.410 | 53.420 |
| copy-sparse | Both every 500 µs | 96 | 4 | 16.78 | 16.78 | 58.021 [56.710–58.190] | — | 69.301 | 3.800 | 53.691 |

<!-- /copy -->

The host-timed call includes dispatch, the device read, return of the data and any interruption of the caller. Adjusted RTT subtracts the entire call per packet before ranking. Most of the median increase occurred inside that interval.

### Where the longest requests waited

<!-- stages -->

| Copies | Max RTT | Pickup | Call | Call end to send | Periodic gap | Max outside series |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| no copies | 218.982 | 2.43 | 203.002 | 0.21 | — | 218.982 |
| host to GPU | 283.522 | 258.002 | 4.27 | 0.2 | 289.773 | 196.081 |
| GPU to host | 270.472 | 2.43 | 3.5 | 250.862 | 260.232 | 155.441 |
| both continuous | 266.932 | 2.02 | 251.632 | 0.23 | 256.992 | 135.921 |

<!-- /stages -->

The loaded maxima coincided with recurring gaps at different points in response processing. “Max outside series” excludes requests overlapping those gaps as a diagnostic only. The main table retains them. These runs lacked NUMA scan counters. A shared timing pattern cannot distinguish the cause of an individual maximum.

## Why extra listeners helped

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

### Memory placement and scan timing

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

## Which socket settings were worth keeping?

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

## One round without the final hash

This experiment used software packet timestamps and an open-loop schedule at the sparse target rate. The CPU authenticated each reply. A separate replay checked device results outside timing. The application interval ends after authentication and nonce checking. CUDA-event samples are separated because recording events changes the path.

<!-- chain -->

Mode 15 used 4,224 lanes, each requesting 16 blocks of 128 bytes. That is 8,650,752 requested bytes per round in a synthetic 48,000 MiB region. The earlier full trial used 600 rounds and BLAKE3.

| Job | Sample | Pings | Median | p99 | Max | Call median | App median | CUDA median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| chain-idle | ordinary | 150 | 107.651 | 126.721 | 134.441 | 54.291 | 154.571 | — |
| chain-idle | events | 30 | 121.381 | — | 151.851 | 68.391 | 169.271 | 39.712 |
| chain-qwen | ordinary | 200 | 108.991 | 163.391 | 189.292 | 54.900 | 156.841 | — |
| chain-qwen | events | 40 | 122.861 | — | 860.695 | 69.550 | 171.192 | 38.176 |
| chain-prepared | ordinary | 300 | 110.811 | 236.072 | 279.512 | 57.501 | 157.851 | — |
| chain-full | ordinary | 150 | 2,147.021 | 2,297.023 | 3,034.891 | 2,093.994 | 2,194.252 | — |

| Model positions/s | Warmup | Before | Overlap | After |
| --- | ---: | ---: | ---: | ---: |
| chain-qwen | 5,493 | 5,485 | 5,000 | 4,995 |
| chain-prepared | 5,484 | 5,003 | 4,997 | 4,992 |
| chain-full | 5,458 | 5,442 | 5,357 | 4,979 |

<!-- /chain -->

The kernel writes every lane's end state and returns only the final pair of records. A prover could compute just those lanes. This is a timing probe and cannot establish residency of the allocation or the model. The full-chain comparison also changed host memory placement. It cannot isolate the cost of the final hash.

In the prepared run the GPU allocation and warmup preceded the baseline. Inference had already slowed before the first measured challenge. The throughput criterion remains open. Overlap includes only complete inference cycles between the first and last measured requests.

## One SEND in each direction on one adapter

Both endpoints used the **same adapter**. The GPU polled a RoCE unreliable-datagram queue, checked the request, read device data, prepared the reply and advanced the queue. Messages and queues used pinned host memory. A CPU helper rang the NIC doorbell. The interval runs between the witness's send and receive **completion timestamps**. It differs from UDP wire timing. No two-host RoCE RTT or helper-free GPU send was measured.

<!-- send -->

The delayed-poll control slept for 2 ms before collecting completions. All jobs used a CPU helper for the outgoing doorbell.

| Job | Measured | Blocks | Median [range] | p99 | Maximum | >100 µs | Shortest gap to next send |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| send-wrap | 70,000 | 1 | 25.646 | 26.758 | 62.078 | 0 | 3.078 |
| send-defer | 256 | 1 | 25.730 | 26.658 | 29.426 | 0 | 2,015.358 |
| send-dense | 1,000,000 | 1 | 32.042 | 60.214 | 352.514 | 125 | 3.010 |
| send-sparse | 96 | 1 | 34.814 | — | 60.538 | 0 | 13,955.910 |

<!-- /send -->

The wrap and defer controls used no inference. Dense and sparse jobs ran inference. Delaying witness polling let the NIC timestamp the reply while the application slept. The short completion interval says nothing about when the witness finished verification.

### When the witness itself paused

The earlier reliable-connection design needed multiple writes and reads per challenge. Here the witness CPU timed all those steps. The GPU interval runs from observing the challenge through publishing the answer. An observer on a different CPU provided an upper bound on when the answer was already visible. The final columns all refer to the request at the maximum.

<!-- rc -->

| Job | Measured | Median | p99 | Max | Request at max | GPU interval | Visible by | Witness wait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rc-observed | 1,000,000 | 22.370 | 44.631 | 763.647 | 346025 | 11.264 | — | 0.0 |
| rc-tapped | 1,000,000 | 22.670 | 45.330 | 220.632 | 231696 | 27.584 | 37.290 | 164.73 |
| rc-confirm | 1,000,000 | 22.671 | 44.531 | 105.161 | 462043 | 28.768 | 38.441 | 0.0 |

<!-- /rc -->

In **rc-tapped**, the witness was waiting to run after the answer became visible. The larger **rc-observed** maximum had no recorded overlapping scheduler wait. Its cause is still open. The observed job used external counters. The other jobs also recorded per-request counters and watched the mailbox. The controls differ, so their maxima cannot establish an optimization.

### Did the transfer actually change memory?

The local integrity test compared the destination bytes with a known pattern and checked an independently initialized source. Board labels distinguish devices only within this test. The status column gives the process exit code. The error pairs are verbs completion status and vendor error.

<!-- integrity -->

| Test | Board | Exit | Observed |
| --- | ---: | ---: | ---: |
| original | A | 1 | original mismatch |
| host_write | A | 0 | correct |
| gpu_write | A | 1 | unchanged |
| host_read | A | 0 | correct |
| gpu_read | A | 1 | error 11/137 |
| host_recv | A | 0 | correct |
| gpu_recv | A | 1 | unchanged |
| host_send | A | 0 | correct |
| gpu_send | A | 1 | error 4/81 |
| sync_write | A | 1 | unchanged |
| base_write | A | 1 | unchanged |
| other_write | B | 1 | unchanged |
| other_read | B | 1 | error 11/137 |
| sync_read | A | 1 | error 11/137 |
| base_read | A | 75 | idle guard skipped |
| base_read_retry | A | 1 | error 11/137 |
| independent_host | A | 0 | 8 reads completed |
| independent_gpu | A | 1 | first read failed 11/137 |

<!-- /integrity -->

The pinned host controls worked. Some device-memory writes and receives completed while leaving the target unchanged. Reads and sends also encountered errors. A local CUDA copy check passed. The independent read check used upstream perftest. The skipped case is retained separately from its completed retry. The tests do not establish which driver or mapping component caused the failure. The working protocols used host memory for message exchange.

## Differences from the measured code

- The release reuses the [portable controller](../run.py), [inference workload](../workload.py) and [frame implementation](../direct/frame.cuh). CPU assignments, addresses, memory policy and hardware selection are supplied at run time. The original launchers staged executables and observed host-specific worker placement.
- The hardware witness retains only raw NIC pairs in its private trace. The released [histograms](results/nic-dense.csv) retain exact integer durations and counts, without packet chronology. Other studies use block statistics, selected events and individual challenge durations. Absolute timestamps, raw logs, device identifiers, model paths and launcher environment are excluded.
- The portable single-reader program combines the settings and lane-chain paths. It takes an explicit nearby CPU. Original placement depended on the measured receive flow. The released prepared mode pauses after warmup under continuous inference. The archived prepared run also isolated initialization from model work and delayed replay until after the final control.
- The local RC and integrity tests share queue setup. The [portable worker survey](worker_windows.py) observes selected CPUs. The full survey and external scheduler sampling are preserved as reduced rows. Timing windows and placements were specific to those runs. [Running and checking the experiments](RUNNING.md) describes the portable diagnostics and remaining differences.
