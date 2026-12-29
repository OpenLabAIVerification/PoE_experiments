# What does competing PCIe traffic cost?

**Continuous copies in both directions increased median and p99 RTT.** The extra time usually appeared inside the host call to the GPU. The largest delays also occurred before and after that call.

[Hardware RTT](../README.md#what-the-witness-nic-measured) · [Source](../measurements/src/copies.cpp) · [Rows](../measurements/results/copies.csv) · [Run the experiment](../measurements/RUNNING.md#two-server-udp)

Times are **µs** unless marked otherwise. Brackets give the range of block medians. Run `python3 tables.py --check` from the [RTT directory](../README.md) to verify the tables.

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

See the [CPU and NUMA controls](stalls.md#memory-placement-and-scan-timing) for trials with scan counters.

## Does the GPU response method matter?

These **local host-call timings** exclude network and authentication. On each GPU, the same job tested a synchronous 32-byte copy into a reused pinned buffer, then a persistent GPU kernel polling a pinned mailbox. Each method ran shuffled blocks of background loads. The selected comparison uses quiet blocks and 8 MiB copies in each direction every millisecond. No inference ran. The A100 (`copy-a`) had a 400 W limit and the H200 (`copy-h`) a 700 W limit.

<!-- transfers -->

| Job | Method | Load | Rounds | Calls | Median [range] | p99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| copy-a | copy | quiet | 8 | 100,000 | 9.940 [9.920–9.960] | 11.670 | 203.670 |
| copy-a | copy | paced | 8 | 100,000 | 9.250 [9.190–9.270] | 401.561 | 501.541 |
| copy-a | mailbox | quiet | 8 | 1,000,000 | 2.400 [2.390–2.410] | 3.720 | 523.391 |
| copy-a | mailbox | paced | 8 | 1,000,000 | 2.260 [2.250–2.280] | 13.960 | 839.822 |
| copy-h | copy | quiet | 8 | 100,000 | 7.723 [7.700–7.773] | 9.778 | 70.137 |
| copy-h | copy | paced | 8 | 100,000 | 7.719 [7.704–7.732] | 180.543 | 199.474 |
| copy-h | mailbox | quiet | 8 | 1,000,000 | 2.556 [2.547–2.558] | 2.841 | 104.393 |
| copy-h | mailbox | paced | 8 | 1,000,000 | 2.569 [2.566–2.571] | 5.671 | 61.623 |

<!-- /transfers -->

Paced transfers barely moved the synchronous copy median while its p99 rose sharply on both GPUs. The mailbox was less sensitive at p99, though it kept a kernel active throughout and still saw long outliers. Compare quiet and paced blocks within each method. The method order was fixed and sample counts differ, which limits comparisons of maxima. [Pooled order statistics](../measurements/results/transfers.csv)
