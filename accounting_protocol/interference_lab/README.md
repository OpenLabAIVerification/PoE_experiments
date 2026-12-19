# When a job on another GPU delays a CUDA call (microbenchmark)

## Question

Can jobs on different GPUs of this node interfere with timings in the live accounting demo? Does releasing
pinned host memory before a job exits help?

## Answer (measured)

**Keep job starts, exits, pinning, unpinning and GPU monitoring outside a timed run.** Consider sharing only
with already warm jobs whose memory use and activity will stay steady. Otherwise reserve the whole node.
Explicitly free or unregister large pinned buffers before shutdown. That reduced the longest delays, though
release itself still blocked a neighboring allocation. Even an exit with no pinned buffer briefly blocked a
neighboring memory query.

For the timed worker, reuse device buffers and collect the free-memory low point in a separate diagnostic
run if that measurement can be separated. Moving the query to the endpoints alone would miss a lower value
between them. For the other worker, the explicit-release measurements require an actual CUDA free or
unregistration. Dropping a tensor can leave its pages in PyTorch's pinned-memory cache. Check the allocator
before relying on early release.

The delay depends on what the other process calls. These are elapsed times on the calling thread. The test
cannot tell whether a GPU kernel already running on the victim board paused.

- **Preallocated GPU work kept moving.** The longest iteration with small host-to-device copies, an in-place
  add and a stream sync took 5.73 ms. No iteration crossed 10 ms. Slow iterations occurred at 7.64 per minute
  during events and 5.43 between them.
- **A memory query waited seconds.** In the loop with a return copy and a periodic
  `torch.cuda.mem_get_info()`, every one of the 1,878 calls over 10 ms was the query. The return copy
  reached 1.30 ms. At all 10 exits with 48 GiB pinned, the longest query finished within 0.321 ms of the
  parent observing exit. The victim thread used at most 0.250 ms of CPU in each affected iteration.
- **The wait grew with pinned size.** At exits holding 0, 1, 8 and 48 GiB from `cudaHostAlloc`, the median
  longest query took 53.23, 159.26, 826.06 and 4,578.46 ms. With `cudaHostRegister` the medians were
  49.35, 163.27, 845.42 and 4,612.44 ms. The longest single query reached 4,623.69 ms.
  The exiting processes themselves took longer, with medians of 11,276.06 and 6,223.86 ms at 48 GiB.
- **Explicit release helped.** Freeing 48 GiB took the aggressor a median 9,483.42 ms. The query loop's
  longest iteration during that free was 1.95 ms. During unregistration the entire loop stayed below 1 ms
  per iteration. After explicit free or unregister, median exit peaks fell to 52.69 and 52.24 ms respectively.
  The long query wait did not move to the explicit release.
- **Fresh allocations also waited seconds.** In a separate loop with the CUDA caching allocator disabled,
  allocating a 4,096-byte GPU tensor with `torch.empty` stalled at all 5 exits holding 48 GiB pinned
  by `cudaHostAlloc`. The median peak was 4,571.80 ms and the maximum 4,578.60 ms. These calls ended
  0.007 to 0.183 ms after the parent observed process exit. None of the 130,124 `is_pinned()` checks
  exceeded 1 ms.
- **For this loop, release moved a smaller wait earlier.** During all 5 explicit `cudaFreeHost` calls
  the victim waited in an allocation (3 trials) or deletion (2 trials). The median peak was 912.74 ms,
  maximum 922.60 ms. The next exit had a median peak of 54.56 ms, close to the 53.81 ms control at
  0 GiB. Keep explicit release out of the timed window too. Median peaks during pinning itself,
  CUDA context creation and launcher checks were 530.72, 542.98 and 105.20 ms. Separate waits during
  the checks summed to a median 800.91 ms.
- **Startup caused shorter, repeated waits.** The median longest query took 535.83 ms during CUDA context
  creation, 576.75 ms during vLLM startup and 137.05 ms during vLLM exit. At the sampled cadence, waits
  over 1 ms during vLLM startup summed to a median 2,292.93 ms per startup. The launcher checks summed to
  640.62 ms with a median peak of 17.33 ms. The individual `nvidia-smi` queries gave median peaks of
  16.47 to 17.42 ms. Summed waits depend on query frequency.
- **Device memory alone gave shorter delays.** During a 48 GiB device allocation the longest query-loop
  iteration was 3.28 ms. Peak query times reached 25.26 ms during device free, 80.99 ms during exit holding
  that memory and 10.76 ms during context reset.

## What this explains

The integration demo's end-of-commit query is in the recorded commit interval after the forward. A blocked query
could explain part of a decode stall there. It cannot explain waits in prefill before the forward synchronized.
A fresh allocation in the forward is a plausible way to block earlier. The probe forced uncached allocations,
and the historical logs do not establish whether the demo missed the cache.

The largest historical stalls exceeded every individual wait here. We have no direct measurements of which CUDA
call blocked during those stalls. The engine trial omitted the demo's pinned input bank and filler. Sharing
with another full serving workload was outside the test.

## How it was measured

Board a ran a continuous torch loop for the full duration of each run. Each iteration copied small buffers
from pinned and pageable host memory, launched an in-place byte increment and synchronized the stream. The
thread ran on a single logical CPU excluded from the aggressor's affinity. Cyclic garbage collection was disabled.
The log preserves every iteration longer than 1 ms, its wall timestamp, the elapsed time in each call, the time
between iterations (host bookkeeping or preemption), and the thread CPU time.

- **Preallocated loop.** Tensors and the stream were reused. This tests whether the neighboring job delays
  ordinary copies, kernel submission or synchronization.
- **Commit calls.** The same loop, plus a pinned device-to-host copy before the sync and periodic
  `torch.cuda.mem_get_info()` after it. In the integration run that reported stalls, `Online.finish` read free
  memory after the commit and before recording the end time. See
  `git show e514b14:accounting_protocol/live/online.py`. That query is absent from the older demo in this
  checkout. The focused run and its complement use identical victim code and disjoint aggressor cases.
- **Allocation probes.** A separate warmed loop without the return copy or memory query. After the preceding
  synchronization and before the next enqueue, a probe checked `pinned.is_pinned()`, allocated a small device
  tensor with `torch.empty`, or deleted that tensor. The probes rotate across different iterations, so they cannot
  all be due at once. The CUDA caching allocator was disabled and its flag checked before warmup and at the end.
  [copy_slots](../live/engine.py) checks for pinned memory when submitting a transfer. Forcing allocation tests
  sensitivity to a cache miss. The historical forward's cache misses were not recorded.

Each randomized block on board c ran under its own `live/job.sh` lock. The launcher interval starts immediately
before starting the shell and ends when the driver reads its job ID. This includes the device checks. The victim's
own launcher was timestamped before the victim loop and cannot be tested against that loop. The separate
`nvidia-smi` trials use the launcher's individual queries and the default summary. The NVML metadata interval
includes Python library version lookups.

Every trial ran in a fresh child process on board c. Context creation includes CUDA runtime initialization
(`cudaSetDevice` and `cudaFree(NULL)`). The context-only trial also calls `cudaDeviceReset`. Memory trials used
the torch wheel's CUDA runtime directly to avoid allocator caching. Each acquired a single buffer. The explicit
case released it before exit. The held case kept it through shutdown. Exit is measured from the child's final
timestamp to the parent's return from waiting for it, including Python and driver teardown. Zero GiB controls
use the same process, context and gaps but skip memory operations. The registration case allocates and writes
the host pages before registration. It releases those pages separately after explicit unregistration.

The engine trial used the demo's in-process Qwen3-32B profile with the connector disabled. Startup includes
imports, actual weights, initialization, graph capture and synchronization. It served no requests, held no input
bank or host filler, and exited normally. The final engine trial closed the last block of each run that included it.

## How to read the tables

The stages are `host` (between iterations), `pinned` and `pageable` (copies to the GPU), `launch`
(the in-place add), `d2h` (return copy), `sync` (stream wait) and `info` (the free-memory query).
Allocation probes use `is_pinned` for the pointer check, `allocate` for the new device tensor and
`delete` for dropping its last reference.

The logs share the host monotonic clock. For each slow iteration, the join assigns its **longest call** to the
interval where that call began. A call crossing a boundary keeps its whole duration and counts once. Between-event
time includes deliberate idle gaps and untimed process overhead. An overlap is a timing observation. Longer
events have more chances to catch unrelated noise, so compare the rates as well as the hit counts.

- **Hits** counts intervals containing such an onset over intervals tested. **Slow/min** divides the number of
  slow iterations by minutes of exposure. Short windows can give high rates from very few observations.
- Times are median [lower quartile, upper quartile] / maximum. Victim times cover only slow iterations. A dash
  means there were none. The **Victim call** table counts individual calls above each threshold, even if a different
  call in the same iteration took longer. Every such call is in the log because its iteration was slow.
  **Longest call** in the event table identifies the largest part of each slow iteration, including possible
  thread descheduling. These times measure elapsed time in the host thread.
- For event types with a victim call over 10 ms, the additional table reports the longest single call and
  the sum of longest calls over 1 ms in each event. Those summaries include zero for an unaffected event.
  A cumulative time may span several separate waits.
- The trace reports the victim thread's CPU time over the whole iteration and the onset and end of the longest
  call relative to the corresponding event. A positive value in the final column means the call outlasted the event.

## Results (measured)

<details>
<summary>Show setup, raw run totals, event frequencies, call times and traces</summary>

Measured on NVIDIA H100 NVL boards with 400 W caps. Python 3.12.14, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80.cu129, CUDA runtime 12.9.79, driver 595.112.07. Each run started after a preflight listing no GPU processes. Trials had at least 0.5 s between timed actions.

Each iteration copied 4,096 bytes apiece from pinned and pageable memory and incremented 32 MiB in place. Timing began after 1,000 warmup iterations. Slow iterations took more than 1 ms. Crossings count longest calls that extended beyond their assigned interval. Clock drift is the maximum absolute change in the wall minus monotonic clock offset at event and slow iteration starts, relative to the loop start.

Engine profile Qwen/Qwen3-32B, fp8_per_tensor weights, fp8 KV, 48 GiB KV pool, 8,192 tokens per batch.

In `commit-calls`, a pinned 4,096-byte return copy per iteration and `torch.cuda.mem_get_info()` every 64 iterations, 249,937 queries in all.

In `remaining`, a pinned 4,096-byte return copy per iteration and `torch.cuda.mem_get_info()` every 64 iterations, 130,067 queries in all.

In `allocations`, a rotating probe every 21 iterations (is_pinned 130,124, allocate 130,124, delete 130,123). Allocation size 4,096 bytes. Caching allocator enabled before warmup / after timing — False / False.

| Raw run | Loop start UTC | Seconds | Iterations | Mean µs | Slow | Crossings | Clock drift ms | Blocks × trials | Seed |
|---|---|---|---|---|---|---|---|---|---|
| grid | 2026-12-16T18:28:53.376Z | 1,282.852 | 31,996,214 | 40.09 | 159 | 0 | 0.0683 | 5 × 21 | 19507 |
| tail | 2026-12-16T18:54:21.946Z | 77.760 | 1,940,255 | 40.08 | 4 | 0 | 0.0459 | 1 × 4 | 998 |
| commit-calls | 2026-12-16T18:55:53.254Z | 847.250 | 15,995,924 | 52.97 | 1,644 | 0 | 0.0499 | 5 × 9 | 20321 |
| remaining | 2026-12-16T19:10:27.573Z | 460.252 | 8,324,280 | 55.29 | 2,284 | 4 | 0.0550 | 5 × 12 | 982 |
| allocations | 2026-12-16T19:18:26.177Z | 420.982 | 8,197,790 | 51.35 | 1,329 | 6 | 0.0588 | 5 × 4 | 8821 |

| Run | Victim launcher UTC | Victim (board a) | Aggressor jobs (board c) |
|---|---|---|---|
| grid | 2026-12-16T18:28:49.860Z | local-20261216-182850-2400822 | local-20261216-182854-2400857, local-20261216-183310-2402099, local-20261216-183726-2403051, local-20261216-184144-2404201, local-20261216-184600-2405836 |
| tail | 2026-12-16T18:54:18.458Z | local-20261216-185419-2413774 | local-20261216-185423-2413798 |
| commit-calls | 2026-12-16T18:55:49.729Z | local-20261216-185550-2414253 | local-20261216-185554-2414276, local-20261216-185841-2415995, local-20261216-190128-2417086, local-20261216-190415-2417905, local-20261216-190714-2419484 |
| remaining | 2026-12-16T19:10:24.065Z | local-20261216-191025-2419943 | local-20261216-191029-2419985, local-20261216-191201-2420534, local-20261216-191333-2420818, local-20261216-191505-2421089, local-20261216-191637-2421420 |
| allocations | 2026-12-16T19:18:22.388Z | local-20261216-191823-2421845 | local-20261216-191827-2421872, local-20261216-191951-2422185, local-20261216-192115-2422400, local-20261216-192239-2422626, local-20261216-192403-2422802 |

All measured scripts stayed unchanged during their runs.

- Files changed since `grid` include `interference_lab/run.py`, `interference_lab/protocol.py`, `interference_lab/victim.py`.
- Files changed since `tail` include `interference_lab/run.py`, `interference_lab/protocol.py`, `interference_lab/victim.py`.
- Files changed since `commit-calls` include `interference_lab/run.py`, `interference_lab/protocol.py`, `interference_lab/victim.py`.
- Files changed since `remaining` include `interference_lab/run.py`, `interference_lab/protocol.py`, `interference_lab/victim.py`.

## Preallocated copies, launch and synchronize

A later preflight at 2026-12-16T18:50:43Z found another GPU process. Its approximate process start was 2026-12-16T18:49:16Z. The process list did not show when GPU use began. We excluded the last 4 trials in their entirety (from 2026-12-16T18:49:00.174Z), plus their intervening and trailing gaps. The excluded window contained 8 slow iterations. It had a maximum of 2.65 ms. The repeat used seed 998 and the same victim code. The pooled sample contains 5 trials per case.

| Onset | Seconds | Slow | Slow/min | >10 ms | >100 ms | >1 s | Victim iteration ms | Longest call (count) |
|---|---|---|---|---|---|---|---|---|
| Between events | 232.243 | 21 | 5.43 | 0 | 0 | 0 | 1.33 [1.32, 1.38] / 1.76 | host 1, sync 20 |
| During events | 1,052.315 | 134 | 7.64 | 0 | 0 | 0 | 1.33 [1.31, 1.35] / 5.73 | host 1, pinned 4, pageable 5, launch 1, sync 123 |
| Overall | 1,284.558 | 155 | 7.24 | 0 | 0 | 0 | 1.33 [1.31, 1.35] / 5.73 | host 2, pinned 4, pageable 5, launch 1, sync 143 |

| Victim call | >1 ms | >10 ms | >100 ms | >1 s | Call ms when >1 ms |
|---|---|---|---|---|---|
| host | 2 | 0 | 0 | 0 | 1.14 [1.08, 1.21] / 1.27 |
| pinned | 4 | 0 | 0 | 0 | 1.27 [1.27, 1.28] / 1.30 |
| pageable | 5 | 0 | 0 | 0 | 1.30 [1.30, 1.91] / 4.96 |
| launch | 1 | 0 | 0 | 0 | 1.30 [1.30, 1.30] / 1.30 |
| sync | 143 | 0 | 0 | 0 | 1.32 [1.30, 1.35] / 5.71 |

| Aggressor event | GiB | Event ms | Hits | Exposure s | Slow/min | Victim iteration ms | Longest call (count) |
|---|---|---|---|---|---|---|---|
| Allocate and touch host pages | 0 | skipped | 0/10 | <0.001 | 0.00 | – | – |
| Allocate and touch host pages | 1 | 519.91 [516.58, 529.44] / 536.97 | 1/10 | 5.222 | 11.49 | 1.33 [1.33, 1.33] / 1.33 | sync 1 |
| Allocate and touch host pages | 8 | 3,691.80 [3,658.19, 3,705.03] / 3,731.04 | 3/10 | 36.843 | 4.89 | 1.30 [1.30, 1.30] / 1.31 | sync 3 |
| Allocate and touch host pages | 48 | 20,669.29 [20,161.08, 20,749.14] / 20,805.61 | 9/10 | 204.808 | 7.03 | 1.33 [1.32, 1.35] / 1.98 | launch 1, sync 23 |
| Between events | – | 513.19 [501.01, 571.18] / 1,500.11 | 19/439 | 232.243 | 5.43 | 1.33 [1.32, 1.38] / 1.76 | host 1, sync 20 |
| CUDA context creation | – | 924.46 [912.48, 1,018.94] / 1,061.44 | 10/95 | 90.854 | 8.59 | 1.34 [1.31, 1.49] / 2.21 | sync 13 |
| Exit after freeing cudaHostAlloc memory | 0 | 146.82 [146.81, 148.11] / 149.11 | 0/5 | 0.728 | 0.00 | – | – |
| Exit after freeing cudaHostAlloc memory | 1 | 138.33 [134.87, 139.00] / 147.67 | 0/5 | 0.686 | 0.00 | – | – |
| Exit after freeing cudaHostAlloc memory | 8 | 142.56 [139.40, 143.52] / 146.93 | 0/5 | 0.709 | 0.00 | – | – |
| Exit after freeing cudaHostAlloc memory | 48 | 138.71 [138.61, 140.08] / 140.83 | 0/5 | 0.690 | 0.00 | – | – |
| Exit after freeing cudaHostRegister memory | 0 | 146.12 [143.08, 150.64] / 155.15 | 0/5 | 0.736 | 0.00 | – | – |
| Exit after freeing cudaHostRegister memory | 1 | 135.80 [133.70, 138.48] / 140.82 | 0/5 | 0.680 | 0.00 | – | – |
| Exit after freeing cudaHostRegister memory | 8 | 133.57 [131.65, 136.21] / 137.53 | 0/5 | 0.670 | 0.00 | – | – |
| Exit after freeing cudaHostRegister memory | 48 | 134.58 [134.10, 136.07] / 141.97 | 0/5 | 0.680 | 0.00 | – | – |
| Exit after freeing cudaMalloc memory | 48 | 173.22 [168.14, 175.72] / 188.52 | 0/5 | 0.872 | 0.00 | – | – |
| Exit after reset | – | 45.55 [44.98, 45.85] / 45.89 | 0/5 | 0.220 | 0.00 | – | – |
| Exit holding cudaHostAlloc memory | 0 | 137.76 [136.18, 138.96] / 140.41 | 0/5 | 0.687 | 0.00 | – | – |
| Exit holding cudaHostAlloc memory | 1 | 395.93 [391.17, 397.61] / 404.73 | 1/5 | 1.966 | 30.52 | 1.31 [1.31, 1.31] / 1.31 | sync 1 |
| Exit holding cudaHostAlloc memory | 8 | 2,043.99 [2,025.46, 2,051.60] / 2,054.59 | 1/5 | 10.166 | 5.90 | 1.30 [1.30, 1.30] / 1.30 | sync 1 |
| Exit holding cudaHostAlloc memory | 48 | 11,299.04 [11,298.77, 11,318.42] / 11,326.31 | 5/5 | 56.390 | 5.32 | 1.33 [1.32, 1.34] / 2.59 | pageable 1, sync 4 |
| Exit holding cudaHostRegister memory | 0 | 143.80 [133.50, 145.92] / 147.77 | 0/5 | 0.699 | 0.00 | – | – |
| Exit holding cudaHostRegister memory | 1 | 290.17 [285.01, 291.16] / 294.16 | 0/5 | 1.440 | 0.00 | – | – |
| Exit holding cudaHostRegister memory | 8 | 1,213.61 [1,206.40, 1,217.12] / 1,224.29 | 0/5 | 6.061 | 0.00 | – | – |
| Exit holding cudaHostRegister memory | 48 | 6,196.96 [6,190.73, 6,218.04] / 6,225.18 | 4/5 | 31.019 | 9.67 | 1.32 [1.30, 1.34] / 1.98 | pinned 1, sync 4 |
| Exit holding cudaMalloc memory | 48 | 163.56 [163.46, 164.24] / 167.04 | 0/5 | 0.818 | 0.00 | – | – |
| NVML and job metadata | – | 345.39 [344.83, 345.81] / 346.18 | 0/6 | 2.071 | 0.00 | – | – |
| Query script exit | – | 18.01 [17.88, 18.20] / 19.15 | 0/5 | 0.091 | 0.00 | – | – |
| Release host pages | 0 | skipped | 0/5 | <0.001 | 0.00 | – | – |
| Release host pages | 1 | 83.20 [82.80, 83.25] / 84.19 | 1/5 | 0.415 | 144.66 | 1.26 [1.26, 1.26] / 1.26 | host 1 |
| Release host pages | 8 | 602.60 [599.16, 610.26] / 610.56 | 1/5 | 3.018 | 19.88 | 1.30 [1.30, 1.30] / 1.30 | sync 1 |
| Release host pages | 48 | 3,329.52 [3,320.72, 3,329.69] / 3,336.69 | 2/5 | 16.628 | 10.83 | 1.31 [1.31, 1.32] / 1.32 | pinned 1, sync 2 |
| cudaDeviceReset | – | 98.47 [96.39, 98.88] / 103.06 | 0/5 | 0.490 | 0.00 | – | – |
| cudaFree | 48 | 24.59 [24.58, 24.64] / 27.94 | 0/5 | 0.126 | 0.00 | – | – |
| cudaFreeHost | 0 | skipped | 0/5 | <0.001 | 0.00 | – | – |
| cudaFreeHost | 1 | 213.27 [212.56, 213.34] / 229.75 | 0/5 | 1.074 | 0.00 | – | – |
| cudaFreeHost | 8 | 1,641.38 [1,620.45, 1,642.09] / 1,647.60 | 1/5 | 8.169 | 7.35 | 1.97 [1.97, 1.97] / 1.97 | sync 1 |
| cudaFreeHost | 48 | 9,537.50 [9,512.17, 9,570.28] / 9,572.76 | 4/5 | 47.617 | 5.04 | 1.62 [1.31, 1.93] / 1.95 | pinned 1, sync 3 |
| cudaHostAlloc | 0 | skipped | 0/10 | <0.001 | 0.00 | – | – |
| cudaHostAlloc | 1 | 591.90 [578.94, 607.37] / 623.29 | 0/10 | 5.909 | 0.00 | – | – |
| cudaHostAlloc | 8 | 4,261.14 [4,233.59, 4,298.96] / 4,313.20 | 5/10 | 42.547 | 9.87 | 1.33 [1.30, 1.33] / 1.96 | sync 7 |
| cudaHostAlloc | 48 | 24,516.65 [24,389.28, 24,542.84] / 24,644.29 | 10/10 | 244.712 | 9.07 | 1.33 [1.32, 1.35] / 2.58 | pinned 1, pageable 3, sync 33 |
| cudaHostRegister | 0 | skipped | 0/10 | <0.001 | 0.00 | – | – |
| cudaHostRegister | 1 | 103.51 [99.26, 105.66] / 108.27 | 0/10 | 1.027 | 0.00 | – | – |
| cudaHostRegister | 8 | 730.50 [725.63, 736.44] / 742.35 | 0/10 | 7.291 | 0.00 | – | – |
| cudaHostRegister | 48 | 3,771.47 [3,733.37, 3,776.99] / 3,786.98 | 2/10 | 37.564 | 4.79 | 1.33 [1.31, 1.34] / 1.35 | sync 3 |
| cudaHostUnregister | 0 | skipped | 0/5 | <0.001 | 0.00 | – | – |
| cudaHostUnregister | 1 | 23.35 [23.01, 23.43] / 23.47 | 0/5 | 0.116 | 0.00 | – | – |
| cudaHostUnregister | 8 | 156.24 [155.20, 157.63] / 159.18 | 0/5 | 0.782 | 0.00 | – | – |
| cudaHostUnregister | 48 | 885.51 [883.16, 888.91] / 889.08 | 1/5 | 4.420 | 13.57 | 1.30 [1.30, 1.30] / 1.30 | sync 1 |
| cudaMalloc | 48 | 6.27 [6.24, 6.32] / 6.35 | 0/10 | 0.063 | 0.00 | – | – |
| job.sh checks | – | 1,053.45 [1,044.38, 1,056.46] / 1,058.51 | 4/6 | 6.284 | 38.19 | 3.17 [1.30, 5.22] / 5.73 | pageable 1, sync 3 |
| nvidia-smi UUID | – | 321.83 [321.37, 322.21] / 323.45 | 0/5 | 1.610 | 0.00 | – | – |
| nvidia-smi memory | – | 329.46 [322.66, 339.87] / 342.29 | 0/5 | 1.656 | 0.00 | – | – |
| nvidia-smi processes | – | 344.11 [343.44, 344.25] / 345.04 | 0/5 | 1.719 | 0.00 | – | – |
| nvidia-smi summary | – | 870.09 [868.58, 872.17] / 872.26 | 1/5 | 4.351 | 13.79 | 1.29 [1.29, 1.29] / 1.29 | sync 1 |
| vLLM exit | – | 805.63 [781.55, 806.80] / 809.94 | 2/5 | 3.982 | 45.20 | 1.32 [1.31, 1.33] / 1.34 | sync 3 |
| vLLM startup | – | 30,951.27 [30,926.46, 31,133.21] / 31,160.12 | 5/5 | 154.939 | 5.81 | 1.32 [1.31, 1.70] / 2.62 | sync 15 |

Longest observed slow iterations by elapsed time.

| Onset UTC | Event | Victim call | Iteration ms | Call ms | CPU ms | From start ms | Past end ms |
|---|---|---|---|---|---|---|---|
| 2026-12-16T18:28:54.102Z | job.sh checks | sync | 5.727 | 5.715 | 5.727 | 160.415 | -890.723 |
| 2026-12-16T18:54:22.695Z | job.sh checks | pageable | 5.046 | 4.955 | 5.046 | 164.451 | -889.107 |
| 2026-12-16T18:29:14.222Z | vLLM startup | sync | 2.620 | 2.607 | 0.087 | 11,040.650 | -20,116.859 |
| 2026-12-16T18:44:15.342Z | vLLM startup | sync | 2.599 | 2.586 | 0.066 | 1,009.649 | -29,914.220 |
| 2026-12-16T18:42:22.702Z | Exit holding cudaHostAlloc memory (48 GiB) | sync | 2.592 | 2.580 | 0.064 | 2,246.621 | -9,069.216 |

## Return copies and end-of-commit memory queries

| Onset | Seconds | Slow | Slow/min | >10 ms | >100 ms | >1 s | Victim iteration ms | Longest call (count) |
|---|---|---|---|---|---|---|---|---|
| Between events | 239.625 | 28 | 7.01 | 0 | 0 | 0 | 1.35 [1.32, 5.79] / 8.64 | pinned 1, pageable 1, sync 16, info 10 |
| During events | 1,067.877 | 3,900 | 219.13 | 1,878 | 157 | 10 | 7.18 [1.59, 14.53] / 4,623.74 | host 3, pinned 8, pageable 10, launch 14, d2h 4, sync 57, info 3804 |
| Overall | 1,307.502 | 3,928 | 180.25 | 1,878 | 157 | 10 | 7.03 [1.59, 14.53] / 4,623.74 | host 3, pinned 9, pageable 11, launch 14, d2h 4, sync 73, info 3814 |

| Victim call | >1 ms | >10 ms | >100 ms | >1 s | Call ms when >1 ms |
|---|---|---|---|---|---|
| host | 3 | 0 | 0 | 0 | 1.30 [1.29, 1.61] / 1.93 |
| pinned | 9 | 0 | 0 | 0 | 1.31 [1.30, 1.31] / 7.20 |
| pageable | 10 | 0 | 0 | 0 | 1.31 [1.28, 1.76] / 1.90 |
| launch | 14 | 0 | 0 | 0 | 1.29 [1.28, 1.30] / 1.94 |
| d2h | 4 | 0 | 0 | 0 | 1.29 [1.28, 1.29] / 1.30 |
| sync | 73 | 0 | 0 | 0 | 1.31 [1.30, 1.34] / 7.44 |
| info | 3,681 | 1,878 | 152 | 10 | 10.59 [1.59, 14.55] / 4,623.69 |

| Aggressor event | GiB | Event ms | Hits | Exposure s | Slow/min | Victim iteration ms | Longest call (count) |
|---|---|---|---|---|---|---|---|
| Allocate and touch host pages | 0 | skipped | 0/10 | <0.001 | 0.00 | – | – |
| Allocate and touch host pages | 1 | 523.21 [519.22, 526.38] / 530.25 | 2/10 | 5.216 | 23.01 | 1.31 [1.31, 1.32] / 1.32 | launch 1, sync 1 |
| Allocate and touch host pages | 8 | 3,665.76 [3,640.95, 3,673.77] / 3,695.01 | 4/10 | 36.498 | 8.22 | 1.33 [1.31, 1.33] / 1.95 | d2h 1, sync 4 |
| Allocate and touch host pages | 48 | 20,568.51 [20,402.79, 20,773.16] / 21,136.56 | 9/10 | 206.138 | 6.40 | 1.34 [1.31, 1.37] / 1.98 | host 1, pinned 2, pageable 2, launch 4, d2h 1, sync 11, info 1 |
| Between events | – | 514.64 [500.98, 570.37] / 1,511.15 | 26/447 | 239.625 | 7.01 | 1.35 [1.32, 5.79] / 8.64 | pinned 1, pageable 1, sync 16, info 10 |
| CUDA context creation | – | 922.02 [910.20, 1,022.26] / 1,061.28 | 95/95 | 90.827 | 1325.16 | 1.69 [1.46, 3.73] / 580.64 | sync 2, info 2004 |
| Exit after freeing cudaHostAlloc memory | 0 | 145.78 [144.25, 147.10] / 148.66 | 5/5 | 0.725 | 661.83 | 49.73 [1.16, 51.63] / 53.32 | info 8 |
| Exit after freeing cudaHostAlloc memory | 1 | 138.18 [135.61, 139.07] / 141.94 | 5/5 | 0.690 | 869.64 | 24.00 [1.04, 50.58] / 54.68 | info 10 |
| Exit after freeing cudaHostAlloc memory | 8 | 140.93 [140.84, 141.27] / 142.92 | 5/5 | 0.706 | 764.72 | 49.83 [1.04, 53.09] / 54.87 | info 9 |
| Exit after freeing cudaHostAlloc memory | 48 | 143.03 [138.71, 143.74] / 144.51 | 5/5 | 0.704 | 511.24 | 52.29 [48.44, 53.21] / 53.87 | info 6 |
| Exit after freeing cudaHostRegister memory | 0 | 145.93 [145.03, 146.93] / 153.90 | 5/5 | 0.734 | 572.35 | 50.78 [24.09, 51.73] / 53.42 | info 7 |
| Exit after freeing cudaHostRegister memory | 1 | 136.49 [134.78, 138.20] / 141.07 | 5/5 | 0.682 | 704.30 | 48.96 [1.08, 52.21] / 57.66 | info 8 |
| Exit after freeing cudaHostRegister memory | 8 | 139.26 [139.04, 142.16] / 146.25 | 5/5 | 0.704 | 596.24 | 53.15 [24.06, 54.17] / 54.77 | info 7 |
| Exit after freeing cudaHostRegister memory | 48 | 141.05 [140.38, 142.70] / 143.34 | 5/5 | 0.705 | 765.81 | 47.45 [1.07, 52.28] / 55.02 | info 9 |
| Exit after freeing cudaMalloc memory | 48 | 174.58 [174.13, 175.34] / 175.98 | 5/5 | 0.856 | 841.21 | 35.43 [28.89, 51.48] / 54.06 | info 12 |
| Exit after reset | – | 42.81 [40.88, 43.59] / 46.59 | 2/5 | 0.213 | 562.75 | 2.26 [2.17, 2.36] / 2.45 | info 2 |
| Exit holding cudaHostAlloc memory | 0 | 140.73 [139.75, 140.93] / 145.29 | 5/5 | 0.701 | 684.50 | 51.48 [1.04, 53.71] / 56.64 | info 8 |
| Exit holding cudaHostAlloc memory | 1 | 398.14 [394.54, 404.63] / 424.78 | 5/5 | 2.011 | 178.99 | 157.85 [155.16, 161.61] / 170.64 | info 6 |
| Exit holding cudaHostAlloc memory | 8 | 2,044.67 [2,040.09, 2,050.54] / 2,065.77 | 5/5 | 10.238 | 35.16 | 825.70 [823.73, 833.20] / 849.76 | sync 1, info 5 |
| Exit holding cudaHostAlloc memory | 48 | 11,276.06 [11,251.27, 11,278.74] / 11,324.54 | 5/5 | 56.351 | 11.71 | 1.92 [1.32, 4,574.56] / 4,616.07 | pageable 1, launch 1, sync 3, info 6 |
| Exit holding cudaHostRegister memory | 0 | 140.85 [139.28, 142.51] / 142.55 | 5/5 | 0.702 | 598.32 | 48.27 [24.76, 50.97] / 52.69 | info 7 |
| Exit holding cudaHostRegister memory | 1 | 292.30 [290.10, 293.77] / 296.81 | 5/5 | 1.462 | 246.23 | 163.02 [161.18, 164.42] / 164.79 | info 6 |
| Exit holding cudaHostRegister memory | 8 | 1,209.41 [1,208.28, 1,213.01] / 1,218.08 | 5/5 | 6.044 | 89.35 | 837.99 [1.26, 845.47] / 847.16 | info 9 |
| Exit holding cudaHostRegister memory | 48 | 6,223.86 [6,214.37, 6,223.91] / 6,230.47 | 5/5 | 31.104 | 11.57 | 4,610.16 [4,602.03, 4,614.33] / 4,623.74 | info 6 |
| Exit holding cudaMalloc memory | 48 | 164.98 [162.26, 167.49] / 167.86 | 5/5 | 0.824 | 582.84 | 75.27 [1.06, 79.28] / 81.03 | info 8 |
| NVML and job metadata | – | 345.53 [344.48, 346.53] / 349.46 | 10/10 | 3.460 | 2601.30 | 14.45 [14.02, 15.05] / 17.95 | info 150 |
| Query script exit | – | 19.31 [18.76, 19.53] / 19.75 | 0/5 | 0.095 | 0.00 | – | – |
| Release host pages | 0 | skipped | 0/5 | <0.001 | 0.00 | – | – |
| Release host pages | 1 | 82.98 [82.74, 82.99] / 83.41 | 0/5 | 0.415 | 0.00 | – | – |
| Release host pages | 8 | 601.09 [597.62, 603.84] / 605.69 | 0/5 | 3.003 | 0.00 | – | – |
| Release host pages | 48 | 3,332.42 [3,329.78, 3,337.83] / 3,395.24 | 2/5 | 16.722 | 14.35 | 1.32 [1.31, 1.33] / 1.35 | pinned 1, launch 1, sync 2 |
| cudaDeviceReset | – | 97.92 [96.50, 99.11] / 99.58 | 5/5 | 0.488 | 738.11 | 7.70 [6.90, 9.79] / 10.81 | info 6 |
| cudaFree | 48 | 25.11 [24.56, 28.05] / 28.06 | 5/5 | 0.130 | 2309.48 | 23.48 [21.75, 24.68] / 25.30 | info 5 |
| cudaFreeHost | 0 | skipped | 0/5 | <0.001 | 0.00 | – | – |
| cudaFreeHost | 1 | 205.18 [202.62, 210.92] / 211.20 | 0/5 | 1.032 | 0.00 | – | – |
| cudaFreeHost | 8 | 1,599.26 [1,593.06, 1,602.48] / 1,626.37 | 1/5 | 8.014 | 7.49 | 1.33 [1.33, 1.33] / 1.33 | pinned 1 |
| cudaFreeHost | 48 | 9,483.42 [9,475.00, 9,490.96] / 9,511.34 | 5/5 | 47.428 | 7.59 | 1.34 [1.32, 1.79] / 1.95 | pageable 1, launch 1, sync 4 |
| cudaHostAlloc | 0 | skipped | 0/10 | <0.001 | 0.00 | – | – |
| cudaHostAlloc | 1 | 585.97 [565.63, 594.48] / 618.36 | 2/10 | 5.824 | 20.61 | 1.40 [1.34, 1.47] / 1.53 | info 2 |
| cudaHostAlloc | 8 | 4,225.50 [4,152.71, 4,260.88] / 4,316.85 | 10/10 | 42.122 | 19.94 | 10.17 [3.88, 10.88] / 11.63 | pageable 2, sync 2, info 10 |
| cudaHostAlloc | 48 | 24,453.05 [24,415.22, 24,495.11] / 24,640.19 | 10/10 | 244.721 | 7.85 | 1.36 [1.32, 67.22] / 68.72 | host 1, pinned 1, pageable 3, launch 3, d2h 1, sync 11, info 12 |
| cudaHostRegister | 0 | skipped | 0/10 | <0.001 | 0.00 | – | – |
| cudaHostRegister | 1 | 105.87 [99.17, 108.32] / 110.25 | 2/10 | 1.039 | 115.53 | 1.37 [1.26, 1.47] / 1.58 | info 2 |
| cudaHostRegister | 8 | 719.92 [716.84, 728.09] / 737.42 | 10/10 | 7.230 | 91.29 | 10.06 [9.31, 10.90] / 11.43 | sync 1, info 10 |
| cudaHostRegister | 48 | 3,794.44 [3,785.14, 3,808.59] / 13,751.98 | 10/10 | 47.898 | 23.80 | 66.72 [1.33, 68.22] / 70.70 | pageable 1, launch 1, sync 6, info 11 |
| cudaHostUnregister | 0 | skipped | 0/5 | <0.001 | 0.00 | – | – |
| cudaHostUnregister | 1 | 22.87 [22.83, 22.93] / 23.44 | 0/5 | 0.115 | 0.00 | – | – |
| cudaHostUnregister | 8 | 153.70 [153.16, 153.99] / 155.86 | 0/5 | 0.770 | 0.00 | – | – |
| cudaHostUnregister | 48 | 885.15 [881.34, 886.03] / 887.97 | 0/5 | 4.420 | 0.00 | – | – |
| cudaMalloc | 48 | 6.39 [6.32, 6.43] / 8.20 | 7/10 | 0.065 | 6414.46 | 1.65 [1.36, 2.70] / 3.28 | info 7 |
| job.sh checks | – | 1,046.69 [1,041.46, 1,056.31] / 1,060.62 | 10/10 | 10.450 | 2618.13 | 14.31 [13.76, 14.72] / 18.08 | pinned 1, sync 1, info 454 |
| nvidia-smi UUID | – | 323.44 [323.23, 324.24] / 325.31 | 5/5 | 1.619 | 2778.89 | 14.23 [11.29, 14.75] / 18.03 | info 75 |
| nvidia-smi memory | – | 341.42 [323.74, 344.25] / 344.63 | 5/5 | 1.676 | 2684.82 | 14.35 [14.01, 14.78] / 17.22 | info 75 |
| nvidia-smi processes | – | 344.96 [343.74, 345.40] / 345.71 | 5/5 | 1.723 | 2646.37 | 14.35 [14.07, 14.81] / 17.72 | info 76 |
| nvidia-smi summary | – | 870.65 [869.86, 871.49] / 872.80 | 5/5 | 4.353 | 1240.52 | 14.35 [13.55, 14.78] / 16.75 | info 90 |
| vLLM exit | – | 780.06 [777.28, 787.26] / 800.02 | 5/5 | 3.921 | 168.32 | 7.95 [6.04, 136.38] / 137.35 | info 11 |
| vLLM startup | – | 30,829.29 [30,752.88, 30,833.48] / 31,188.10 | 5/5 | 154.311 | 263.62 | 14.11 [13.26, 14.92] / 581.14 | host 1, pinned 2, launch 2, d2h 1, sync 8, info 664 |

Events with a victim call over 10 ms. Times include zeros for unaffected events.

| Event | GiB | Hits >10 ms | Calls >10 ms | Calls >1 ms/event | Longest ms | Sum >1 ms |
|---|---|---|---|---|---|---|
| CUDA context creation | – | 95/95 | info 328 | 20.00 [19.00, 21.00] / 27.00 | 535.83 [534.43, 570.73] / 580.60 | 654.41 [647.77, 740.25] / 783.88 |
| Exit after freeing cudaHostAlloc memory | 0 | 5/5 | info 5 | 1.00 [1.00, 2.00] / 2.00 | 51.47 [51.22, 51.90] / 53.27 | 51.47 [51.22, 52.93] / 54.41 |
| Exit after freeing cudaHostAlloc memory | 1 | 5/5 | info 5 | 1.00 [1.00, 2.00] / 2.00 | 50.65 [50.19, 53.00] / 54.63 | 51.72 [50.19, 53.00] / 55.68 |
| Exit after freeing cudaHostAlloc memory | 8 | 5/5 | info 5 | 1.00 [1.00, 1.00] / 2.00 | 53.04 [52.60, 53.49] / 54.83 | 53.49 [52.60, 54.14] / 54.83 |
| Exit after freeing cudaHostAlloc memory | 48 | 5/5 | info 5 | 1.00 [1.00, 1.00] / 2.00 | 52.69 [51.79, 53.31] / 53.82 | 53.31 [51.79, 53.71] / 53.82 |
| Exit after freeing cudaHostRegister memory | 0 | 5/5 | info 5 | 1.00 [1.00, 1.00] / 1.00 | 51.19 [50.73, 52.18] / 53.37 | 51.19 [50.73, 52.18] / 53.37 |
| Exit after freeing cudaHostRegister memory | 1 | 5/5 | info 5 | 1.00 [1.00, 1.00] / 2.00 | 51.99 [51.37, 52.70] / 57.62 | 51.99 [51.37, 52.70] / 57.62 |
| Exit after freeing cudaHostRegister memory | 8 | 5/5 | info 5 | 1.00 [1.00, 1.00] / 2.00 | 53.59 [53.10, 54.65] / 54.72 | 53.59 [53.10, 54.65] / 54.72 |
| Exit after freeing cudaHostRegister memory | 48 | 5/5 | info 5 | 2.00 [1.00, 2.00] / 2.00 | 52.24 [51.98, 53.60] / 54.98 | 53.25 [53.00, 53.60] / 54.98 |
| Exit after freeing cudaMalloc memory | 48 | 5/5 | info 10 | 2.00 [2.00, 2.00] / 3.00 | 52.17 [51.18, 53.66] / 54.02 | 84.76 [84.29, 89.11] / 89.34 |
| Exit holding cudaHostAlloc memory | 0 | 5/5 | info 5 | 1.00 [1.00, 1.00] / 2.00 | 53.23 [53.21, 54.99] / 56.58 | 54.21 [53.23, 54.99] / 56.58 |
| Exit holding cudaHostAlloc memory | 1 | 5/5 | info 5 | 1.00 [1.00, 1.00] / 2.00 | 159.26 [156.34, 162.33] / 170.60 | 159.26 [156.34, 162.33] / 170.60 |
| Exit holding cudaHostAlloc memory | 8 | 5/5 | info 5 | 1.00 [1.00, 1.00] / 2.00 | 826.06 [825.26, 835.52] / 849.71 | 826.06 [825.26, 835.52] / 849.71 |
| Exit holding cudaHostAlloc memory | 48 | 5/5 | info 5 | 2.00 [2.00, 2.00] / 3.00 | 4,578.46 [4,570.56, 4,584.27] / 4,616.03 | 4,578.46 [4,573.14, 4,586.18] / 4,617.32 |
| Exit holding cudaHostRegister memory | 0 | 5/5 | info 5 | 1.00 [1.00, 1.00] / 2.00 | 49.35 [48.23, 52.50] / 52.65 | 49.35 [48.23, 52.50] / 54.21 |
| Exit holding cudaHostRegister memory | 1 | 5/5 | info 5 | 1.00 [1.00, 1.00] / 1.00 | 163.27 [162.67, 164.74] / 164.74 | 163.27 [162.67, 164.74] / 164.74 |
| Exit holding cudaHostRegister memory | 8 | 5/5 | info 5 | 2.00 [1.00, 2.00] / 2.00 | 845.42 [843.81, 845.44] / 847.12 | 845.42 [844.84, 846.65] / 847.12 |
| Exit holding cudaHostRegister memory | 48 | 5/5 | info 5 | 1.00 [1.00, 1.00] / 2.00 | 4,612.44 [4,607.78, 4,614.90] / 4,623.69 | 4,613.45 [4,607.78, 4,614.90] / 4,623.69 |
| Exit holding cudaMalloc memory | 48 | 5/5 | info 5 | 1.00 [1.00, 1.00] / 2.00 | 78.84 [78.34, 80.42] / 80.99 | 78.84 [78.34, 80.42] / 80.99 |
| NVML and job metadata | – | 10/10 | info 150 | 15.00 [15.00, 15.00] / 15.00 | 16.60 [16.28, 17.15] / 17.91 | 218.76 [217.00, 220.38] / 221.78 |
| cudaDeviceReset | – | 2/5 | info 2 | 1.00 [1.00, 1.00] / 1.00 | 8.38 [6.92, 10.20] / 10.76 | 8.38 [6.92, 10.20] / 10.76 |
| cudaFree | 48 | 5/5 | info 5 | 1.00 [1.00, 1.00] / 1.00 | 23.44 [21.70, 24.63] / 25.26 | 23.44 [21.70, 24.63] / 25.26 |
| cudaHostAlloc | 8 | 8/10 | info 8 | 1.00 [1.00, 2.00] / 2.00 | 10.61 [10.08, 10.91] / 11.59 | 11.24 [10.90, 11.60] / 12.46 |
| cudaHostAlloc | 48 | 10/10 | info 10 | 3.00 [2.25, 3.75] / 5.00 | 67.87 [67.38, 68.38] / 68.67 | 70.82 [69.82, 72.13] / 72.91 |
| cudaHostRegister | 8 | 6/10 | info 6 | 1.00 [1.00, 1.00] / 2.00 | 10.18 [9.62, 10.94] / 11.39 | 10.18 [9.62, 10.94] / 13.30 |
| cudaHostRegister | 48 | 10/10 | info 10 | 2.00 [1.25, 2.00] / 3.00 | 68.18 [67.32, 68.36] / 70.65 | 69.51 [68.35, 70.38] / 71.95 |
| job.sh checks | – | 10/10 | info 434 | 45.00 [45.00, 45.75] / 46.00 | 17.33 [17.03, 17.72] / 18.03 | 640.62 [630.33, 649.50] / 655.99 |
| nvidia-smi UUID | – | 5/5 | info 65 | 15.00 [15.00, 15.00] / 15.00 | 17.42 [16.11, 17.93] / 17.98 | 200.65 [199.89, 200.71] / 201.76 |
| nvidia-smi memory | – | 5/5 | info 71 | 15.00 [15.00, 15.00] / 15.00 | 16.61 [16.26, 16.64] / 17.17 | 216.48 [200.68, 217.20] / 217.31 |
| nvidia-smi processes | – | 5/5 | info 75 | 15.00 [15.00, 15.00] / 15.00 | 16.65 [16.50, 17.29] / 17.67 | 219.06 [217.80, 219.63] / 220.29 |
| nvidia-smi summary | – | 5/5 | info 75 | 18.00 [17.00, 18.00] / 18.00 | 16.47 [16.13, 16.65] / 16.70 | 222.22 [221.69, 222.32] / 225.14 |
| vLLM exit | – | 5/5 | info 5 | 2.00 [2.00, 2.00] / 2.00 | 137.05 [135.61, 137.22] / 137.30 | 142.29 [142.06, 142.87] / 143.48 |
| vLLM startup | – | 5/5 | info 539 | 134.00 [133.00, 135.00] / 136.00 | 576.75 [576.74, 576.96] / 581.09 | 2,292.93 [2,276.34, 2,293.51] / 2,325.22 |

At 10 of 10 held 48 GiB host exits, a call lasted over 1 s (info 10). The longest calls ended 0.115 to 0.321 ms before the parent observed process exit. Their iterations used 0.220–0.250 ms of victim thread CPU time.

Longest observed slow iterations by elapsed time.

| Onset UTC | Event | Victim call | Iteration ms | Call ms | CPU ms | From start ms | Past end ms |
|---|---|---|---|---|---|---|---|
| 2026-12-16T19:04:45.739Z | Exit holding cudaHostRegister memory (48 GiB) | info | 4,623.735 | 4,623.688 | 0.228 | 1,606.469 | -0.310 |
| 2026-12-16T19:03:23.737Z | Exit holding cudaHostAlloc memory (48 GiB) | info | 4,616.074 | 4,616.027 | 0.221 | 6,708.346 | -0.166 |
| 2026-12-16T19:09:12.519Z | Exit holding cudaHostRegister memory (48 GiB) | info | 4,614.951 | 4,614.905 | 0.232 | 1,608.887 | -0.115 |
| 2026-12-16T18:57:16.548Z | Exit holding cudaHostRegister memory (48 GiB) | info | 4,612.484 | 4,612.436 | 0.235 | 1,611.125 | -0.299 |
| 2026-12-16T19:01:21.595Z | Exit holding cudaHostRegister memory (48 GiB) | info | 4,607.831 | 4,607.783 | 0.250 | 1,606.268 | -0.316 |

## Pinned-pointer checks and uncached allocations

| Onset | Seconds | Slow | Slow/min | >10 ms | >100 ms | >1 s | Victim iteration ms | Longest call (count) |
|---|---|---|---|---|---|---|---|---|
| Between events | 44.908 | 9 | 12.02 | 0 | 0 | 0 | 7.32 [5.94, 7.74] / 8.14 | host 1, allocate 3, delete 2, pageable 2, sync 1 |
| During events | 376.074 | 1,320 | 210.60 | 190 | 73 | 5 | 2.27 [1.59, 3.65] / 4,578.88 | allocate 733, delete 578, pinned 1, pageable 1, launch 1, sync 6 |
| Overall | 420.982 | 1,329 | 189.41 | 190 | 73 | 5 | 2.29 [1.59, 3.68] / 4,578.88 | host 1, allocate 736, delete 580, pinned 1, pageable 3, launch 1, sync 7 |

| Victim call | >1 ms | >10 ms | >100 ms | >1 s | Call ms when >1 ms |
|---|---|---|---|---|---|
| host | 1 | 0 | 0 | 0 | 6.47 [6.47, 6.47] / 6.47 |
| is_pinned | 0 | 0 | 0 | 0 | – |
| allocate | 713 | 100 | 46 | 5 | 2.52 [1.64, 3.46] / 4,578.60 |
| delete | 558 | 90 | 26 | 0 | 2.19 [1.49, 3.73] / 922.60 |
| pinned | 1 | 0 | 0 | 0 | 1.28 [1.28, 1.28] / 1.28 |
| pageable | 3 | 0 | 0 | 0 | 1.27 [1.27, 3.54] / 5.81 |
| launch | 1 | 0 | 0 | 0 | 1.23 [1.23, 1.23] / 1.23 |
| sync | 7 | 0 | 0 | 0 | 1.32 [1.31, 1.32] / 2.49 |

| Aggressor event | GiB | Event ms | Hits | Exposure s | Slow/min | Victim iteration ms | Longest call (count) |
|---|---|---|---|---|---|---|---|
| Between events | – | 514.71 [500.73, 578.12] / 1,573.67 | 8/81 | 44.908 | 12.02 | 7.32 [5.94, 7.74] / 8.14 | host 1, allocate 3, delete 2, pageable 2, sync 1 |
| CUDA context creation | – | 921.99 [916.73, 1,015.85] / 1,050.75 | 20/20 | 19.144 | 2927.22 | 2.01 [1.57, 3.01] / 585.17 | allocate 547, delete 387 |
| Exit after freeing cudaHostAlloc memory | 0 | 147.02 [146.01, 148.17] / 149.08 | 5/5 | 0.732 | 3851.02 | 3.22 [2.80, 8.30] / 55.48 | allocate 25, delete 22 |
| Exit after freeing cudaHostAlloc memory | 48 | 141.07 [140.78, 143.90] / 143.94 | 5/5 | 0.707 | 4325.56 | 3.23 [2.79, 4.03] / 56.14 | allocate 24, delete 27 |
| Exit holding cudaHostAlloc memory | 0 | 139.98 [139.62, 140.03] / 140.50 | 5/5 | 0.693 | 4242.01 | 3.22 [2.70, 8.09] / 55.22 | allocate 26, delete 23 |
| Exit holding cudaHostAlloc memory | 48 | 11,253.42 [11,239.37, 11,254.20] / 11,258.95 | 5/5 | 56.217 | 56.57 | 3.17 [2.71, 4.15] / 4,578.88 | allocate 27, delete 24, sync 2 |
| NVML and job metadata | – | 345.98 [345.95, 348.07] / 348.25 | 5/5 | 1.734 | 1038.26 | 37.84 [1.26, 87.96] / 106.90 | allocate 17, delete 13 |
| cudaFreeHost | 0 | skipped | 0/5 | <0.001 | 0.00 | – | – |
| cudaFreeHost | 48 | 9,482.72 [9,474.07, 9,484.35] / 9,506.47 | 5/5 | 47.392 | 7.60 | 902.84 [892.06, 915.62] / 922.91 | allocate 3, delete 2, sync 1 |
| cudaHostAlloc | 0 | skipped | 0/10 | <0.001 | 0.00 | – | – |
| cudaHostAlloc | 48 | 24,418.16 [24,382.31, 24,440.99] / 24,502.90 | 10/10 | 244.189 | 7.62 | 68.63 [1.39, 521.71] / 563.61 | allocate 12, delete 13, pinned 1, pageable 1, launch 1, sync 3 |
| job.sh checks | – | 1,054.37 [1,043.52, 1,062.76] / 1,063.36 | 5/5 | 5.265 | 1356.14 | 2.17 [1.23, 71.69] / 106.71 | allocate 52, delete 67 |

Events with a victim call over 10 ms. Times include zeros for unaffected events.

| Event | GiB | Hits >10 ms | Calls >10 ms | Calls >1 ms/event | Longest ms | Sum >1 ms |
|---|---|---|---|---|---|---|
| CUDA context creation | – | 20/20 | allocate 36, delete 26 | 45.00 [44.00, 47.00] / 49.00 | 542.98 [541.66, 554.59] / 584.85 | 764.27 [753.81, 851.26] / 893.11 |
| Exit after freeing cudaHostAlloc memory | 0 | 5/5 | allocate 5, delete 5 | 9.00 [9.00, 10.00] / 10.00 | 53.41 [51.82, 53.59] / 55.31 | 100.25 [100.21, 100.67] / 102.21 |
| Exit after freeing cudaHostAlloc memory | 48 | 5/5 | allocate 4, delete 6 | 10.00 [10.00, 10.00] / 11.00 | 54.56 [54.48, 54.56] / 55.96 | 99.60 [96.56, 99.92] / 101.56 |
| Exit holding cudaHostAlloc memory | 0 | 5/5 | allocate 5, delete 5 | 10.00 [9.00, 10.00] / 11.00 | 53.81 [53.16, 54.38] / 55.04 | 100.31 [99.98, 100.53] / 101.78 |
| Exit holding cudaHostAlloc memory | 48 | 5/5 | allocate 5, delete 5 | 10.00 [10.00, 11.00] / 11.00 | 4,571.80 [4,563.90, 4,572.22] / 4,578.60 | 4,615.03 [4,610.23, 4,616.24] / 4,621.67 |
| NVML and job metadata | – | 5/5 | allocate 10, delete 5 | 6.00 [5.00, 6.00] / 6.00 | 104.83 [104.66, 106.49] / 106.69 | 267.81 [266.79, 267.95] / 272.50 |
| cudaFreeHost | 48 | 5/5 | allocate 3, delete 2 | 1.00 [1.00, 1.00] / 2.00 | 912.74 [892.40, 916.27] / 922.60 | 912.74 [893.72, 916.27] / 922.60 |
| cudaHostAlloc | 48 | 10/10 | allocate 9, delete 11 | 2.00 [2.00, 3.75] / 6.00 | 530.72 [527.49, 543.16] / 563.31 | 603.02 [595.82, 611.98] / 632.05 |
| job.sh checks | – | 5/5 | allocate 23, delete 25 | 21.00 [20.00, 22.00] / 24.00 | 105.20 [104.89, 105.55] / 106.41 | 800.91 [791.73, 805.03] / 809.43 |

At 5 of 5 held 48 GiB host exits, a call lasted over 1 s (allocate 5). The longest calls ended 0.007 to 0.183 ms after the parent observed process exit. Their iterations used 1.086–18.830 ms of victim thread CPU time.

Longest observed slow iterations by elapsed time.

| Onset UTC | Event | Victim call | Iteration ms | Call ms | CPU ms | From start ms | Past end ms |
|---|---|---|---|---|---|---|---|
| 2026-12-16T19:25:18.360Z | Exit holding cudaHostAlloc memory (48 GiB) | allocate | 4,578.880 | 4,578.601 | 8.994 | 6,675.726 | 0.132 |
| 2026-12-16T19:23:56.914Z | Exit holding cudaHostAlloc memory (48 GiB) | allocate | 4,572.500 | 4,572.217 | 1.086 | 6,681.384 | 0.183 |
| 2026-12-16T19:22:32.716Z | Exit holding cudaHostAlloc memory (48 GiB) | allocate | 4,572.075 | 4,571.795 | 1.172 | 6,687.161 | 0.007 |
| 2026-12-16T19:19:01.937Z | Exit holding cudaHostAlloc memory (48 GiB) | allocate | 4,564.196 | 4,563.901 | 18.830 | 6,647.673 | 0.079 |
| 2026-12-16T19:20:28.774Z | Exit holding cudaHostAlloc memory (48 GiB) | allocate | 4,561.580 | 4,561.368 | 17.709 | 6,678.045 | 0.046 |

</details>

## Running it

Reserve a window with no other timed work on the node. Set `GPU_A` to the victim index, `GPU_C` to the aggressor
index, `POE_SCRATCH` to the shared lock and scratch root, and `POE_MODEL_CACHE` to the cached model hub.
Use the environment in the tables. Run from `accounting_protocol/`. Each output directory must be new.

```bash
export GPU_A GPU_C POE_SCRATCH POE_MODEL_CACHE
set -e
export HF_HOME="$(dirname "$POE_MODEL_CACHE")"
base="$POE_SCRATCH/interference"
python interference_lab/run.py "$base/grid" --seed 19507 --rounds 5 --gap 0.5
python interference_lab/run.py "$base/commit-calls" --seed 20321 --rounds 5 --gap 0.5 --commit-calls
python interference_lab/run.py "$base/remaining" --seed 982 --rounds 5 --gap 0.5 --remaining
python interference_lab/run.py "$base/allocations" --seed 8821 --rounds 5 --gap 0.5 --allocations
python interference_lab/tables.py "$base/grid"
python interference_lab/tables.py "$base/grid" --trace
python interference_lab/tables.py
python interference_lab/test_lab.py
```

With no arguments, the table script uses the published rows. Passing a run directory reports that run
alone, including any trials later excluded from a pooled result. `--trace` prints every raw slow iteration.

The published grid also has a separately recorded repeat,
`python interference_lab/run.py "$base/tail" --seed 998 --rounds 1 --gap 0.5 --repeat-tail`.
It covers the specific trials identified by this run's later preflight. A new complete grid does not need
that correction unless it encounters the same overlap.

The driver lists GPU processes once and refuses a busy node. It checks the other live locks between phases.
These checks cannot reserve the node against unrelated launchers. Wait if busy. A job failure stops the run.
After a GPU fault or hang, stop and report it.

## Files

- `run.py` starts the launcher jobs, timestamps their checks and monitors the workers.
- `protocol.py` defines the shuffled blocks, clocks, other-job checks and job metadata.
- `victim.py` runs the torch loop and times its calls.
- `aggressor.py` runs the timed events and waits for each worker's exit.
- `tables.py` checks the schedule and source hashes, joins the logs and prints the tables.
- `test_lab.py` checks the trial plan, release modes and time join on CPU.
- [Results](../results/interference_lab) contain `run.json` (plan, launch times, job IDs, versions, commands
  and hashes), `aggressor.jsonl` (event intervals) and `victim.json` (loop totals and every slow iteration).
  `overlap.json` is a separate manual observation recorded after the grid.

## Differences from the measured code

The measured drivers and victims are preserved in local Git history. Use `6448e68` for `grid`,
`185db73` for `tail`, `7a39dd6` for `commit-calls`, `211fc84` for `remaining` and `ac20d46`
for `allocations`. Each revision matches the corresponding recorded source digests. Later versions added
the subset selection and extra probes described above. The table script and CPU checks evolved during
analysis. The demo and its specification were unchanged.

A later preflight refused to launch because it found another process. Its approximate start may overlap
the end of the grid. We preserved those rows, excluded the affected trials from the pooled result and
repeated them after the node cleared. `tables.py` prints the cutoff and replacement details.
The vLLM workers exited normally with a warning that their process group had no explicit shutdown.
There were no GPU faults or hangs.
