# Where decode waits for a CUDA graph

**Graph entry explains the large gaps encountered by the responder.** In the [4 Hz trace](../../results/commit_time/dt1.json), 16 of 18 GPU waits lasting at least 1 ms crossed a gap of at least 1 ms. Every such gap ran from an eager elementwise kernel's end to the first embedding node. The GPU wait ended 40.8–49.217 µs after entry, at the first QKV gate (804). The remaining waits reached incoming KV gates 1 and 17.

Challenge 48 took 7.709 ms. Its 5.500 ms GPU wait comprised 1.164 ms before the gap, 4.289 ms in the gap and 0.047 ms from graph entry to the wait's end. Changing QKV itself could address only part of that last interval.

## Worker stream gaps

These are CPU reductions of the existing [commitment runs](../../commit_time/README.md) on a 400 W NVIDIA H100 NVL. Each trace covered 2,811 replays of the same decode workload. Both reported zero drops. Times below measure intervals without a recorded worker kernel, copy or memset. Other activity can run concurrently.

| Run | Location | Intervals | Median µs | p99 µs | Max µs | ≥1 ms |
|---|---|---:|---:|---:|---:|---:|
| dq2 quiet | Before entry | 2,811 | 2,665.456 | 4,849.947 | 9,142.932 | 2,615 |
| dt1 4 Hz | Before entry | 2,811 | 2,670.352 | 4,839.517 | 8,300.751 | 2,617 |
| dq2 quiet | Inside replay | 5,541,120 | 0.448 | 0.960 | 2,842.802 | 2 |
| dt1 4 Hz | Inside replay | 5,541,120 | 0.448 | 0.960 | 2,523.791 | 3 |

In dt1 the median gap before entry increased from 1,642 µs for 1,089 nodes to 4,224 µs for 2,433 nodes. Graph size varies with batch. The 8.096 s total across entry gaps is comparable to the 7.756–9.131 s difference in elapsed time from the two event runs below. Some delay may also exist without profiling.

A separate pattern appears **inside** replay. All nine gaps of at least 10 µs fell within 100 activities of a multiple of 100,000 in the combined trace. These windows covered 11,097 adjacent node pairs in dq2 and 11,013 in dt1. Elsewhere the largest interior gap was 1.984 µs in dq2 and 1.920 µs in dt1. No responder activity overlapped any of the nine gaps. They occurred at different nodes around FA3, projections and gates. This alignment was found after examining the data. The traces have no buffer delivery timestamps or host launch timings to identify a cause.

## First QKV gate with and without tracing

Each row is one run at 4 Hz. Values are median / maximum in milliseconds over replies at gate 804. The [host wait](../../live/responder.py) includes responder launch and gate detection, excluding commitment wait. Witness timing runs from nonce issue to receipt of the reply.

| Run | Job | Replies at 804 | Host wait | Witness reply |
|---|---|---:|---:|---:|
| d1 events | local-20261217-120427-2858770 | 13 | 0.439 / 0.953 | 2.679 / 3.199 |
| d2 events | local-20261217-121332-2861807 | 22 | 0.584 / 1.614 | 2.824 / 3.788 |
| dt1 CUPTI | local-20261217-122844-2870955 | 16 | 3.658 / 5.546 | 5.825 / 7.709 |

The quiet trace used job local-20261217-122114-2864906. The smaller waits without tracing and the periodicity suggest a profiler contribution. Arrival times differ by run. The [synthetic graph experiment](../graph_probe/README.md) tests this interpretation with identical work and alternating CUPTI on/off.

## Reproducing the analysis

From the accounting protocol directory, print the tables and the individual outliers from the [public aggregate](../../results/interrupt_lab/graph_gaps/decode.json).

```bash
python interrupt_lab/graph_gaps/tables.py
```

With the archived commit timing directory in CT, rebuild into a fresh file.

```bash
out=$(mktemp -d)
PYTHONPATH=live:src python interrupt_lab/graph_gaps/reduce.py "$CT" "$out/decode-gaps.json"
cmp "$out/decode-gaps.json" results/interrupt_lab/graph_gaps/decode.json
```

The [reducer](reduce.py) uses the [original reader](../../commit_time/cpu/kernels.py), separates streams by the commitment gate and validates one contiguous worker graph per step. Entry precedes the first node, exit follows the last, and outside spans consecutive non-graph activities. Ordinals count all activities from zero in stable start-time order, including responder activity. Node positions count from zero within a replay. Steps start at one. The reducer checks each long wait against its original maximum uncovered interval, clipped to the wait. The comparison uses the archived reply stage arrays from all runs and the public witness timings.

## Differences from the measured code

This analysis adds a CPU reducer and tables. No worker or collector changes and no new GPU runs.
