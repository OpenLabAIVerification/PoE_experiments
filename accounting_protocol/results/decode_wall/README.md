# Decode overhead from online accounting on Qwen3-32B FP8

**Online accounting added 2.47 seconds in the pair without extra internal timers.** Building
the write plan and submitting records accounted for 54% of the time spent in code unique to the live worker.
Most of the extra time arose on ordinary decode steps.

We compared the `schedule` and `live` modes of the [V3 serving benchmark](../../README.md).
The control already pays for interruptibility and synchronous scheduling.
Both use the same synchronous runner and interruptible model kernels. Each run generated 33,854 tokens
in 1,958 steps on a single 400 W H100 NVL. All eight runs matched the original live input and output digests,
active batch histogram and transfer volume. Each live trial used placement checks and a 2 Hz witness, and passed
the public log and commitment checks. The timer excludes engine startup and warmup. These runs
used a prepared KV bank with placeholder producer references. They include KV transfer and exclude
prefill inference, saving individual step archives and offline inference replay.

[PR #16](https://github.com/OpenLabAIVerification/PoE_experiments/pull/16) reported a 2.859 s
difference between medians. The new runs measure the same change with extra timing detail.
The original runs lack the event records needed to divide those exact 2.859 s among operations.

## Main findings

The detailed timing showed 1.07 s for preparing the write plans and 0.84 s for submitting records.
Both activities include required work, so the timings identify where to look for savings.

- The pair with no internal instrumentation took 2.47 s longer with accounting. The lightly observed
steps of the complementary runs reconstruct a 2.69 s gap over one pass. Ordinary decode steps
without imports or resets accounted for 2.15 s of that gap (80%).
Among those ordinary steps, 1,755 had no overlap with the responder from local nonce receipt through reply submission,
including the time between engine calls. Those steps alone added 1.73 s (64% of the gap)
with a median increase of 0.91 ms per step. This comparison is descriptive and includes normal run-to-run variation.
- On the fully timed run and the complementary timed steps, the mean time spent in live-only regions was
3.55 s. The same vLLM and engine operations took 0.61 s less overall. Reading timing events added another
0.11 s to the difference, giving 3.05 s in all. Other timing overhead is inside the regions where we inserted the markers.
The worker's existing counters measured 1.26 s of preparation with light observation
and 1.31 s with full timing.
- The GPU forward interval was 0.74 s shorter on average across the detailed observations,
even with live challenges. KV imports took 0.40 s less and resets took an additional 0.40 s. These intervals help explain the shared time above. The experiment does not isolate a cause for the change in forward speed.
- The next throughput test should focus on CPU work per request and small transfers. The
[measured worker](https://github.com/OpenLabAIVerification/PoE_experiments/blob/06fef6a/accounting_protocol/live/publication_v3.py#L175-L182)
submitted eight metadata copies even for a single new token. Checking free memory after each commitment took 0.20 s per run.
The measurement leaves the protocol, validation and coverage settings intact.

### Detail within the largest recurring costs

| Region | Full pair, seconds | Complementary timed steps, seconds |
|---|---:|---:|
| Per-request local positions, previous token checks and prefix updates | 0.417 | 0.418 |
| Import references and positions | 0.128 | 0.128 |
| Hash the announced slot lists | 0.029 | 0.029 |
| Other placement and write-plan construction | 0.493 | 0.499 |
| Prepare record calls and upload metadata | 0.338 | 0.344 |
| Submit hidden-state hashes, placement copies and reset metadata | 0.247 | 0.249 |
| Submit KV record calls | 0.126 | 0.130 |
| Submit result copies and commit gate | 0.117 | 0.124 |

These are intervals on the host. GPU execution can continue after a submission returns.
For comparison, the CUDA stream interval for KV records was 0.326 s, and the ledger root interval was 0.248 s. Both include gaps between operations.

## Serving time in seconds

| Observation | First mode | Schedule only | Live | Live minus schedule | Challenges | GPU challenge time |
| --- | --- | --- | --- | --- | --- | --- |
| PR #16 medians | Mixed | 74.448 [74.394–75.297] | 77.307 [77.121–77.719] | 2.859 | — | — |
| No extra internal timing | Schedule | 75.392 | 77.861 | 2.469 | 146 | 0.254 |
| All steps timed | Live | 75.623 | 78.727 | 3.104 | 156 | 0.272 |
| Half A timed | Schedule | 75.505 | 78.587 | 3.083 | 161 | 0.281 |
| Half B timed | Live | 75.917 | 78.518 | 2.601 | 142 | 0.248 |

The clock starts after warmup and ends after the serving queue drains and the device synchronizes.
In A we selected one step at random from each adjacent pair for detailed timing.
In B we timed the other step in each pair. Both workers use the same selection. Each actual step is measured
twice per worker overall, once in the full pair and once across A and B combined. All comparisons
below use the actual observed step order. The A and B combination reconstructs one pass over the workload.

## Steps and their contribution

| Step type | Count | Full pair extra s | Combined A and B timed steps extra s | Combined A and B lightly observed steps extra s |
| --- | --- | --- | --- | --- |
| Import KV | 32 | 0.096 | 0.096 | 0.082 |
| Reset without import | 26 | 0.467 | 0.470 | 0.458 |
| Ordinary decode | 1900 | 2.541 | 2.430 | 2.148 |
| All steps | 1958 | 3.104 | 2.996 | 2.688 |

Each step includes admission and result handling since the previous step. The final step includes the trailing queue drain.
Ordinary steps have no KV imports or resets. All three groups can receive challenges.

## Wall time by operation

Each nanosecond goes to the active host region, including any wait for the GPU. A GPU operation queued by an earlier call
can finish during a later region. The figures below do not add asynchronous GPU time again. The first three numeric columns
average the two observations per step. The last two show the changes in those observations individually.

| Where the worker spent time | Schedule s | Live s | Change s | Full pair change s | Combined A and B change s |
| --- | --- | --- | --- | --- | --- |
| Build placement, write plan and announcement digest | 0.000 | 1.071 | +1.071 | +1.068 | +1.074 |
| Pack metadata into pinned buffers | 0.000 | 0.056 | +0.056 | +0.056 | +0.056 |
| Send announcement and submit resets | 0.000 | 0.191 | +0.191 | +0.190 | +0.192 |
| vLLM execution through logits, including waits | 73.721 | 72.999 | -0.722 | -0.689 | -0.754 |
| Submit record hashes and copies | 0.000 | 0.837 | +0.837 | +0.828 | +0.847 |
| vLLM token sampling, including waits | 0.618 | 0.602 | -0.017 | -0.008 | -0.025 |
| Collect outputs and check GPU placement | 0.000 | 0.117 | +0.117 | +0.116 | +0.117 |
| Build row, import and output commitments | 0.000 | 0.411 | +0.411 | +0.406 | +0.416 |
| Update ledger, compute root and wait for result | 0.000 | 0.434 | +0.434 | +0.433 | +0.436 |
| Chain, archive and update feedback state | 0.000 | 0.096 | +0.096 | +0.095 | +0.097 |
| Send step commitment to witness | 0.000 | 0.064 | +0.064 | +0.064 | +0.063 |
| Read free memory and collect step statistics | 0.000 | 0.277 | +0.277 | +0.275 | +0.278 |
| Engine, request loop and other work | 1.311 | 1.438 | +0.128 | +0.160 | +0.096 |
| Read earlier timing events | 0.082 | 0.190 | +0.108 | +0.111 | +0.105 |
| Total | 75.731 | 78.781 | 3.050 | 3.104 | 2.996 |

Regions present only in the live worker occupied 3.553 s on average. This gross cost includes submission and
synchronization. The vLLM execution row includes time for previously submitted work to finish, including transfers,
resets and responses. Record preparation includes transfers of headers and results, placement diagnostics, launch
of KV and hidden-state hashes, and the final pause check. Saving records to disk is disabled.
[All host intervals](host.csv) include the finer breakdown and the time charged to the main thread.
Thread CPU time can include polling inside CUDA runtime calls.

## What happened on the GPU

| GPU stream interval | Schedule s | Live s | Change s | Full pair change s | Combined A and B change s |
| --- | --- | --- | --- | --- | --- |
| Transformer forward | 68.116 | 67.380 | -0.736 | -0.751 | -0.720 |
| Forward end through return from logits | 1.200 | 1.218 | +0.018 | +0.031 | +0.006 |
| Incoming KV | 1.558 | 1.154 | -0.405 | -0.404 | -0.405 |
| Reset interval | 0.000 | 0.402 | +0.402 | +0.400 | +0.404 |
| Record preparation | 0.000 | 0.881 | +0.881 | +0.875 | +0.887 |
| • Headers and initial pause check | 0.000 | 0.261 | +0.261 | +0.258 | +0.264 |
| • Hidden digest and placement copies | 0.000 | 0.250 | +0.250 | +0.248 | +0.251 |
| • KV record calls | 0.000 | 0.326 | +0.326 | +0.325 | +0.327 |
| • Result copies and final pause check | 0.000 | 0.044 | +0.044 | +0.044 | +0.045 |
| Ledger update and readback | 0.000 | 0.370 | +0.370 | +0.369 | +0.371 |
| • Ledger root reduction within that update | 0.000 | 0.248 | +0.248 | +0.249 | +0.247 |

CUDA events measure elapsed stream spans. They include gaps between submissions and pauses inside the measured span.
They overlap the preceding wall-clock table and the indented rows are subsets. The root span includes reduction kernel
launches. KV record calls include row processing, all layers and any holds within those calls. Time executing the
challenge on its own stream is counted in the serving measurements above. It must not be added again here.

## Checking the timers

The timing code recorded event timestamps on the current stream and read them 16 timed steps later, after querying readiness.
The last 16 measurements were read after serving. Marker insertion, Python calls and elapsed-time queries have a cost.
For the following comparison, both steps of an adjacent pair must have no reset, import or overlapping challenge
in either A or B. For each adjacent pair we averaged the two timed-minus-light differences after reversing the selection
in B. This controls for which batch was timed and for a fixed offset between the two runs.

| Cost per step in µs | Adjacent pairs | Mean | Median | 10% trimmed mean | P10 | P90 |
| --- | --- | --- | --- | --- | --- | --- |
| Schedule | 686 | 141.6 | 122.1 | 145.2 | -326.8 | 577.5 |
| Live | 686 | 293.8 | 285.4 | 288.2 | -56.6 | 679.3 |
| Live minus schedule | 686 | 152.2 | 161.1 | 141.8 | -377.9 | 783.9 |

The lightly observed steps retain wrappers, outer timestamps and the unchanged worker's own counters. The four
measurements below use those pre-existing counters, exported after the worker finished. Totals reconstruct one pass
over the input using the two complementary runs. They include different challenge arrivals and device conditions.

| Built-in interval | Lightly observed steps s | Timed steps s | Difference s |
| --- | --- | --- | --- |
| Plan through announcement and reset submission | 1.259 | 1.311 | +0.052 |
| After forward through final bookkeeping, including sampling | 2.753 | 2.950 | +0.196 |
| Incoming KV on GPU | 1.151 | 1.155 | +0.004 |
| Reset on GPU | 0.400 | 0.404 | +0.004 |

The built-in pre and post intervals include normal worker activity such as token sampling. They are useful for
validating timing bias but have different boundaries from the exclusive regions above. They do not measure added time by themselves.

## Challenges and GPU clocks

In the fully timed pair, we selected ordinary steps with a response overlapping the engine call and
between 0 and 3 ms of GPU challenge time assigned by local receipt. This filter approximates a single arrival.
The two neighboring steps also had to be ordinary, with the same active batch size and no overlapping responses.
The live difference compares the middle step with its neighbors. The paired difference also subtracts the matching
difference in the schedule control. This is a scale check, since longer steps are more likely to receive a challenge.

| Local comparison in µs | Steps | Mean | Median | P10 | P90 |
| --- | --- | --- | --- | --- | --- |
| Live step | 111 | 1826.1 | 1828.7 | 1157.0 | 2510.7 |
| Live minus schedule | 111 | 1789.7 | 1782.7 | 1026.0 | 2666.6 |
| GPU forward and logits difference | 111 | 1649.8 | 1752.3 | 422.4 | 2681.9 |
| GPU challenge duration | 111 | 1742.3 | 1743.3 | 1718.7 | 1761.7 |

The existing NVML sidecar sampled the device at 20 Hz. The six runs with exact monotonic timestamps below
use all samples inside the serving window. Power and clock readings are medians. The flag columns give the fraction of samples with that flag set.
The study keeps the cap fixed, so it cannot estimate the effect of raising it.

| Run | Samples | Power W | SM MHz | HBM MHz | Power cap flag | Thermal flag | Temperature °C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| f1s | 1513 | 395.0 | 1635 | 2619 | 92.5% | 0.0% | 70 |
| f1l | 1575 | 393.7 | 1680 | 2619 | 86.7% | 0.0% | 70 |
| a1s | 1510 | 394.9 | 1635 | 2619 | 91.8% | 0.0% | 70 |
| a1l | 1572 | 393.5 | 1665 | 2619 | 87.4% | 0.0% | 70 |
| b1s | 1518 | 394.6 | 1635 | 2619 | 91.5% | 0.0% | 70 |
| b1l | 1570 | 393.6 | 1680 | 2619 | 86.9% | 0.0% | 70 |

## A closer look at the CPU work

On the CPU we reconstructed the input for `ScheduleV3.make` from every archived step of the original live repeat 1.
The check matched the write rows, request identifiers, producer references, previous output references and reset slots.
We then timed six uninstrumented and six instrumented CPU passes in alternating order with four CPU cores and four OpenMP threads.
The replay isolates the planner body. In the serving loop this code also competes with the rest of the worker.
The planner replay has a separate clock from the GPU experiment.

| Planner routine | Calls per pass | Median ms [min–max] |
| --- | --- | --- |
| Planner alone | 1958 | 464.6 [460.5–467.4] |
| Planner, with nested timers | 1958 | 483.2 [479.6–486.6] |
| Update local token prefixes | 33854 | 162.8 [162.1–165.1] |
| Build imported token references | 32 | 82.8 [81.9–83.7] |
| Hash announced slot lists | 1958 | 9.2 [9.1–9.3] |

The timers include data preparation and calling into C. They do not measure the hash operations alone.
The live worker also converts slot arrays to Python tuples, prepares transfer descriptions, checks worker placement
and stages pinned metadata outside the planner body.

## Run inventory and reproduction

Measured at [revision `06fef6a`](https://github.com/OpenLabAIVerification/PoE_experiments/commit/06fef6a1ee6217b1dad12783c1751bf6edcd939d) with vLLM
`0.28.1rc1.dev472+gd9105ea80`, PyTorch `2.13.0+cu129`, CUDA runtime `12.9`, and driver
`595.112.07`. The worker used GPU-local preferred NUMA allocation.
The full and split timing copies keep the original CUDA kernels, witness, verifier and protocol.
Only the split copy exports the existing worker counters after serving. Source hashes are the worker's own hashes.
These measurements predate [PR #19](https://github.com/OpenLabAIVerification/PoE_experiments/pull/19),
which changed the memory budget and graph settings. The results describe the earlier revision.

| Run | Job ID | Worker hash prefix | Steps timed in detail | Serving s | Generated tokens/s | Maximum step ms |
| --- | --- | --- | --- | --- | --- | --- |
| p1s | local-20261223-160910-83894 | 91a941eb9e9c | 0 | 75.392 | 449.0 | 147.24 |
| p1l | local-20261223-161218-90894 | 91a941eb9e9c | 0 | 77.861 | 434.8 | 141.91 |
| f1l | local-20261223-161614-94007 | c5773d39a776 | 1958 | 78.727 | 430.0 | 142.08 |
| f1s | local-20261223-161928-96670 | c5773d39a776 | 1958 | 75.623 | 447.7 | 146.93 |
| a1s | local-20261223-162237-99641 | 7bd88012775f | 979 | 75.505 | 448.4 | 147.87 |
| a1l | local-20261223-162545-102295 | 7bd88012775f | 979 | 78.587 | 430.8 | 142.14 |
| b1l | local-20261223-162901-104777 | 7bd88012775f | 979 | 78.518 | 431.2 | 142.00 |
| b1s | local-20261223-163222-107420 | 7bd88012775f | 979 | 75.917 | 445.9 | 147.53 |

Run the following command at the repository root with Python and NumPy to regenerate and check the tables from the published measurements.

```bash
python accounting_protocol/results/decode_wall/tables.py --check
```

- [Run summaries](runs.json) include the worker job IDs, normalized commands, code hashes, power summaries, worker counters and CPU replay times. The final letter of each run label is `s` for schedule or `l` for live.
- [Step durations](steps.csv) contain relative durations in nanoseconds and counts. `busy_engine` covers the engine call. `busy_wall` also covers time between calls. The forward and logits difference is available only for rows with `detailed=1`.
- [Host regions](host.csv) and [GPU intervals](gpu.csv) give the full and complementary observations separately. Their control and live columns average those two observations.
- [The earlier control results](../fullbank_controls.json) supply the PR #16 medians and ranges.

The command reproduces the analysis on the CPU. The measurement harness, private inference records, witness logs and device traces are outside this release.
