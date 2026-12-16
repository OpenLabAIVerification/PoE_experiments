# Live KV placement study

Study specified before collecting placement trials. The initial counterexample used a snapshot of a short, lightly used cache. This test asks what can be seen with regular inference running, at high active demand, while the actual KV arena spans HBM and host memory.

## Controlled comparison

Run the [8,192-token workload](extended.md) on one NVL. Keep the 7,968-block eager profile, 64 BF16 layers, prefix support, 48 MiB pad, ordinary 128-step directories and unchanged random arrival law. Use the same fixed-size, indexed, jointly challenged image in both conditions. Use one process-local KV allocation for the 64 native views with an explicit CUDA virtual-memory backing. Only use allocations created by the experiment. Keep vLLM code and weights unchanged. Verify the views by bounds, storage, contiguity and address comparisons. The 250 selected 2 MiB page locations are dispersed over the KV allocation by the same largest-gap rule as the earlier fixture. The locations are fixed before any inference. No weights or separate pad are moved.

* In the local condition all KV pages are in HBM.
* In the host condition 500 MiB of the same KV are in pinned system memory. Infer and answer directly against this allocation. Re-query actual backing at each phase. Allocate a separate 500 MiB local buffer, initialize it, and keep it through the entire host phase. Require the device free counter to reflect the allocation. The diagnostic buffer shows usable capacity. It receives no attribution credit.

Allow one short feasibility run to test allocation, attention, the transition in both directions, and exact private replay. Exclude its data from evaluation. If unsupported, document the failure. Do not select placements, latency thresholds or a sample by observed performance.

## Schedule

Use an initial 1,024 local steps. Then use **20 paired blocks**, each two consecutive 1,024-step intervals, one per condition. Randomly permute ten local-first and ten host-first pairs using Python Random(987123). Finish on all-local memory. The allocation changes only between intervals, immediately after a settled step and after all due queries have finished. The next interval includes the transition delay and all subsequent scheduled probes through its last step. All replies for a cut use one fixed placement. Pending timer arrivals are included, even if a transition makes them late. A change of placement must preserve all bytes and release superseded backing. The separate private validation run uses ordinary all-local vLLM with the same authorized inputs, original commitments, all ordered updates and every recorded nonce. No duplicate copy of the active arena is consulted to produce the timed replies.

## Measurements and interpretation

Calibrate the same nearest-rank p99 clocks on the first 1,800 seconds of the **original long-context trace** before starting the placement trial. Record a digest for the calibration. Score each new reply by the recipe it actually used, with strict greater-than for a miss. Report all local and host results, including the number of bulk receipts. Include direct empirical distributions and their overlap, differences within paired blocks, and 95% resampling intervals stratified by order. Report the overhead of the physical transitions separately as well as included. Treatment is assigned by the step that actually answered, not by scheduled time. The primary timed outcome is the interval from witness nonce issuance to digest receipt. The wait from scheduled arrival to issuance, total elapsed time and generation rate are separate outcomes. Observe both directions of any differences.

Measure the active share in either condition, splitting the moved subset into active, stale and unwritten bytes using the recorded slot history. The sampled positions span arbitrary parts of the KV pool, not one particular sequence. An iteration can process different numbers of prefill and generated tokens. Compare both time per step and generated tokens per second. A 500 MiB KV subset held outside HBM tests one capacity shortfall, with no compression or remote arithmetic. This experiment supplies evidence about one implementation. It cannot certify exclusion of other placements. The challenge-frequency sweep stays deferred.

## Reading differences in response times

Added at 12:39 CET, after the feasibility check and before the comparison. The pilot reproduced all 28 replies on an all-local replay, including the three forced receipts during host placement. Keep the 500 MiB assignment and timer schedule above. The pilot contributes no evaluation data.

Use both the difference in proportions exceeding each frozen nonce-to-answer limit and the probability that a random host time exceeds a random local time, splitting ties equally. The latter is the rank statistic AUC, centered at 0.5. Assess differences in either direction. Keep one family of six comparisons, the two statistics for each of three challenge types. As a sensitivity check, hold all receipts at their observed intervals and enumerate every balanced assignment of ten host-first and ten local-first pairs. Calculate the two-sided tail areas under this assignment law and adjust across the six tests with Holm's method. A tie counts toward the tail. This treats the predeclared shuffle as a random design. The sharp null requires no effects on any observation, including interval lengths, carryover and arrival counts. The test can detect systematic differences between these treatments. A low tail area does not measure the probability of detecting individual nonlocal replies. For example, a small consistent time shift can be measurable after hundreds of replies even when most individual replies overlap.

Report the amount of time with the diagnostic allocation in place separately from the step-assigned intervals. Every change of backing takes time. In the host treatment only count time after the placement and buffer checks complete, and stop credit before the next change begins. Keep a conservative calculation that also withholds those transition times from active KV. The clock granularity is settled cuts and synchronous treatment reports. A byte-time share describes this experiment's state, without providing a proof of physical placement to an external party.

## Calibration locked at 12:42 CET

The [calibration file](../results/extended_limits.json) from GPU 0 has SHA-256 `a38f776f99ac9bfd28737c24e9c56116b6098a08190748d0c1cf321230cd1c64`. The [original record](../results/extended/record.json) commits receipt `e3c451264ae09d9b34a766f593b63c1957774ee792ac321fca2824e9bf848988`. There were 1,808 scheduled observations in the first 30 minutes. Use the limits unchanged on GPU 2. This tests transfer across boards. Compare the local and host intervals on that same second board.

| Recipe | Observations | Nonce to digest | Scheduled time to digest |
| --- | ---: | ---: | ---: |
| Bulk | 69 | 64.990024 ms | 149.532163 ms |
| Scatter | 585 | 4.961783 ms | 58.211732 ms |
| Two-round checkpoints | 1,154 | 3.641419 ms | 56.366581 ms |

With 69 observations the nearest-rank p99 equals the sample maximum. Its population exceedance rate has substantial uncertainty. Pressure on a running service and the delay to a committed cut are part of the second clock. The strict lower estimate of time with a verified placement omits the first inter-cut interval of each 1,024-step phase, including phases with no change. All deadlines still count those intervals.

## Throughput diagnostic fixed at 12:59 CET

A 1,024-step phase may contain mostly prefill or mostly decode. Raw generated tokens per second retain this variation. Add a comparison of the time for the same steps in the original high-demand calibration run, provided the ordered request updates and accepted tokens match. Exclude the measured transition time. Also remove the time from the settled cut through its final due answer, wherever that interval lies in the timed block, on both runs. Compare remaining elapsed times for the same step ranges. Report the ratio of host to local after dividing each treatment by its corresponding reference elapsed time. Resample whole pairs within order. Keep the original raw timings as well. This diagnostic is not a new response deadline.

## Evidence over time

Added at 13:02 CET, before the comparison. Measure how frequently a randomly positioned interval of 1, 5, 10, 20 or 30 seconds actually contains a full question and answer, at least one late response or at least two late responses. Use the original per-recipe nonce-to-reply limit and the real random arrival times. Do not treat probes within the interval as independent. Use only a stable part of each placement phase, from the first confirmed cut after the switch through arrival of its last cut. Require both the scheduled time and the completed answer to be inside the interval. This drops any question spanning its edge. Also report the probability of containing a completed bulk probe.

For a given duration, use only pairs in which both phases are long enough. Pick an eligible pair with equal weight, then a start time uniformly within the corresponding phase. Integrate exactly over time using the individual probe endpoints. Report the paired difference and resample whole pairs within order. These descriptive comparisons show the false alarms an "any late" rule would generate here. They are conditional on having stable placement. They do not extrapolate to longer or adaptively chosen intervals.

## Geometry checked at 13:08 CET

The selected pages are dispersed in the allocation address space. The native 64-layer layout has exactly 249 pages of 2 MiB per layer. For this layout the midpoint rule repeatedly hits the same offsets in different layers. Exactly 1,536 token positions contribute 63 layer pieces each, 512 contribute 59 and 1,024 contribute one. The remaining 124,416 positions contribute nothing. Thus 2,048 positions supply 496 of the 500 MiB. The treatment has the byte size of a 2,000-token history, but does not follow one request. The measured active share of the treatment must be counted by physical position, with each position weighted by the number of selected layers.
