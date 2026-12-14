# At what placement size do live timings separate?

Supplementary study specified at 15:30 CET on 14 December. The first [500 MiB placement](serving-kv.md) and [snapshot comparison](scope.md) were complete. In the first live comparison even the best single-reply deadlines with hindsight would have detected less than 4% of the mixed replies with a 1% local rejection budget. The isolated snapshot showed a large change between 500 MiB and 1 GiB. This motivates testing those same sizes during real inference. The two-scope local calibration is underway. No two-scope placement has been started.

## Fixed inputs

Use the [live two-scope policy](live-scope.md). Keep the 1 Hz exponential timer, same 1 in 30 bulk, 10 in 30 scatter and 19 in 30 checkpointed chunk probabilities. The nonce selects exactly one scope with equal probabilities. Use the same board as the scope calibration and its original frozen six nonce deadlines, without selecting or recalibrating any threshold. The calibration and the primary two-scope study keep their original designs. This supplementary comparison has its own experimental unit and will be reported separately.

Use the 512-request, 53,081-step workload, seed 8350, and the 7,968-block eager profile. The 64-layer KV table is built over one stable virtual allocation. Displace only native KV in increments of 2 MiB according to the same nested page selection as the isolated high-demand snapshot. Check the driver backing on each transition. Hold a separate initialized allocation of exactly the displaced size in GPU memory through the treatment. Release it before changing size. No extra inference uses this buffer.

Allow one short feasibility test of all sizes and the return to local memory, with an independent all-local replay, before timing the full trial. The pilot has separate paths and is excluded from all estimates. Retain failures. Do not select or exclude a run, condition, window, question or block on the basis of latency.

## Schedule

Use 0, 100, 250, 500, 1,024 and 2,048 MiB on the host. Remain local through the answer to cut 4,096. Then use **12 complete blocks of six 640-step intervals**. Each size appears once per block. Return to local after answering cut 50,176. Warmup and final drain are retained for integrity and excluded from comparisons. Verify a fresh independent local replay against every committed step, write, token, reply and final state. A separate GPU may read the growing private log during the run. Only accept that replay after both logs are sealed and rechecked byte for byte.

Use a balanced order derived from the row 0, 1, 5, 2, 4, 3 and the five rows obtained by adding each offset modulo six. Use two cycles. In each cycle independently shuffle the mapping from numbers to sizes, then shuffle the order of the six rows, using Python Random with seed 184092 for both cycles in sequence. This balances both ordinal position and previous size **within a block** across each six-block cycle. Transitions across blocks are not balanced. One size can follow itself there. The order stays fixed regardless of measured effects.

## Primary descriptive comparison

The unit of replication is one complete block. Assign each probe to the placement at its cut, including delayed probes at transitions. Count a strict exceedance of its scope and recipe’s **nonce-to-reply** threshold. Report late counts and denominators in each size and recipe, every scope separately, and for all observations together. The main effect is the difference of the observed late fraction at each size and the observed late fraction at zero. This uses the realized random mix, including sparse bulk observations. Also report the per-cell probability that a reply with displaced KV is slower than a local reply, counting ties at half. No comparison for a cell lacking either placement. Avoid extrapolating from a handful of bulk replies.

Resample complete blocks within each six-block cycle 20,000 times, with common draws for every comparison, and give empirical 2.5% and 97.5% quantiles. Report the number of valid draws if a rare recipe disappears. These are pointwise descriptions of one run, without a population guarantee or a test of a particular cutoff for the onset of a detectable effect. The same local observations serve as the reference for all five sizes.

For 5, 10 and 20 seconds, also measure how often a randomly positioned stable window contains a completed probe, one late probe, and two late probes. Require both the scheduled time and the completed answer to be inside. Use every eligible start time. Give each block equal weight, using only blocks for which every size has positive eligible duration. Use the same resampling approach. Count late replies by the original nonce clock.

## Service and occupancy

Count active requested rows weighted by time and selected layer pieces. For a lower estimate of time with confirmed backing, withhold the first inter-cut interval after every switch, even when size repeats. Charge those intervals to the denominator. Report how many displaced bytes had active KV and what fraction of non-weight CUDA capacity held active KV on the device. Check the integral against the full independent physical inventory.

As a diagnostic compare each set of 640 steps with those same steps in the all-local two-scope reference, after matching private request, release and output streams. Remove the time measured for changing and checking backing and for replying to due questions in both recordings. Divide each size’s total time ratio by the analogous ratio at zero displacement. This comparison can reflect the extra application cost of reading host KV. It cannot isolate a hardware parameter or replace the throughput comparison with bare serving.

[Order and sample calculations](../src/hbm32/scale.py) · [Service](../scripts/serve_sizes.py) · [Analysis](../scripts/analyze_sizes.py) · [Results](../results/live_sizes.json)
