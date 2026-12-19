# How much lateness fits a memory budget?

**Discussion only.** [The protocol](../SPEC.md#14-open-items) leaves the treatment of slow replies open. This study applies hypothetical deadlines to the original witness timestamps offline. It leaves the challenge, timeouts, transcript rules and verification unchanged.

[Explore the measurements](../results/combined_validation/report.html) · [Run instructions](README.md) · [Arithmetic](budget.py)

## Compare memory over time

Suppose a fixed amount of memory is available for other work throughout an observation period. Its value in byte-seconds is the number of bytes multiplied by the length of the period. Brief access to the whole board can have the same **average** value. It can have a very different peak value. A workload that only needs one contiguous burst is a reason to limit bursts separately.

Pick the baseline **before** the period, for the particular board, engine and role. A prover who increases its own remainder should never earn more leeway. Here are two possible reference quantities, calculated from the published [prefill](../results/coverage_demo/rounds/pl2.json) and [decode](../results/coverage_demo/rounds/dl2.json) profiles.

| Reference | Prefill, MiB | Share of board | Decode, MiB | Share of board |
|---|---:|---:|---:|---:|
| All bytes outside challenged pages | 5,622 | 5.8666% | 4,022 | 4.1970% |
| Potential reuse, estimated by category | 580.614 | 0.6059% | 684.901 | 0.7147% |

The denominator is the full 95,830 MiB board. The large figure includes driver memory and activations. The [workspace rule](../SPEC.md#31-the-activation-workspace) accounts for some memory through inference even when it is outside the challenged pages. Empty KV slots filled with challenge data and the pad are challenged. They do not form part of either reference.

For a first design exercise I would use the smaller figure. This follows the [existing classification](../live/filler_tables.py) of the allocator reserve, allowance, margin and worst pad rounding as potentially reusable, applied to this build's calibration. It omits possible savings in the CUDA context and includes some space a particular worker may need. It is an estimate. Neither figure measures the extra capacity that could be kept elsewhere while still answering **on time**. That is a separate, deadline-dependent question. The account check's tolerance for calibration spread is also separate.

## A conditional conversion

Let `M` be total board memory, `U` a chosen reference in bytes, and `η` the share of that reference allocated to lateness. Aim to keep the extra exposure below `η U` bytes on average. For a period of length `T` that is `η U T` byte-seconds.

Let `x(t)` denote the extra fraction of the board made available at time `t` beyond what can already escape with timely replies. To interpret lateness as exposure requires both of the following assumptions.

* Challenges sample time representatively, independently of the prover's ability to answer. Their deadlines apply to the relevant state at those times.
* At the chosen deadline, the conditional probability of a late or otherwise failed answer is at least `s x(t)` for that state. The sensitivity `s` is a lower bound that would have to hold across the strategies in scope.

Then the population failure probability `p` satisfies `p ≥ s × mean(x)` by averaging. A sufficient target is

```
p ≤ s × η × U / M
```

With full sensitivity this charges the entire board to a failed opportunity. Halving sensitivity halves the target rate. Counting all honest stalls against the target is conservative under those assumptions. If extra capacity can be recovered in time on every challenge, the observations alone give no positive sensitivity for it. A looser deadline can lower both the honest late rate and the ability to detect missing memory. The honest-worker runs measure only the first effect.

## An example, separate from the measured runs

Spend **10%** of each reference and assume full sensitivity. For scale, consider a **fixed** sample of 14,400 independent challenges with one common failure probability. The last column gives the largest late count whose one-sided 95% upper confidence limit fits the target. An observation exactly at the illustrative deadline counts as timely.

| Role and reference | Target population rate | Minimum sample with zero late | Maximum late in 14,400 |
|---|---:|---:|---:|
| Prefill · whole remainder | 0.58666% | 510 | 69 |
| Decode · whole remainder | 0.41970% | 713 | 47 |
| Prefill · estimated reuse | 0.06059% | 4,943 | 3 |
| Decode · estimated reuse | 0.07147% | 4,191 | 4 |

For a target `p₀`, sample size `n` and count `k`, the calculation tests whether `Pr[Binomial(n, p₀) ≤ k] ≤ α`. With zero late, the one-sided upper limit is `1 − α^(1/n)`. This explains why simply allowing a fraction of the observed sample is too generous for a confidence claim. A stricter illustrative `α = 10⁻⁶` would need at least 22,796 prefill and 19,324 decode replies even with zero late under the smaller reference. These are sample-design examples. They set neither a protocol error probability nor an honest-worker rejection target.

## What a decision rule would still need

* Fix the workload class, independent observation period, reference, deadline and error budget in advance. Keep separate accounts per role. Budget across repeated tests and handle correlated stalls or adaptive behavior explicitly. The current runs stop with the workload, and the offline deadline sweep is descriptive.
* Continue to verify every late reply. A missing, invalid or incomplete exchange cannot be treated as a verified late reply. Invalid evidence still fails. A separate hard close would limit how long one outstanding nonce can block service.
* The [witness](../src/witness_proc.py) draws independent arrival times but queues arrivals while a nonce is open. It times from **issue**. A prover gets no new surprise during that interval. Keep the due times, account separately for unsampled time and arrivals still pending at close, and prevent selective restarts. A delayed issue and a late answer are distinct observations. Do not silently drop either from the audit.
* Check a short-window or consecutive-miss limit as well as cumulative exposure if bursts matter. A count over a long period alone gives no instantaneous memory guarantee.
* Measure how the deadline affects the amount that can escape on time and justify a detection bound. A tighter baseline could warrant a tighter budget. Without these measurements, the table is a way to compare choices, with no bound on actual undeclared memory.
