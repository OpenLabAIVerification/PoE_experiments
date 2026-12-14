# How much Qwen3-32B memory can we account for?

**The long-context run averaged 79.17% active KV** across the first 30 minutes on one H100 NVL. This clears the 70% goal even with startup included. The high active share came from longer histories on nearly the same number of simultaneous requests. Counting stale rows together with active ones would have hidden that change.

**The service reclaimed 500 MiB on the GPU and still answered 926 of 929 challenges on time.** It served real KV directly from host memory and wrote a separate GPU buffer of the same size. GPU-resident active KV still averaged 78.89% of non-weight capacity in that condition. All 2,325 replies across the run matched an independent all-local replay. A subtle shift in scatter latency was measurable across the experiment.

**The experiment does not establish a sub-GB limit on capacity available for extra work.** At a settled step 956.9 MB of CUDA memory lay outside the assigned image. That gap already exceeds the 524.3 MB needed for a separate, unshared 2,000-token KV history. A bound on the gap needs a separate bound on what was actually resident.

[Explore the measurements](explorer.html) · [Reproduce the study](README.md) · [Storage assumptions](docs/storage.md) · [Run log](docs/progress.md)

### What a successful check means

The [standalone prototype](../dist/qwen3-hbm.tar.gz) includes a [public demonstration and private validation commands](standalone/README.md). Two short recordings in extracted installations reproduced every response under private GPU replay, [33 of 33 with the original input files](results/standalone/replay.json) and [36 of 36 with newly prepared inputs](results/standalone_fresh/replay.json). Each recording covered 85,512 KV writes. Acceptance establishes consistency of the supplied records within the scope of each check. It leaves physical location, continuous occupation and the possibility of another batch element unresolved.

| Requirement | Finding | Scope |
| --- | --- | --- |
| No workload plaintext to the witness | Met on the measured interface | Commitments, replies, timing and step or layer numbers are visible. Synthetic inputs are reproducible. Formal privacy and remote isolation are outside this experiment. |
| Full physical memory coverage | Open | 956.9 MB of CUDA memory remains unassigned. In the six-size study 324 of 327 replies still met their deadlines with 500 MiB off device. |
| Time-local verification | Partial | A private CPU checked 128 steps and their memory replies without older history. Preparing the opening required replay from startup. The check assumes a valid opening state and correctly computed tensors. |
| Low honest overhead | Met in the four-layer serving trial | Throughput loss was 1.46% in service and 1.90% including per-run initialization and final checking. The cost of preparing or verifying offline evidence is separate. |

## 1. Why the workload matters

Each token contributes 4,096 bytes in each of 64 layers. At 262,144 bytes per token, 70% of the 34,427,459,584 non-weight CUDA bytes requires **91,932 live positions**. For 16 simultaneous requests that is about 5,746 computed positions per request. A larger cache alone cannot increase the amount of live work.

| Same 7,968-block arena | Mixed lengths | Long contexts |
| --- | ---: | ---: |
| Simultaneous requests, time average | 14.77 | 15.65 |
| Computed positions per active request | 1,109 | 6,645 |
| Live positions, time average | 16,383 | 103,975 |
| **Active KV** | **12.47%** | **79.17%** |
| Stale KV from earlier writes | 83.38% | 16.57% |
| Original fill in unwritten slots | 1.22% | 1.33% |
| Separate issuer pad | 0.15% | 0.15% |
| Outside the assigned image | 2.78% | 2.78% |
| Active plus stale KV | 95.85% | 95.74% |

The two right columns use the same denominator. Each is a time-weighted average of settled physical positions, counted once each. Separate pad and initial fill receive zero inference credit. Dropping every row that might be changing throughout the next forward leaves 95.68% with a KV origin on the long run. A recorded origin does not establish the need to retain that many physical bytes. [Mixed accounting](results/expanded/coverage.json) · [Long accounting](results/extended/coverage.json)

### How often was active KV above 70%?

The [long-context study](docs/extended.md) used 512 synthetic requests with 5,824–6,208 prompt tokens and 1,416–1,696 generated tokens per request. The batch limit was 16 with 128 scheduled positions per step and an 8,192-token context limit. There were no preemptions, resumptions or shared live prefixes. This is a deliberately busy benchmark. It does not estimate the distribution of production requests.

* The first crossing came at **31.14 s**. Another 37.78 s fell below the target in 29 later dips. The longest of those dips was 7.87 s. The service met the target for 1,731.08 of 1,800 s, or **96.17% of the time**.
* The time-weighted fifth percentile was 71.13% and the median was 80.77%. The average after the first three minutes was 79.94%. Across the entire 39.5-minute recording, including the final drain, the mean was 78.90%.
* Dropping every request due for release throughout its last interval still gives 79.11%. Including the 533.3 MB board reserve in the denominator gives 77.96%. These are separate sensitivity checks.
* A second count used only known prompt lengths and accepted outputs. After the first output the worker has processed the prompt. After output number m it has processed the prompt plus m−1 generated tokens. Counting from the first output to the last and excluding prefill gives **77.72%**. Using at most seven milestones per request and rounding credited intervals inward to 32-step boundaries gives **74.19%**. Both are retrospective checks on this unshared, uninterrupted workload.

The 30-minute pressure result is a time average. It is not a continuous minimum or a percentage of challenges answered. The full recording covered 53,081 steps with 415 directory boundaries and 3,876,416 writes. Its private diagnostic journal was 296.0 MB. The witness transcript was 8.85 MB. Both figures include the drain after the evaluation interval. The experiments used only synthetic requests.

An independent replay on GPU 2 reproduced all **3,876,416 writes, 797,574 generated tokens and 2,331 replies** from GPU 0. This check uses private data and another GPU. It establishes consistency of the recorded experiment. The timer process itself needed only commitments and digests.

[Recorded run](results/extended/record.json) · [Replay](results/extended/replay.json) · [Physical lifetimes](results/extended/age.json) · [Output-only diagnostic](results/extended/outputs.json) · [Reference implementation](scripts/outputs.py)

### How much history should a local check keep?

For every slot, start a clock on a write and restart it on the next write. A release changes the category to stale and leaves the clock running. The table shows the share of bytes in each category whose current writer falls inside the specified history, weighted by duration. It counts every moment, including warmup.

| History in steps | Mixed active | Long active | Long stale | Long KV older than the window, mean |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 70.06% | 9.37% | 0.36% | 30.39 GB |
| 512 | 100% | 35.53% | 4.09% | 23.04 GB |
| 1,024 | 100% | 67.67% | 9.86% | 13.96 GB |
| 2,048 | 100% | 100% | 96.91% | 176.2 MB |
| 4,096 | 100% | 100% | 100% | 0 B |

A directory checkpoint every 128 steps is compatible with a longer rolling history. They serve different purposes. A 128-step history would have missed the original writes of over 90% of the live KV in this run. A 4,096-step buffer reached every written row here. That horizon can fail on other workloads. For example, the smaller eager arena with prefix caching disabled still had about 535 MB of older KV at the same horizon. [Mixed lifetimes](results/expanded/age.json) · [Smaller arena](results/eager_steady/age.json)

### Can the private journal be shortened?

Yes, once earlier transitions have been checked and their outstanding evidence is safe to retire. A CPU experiment checked the chain from scratch at setup and restarted **414 times** from the next committed directories. Every interval matched. The peak serialized input for one checkpoint plus its next 128 steps was **9.82 MB**, including an 8.16 MB directory. The full private update journal was 295.99 MB. The plan, keys, private tensor evidence and witness log are separate.

The directory can identify an old writer without retaining its entire step. Opening a read of an overwritten value still requires old bytes or a means of recreating them. On the original trace, continuing for one more forward after answering exposed an average of 20.59 MiB to KV overwrites, up to 32 MiB per outstanding answer. That estimate assumes every affected piece might be requested. [Restart checks and delayed draws](docs/retention.md) · [Comparison with Claude’s approach](docs/claude-comparison.md)

### Can a CPU also reproduce the memory answers locally?

Yes, given a pinned window and private openings. In one extracted installation, a CPU recomputed all six replies across steps 513–640, including one bulk reply. It checked the KV and hidden rows for 15,035 writes, without access to the full witness log or any earlier journal. The public packet was 42,650 bytes. The private opening took **37.53 GB**, plus 99.88 GB of fixed inputs. The check took 131.36 seconds on 20 CPU threads. One bulk reply took 89.75 seconds. A separate pilot interval matched five of five replies.

For the [high-demand interval](results/layers/window-4096-cpu.json) the CPU checked 9,324 writes and all five replies in steps 4,097–4,224. One bulk reply had to use the first 44 layers of the new KV rows and the last 20 layers of their old versions. The opening took 35.97 GB. The CPU check took 125.47 seconds for 5.65 seconds of inference.

The experiment used a private GPU replay from startup to prepare each opening. A CPU check authenticates the starting state against the witness record and verifies the subsequent memory transitions. It assumes that the initial state was valid and the committed tensor values were correctly computed. It gives the witness no plaintext. It does not prove transformer arithmetic or zero knowledge. [Private interval design and data](docs/layer-window.md)

## 2. Where the memory went

The local model cache matched the expected SHA-256 names of all 17 shards. Every one of 515 vLLM tensors matched an independent packing. The challenge concatenates large weights, all native KV layers, a 48 MiB pad, then the small weight tensors. Its page table points at the serving allocations. Initial issuer bytes occupy every slot until the first KV write. A partial reuse changes only the positions written. The previous occupants of the remaining positions are still recorded. [Model inventory](results/model.json) · [Issuer manifest](results/issuer.json)

| Long-context image | Bytes |
| --- | ---: |
| BF16 weights | 65,524,246,528 |
| KV arena, 127,488 positions | 33,420,214,272 |
| Separate pad | 50,331,648 |
| **Total assigned at a cut** | **98,994,792,448** |
| Outside the image at a cut | 956,913,664 |
| **CUDA capacity** | **99,951,706,112** |
| Additional board reserve | 533,331,968 |
| **NVML board total** | **100,485,038,080** |

The 956.9 MB gap is a measure of **uncredited space**. At the end of the long run it comprised 722.3 MB outside PyTorch’s allocator, 82.0 MB of other live allocations, 84.9 MB of unused allocator capacity and 67.7 MB reported free. Only the last figure was free according to CUDA at that moment. None of these components has been established as permanently unavailable to the operator. [End-state counters](results/extended/record.json)

During a forward the conservative charge for every changing row adds 21.7 MB on average and at most 33.6 MB. The gap rises to **978.6 MB on average** or **990.5 MB at worst** under that convention. Using the full board denominator instead leaves **1,490.2 MB** unassigned even at a settled cut. Credit for an activation workspace would require an independently justified simultaneous minimum. The measured peaks alone do not supply one.

### Headroom and reuse

With an ordinary 7,168-block arena, weights plus 28 GiB of KV left 4.36 GB of CUDA memory. The [allocation traces](results/map_analysis.json) include graph capture, model loading, prefill, decode, release, reuse and idle. In a short graph trial with a 3,208 MiB pad, the gap fell just under 1 GB. Longer attempts at that setting failed. The sustained graph setting used 3,120 MiB and left 1.091 GB. The compact eager setting used 3,248 MiB. The larger arena converted 3,200 MiB of separate pad into usable KV space at the same settled gap of 956.9 MB.

A second change enabled prefix caching on independent inputs. This changed which free blocks vLLM reused. In matched short controls the service had written 4,828 positions with caching disabled versus 114,672 with it enabled by step 1,088. No shared live prefix was credited. In the 30-minute mixed run the higher turnover raised the share with a real KV origin while live occupancy stayed near 12.5%. That is why the active column is essential.

### Does the same headroom stay idle?

Follow the actual assignments of 16-token blocks. Count a block only if it stays unbound to any request for the entire interval, excluding the allocator’s reserved null block. Treat a newly bound block as busy from the preceding cut and a released one as busy through the release cut. This also drops unused space within a partially filled block. The numbers below are time averages over all possible window starts. Each window can have a different set of unbound blocks.

| Window | Mean unbound throughout, mixed | Mean unbound throughout, long | Long with ≥500 MiB throughout | Long with ≥500 MiB after 180 s |
| ---: | ---: | ---: | ---: | ---: |
| Instant | 29.07 GB | 6.11 GB | 100% | 100% |
| 1 s | 28.36 GB | 5.67 GB | 100% | 100% |
| 5 s | 25.52 GB | 3.93 GB | 99.90% | 99.97% |
| 10 s | 21.97 GB | 1.91 GB | 74.15% | 74.96% |
| 20 s | 14.88 GB | 294.0 MB | 9.10% | 5.54% |
| 30 s | 7.79 GB | 105.4 MB | 2.40% | 0% |
| 60 s | 0 B | 8.3 MB | 0.46% | 0% |

The distinction matters for both headroom and the size of the unit we check. In the long workload after 180 seconds, every one-second window had at least **2.82 GB** in unbound blocks. Yet at any one time at most **one** aligned group of 32 consecutive blocks was entirely unbound. Such a group spans 2 MiB in each layer, or 128 MiB across all layers. Checking only that each large page contains live data would miss the gaps within it.

The protocol retains the last writer or the issuer fill across these intervals. None of the unbound bytes is counted twice as additional free space. This calculation describes scheduler demand and makes no claim that an unbound block could be overwritten safely. The mixed and long workloads use independent prompts. Shared prefixes or an allocator that deliberately retains particular pages can change these times. [Window definition](docs/inactive.md) · [Measured persistence](results/idle.json)

### Temporary pad extension

In a wider, 64-request profile a temporary 240 MiB extension occupied space only after two consecutive decode steps. It was held for 8.19% of the measured time and added just 20.6 MB of coverage on average. All 347 comparison replies matched on replay. The average benefit was small relative to the 1.43 GB gap in this profile. [Dynamic allocation policy](src/hbm32/elastic.py) · [Paired study](results/service_analysis.json) · [Incomplete trials](results/failures.json)

## 3. What the witness measures

The service commits the workload and initial state before inference. At each step it hashes every changed KV row directly across the 64 native views, records accepted tokens and allocation changes, and sends a chained commitment to a separate local process. A regular checkpoint also commits the current ownership directory and live request state. The independent timer uses exponential delays with a mean of one second. On the first settled step after an arrival, the witness releases an unpredictable nonce. The service pauses at this boundary, computes the response and returns a 32-byte digest. Queued arrivals are retained. The frequency was fixed throughout.

The recipe, committed root, image geometry and nonce fix what the service must read. The sparse recipes retain [parallel lanes](https://github.com/ai-verification-observatory/PoE_experiments/tree/7480827eeaf2b2c1ef1c8ccb7821154820a91166/memory_challenges/lane_chain). Each of 4,224 lanes has 600 dependent rounds in one of eight logical slices. The first location follows from the public seed. Once committed data are fixed, later locations follow from the preceding private result. The witness needs no advance knowledge of the contents. Hardware scheduling cannot change the prescribed answer.

The [new kernel](src/hbm32/kernels.cu) accepts arbitrary BF16 byte patterns. It combines floating-point matrix work with an integer calculation on the original bytes and finishes with keyed BLAKE3. The checkpointed chain retains 16 bytes per lane every two rounds, giving 20,275,200 bytes of intermediate records on the device. It returns only the digest. The experiment establishes no cost bound for a specialized accelerator.

### How close did the responses get to 3.9 TB/s?

The table shows effective logical bytes requested divided by elapsed time, as a percentage of the H100 NVL’s 3.9 TB/s rating. The read control has a cheap dependency and a returned sink. It can follow different sparse addresses. Each full response includes preparation of the challenge seed, computation, final digest and transfer of the reply. The readings are medians of 101 trials per cell on a 92 GiB fixture, on a 400 W board. They do not measure raw HBM bus transactions.

| Recipe | Read, 10 ms gaps | Full, 10 ms gaps | Read, back-to-back | Full, back-to-back |
| --- | ---: | ---: | ---: | ---: |
| Bulk, every 2 KiB tile | 94.24% | 52.10% | 93.78% | 44.52% |
| Scatter, sixteen 128 B sectors per round | 77.76% | 46.22% | 78.78% | 40.18% |
| One 1 KiB chunk per round | 72.23% | 34.09% | 75.76% | 28.88% |
| Chunk, checkpoints every two rounds | 72.09% | 32.12% | 75.36% | 26.90% |

The full bulk response with gaps took 48.62 ms versus 26.88 ms for its read control. The near-read-only target remains open. Back-to-back full bulk trials sampled a median 395 W and 1,215 MHz, versus 287 W and 1,620 MHz with gaps. Changing rest conditions changes multiple factors. These numbers cannot isolate the cause. All 1,616 trials matched a separate scheduling mode, and eight CPU reference checks covered the recipe and control combinations. [Bandwidth](results/rates_analysis.json) · [Validation](results/rates_replay.json)

### During long-context inference

The 1,808 random probes in the 30-minute evaluation included 69 bulk, 585 scatter and 1,154 checkpointed chunk probes. The service's local call, the witness interval from nonce to response and the whole time from the timer firing have different meanings. Their separate medians need not add.

| Challenge | Requested bytes | Local call | Nonce to reply | Timer to reply | Nonce to reply as % of peak | From timer as % of peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bulk | 98.995 GB | 60.72 ms | 60.88 ms | 87.03 ms | 41.69% | 29.17% |
| Scatter | 5.190 GB | 4.31 ms | 4.45 ms | 26.97 ms | 29.91% | 4.93% |
| Checkpointed chunk | 2.595 GB | 3.13 ms | 3.27 ms | 25.80 ms | 20.37% | 2.58% |

The median delay until issuance was **22.82 ms**, p99 was 53.18 ms and the maximum was 108.03 ms. Waiting for the next settled step dominates end-to-end sparse latency. This harness uses normal step boundaries. It does not interrupt an executing kernel. Withholding the nonce until then avoids giving the service advance notice of the chosen addresses. It also leaves a gap between timer arrival and the state actually queried.

The sum of nonce-to-reply times was 10.41 s, or 0.58% of the evaluation period. The rest of the serving cost includes online commitments, bookkeeping, pausing and restart. The largest scheduled gap was 7.18 s. A uniformly positioned 100 ms interval contained both a scheduled arrival and its nonce issuance only 7.46% of the time. For a one-second interval the proportion was 62.46%. In a 30-second interval at least one such probe was always present on the measured trace, but a bulk probe was present only 71.82% of the time. These are opportunities to observe a discrepancy. Correct responses produced using external memory need not reveal it. [Service timing](results/service_analysis.json) · [Observation model](results/extended_budget.json)

## 4. What the shortfall tests tell us

### A frozen Qwen image

This first test used a short, lightly used Qwen cache. The [experiment](docs/real-timing.md) reconstructed a committed image outside the serving process. The responses with off-device data used direct addressing. For each placement we verified that the GPU could allocate and initialize a separate buffer of exactly the displaced size. All bytes had to retain their prescribed values. Host and peer trials used no compression or remote arithmetic. Every one of 7,650 measurements per campaign was reproduced with all-local data under the other address lookup method.

Frozen local p99 thresholds gave the following held-out late percentages. Each column weights the three challenge types in the serving mix of 1, 10 and 19 per 30 in expectation. Each nonzero placement had 200 replies per type. The same displaced observations are scored against two different clocks. The zero row uses each deadline's matching local control.

| Displaced | Host, direct limit | Host, indexed limit | Peer, direct limit | Peer, indexed limit |
| ---: | ---: | ---: | ---: | ---: |
| 0 MiB | 3.58% | 0.35% | 0.65% | 1.17% |
| 100 MiB | 5.48% | 0.00% | 3.53% | 0.48% |
| 250 MiB | 5.90% | 0.00% | 3.17% | 0.48% |
| 500 MiB | 16.47% | 0.00% | 1.95% | 0.48% |
| 1,024 MiB | 42.65% | 33.65% | 3.50% | 0.48% |
| 2,048 MiB | 96.87% | 96.67% | 6.32% | 0.65% |

At 500 MiB, **all 600 host replies** and **598 of 600 peer replies** met the respective indexed deadlines. Avoiding part of the ordinary lookup cost was enough to change the conclusion. With the direct deadline, the host late rate exceeded the local rate by 12.88 percentage points. A paired 20-block resampling interval gives 10.38 to 15.57 points. The peer difference was 1.30 points, with an interval of −0.10 to 2.78 points. The peer results are not monotone in size. These measurements do not support converting a response latency directly into missing bytes.

As an illustration, suppose the direct local and displaced rates stayed constant and independent across 60 arrivals. A count test with a 1% false alarm budget would flag seven or more late host replies and three or more late peer replies under their respective calibrations. Its predicted detection rates for 500 MiB would be 88.44% and 11.23%. These are conditional calculations. Correlated observations and different boards or workloads can change both probabilities. The isolated indexed host limits marked 1,747 of 1,803 honest responses late on the mixed serving run. That transfer failure is why live service needs separate calibration. [Block comparisons](results/thresholds.json) · [Host trials](results/real_host_analysis.json) · [Peer trials](results/real_peer_analysis.json)

The [tail](results/tail_analysis.json) and [dispersed](results/dispersed_analysis.json) experiments used fixed artificial images to separate the effect of page placement. At 500 MiB in host memory the two mixed late percentages were 19.83% and 12.67%. The corresponding local rates also differed, at 0.02% and 1.30%. Placement and operating conditions matter.

### During inference with 500 MiB displaced

The [live test](docs/serving-kv.md) moved 250 pages of 2 MiB each between GPU and host under the same virtual addresses used by vLLM attention. Both conditions used identical kernels and indexed addressing. A separate initialized buffer occupied the reclaimed 500 MiB of HBM. The 20 pairs each contained two 1,024-step intervals. Half started local and half started mixed. The analysis retains scheduled arrivals delayed by a switch. It excludes the first 1,024 steps and final drain from the paired comparison.

The placement was dispersed in allocation order. Page geometry caused the same physical token offsets to recur in many layers. Of the 500 MiB, 496 MiB came from pieces of 2,048 positions and 4 MiB from another 1,024 positions. This has the **size** of a 2,000-token history. Its contents span several requests, as well as positions without a live owner.

The deadlines were locked on GPU 0 before opening the experiment on GPU 2. They describe the original service. There were only 69 bulk calibration replies, so the nearest-rank p99 was the **largest observation**. Even with independent continuous times drawn from a fixed distribution, a sample of 69 has only a 1 − 0.99⁶⁹ ≈ 50% chance of reaching the population p99. The actual held-out local rejection rate matters more than the name of the quantile. [Frozen limits](results/extended_limits.json)

During the host intervals, **411.37 MiB of the displaced 500 MiB was active KV** on average. For a conservative measurement of sustained placement we withheld the first step of every 1,024-step interval, even when the previous placement continued. The remaining 907.43 seconds accounted for 99.64% of the host intervals. Giving no active credit for the omitted time, GPU-resident active KV occupied **78.89%** of non-weight capacity during the host condition and **79.24%** in the local condition. This comparison still clears the active-demand target on the GPU itself.

The treatment covered adequate live demand while keeping 524,288,000 bytes of initialized local storage available to the experiment. During confirmed host placement, 1,481,201,664 CUDA bytes lay outside the locally backed part of the prescribed image. This includes the original 956.9 MB of uncredited space. The separate 500 MiB buffer was demonstrably usable. The rest of the 1.48 GB has no corresponding usability demonstration. [Allocation records](results/kv_service/observed.json) · [Request and KV accounting](results/kv_service/coverage.json)

**All 2,325 answers matched an independent all-local replay.** It also matched 3,876,416 writes and 797,574 generated tokens. Of the 1,791 scheduled questions answered within the paired intervals, **926/929 mixed and 860/862 fully local answers met their respective limits**. The first 46 and last 488 probes were outside the paired comparison. [Original service](results/kv_service/record.json) · [Replay](results/kv_service/replay.json) · [Paired analysis](results/kv_study.json)

| Nonce to reply | Local median | Mixed median | Deadline | Late, local | Late, mixed | Chance mixed is slower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bulk | 58.37 ms | 56.88 ms | 64.990 ms | 0/29 | 0/33 | 47.13% |
| Scatter | 4.307 ms | 4.388 ms | 4.962 ms | 1/291 | 0/289 | 58.97% |
| Checkpointed chunk | 3.133 ms | 3.119 ms | 3.641 ms | 1/542 | 3/607 | 47.77% |

The last column compares all host and local reply times within a recipe and gives a tie half weight. **Scatter showed a small, measurable change**. Its median rose by 80 µs. Under the null of no effect on any observation, 184,756 balanced assignments of the 20 pairs gave a two-sided p-value of 0.0032 for the scatter rank statistic, or 0.0193 after the predeclared six-test Holm correction. No other comparison cleared 0.05 after correction. The result gives no useful single-reply exclusion rule. In particular every displaced scatter reply met its deadline. The bulk sample was small, and a zero observed late count leaves the risk of future misses unknown.

Starting the clock at the timer resulted in 4/862 late local and 10/929 late mixed replies. The wait until issuance itself exceeded its separate limit 4 and 10 times respectively. Counts alone cannot identify the cause of an individual miss. [Randomization method](src/hbm32/randomization.py) · [Limits and conditions](docs/serving-kv.md)

### Could we simply tighten the deadlines?

For this check, imagine that we know which replies used host memory **before choosing the deadlines**. Give each recipe its own fixed time limit. Let the experiment use its entire budget of local rejections on whichever recipes help most. What is the greatest number of the 929 mixed replies any such rule could flag on these same observations?

| Allowed local rejection rate | Local replies allowed above deadline | Maximum mixed flagged from nonce | Maximum mixed flagged from timer |
| ---: | ---: | ---: | ---: |
| 0% | 0 | 2 | 5 |
| 1% | 8 | 35 | 21 |
| 5% | 43 | 99 | 69 |
| 10% | 86 | 142 | 134 |

With the nonce clock and at most 1% local rejections, even the best deadlines with hindsight would flag only **35/929 (3.77%)** mixed replies. To flag at least half the mixed replies would require rejecting **379/862 (43.97%)** local replies. To flag nine in ten would require rejecting 746. Including the step wait made separation at the 1% budget worse.

This [retrospective calculation](docs/deadline-overlap.md) is exact for single-reply upper limits on this sample. The original frozen scores stay unchanged. It shows how much the timings overlap. A test that combines replies over time can behave differently.

### Would repeated probes reveal the difference?

Select a paired block uniformly, then a window start uniformly in the stable part of each placement. Each probe must fit entirely inside that window from scheduled arrival to digest receipt. The late rule still measures from nonce issuance. The calculation uses every possible start time and the actual sequence of arrivals. Neighboring windows share observations.

| Window | Any complete probe, mixed | Complete bulk, mixed | ≥1 late, local | ≥1 late, mixed |
| ---: | ---: | ---: | ---: | ---: |
| 1 s | 62.70% | 3.39% | 0.23% | 0.33% |
| 5 s | 99.13% | 16.82% | 0.77% | 1.73% |
| 10 s | 100% | 29.49% | 1.58% | 3.42% |
| 20 s | 100% | 44.86% | 4.15% | 7.11% |
| 30 s | 100% | 55.91% | 5.50% | 10.88% |

For a 30-second window the difference in flag rates was 5.38 percentage points, with a paired 95% resampling interval from −1.30 to 16.35 points. None of the tested windows in either arm contained two late replies. This applies to stable intervals within the observed trajectory. It cannot be extrapolated to arbitrary durations or continuously monitored service.

An [exploratory rule](docs/rank-windows.md) used the ranks of every reply, including timely ones. Thresholds came from two disjoint 900-second portions of the original GPU 0 run. It flagged **no windows** in either placement on GPU 2. At 30 seconds the probability of a higher mixed score in a random pair of windows from the same block was 56.16%, with a wide 95% interval of 37.19–74.70%. The rank result depends on the recipe mix and on clock conditions. For the fixed rules tested here, many complete probes still provided little discrimination.

### What did the placement itself cost?

Across 20,480 steps per condition the all-local phases generated 348.06 tokens/s versus 344.69 with 500 MiB off device. The mixed phases were 0.97% slower by this measure, with a 95% paired interval from a 2.18% speedup to a 4.25% slowdown. Excluding time spent changing and checking the backing gave 348.76 and 345.60 tokens/s. The two sets of steps contained different amounts of prefill and decode.

For a second, workload-adjusted comparison, match each interval to the same steps in the original all-local recording, after checking the exact request, release and generated-token streams. Exclude measured placement transitions and challenge pauses. The mixed time ratio divided by the local time ratio increased by **1.29%** with a 95% interval of 0.82–1.97%. This is a relative cost against a separate trace on a different board. The intervention includes placement, allocation and their consequences for the machine. It does not isolate a particular component of memory latency. Neither figure estimates the cost of enabling the protocol.

## 5. Should a challenge include weights?

### Same snapshot, same lookup

The [snapshot experiment](docs/scope.md) used the first regular directory boundary with a random reply between 180 and 1,800 seconds in the live test. At step 11,648, 16 requests occupied 110,379 active positions, **84.05%** of non-weight CUDA capacity. Of the 500 MiB selected for displacement, 448.75 MiB held active KV. The independent replay captured this state after the original timed reply. All 127,488 row hashes, the directory, original nonce and prescribed answer were checked before the speed tests.

Both scopes used indexed addressing. The whole-image version covered 98.995 GB. The narrower version covered the 33.420 GB KV arena and 48 MiB pad, or 33.471 GB together. The smaller bulk challenge therefore has about a third of the work. Both sparse variants still issue the same number of draws, now concentrated on fewer addresses. Only native KV could be moved to host RAM.

| Recipe and scope | Read time | Read, % of 3.9 TB/s | Full time | Full, % of 3.9 TB/s |
| --- | ---: | ---: | ---: | ---: |
| Bulk, whole image | 27.77 ms | 91.41% | 48.43 ms | 52.42% |
| Bulk, KV + pad | 9.48 ms | 90.52% | 16.15 ms | 53.13% |
| Scatter, whole image | 2.17 ms | 61.44% | 3.19 ms | 41.72% |
| Scatter, KV + pad | 2.58 ms | 51.53% | 3.45 ms | 38.60% |
| Checkpointed chunk, whole image | 1.12 ms | 59.66% | 2.12 ms | 31.32% |
| Checkpointed chunk, KV + pad | 1.15 ms | 58.01% | 2.14 ms | 31.14% |

These medians use 51 all-local observations per cell on GPU 0, with a 128 MiB cache write and 30 ms rest before each trial. The median sampled pre-trial clock was 1,770 MHz. Timings exclude inference, the wait for a cut and witness transport. A second all-local execution with different lane scheduling matched **10,950 measurements** including 312 read controls. An earlier interrupted attempt stopped during local calibration and contributed no measurements. [Complete results](results/scope_analysis.json) · [Replay](results/scope_replay.json) · [Interruption record](results/failures.json)

Each recipe and scope had its own p99 from 400 calibration replies. Each held-out cell had 200 replies per recipe over 20 paired blocks. The last column subtracts each scope’s local rate, then subtracts the whole-image increase from the KV + pad increase. Values are percentage points with 95% resampling intervals, using identical block draws across scopes.

| KV on host | Late, whole image | Late, KV + pad | Difference in increases |
| ---: | ---: | ---: | ---: |
| 0 MiB | 0.57% | 1.00% | local baselines |
| 100 MiB | 1.02% | 1.50% | +0.05 [−2.50, 2.72] |
| 250 MiB | 0.92% | 1.17% | −0.18 [−2.08, 1.80] |
| 500 MiB | 1.93% | 3.73% | +1.37 [−0.72, 3.53] |
| 1,024 MiB | 34.48% | 37.93% | +3.02 [1.23, 4.85] |
| 2,048 MiB | 100% | 100% | −0.43 [−1.63, 0.78] |

The table uses the 1:10:19 recipe mix. At 1,024 MiB all 200 scatter replies per scope were late. Whole-image bulk had 12/200 late versus 200/200 for KV + pad. The checkpointed chunk had only 3/200 and 4/200 late. A weighted average can therefore hide large recipe differences.

At **500 MiB**, scatter had only 5/200 late whole-image replies and 18/200 late KV + pad replies. The corresponding chances that a displaced reply took longer than a local one were **94.85%** and **92.81%**. The first of those fell to 58.97% in the live whole-image experiment. A slight shift can separate many pairs of isolated timings without reliably crossing a conservative deadline. Running under sustained inference changes the comparison substantially.

### What the lanes read

A separate instrumented replay recorded addresses only in private memory. It used the first 500 MiB held-out trial of each sparse recipe and scope in each of 20 blocks. The combined hash over all 80 traced replies matched the original measurements. We checked each lane’s slice and every chunk’s eight aligned 128-byte sectors. The table counts each distinct logical byte at most once per reply. The last column counts the union over 20 challenges against the **same frozen snapshot**.

| Sparse recipe and scope | Distinct share of all requested bytes | Distinct MiB read from the 500 MiB | Of those, live MiB | Lanes touching that subset | Subset covered after 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scatter, whole image | 97.42% | 25.53 | 22.92 | 37.50% | 64.96% |
| Scatter, KV + pad | 92.63% | 71.80 | 64.43 | 100% | 95.50% |
| Checkpointed chunk, whole image | 98.70% | 12.94 | 11.62 | 37.48% | 40.83% |
| Checkpointed chunk, KV + pad | 96.22% | 37.38 | 33.54 | 99.99% | 78.87% |

The large weights fill the first five of eight whole-image slices and part of the sixth. Only 1,584 of the 4,224 lanes can encounter KV there. In the narrower scope all 4,224 lanes can encounter KV, while repeated draws become more common. A lane can encounter the displaced region only occasionally and still count as touching it. For the narrower chunk chain, 99.99% of lanes touched it at least once but only 1.57% of individual lane rounds did.

The lead from concentrating the probes is **more distinct KV read for the same nominal sparse work**. Neither distinct addresses nor affected lane counts establish forced off-device transfers. The timings already include concurrent work and the memory hierarchy. [Address accounting](results/footprint_analysis.json) · [Data checks](scripts/analyze_footprint.py)

### Live scope selection with 500 MiB off device

The low bit of each new witness nonce selected either the whole image or just KV and the issuer pad. Both views directly addressed the serving tensors. The operator could choose neither the scope nor the rows. We kept the overall challenge rate at one per second on average. A new fully local reference on GPU 2 fixed six separate time limits before the placement test. The 20 paired blocks contained **1,872** replies. Independent, fully local replay matched all 2,220 reference and 2,383 placement replies, including those outside the paired blocks.

| Live scope and recipe | Late, local | Late, host | Local median, ms | Host median, ms | Chance host is slower, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole, bulk | 0/16 | 0/17 | 58.067 | 56.658 | 37.13% (22.57–54.76) |
| Whole, scatter | 2/151 | 2/138 | 4.295 | 4.362 | 59.98% (53.53–66.14) |
| Whole, chunk | 0/285 | 6/314 | 3.162 | 3.124 | 46.75% (41.64–52.06) |
| KV + pad, bulk | 0/9 | 0/14 | 20.828 | 20.441 | 33.33% (10.71–59.62) |
| KV + pad, scatter | 2/185 | 7/168 | 4.528 | 4.667 | 65.64% (58.47–72.35) |
| KV + pad, chunk | 3/275 | 4/300 | 3.162 | 3.134 | 47.67% (42.06–53.26) |

The host condition left an average of 425.5 MB of active KV off device. Active KV still on the GPU averaged 78.24% of non-weight capacity. **932 of 951 replies were on time** in this condition, compared with 914 of 921 in the fully local condition. Count a tie as half when comparing times. The 95% intervals resample paired blocks. The scatter comparison improved by 5.66 percentage points on the narrower scope, with an interval of −3.26 to +14.30 points for the improvement. The data do not establish that the narrower scope improves separation.

Using the prescribed recipe probabilities, lateness increased from 0.44% to 1.69% for the whole image and from 1.05% to 2.23% for KV plus pad. The difference between the two increases was −0.07 percentage points (95% interval −2.18 to +2.14). Among 20,000 paired resamples, 19,952 included every bulk cell. During the first 30 minutes the longest gap without a whole-image challenge was 14.30 s. For whole-image bulk alone it was **265.26 s**. Narrowing the scope reduces the opportunities to check weight storage.

[Design and limits](docs/live-scope.md) · [Measured scope effects](results/live_scope.json) · [Deadline comparisons](results/deadline_overlap.json)

### How much missing KV was visible during service?

We kept the two-scope protocol, the same six frozen limits, the same board and a separate GPU buffer equal to the displaced size. Each of 12 blocks tested all six sizes for 640 steps each, in a balanced randomized order. The scored period covered 2,238 replies. A separate GPU reproduced all 2,528 answers with fully local storage, including warmup and drain.

| Live KV on host | Late replies | Late rate | Extra late, points (95% interval) | ≥1 late in 10 s | ≥2 late in 10 s | Active on GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 MiB | 2/325 | 0.62% | — | 7.75% | 0.00% | 78.99% |
| 100 MiB | 4/328 | 1.22% | 0.60 (−0.90 to 1.93) | 14.10% | 0.00% | 79.39% |
| 250 MiB | 7/347 | 2.02% | 1.40 (0.34 to 2.50) | 27.12% | 3.76% | 79.13% |
| 500 MiB | 3/327 | 0.92% | 0.30 (−0.92 to 1.42) | 7.20% | 0.00% | 78.32% |
| 1,024 MiB | 139/396 | 35.10% | 34.49 (31.31 to 37.48) | 96.42% | 93.31% | 75.63% |
| 2,048 MiB | 362/515 | 70.29% | 69.68 (66.43 to 73.36) | 100.00% | 99.85% | 74.75% |

The first column is the size of the displaced KV allocation, which includes active and inactive positions. The last column credits only active KV on the device, as a fraction of all non-weight CUDA capacity, with transition intervals charged against it. At 500 MiB an average of 432.1 MB of active KV was on the host. For the ten-second columns, require the arrival and the completed answer to lie in the same interval of stable placement. Average over all possible such window starts within each block, then equally across blocks. These overlapping windows describe this trace. They are dependent observations.

The 500 MiB condition again looked much like the local control. The higher rate at 250 MiB came from seven late replies. The pattern below 1 GiB was irregular. Each comparison uses the same local control and a pointwise 95% resampling interval from 12 blocks. There is no basis here for assigning a precise capacity threshold.

At 1,024 MiB, **all 129 scatter replies** exceeded their limits and **none of 246 checkpointed chunk replies** did. At 2,048 MiB, whole-image bulk had 0/4 late while KV-only bulk had 9/9. Bulk counts are particularly small. The distinction between recipes matters. The 1 GiB and 2 GiB placements also increased matched serving time by 11.98% and 52.13% respectively after removing the measured switch and reply costs. A service that incurs this much change in ordinary inference is a different timing environment.

[Trial design](docs/live-sizes.md) · [Results and breakdown by recipe](results/live_sizes.json) · [Physical occupancy](results/sizes/coverage.json) · [Independent replay](results/sizes/replay.json)

## 6. Can one set of time limits be used across runs?

The first 30 minutes of three fresh, ordinary runs used exactly the same high-demand request stream and full-image recipes. Every KV page was local. GPU 0 had **0.98%** and **1.08%** late replies on separate runs. GPU 2 had **20.32%**. All three averaged about 79.17% active KV. The original GPU 0 calibration and the earlier placement run provide context.

| Run, first 1,800 s | Late, nonce clock | Local call outside GPU events, median | Same interval, p99 | At least 1 ms | Late and at least 1 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original local, GPU 0 | 16/1,808 | 0.378 ms | 0.665 ms | 0 | 0 |
| Alternating placement, GPU 2 | 5/1,790 | 0.370 ms | 0.782 ms | 1 | 0 |
| New local, GPU 0, first | 18/1,836 | 0.364 ms | 0.791 ms | 1 | 1 |
| New local, GPU 2 | 365/1,796 | 0.516 ms | 1.401 ms | 449 | 345 |
| New local, GPU 0, repeat | 20/1,856 | 0.381 ms | 0.662 ms | 1 | 1 |

All five rows use the frozen original limits. The alternating run here includes warmup and ends at 1,800 seconds. Section 4 compares the 20 complete paired blocks of that same run. The two samples overlap and have different endpoints. The first new GPU 0 service run completed. Its subsequent bare comparison was stopped and excluded. Both legs were restarted together.

On the new GPU 2 run, bulk had **0/79** late, scatter **95/601** and checkpointed chunk **270/1,116**. The slow local calls appeared more often after a longer gap between successive nonce issuances. For gaps under 250 ms, 7/389 calls spent at least 1 ms outside the GPU events. For gaps of at least three seconds it was 91/96. The first call has no preceding gap.

The interval outside the GPU events includes storage checks, key preparation, dispatch, synchronization and returning the digest. The logged times do not identify a cause. As a sensitivity calculation, replacing just this interval by the original per-recipe median would leave zero late replies on the new GPU 2 run and one on each new GPU 0 run. **No adjustment enters the witness scores.** The 1 ms diagnostic and the substitution were chosen after seeing the GPU 2 result. [Clock definitions](docs/clock-portability.md) · [Clock measurements](results/clock_analysis.json)

Combining many replies did not resolve this problem. The [rank rule](docs/rank-windows.md) flagged 4.73% and 5.81% of 30-second windows on the new all-local GPU 0 runs and 14.68% on the new all-local GPU 2 run. It had flagged none in either arm of the original 500 MiB placement study. A repeatable difference under controlled switching can be hard to distinguish from changes between otherwise ordinary service runs. [Results by duration](results/rank_windows.json)

## 7. What did an honest service pay?

Run the same Qwen3 workload once with the recorder and random challenges and once with the protocol buffers released. Check that the generated token streams match. Keep the 7,968-block arena, prefix caching and eager execution fixed. The two high-occupancy pairs reverse the order on different boards. Each leg generated 797,574 tokens. These pairs used the original settled-step protocol with a local CPU witness and a one-second mean challenge interval.

| Serving comparison | Bare tokens/s | Online tokens/s | Throughput loss |
| --- | ---: | ---: | ---: |
| GPU 0, online first | 341.06 | 336.58 | 1.32% |
| GPU 2, bare first | 352.74 | 344.84 | 2.24% |
| Both long-context pairs | 346.80 | 340.66 | **1.77%** |
| Mixed requests, 12 short pairs | 358.49 | 352.86 | 1.57% |

We divided total generated tokens by total wall time per condition. Serving includes the online commitments, bookkeeping, pauses and replies. The long-context pairs answered 4,690 random questions. The reply intervals alone consumed 0.57% of online time. The pooled loss rose to **2.18%** when we charged each leg for its own initialization and **2.20%** with the final consistency check as well. Loading and independently checking the weights, preparing the issuer corpus and private offline replay are separate costs. The short mixed comparison is especially sensitive to the choice to amortize initialization.

The preselected 2% goal was met on the pooled serving measure. One of the two individual pairs exceeded it. Two boards, with order and board confounded, give too little evidence for a deployment-wide upper bound. A supplementary long-context pair with a directory every 32 steps lost 1.96% during service. A single additional comparison cannot isolate the effect of this shorter interval.

[Long-context pairs](results/long_comparison.json) · [Short comparisons](results/service_analysis.json) · [32-step supplement](results/fresh/pair.json) · [Measurement code](scripts/pairs.py)

## 8. Pausing inference every four layers

The original service waited for a step to finish. The second version announces a commitment to the write schedule before each forward, then checks for a pause request before layer zero and after every four decoder layers. Once the service reports the step and layer, the witness chooses a fresh nonce and recipe. The claimed position, prior commitment and schedule are bound to that challenge. The GPU answers while the forward is held and resumes after sending the digest. The protocol asks for no acknowledgement on ordinary forward steps. The socket and independent witness process are local.

The witness receives commitments, digests and metadata. It sees the step, layer, timing and frequency of messages. It sees no token IDs, slot lists, activations, KV bytes or model parameters. This is a property of the implemented messages. The test uses reproducible synthetic inputs, no authenticated remote channel and no OS-level isolation between participants. It is not a formal privacy proof.

### How long does the witness wait?

Compare the first 30 minutes on GPU 0 with 1,808 arrivals in the original run and 1,850 in the four-layer run. The same 1 Hz exponential arrival law generated independent schedules. All times are milliseconds. Each row gives its own distribution.

| Witness interval | Step median | Layer median | Step p95 | Layer p95 | Step p99 | Layer p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Timer to nonce | 22.82 | 1.63 | 47.66 | 3.09 | 53.18 | 3.38 |
| Nonce to digest | 3.41 | 3.01 | 4.80 | 4.35 | 61.72 | 61.03 |
| Timer to digest | 27.05 | 4.85 | 56.58 | 7.34 | 104.20 | 62.90 |

Most of the difference came before the nonce was issued. In the new path the median pause request preceded nonce issuance by **1.52 ms** and the longest such interval was 3.63 ms. During this time the service knew a challenge was pending. Checking the resulting position against a commitment does not establish that the service used the first available gate. The median time from the timer to the digest fell substantially. At the 99th percentile the mix includes expensive bulk replies. The new implementation also changed socket handling, buffer preparation and storage checks, so these numbers measure the whole implementation change.

| Four-layer service | Count | GPU median | Nonce to digest | Timer to digest | Nonce clock, % of 3.9 TB/s | Timer clock, % of 3.9 TB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bulk | 58 | 60.038 | 60.203 | 61.680 | 42.16% | 41.15% |
| Scatter | 601 | 3.898 | 4.055 | 5.580 | 32.82% | 23.85% |
| Checkpointed chunk | 1,191 | 2.733 | 2.881 | 4.430 | 23.09% | 15.02% |

These medians use the same logical byte counts as the read controls in section 3. Faster pauses leave the bandwidth target open. The timer clock includes queueing, parking and witness communication. On that clock the sparse medians were under 6 ms. The full-image bulk response took over 60 ms.

A uniformly placed 100 ms interval contained both an arrival and its completed reply 9.16% of the time on the four-layer run versus 6.92% on the step run. The longest arrival gap on the four-layer run was 7.06 s. Faster responses help within an interval that gets a challenge. They cannot cover all the intervals between challenges.

[Design and timing assumptions](docs/layer-pause.md) · [Online measurement](results/layers/record.json) · [Witness log](results/layers/witness.jsonl)

### Cost of the four-layer path

The protocol and bare legs each generated the same 797,574 tokens. The bare leg, run second on the same board, finished in 2,338.23 seconds at 341.10 tokens/s. Measure the loss against this same reference as we include additional work.

| Four-layer throughput | Seconds | Tokens/s | Loss |
| --- | ---: | ---: | ---: |
| Serving with commitments and challenges | 2,372.85 | 336.13 | 1.46% |
| Also charge per-run initialization | 2,382.70 | 334.73 | 1.87% |
| Also charge the final consistency check | 2,383.54 | 334.62 | 1.90% |

These figures include per-forward schedule commitments and layer gates. The second row adds 9.86 s for the per-run setup, including validating issuer data and initializing the KV space. The third row also includes 0.83 s to check the layout, entire final KV directory and pad and to reconcile the transcript. None includes model loading, independently packing and comparing the weights, initial issuer provisioning, compiler warmup, generating evidence on a second GPU or privately checking that evidence.

This single pair clears the 2% serving target in the tested configuration. It does not show a reliable performance advantage over the original recorder. The original implementation itself varied from 1.32% to 2.24% across the two long comparisons. The high-occupancy measurements used synthetic, unshared prompts on a single local replica. [Comparison](results/layers/comparison.json) · [Service code](scripts/serve_layers.py)

### What the private replay actually established

GPU 2 reproduced all **2,424 answers**, 3,876,416 KV writes and 797,574 generated tokens recorded on GPU 0. For every announcement and reply it checked the actual physical destinations against the original recording. The replay sampled the image at the named boundary without pausing for a witness. Of the 2,424 responses, 2,125 were inside a forward. Every one of those showed distinguishable old and new values in the scheduled rows.

The replay checked **12,894,272 individual 4 KiB pieces**. Of these, 6,456,748 came from completed layers and 6,437,524 from layers yet to run. Two of the completed pieces happened to be byte-identical to their prior versions. The checker counted those as matching but indistinguishable. It still checked the two complete row digests. The replay confirms that the image can be explained at a partial update. The observer sees the digest and cannot infer which of these checks would pass on an untrusted recording.

In a **separate comparison between the old and new services**, the preplanned requests, order of writes, releases, logical positions, token inputs and outputs all matched. Their literal block numbers differed from the first forward. The new path warmed up the worker before recording. We have no isolated measurement of the effect of this warmup. After seeing the mismatch we tested whether a single mapping of block IDs held for the whole trace. All 7,967 usable blocks mapped one-to-one, with every within-block offset preserved across all 3,876,416 writes. No ID was the same in both runs. This supports a workload comparison. The services had different physical layouts. The independent replays within each experiment still checked the original IDs exactly.

Active KV averaged **79.18%** of non-weight CUDA capacity in the first 30 minutes. The separate output-based check credited 77.73%. Average witness traffic including both directions was 2,495 B/s, versus 1,720 B/s before. There were 53,080 schedule announcements and no ordinary acknowledgement waits. The witness log occupied 16.17 MB and private transitions occupied 295.99 MB. The CPU accounting chain again checked all 415 intervals, with a peak of 9.82 MB for the opening directory and at most 128 journal events. Keeping tensor evidence for a later draw is a separate expense. A pause exposed 10.37 MiB of KV on average to overwriting before the forward itself finished. Allowing one more complete forward raised this estimate to 31.25 MiB, with a maximum of 64 MiB per pending reply.

[Independent replay](results/layers/replay.json) · [Measured traffic and timings](results/layers/analysis.json) · [Accounting restarts](results/layers/retention.json) · [Cross-run comparison](scripts/analyze_layers.py)

### Would changing a small part of a row have changed a reply?

On a separate copy during private replay, replace the first scheduled token’s most recent four completed layers with the pre-forward version. That changes a region of 16 KiB. No change was attempted before layer zero. Every other case had some byte difference. Re-evaluate the ordinary kernel and compare the digest. A separate instrumented pass counts which 128-byte sectors the original answer read, including the scheduled pieces it only partly touched.

| Scheduled KV during pauses | All replies | 4 KiB pieces reached | 128 B sectors reached | Different digest / changed input |
| --- | ---: | ---: | ---: | ---: |
| Bulk | 74 | 100.00% | 100.00% | 69/69 |
| Scatter | 786 | 81.30% | 5.10% | 740/742 |
| Checkpointed chunk | 1,564 | 9.95% | 2.58% | 495/1,471 |

The first two percentages count unique pieces or sectors per reply within scheduled rows, then sum across replies. Reaching a piece means reading at least one of its 32 sectors. In this experiment a changed sector was read in exactly 1,304 cases and the digest changed in all 1,304. That leaves **978** changed inputs with the original digest. Those responses missed the changed sectors. This is a fixed, deliberately small substitution. It is not a detection probability for arbitrary modifications or a test of physical location. [Procedure](docs/layer-reach.md) · [Counts](results/layers/reach_summary.json)

## 9. What remains unproved

1. **Physical residence.** Assigning a value is different from forcing it to stay on one accelerator. Direct host reads let correct replies coexist with a reusable 500 MiB GPU allocation. The CUDA accounting gap itself also exceeds that size. The experiments provide no calibrated upper bound below one extra sequence.
2. **Continuous occupation.** Honest operation can pause quickly. Random challenges leave time intervals with no observation, and the witness does not independently establish the first physically available stopping point.
3. **Private verification.** The on-wire messages contain no tensors. The time-local CPU check still needs large private openings and accepts committed model outputs as inputs to the memory check. Efficient production of openings and confidential verification of inference remain separate problems.
4. **Operating cost.** The four-layer path met the 2% online target on one high-demand pair. Its verification costs, network effects and behavior under sustained production workloads remain unmeasured by that comparison.

For the next physical-residence experiment, the key question is how often an honest run and a run with 500 MiB displaced can be distinguished under calibration that transfers across runs. Keep reporting the honest rejection rate next to any detection rate. Improving attribution alone cannot close this gap.
