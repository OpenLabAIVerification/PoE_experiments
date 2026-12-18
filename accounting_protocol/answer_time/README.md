# Why some replies take longer during Qwen3-32B serving

[Inspect the individual replies](../results/answer_time/report.html) · [Published demo](../coverage_lab/DEMO.md) · [Public rows](../results/answer_time) · [Job IDs](JOBS.md) · [Rebuild the tables](tables.py)

The [combined validation](../validation/README.md) runs the balanced challenge, first-block relay and allocator warmup together. Its [deadline calculator](../results/combined_validation/report.html) compares late replies with an illustrative memory budget.

**The longest published prefill replies spent the extra time inside the GPU challenge.** Fresh timing inside the memory kernel reproduced a similar tail. A low clock on the GPU's streaming multiprocessors (SMs) after prefill and occasionally uneven block placement both matter. Decode showed a mix of device work, readiness and delays at the local endpoints.

**There is a second, separate tail.** A response already waiting on the GPU can delay the block that relays a pause in a prefill matrix multiplication. Moving that check to the first block removed the millisecond waits in our controlled test. [Compare the first-pass timelines](../results/answer_time/report.html#admission) or [inspect the live cases](#direct-timestamps-in-the-prefill-worker).

**How much does this matter in ordinary serving?** At a mean 4 Hz, the [fresh runs without timing probes](#full-runs-without-timing-probes) reproduced an 8.256 ms reply in the released worker. Of that, 5.769 ms elapsed before the challenge could start. The combined experimental changes brought the longest observed prefill reply down to 3.297 ms in two runs. A wait before the first projection and GPU execution times close to 3 ms remained. Balanced placement lowered decode reply p99 from 2.346 to 2.180 ms.

**One fresh GPU allocation can hold up the listener.** A 52.127 ms reply spent 1.815 ms on the GPU. Three more observations at the same step and vocabulary gate had [launch waits of 28.712–99.810 ms](#a-long-wait-outside-the-recorded-park-interval). Both waits with allocation markers fell entirely inside allocation of the vocabulary output. [Warming the allocator](#warming-the-allocator) removed the new allocation at this step with no increase in peak memory. The original observation lacks the markers to identify its cause directly. [Compare the timelines](../results/answer_time/report.html#launchPanel).

**Inference can stall while replies stay fast.** A [query for free memory](#when-inference-stops-and-replies-continue) blocked for 4.582 and 5.481 seconds as a verifier on another GPU exited. The listener completed 489 challenges during those two calls. The longest took 2.042 ms.

The historical jobs saved a timer spanning the GPU challenge. They cannot tell us the clock or block placement of an individual old reply. This study separates measurements from the original jobs, fresh instrumented runs, controlled replays of the same challenges and fresh runs without probes. The worker, local witness and independent replay run on one host. There is no network leg to estimate. The protocol, released kernels and published results remain unchanged. The alternatives run only through this study's entry points. Unless stated otherwise, square brackets after a median give the 25th and 75th percentiles.

## What the published jobs actually timed

Each role ran twice on board c, an NVIDIA H100 NVL at 400 W, with a local witness issuing challenges at a mean 4 Hz. The [coverage demo](../coverage_lab/DEMO.md#runs-and-source-records) used real vLLM forwards and prepared KV. Each prefill run processed 488,159 new tokens across 64 requests. Each decode run produced 50,801 tokens across 48 requests. Values are pooled over replies, with linearly interpolated percentiles.

| Published jobs | Replies | GPU p50 / p99 / max, ms | Full p50 / p99 / max, ms | Full >3 ms |
|---|---:|---:|---:|---:|
| Prefill `pl2 pl3` | 601 | 1.979 / 2.750 / 3.448 | 2.174 / 2.966 / 3.690 | 4 |
| Decode `dl2 dl3` | 901 | 1.860 / 2.064 / 2.096 | 2.104 / 2.359 / 2.639 | 0 |

All published prefill replies over 3 ms are below. That cutoff describes this sample. The decode examples are the longest full reply and the largest lower bound on return time. All entries are microseconds.

| Run / challenge | Full | Pickup + return | Readiness | GPU | Host excess |
|---|---:|---:|---:|---:|---:|
| `pl2 / 21` | 3,689.8 | 114.2 | 118.9 | 3,448.2 | 8.5 |
| `pl3 / 171` | 3,252.3 | 123.8 | 187.3 | 2,932.1 | 9.1 |
| `pl3 / 66` | 3,151.5 | 117.2 | 32.5 | 2,993.4 | 8.4 |
| `pl3 / 6` | 3,118.9 | 95.4 | 26.6 | 2,989.2 | 7.8 |
| `dl2 / 205` | 2,638.6 | 464.5 | 99.8 | 2,068.3 | 6.1 |
| `dl2 / 140` | 2,390.2 | 481.6 | 40.1 | 1,862.1 | 6.4 |

Compare each component with its own pooled median for that role. The GPU had the largest increase for **all 7** prefill replies at or above the full-reply p99. For decode the GPU led in 7 of 10, readiness in one and the endpoints in two. In `dl2 / 205` pickup took at least 378.6 µs. In `dl2 / 140` return took at least 423.4 µs. Even a normal device time can coincide with a slow reply.

### Which clock measures what

A gate is a safe place to stop inference and answer on a consistent image of memory. To arm a pause the listener raises a host flag. When the GPU acknowledges it has stopped at a gate, the worker is parked. The first challenge kernel may already be waiting on the GPU at that point.

* **Pickup** runs from the witness timestamp on issuing a nonce to the listener receiving the complete frame (`t0`). **Return** runs from the listener observing completion (`t4`) to the witness receive timestamp. The witness may read before send returns. Using the end of send would smear time between these components.
* **Readiness** is `t3 − t0`. It includes coordination, launching a waiting graph when required and reaching a usable image. At a parked gate `t3` precedes permission to answer. On a stable image it can precede launch.
* **GPU** is the difference of two `%globaltimer` readings inside a single submitted CUDA graph. The [first kernel](../live/responder.py) stamps after observing permission. The last stamps after copying the response root into mapped memory and before publishing completion. No CPU work is required between these kernels. The interval includes device scheduling and stalls, kernel gaps, the memory challenge and the response root. The per-step commitment is separate.
* **Host excess** is `t4 − t3 − GPU`. It includes any launch time after `t3`, permission and completion visibility and any late polling. It measures elapsed time outside the device interval. It does not measure total CPU consumption.
* **Full** is pickup + readiness + GPU + host excess + return. These terms sum exactly before rounding. With the old [endpoint bounds](../live/combined_endpoints.py), the sum of pickup and return is exact, with a single unresolved offset for the split. Most new probed jobs saved the witness's monotonic origin separately, so we can also resolve each endpoint and check it against those bounds. We never subtract a GPU timestamp from a host timestamp.

### Independent timing of the kernels

The earlier [commit study](../commit_time/README.md) captured complete CUDA activity. The host implementation differed. The generated challenge device source matches byte for byte. [Activity matching](activity.py) checked graph identity, stream, launch order, shapes, missing records, start spacing and interval containment against the worker timer. All six launches matched for every reply. These data identify the expensive stage on that worker. The fresh runs below address the current worker.

| Earlier job | Replies | Memory kernel p50 / p99 / max, µs | Checkpoint root p50 / p99 / max, µs | Max summed gaps, µs | GPU vs memory time, Pearson r |
|---|---:|---:|---:|---:|---:|
| `pt1` prefill | 315 | 1,785.3 / 2,099.3 / 2,202.5 | 76.1 / 84.3 / 88.5 | 3.1 | 0.9974 |
| `dt1` decode | 448 | 1,795.3 / 1,959.0 / 1,969.1 | 54.8 / 58.5 / 62.2 | 2.9 | 0.9997 |

In the slowest 20 device intervals per role, the trace showed no overlapping worker computation or copies during the memory kernel apart from a parked gate. The profiler measures this worker only. The final hash of the checkpoint array is a small fraction of these intervals.

## Inside the live memory challenge

The diagnostic worker records one warp in every block before and after the original lane chain. It reads the SM identifier, elapsed cycles and device nanoseconds. The interval from the earliest sampled start to the latest sampled finish is a **lower bound on time inside the memory kernel**. It includes stalls. Other warps may finish later. The residual also contains work before the samples, launch gaps, the response root and publication. Records are downloaded after the listener stops.

Three examples illustrate why the tail has more than one component.

* In `pm2 / 203` the witness measured 3.680 ms. Pickup and return took 114.9 µs in total, readiness 228.5 µs and host excess 10.1 µs. The GPU measured 3.327 ms. Samples inside the memory kernel spanned 3.208 ms at 795 MHz. The last sample on the SM with three blocks ended 741.1 µs after the last sample on SMs with at most two.
* In `pm1 / 169` the witness measured 3.399 ms, the device measured 3.100 ms and the sampled memory span was 2.989 ms at 851 MHz. Three blocks ran on one SM concurrently. Its final sample ended 670.6 µs after the last sample on SMs with at most two blocks.
* In `pb1 / 125` the witness measured 3.487 ms, the device measured 3.171 ms and the sampled span was 2.976 ms at 645 MHz. Placement was even. Pickup took 27.0 µs, readiness 188.9 µs, host excess 11.4 µs and return 89.0 µs. A host delay cannot account for this kernel span.

For each reply we take the median across blocks of elapsed cycles divided by elapsed device time. This gives an effective SM clock over the sampled work. The ratio and duration share a denominator, so correlation alone would be weak evidence. The cycle counts, independent board observations and randomized experiments below provide separate checks.

### Context and clock speed

The prefill cap was 8,192 new tokens. The final partial step contained 4,831. The **mean query depth** is the average one-based token position over the newly evaluated queries on a step. It includes each query's own token. A step can span several requests. A high maximum position for one request need not imply high mean depth. The same schedule aggregates were checked against the authenticated evidence for both published prefill runs and every new prefill run.

| Mean query depth | Steps | Published replies | GPU p50 / p99 / max, ms | Full p50 / p99 / max, ms | Full >3 ms |
|---|---:|---:|---:|---:|---:|
| Below 8,192 | 22 | 161 | 2.148 / 2.991 / 3.448 | 2.363 / 3.192 / 3.690 | 4 |
| 8,192 to below 16,384 | 26 | 281 | 1.979 / 2.562 / 2.606 | 2.165 / 2.762 / 2.827 | 0 |
| At least 16,384 | 12 | 154 | 1.874 / 2.185 / 2.201 | 2.063 / 2.417 / 2.493 | 0 |

Five replies between steps have no pending step and are omitted here. The four long replies occurred at depths averaging 4,096.5 to 5,523.5 tokens. The time spent reaching a gate and the subsequent GPU answer time are different quantities.

The board also reported lower SM clocks **outside** replies. We excluded every listener interval with 5 ms on each side and took one median SM clock per step. In `pm1` the medians across the three groups were 1,005, 1,095 and 1,215 MHz. In `pm2` they were 1,020, 1,095 and 1,200 MHz. Both jobs sampled NVML about every 2 ms. The reported SM clock typically changed only every 100 ms. Its software power cap flag was set in 36,328 of 36,398 retained samples in the first job and 36,126 of 36,186 in the second. The memory clock read 2,619 MHz throughout. The flag was common during ordinary work too, so it cannot identify individual slow replies.

For replies with even placement in the two ordinary prefill probes, 43 ran below 900 MHz. The median GPU time was 2.431 ms [2.362, 2.514]. For 296 at or above 1,100 MHz it was 1.888 ms [1.852, 1.938]. The last sampled block actually used fewer cycles in the slow group, 1.972 million versus 2.066 million at the median. Different request mixes and recent work can change together. The controlled experiments below test timing for identical inputs.

### Uneven placement

The released launch assigns the memory challenge to 264 blocks on 132 SMs. A block uses eight warps. Sometimes three blocks run concurrently on one SM. We classified a triple only when all three sampled intervals overlapped on that SM. The lag compares its last finish with the last finish on SMs carrying at most two blocks.

| Ordinary probe | Concurrent triples / replies | Last sample on that SM | Lag median [quartiles], µs | GPU median with / without a triple, ms |
|---|---:|---:|---:|---:|
| Prefill `pm1 pm2` | 41 / 620 | 41 | 367.1 [220.2, 542.0] | 2.282 / 1.977 |
| Decode `dm1 dm2` | 208 / 951 | 208 | 165.4 [150.9, 180.5] | 1.995 / 1.850 |

All nine ordinary probed prefill replies above 3 ms had more than 2.5 ms inside the memory kernel. Six had a concurrent triple. The lag is an observed difference inside one launch. It does not predict the entire time saving from changing placement. In particular, changing the launch can change which block sees the slowest memory requests.

### Balancing the challenge

[The experimental launch](balance.py) uses 384 threads per block. The extra four warps exit after the block barrier. The original 256 threads compute the same lanes and checkpoints. Register allocation limits occupancy to two blocks per SM on this build. The worker checks that limit on startup. It leaves space for a parked gate. The experiment requires no new challenge buffers.

Each cell shows pooled median / p99 / maximum in milliseconds over two live rounds per role and launch at 4 Hz. Both launches in this comparison use probes. Every answer passed independent replay. Nonces and arrival times differ across runs.

| Inference | Launch | Replies | GPU | Witness | Full >3 ms |
|---|---|---:|---:|---:|---:|
| Prefill | Ordinary | 620 | 1.986 / 2.894 / 3.327 | 2.200 / 3.116 / 3.680 | 9 |
| Prefill | Balanced | 596 | 1.947 / 2.723 / 3.171 | 2.171 / 2.945 / 8.162 | 4 |
| Decode | Ordinary | 951 | 1.856 / 2.040 / 2.103 | 2.103 / 2.338 / 2.424 | 0 |
| Decode | Balanced | 914 | 1.838 / 1.917 / 1.937 | 2.079 / 2.204 / 2.347 | 0 |

All 596 prefill and 914 decode replies on the balanced launch used all SMs with two concurrent blocks each. There were no delayed blocks in those samples. In decode the number of GPU intervals over 2 ms went from 89 to zero. Prefill still had slow responses at low clocks and a distinct wait to pause described below.

## Replay the same memory, gate and nonce

The original evidence lets the independent verifier reconstruct each logical image, down to the effective nonce and gate. We selected all four long prefill cases and four shorter ones from the same gate families. Every trial poisoned the output buffers, ran a new response, checked the root against the witness and compared the full 20,275,200-byte checkpoint array to the verifier's reference. Physical addresses, arrival timing, the parked gate and the historical board state are not reconstructed.

**Did the same inputs stay slow?** After identical copy workloads the four long cases had median GPU times from 1.870 to 1.886 ms with probes. The shorter cases also ran near those times. The control changed the work preceding each response in random order within each of 36 blocks per case. The conditions included copies, short BF16 matrix multiplications, the same multiplications followed by rest and an idle interval. All ended in the same copies and stream drain. Even the slowest of the 1,440 probed trials took 2.114 ms on the GPU. The additional 1,152 unprobed trials in `r2u` and `r3u` had a median of 1.875 ms, p99 of 2.084 ms and maximum of 2.134 ms. The two probed jobs were `r2s` and `r3s`.

**Could host polling masquerade as a long GPU interval?** In an additional arm after the copies, the calling thread slept for 4 ms immediately after graph submission. Over 288 paired comparisons the median increase in wall time was 2,185.7 µs [2,167.0, 2,207.5]. The device change was 4.2 µs [−26.1, 34.3]. Brackets here and below are the 25th and 75th percentiles. The device timer excludes this kind of delayed pickup of the finished answer.

### Recent prefill work matters

Two `pl2` replies occurred at the same pre-commit gate. `21` was on step 5 and `184` on step 39. The verifier reran each original 8,192-token forward before challenging the same data. The same final copies and drain preceded every call. We compared every hidden row to the reference outside the timed interval. All 72 additional forwards in `r2h` and 216 in `r2d` matched.

In `r2h` with probes, `21` took 2.335 [2.218, 2.475] ms immediately after the forward at a median 894 MHz. Allowing 50 ms of rest moved it to 1.904 [1.882, 1.922] ms at 1,145 MHz. The last sampled warp's elapsed cycles went from a median 1.995 million to 2.108 million. It completed sooner despite using more cycles. All 18 paired comparisons favored the rested case. The median paired saving was 415.3 µs. For `184` the saving was 6.9 µs and only 10 of 18 pairs improved.

In `r2d` we used the **released responder** without block or listener probes. Each of 18 randomized blocks per challenge included every rest duration. Each row incurred a separate forward. The table shows GPU time for `21` and the paired difference from immediate submission. The last column is the GPU median for `184`.

| Requested rest | Measured median rest, µs | `21` GPU median [quartiles], ms | Paired saving, µs | Faster pairs / 18 | `184` GPU, ms |
|---|---:|---:|---:|---:|---:|
| Immediate | 1.8 | 2.472 [2.410, 2.644] | — | — | 1.876 |
| 250 µs | 315.0 | 2.489 [2.372, 2.740] | +59.8 | 11 | 1.875 |
| 1 ms | 1,064.8 | 2.579 [2.419, 2.717] | −41.3 | 9 | 1.877 |
| 3 ms | 3,071.3 | 2.587 [2.297, 2.719] | −8.7 | 9 | 1.873 |
| 10 ms | 10,073.5 | 2.411 [2.312, 2.554] | +104.5 | 12 | 1.878 |
| 50 ms | 50,110.0 | 1.919 [1.899, 1.928] | +547.0 | 18 | 1.880 |

The timing of the submission changes how long identical challenge work takes. Adding rest to a live response would cost much more than the saving. This control does not locate a precise recovery time, and even the 2.938 ms maximum immediately after the forward was below the historical 3.448 ms. The two steps had different request mixes. No hardware clocks or power limits were changed.

## Separate host delays

The earlier [listener experiments](../tails/README.md) recorded 44,314 replies at 48 Hz. Twelve had more than 1 ms of host excess in the answer phase. All had at least 3.311 ms of system CPU time in the bracketing interval, with no listener context switches there. In `tails/dd1 / 1345`, a 17.146 ms reply contained 1.861 ms on the GPU and 15.151 ms of listener system CPU time. These older conditions have a different challenge rate and memory policies.

A fresh decode control (`dk1 / 206`) spent 1,250.2 µs in pickup. A listener polling gap overlapped 1,232.4 µs of pickup. Over the whole 1,372.8 µs gap, the listener had one context switch and accumulated 1,313.4 µs less thread CPU than elapsed time. The 4.125 ms reply included 2.621 ms on the GPU, typical for that deliberately constrained launch. In a separate prefill control (`pk1 / 226`), readiness itself took 2,589.2 µs, with 2,564.2 µs between arming and observing the park.

We used NUMA memory binding on the live worker. Listener counters, polling gaps and witness run-queue measurements can separate some stalls. Witness scheduler accounting brackets the exchange and can include work on either side. A sleeping receiver does not accumulate run-queue time during sleep. No kernel-level evidence identifies a particular NUMA scan, driver call or OS routine as the cause of the original tail.

## A long wait before the challenge

Fresh prefill run `pb2` produced a much longer reply, challenge `263`. Independent replay accepted the response. The witness measured **8.162 ms**. Readiness took **5.835 ms**. The GPU challenge took only **2.134 ms**, of which the memory samples covered 1.989 ms. Both endpoints together took 183.0 µs and the host excess was 10.3 µs.

The graph launch took 25.3 µs. The listener saw the waiting GPU kernel start 2.5 µs after the launch returned. From arming to observing the park at gate `26802` it then took 5,801.4 µs. The listener accumulated 5,835.1 µs of thread CPU during readiness, with zero context switches or page faults recorded there. The witness had no recorded run-queue delay. This places the long wait before the challenge. The native gate label is shared by the projection and a fused caller. It cannot say which earlier work held up the park, or when the model thread submitted the next operation.


### Direct timestamps in the prefill worker

In `pf1` we added 76,680 host and CUDA event markers around projection, fusion and attention calls. At a mean 4 Hz all 332 answers reached readiness within 222.5 µs. A separate 16 Hz diagnostic (`pf2`) captured another outlier. The full reply for `226` took 8.173 ms. Its readiness took 5.702 ms and its GPU answer took 2.337 ms. The listener saw 5.668 ms from arming through the park.

The model thread had already submitted the gate-up projection at gate `29802` and the fused caller sharing that gate. The **whole 5.668 ms** came after both submissions. These ordering tests use the same host monotonic clock. The CUDA events put the first operation on the GPU close to arming. Their approximate alignment uses a start bracket per step and reports the offset at the end. Exact cross-domain timing is unnecessary to establish submission order.

The ping-pong kernel uses thread block clusters of two. At 8,192 rows it dispatches 132 persistent blocks. [One warp in the last block](../interrupt_lab/interval/direct.py) polls the mapped pause flag and relays it to the other blocks on the GPU. The prior [projection microbenchmark](../interrupt_lab/live_gemm/bench.py) raised the host flag after enqueue, without launching a waiting response graph. A challenge can also reach the GPU just **before** the next multiplication starts. If only 130 blocks start, the entire first wave can be unaware of the request.

We repeated the 16 Hz diagnostic with [the first pass of each relevant multiplication instrumented](relay_live.py). The only change between the two instrumented schedules was moving the host poll and initial relay clear to the first block. The trace records each block's initialization, the time its producer left the loop, its continuation cursor and the relay write, using the same GPU timer. It retains a separate progress vector per dispatch with 47,185,920 bytes of diagnostic storage. The plain candidate uses the original reusable buffer.

We flag a late block at 30 µs from the first observed start. This is a descriptive threshold. Each step and gate key is matched to the original host and stream markers. The key can have multiple replies. We report the number of passes separately and use the first park for that key. The stop cursor distinguishes a real interruption of the projection from a park at its ordinary end or a later fused operation.

The previous and new relay positions ran in the order last, first, first, last. Each recorded 7,552 direct first passes, covering gate-up and QKV at all 59 full steps. The partial step uses a different schedule. Across 15,104 marked dispatches per placement, we observed 783 genuine first-pass stops with the last block and 812 with the first. The four runs had identical model inputs. The witness generated fresh challenges in each.

| 16 Hz run | Relay block | Reply ID | Gate | First 130 started by, µs | Last pair started by, µs | Relayed at, µs | Wait to park, µs | Full reply, ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `px1` | Last | 294 | 37802 | 0.32 | 5,537.9 | 5,542.9 | 5,632.2 | 7.640 |
| `px1` | Last | 653 | 804 | 0.38 | 1,188.7 | 1,192.2 | 2,140.2 | 4.477 |
| `px1` | Last | 813 | 37802 | 0.67 | 5,833.1 | 5,838.6 | 5,895.3 | 8.492 |
| `py1` | First | 462 | 51802 | 0.29 | 54.7 | 3.7 | 120.9 | 2.443 |
| `py1` | First | 949 | 26804 | 0.45 | 54.8 | 3.9 | 114.6 | 2.598 |
| `py2` | First | 196 | 10802 | 0.61 | 55.6 | 4.4 | 124.3 | 3.109 |
| `px2` | Last | 755 | 804 | 0.42 | 1,157.2 | 1,160.6 | 1,425.6 | 3.798 |

This table includes every delayed final pair. Block times and the relay write are relative to the first block starting. The listener independently measures the wait from arming through observing the park. The two origins can differ. In `px1 / 653` at least 749.7 µs of the wait preceded the worker's first projection call. In `px1 / 813` all the marked calls for that gate had already been submitted. After the last block finally started it published the request in 5.5 µs. Only two blocks had any work left.

The result with an early relay explains why the final pair could then start sooner. The first 130 blocks could see the pause and exit quickly, freeing resources. All 132 blocks had continuation work in each of the three delayed cases with the new relay. The kernel made another pass after the response. `py2 / 196` still took over 3 ms, with 2.826 ms in the GPU challenge itself. Changing the pause relay has no direct effect on that work.

For the original placement the listener recorded 1,447 projection or fused parks in 2,473 replies. Four waits exceeded 250 µs, all four above 1 ms and all four coinciding with the late pair. Median / p99 / maximum were 75.4 / 147.6 / 5,895.3 µs. With the new relay the 1,442 such parks in 2,567 replies measured 78.5 / 135.9 / 170.9 µs. Total readiness across **all** gates peaked at 297.1 µs in the new runs. These are sample maxima. Three observed late pairs with the mitigation are too few to establish a failure rate.

These new traces establish a failure mechanism in live serving. The original `pb2 / 263` and `pk1 / 226` lacked per-block markers. Their waits, gate positions and the listener records are consistent with this mechanism. We cannot assign every microsecond in those specific jobs to it.

### Synthetic test of the launch order

[The isolated experiment](admission.py) uses the real serving projection on quantized synthetic activations and weights. Every output is compared byte for byte with stock vLLM. A small static fragmented image with 32 pages, 256 lanes and 24 rounds keeps the original response graph and waiting kernel. The input fed to the memory challenge and the amount of work after permission differ from live serving. This test measures **time to park**. It has no model or protocol receipt.

We randomized four conditions within each block. The ordinary condition measures a complete uninterrupted projection with CUDA events. A host-only probe raises a flag before submission. For the other two, a socket peer sends a fresh challenge either before submission or 50 µs after it returns. In the early condition the host waits until it sees the flag, then deliberately allows another 20 µs before enqueuing the projection. The native wait is measured by the listener from return of the response graph launch to observation of the park. That includes the artificial lead and projection submission when the listener goes first. The flag-only arm times the probe thread from setting the flag. The two clocks start at slightly different events.

We ran the two placements in first, last, last, first order. Each round contained 101 measured blocks plus one excluded warmup block. The following cells are median / p99 µs in 202 observations per condition and shape, without block probes. QKV multiplies an 8,192 × 5,120 matrix by a 5,120 × 10,240 matrix. Gate-up uses 51,200 output columns. All native responses matched the reference root. All requested interruptions below triggered a continuation and finished at the intended gate.

| Shape | Relay | Uninterrupted | Flag before | Challenge before | Challenge after |
|---|---|---:|---:|---:|---:|
| QKV | Last | 1,287 / 1,336 | 176 / 201 | **1,324 / 1,376** | 113 / 125 |
| QKV | First | 1,312 / 1,384 | 187 / 225 | **255 / 292** | 88 / 116 |
| Gate-up | Last | 5,838 / 6,041 | 173 / 205 | **5,834 / 5,997** | 76 / 124 |
| Gate-up | First | 5,829 / 6,321 | 187 / 226 | **253 / 282** | 86 / 114 |

In the early native condition all 404 original waits exceeded 1 ms. The longest of the corresponding 404 new waits was 328.3 µs. The smaller differences in the other columns go in both directions. The original host-only test misses the large delay even when the flag is raised ahead of time. The effect requires the launch order in this experiment.

Separate probed runs (`backt`, `frontt`) captured 101 blocks per shape. The final pair started late on every early native trial and on none of the other arms. The last-block relay started a median 1,153.5 µs after the first block in QKV, 5,649.6 µs in gate-up. The first-block relay started within 1.3 µs of the initial block even in the worst early native trial. This experiment isolates placement and launch order. It does not identify which hardware resource controls cluster admission or promise a particular issue order on another device.

We also timed uninterrupted work against stock FP8 CUTLASS on the same board. Each job interleaved two calls per implementation in alternating ABBA and BAAB blocks. The difference is the mean interruptible time divided by the mean stock time within that block, minus one. The table shows percentage median [quartiles] over 62 blocks per cell. These runs keep the GPU busy and can have different clocks from the randomized pause tests.

| Projection | Last relay vs stock | First relay vs stock |
|---|---:|---:|
| QKV | +0.303% [+0.081%, +0.394%] | +0.310% [+0.151%, +0.452%] |
| Gate-up | −0.699% [−0.709%, −0.689%] | −0.664% [−0.679%, −0.651%] |

The experiment found little change to ordinary cost on these shapes. These are tuned schedules for this model and chunk size. The results should not be extrapolated to arbitrary matrix dimensions.

## Full runs without timing probes

The following control keeps the published 4 Hz mean and the ordinary stage timers. There are no additional listener counters, CUDA events, per-block clocks or board samplers. The released worker is `u`, the balanced challenge launch is `v`, and the combination with the first-block relay is `z`. Only the prefill schedule has this relay. Verification ran separately from the timed jobs.

Independent replay checked all 3,581 replies and 11,604 steps in these ten rounds. Each row pools replies from two rounds. The three values are median / p99 / maximum. The throughput range uses the total number of new forward tokens divided by serving seconds in each round.

| Role / jobs | Replies | Readiness, µs | GPU, ms | Full, ms | Full >3 ms | Forward tokens/s, range |
|---|---:|---:|---:|---:|---:|---:|
| Prefill · `pu1 pu3` | 624 | 55.6 / 169.2 / 5,768.8 | 1.975 / 2.796 / 3.141 | 2.195 / 3.066 / 8.256 | 8 | 6,370.3–6,423.2 |
| Prefill · `pv1 pv2` | 588 | 43.4 / 166.8 / 1,845.6 | 1.965 / 2.762 / 3.037 | 2.183 / 3.006 / 3.885 | 7 | 6,345.3–6,371.8 |
| Prefill · `pz1 pz2` | 628 | 46.3 / 155.8 / 1,211.9 | 1.971 / 2.797 / 2.981 | 2.191 / 2.950 / 3.297 | 5 | 6,372.0–6,374.0 |
| Decode · `du1 du2` | 853 | 48.9 / 124.0 / 194.4 | 1.859 / 2.054 / 2.134 | 2.107 / 2.346 / 2.413 | 0 | 447.8–452.9 |
| Decode · `dv1 dv2` | 888 | 47.3 / 124.4 / 238.8 | 1.835 / 1.910 / 1.954 | 2.068 / 2.180 / 2.218 | 0 | 446.4–448.1 |

In `pu3 / 204` a reply took **8.256 ms**. Readiness alone took **5.769 ms** at gate `18802`, with 2.280 ms on the GPU, 7.5 µs of host excess and 199.8 µs at the endpoints. This reproduces the gate-up delay at the ordinary rate without instrumentation. It lacks per-block stamps, so the exact cause in that launch remains unobserved. The two shorter waits over a millisecond in `pv2` and `pz1` were at the very first projection. We investigate them below.

Balancing the decode launch reduced the number of GPU intervals over 2 ms from 105 to zero. Prefill GPU p99 stayed close to 2.8 ms in all three configurations. For throughput we paired the first completed rounds for each configuration, then the second. Relative to the released worker, balanced decode changed by −0.68% at the median (−1.06% to −0.31%). Prefill with both changes measured −0.37% (−0.80% to +0.06%). These comparisons include all accounting and challenge costs, with different random arrival counts and nonces. Two pairs cannot establish a sub-percent cost or a worst-case latency bound.

## Before the first projection

In the two fresh balanced prefill jobs with millisecond waits, both pauses were at gate `804`, the first QKV projection. The witness issued the nonce very early in the step. Times in this table are microseconds. Issuance is relative to the witness receiving the step announcement. The interval for permission to start uses the endpoint bounds. The last column is a range from six **separate** runs with host markers (`pf1 pf2 px1 px2 py1 py2`) at the same step.

| Run / reply | Step | Issue | Permission | Wait from launch return to park | First QKV call in traced runs |
|---|---:|---:|---:|---:|---:|
| `pz1 / 151` | 32 | 72.3 | 1,293.7–1,331.9 | 1,205.0 | 957.5–1,671.2 |
| `pv2 / 225` | 44 | 856.5 | 2,713.4–2,754.9 | 1,823.4 | 760.0–1,575.9 |

The waiting graph was seen running 6.9 and 6.4 µs after launch respectively. The time before the model thread first calls the projection can explain a substantial wait, particularly in `pz1` with the early relay. The job without the early relay could include both sources of delay. Neither job saved the actual submission timestamp. In the separate direct observation `px1 / 653`, both delays are visible on the same step.

[The entry experiment](entry.py) keeps the announced step, witness and nonce rule unchanged. We tested the existing gate `804` on a stable image during the preparation of a large prefill step. At this gate all announced resets and incoming rows must already be visible. No layer has written new KV. The synchronous model worker qualifies 23 of the 60 steps. None had incoming KV. Of those, 21 had no resets and the other two reset 3 or 12 slots. When there are resets, it waits on the existing stream event after the final reset. All other steps use the ordinary GPU gates.

The listener and worker open and close this interval under the same mutex used to claim a stable image during decode preparation. A nonce can already be waiting for a GPU gate at opening. In that case the worker submits an ordinary gate at once. The worker drains a stable claim before submitting the first QKV call. Later arrivals use the ordinary GPU gates. Model preparation can continue in parallel with a challenge on the stable image. We did not change the protocol, shorten the challenge or move the announcement.

The [synthetic test](entry_test.py) ran 101 randomized blocks, each with a fresh nonce in five conditions. The small fragmented image had 32 pages, 256 lanes and 24 rounds. The native roots and all checkpoints matched the independent implementation in all 505 trials. We inserted a 1 ms gap before an ordinary gate. The median / p99 time to readiness in microseconds was 1,014.5 / 1,017.6. If the nonce was already armed, opening the interval and submitting the immediate gate brought this to 14.2 / 17.0. For a nonce received inside the interval it was 0.09 / 0.28. All 101 arrivals after closing used the GPU gate. Of 101 arrivals racing the close, 89 had already claimed the stable state and the other 12 went to the GPU gate. A claim drained before the model thread could proceed.

**How much of the wait really precedes the projection?** We recorded host markers at the announcement and first QKV call, using the listener's monotonic clock. For the live control `pe1 / 993`, the listener received the nonce 1,017.5 µs before the first call of step 49. Readiness took 1,350.0 µs, GPU work 1,934.6 µs and the full reply 3,398.0 µs. The model thread spent about as much CPU time as wall time preparing that step. This wait started during ordinary model preparation. It cannot all be slow GEMM interruption.

Two natural arrivals with the stable gate open illustrate the overlap. In `ph1 / 342` the listener received the challenge 223.5 µs before the call on step 18. Readiness took 1.26 µs. The challenge ran on the stable image for 2,257.0 µs on the GPU. The model thread waited for the response before submitting QKV. The witness observed 2,472.1 µs in total. In `ph4 / 435` the listener received the challenge 1,486.1 µs before the same step's call. Readiness took 1.13 µs and GPU work took 2,050.4 µs. The worker spent 608.3 µs checking and closing the entry. Total reply time was 2,259.5 µs.

These were all three arrivals during the eligible preparation intervals out of 5,244 replies in four 16 Hz runs with ordinary preparation (`pe1 ph1 ph4 pe4`). This sample is small. A stable claim can precede graph launch. We also show the elapsed time **from receipt to observed completion minus GPU time**, which charges both readiness and host excess, including any launch after the decision. Those two stable replies needed 30.6 and 30.8 µs outside the GPU while the listener handled them.

Of the 5,244 replies, 239 arrived during [long intervals after commit synchronization](#when-inference-stops-and-replies-continue) on the model thread. Removing those arrivals leaves the same three examples among 5,005 replies. Use the arrival counts to illustrate exposure under this workload, with its particular input and reset mix.

### Positive control with a delayed first projection

In a separate set of four real serving rounds, we added an 18 ms host delay before input preparation on eligible steps. The witness continued to choose nonces independently at a mean 16 Hz. The order was open, ordinary, ordinary, open. We grouped every nonce received from the end of reset submission or entry opening through the first projection call, irrespective of where it was answered. [Explore the individual arrivals](../results/answer_time/report.html#preparation). Values are median / maximum over the arrivals in this interval.

| Jobs | Arrivals | Time left to first call, ms | Readiness, µs | Listener outside GPU, µs | Full reply, ms | Finished before call |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary `pe2 pe3` | 16 | 9.354 / 18.277 | 9,635.8 / 18,528.1 | 9,642.6 / 18,535.2 | 11.684 / 20.509 | 0 |
| Stable image `ph2 ph3` | 18 | 7.258 / 19.242 | 0.635 / 1.160 | 24.1 / 68.1 | 2.053 / 2.438 | 16 |

All 16 ordinary replies waited through the first call. Together they spent 168.513 ms of 172.751 ms of readiness before reaching that call. All 18 stable replies reached readiness before the call. The model thread drained the two claims still active when it arrived there. Arrival times differ between arms. The intervention isolates the period at risk, and these extended periods are excluded from all ordinary latency estimates.

## A long wait outside the recorded park interval

The longest reply in the 16 Hz control `pe1` was challenge `50`, at the vocabulary gate of step 2. The witness timed **52.127 ms**. Readiness alone accounted for **50.165 ms**. The GPU measured **1.815 ms**. That is a third location for a long delay.

We can narrow the interval even though this job had no listener probes. The listener took 0.18 µs to acquire the lock. After the launch returned it saw the waiting graph start within 1.88 µs and the park at 581.5 µs. The responder recorded no retries. This leaves **49.584 ms** split between receipt through the launch return marker, and observation of the park through permission to answer. Neither endpoint delivery nor device challenge execution can account for that interval. The 50 ms limit applies to a waiting GPU kernel, so proximity to that value alone does not demonstrate a timeout. We lack the absolute launch return time and thread CPU counters for this event.

A [separate, earlier decode trace](../tails/README.md#decode-and-cuda-launch-contention) illustrates what a similar residual can mean. In `tails/dc1 / 70` the residual was 46.513 ms. Direct markers measured 46.503 ms inside the launch bracket, with only 68.0 µs of listener CPU and one voluntary switch. A CUDA driver call on the worker thread, `cuKernelSetAttribute`, overlapped 46.433 ms. That decode job used a different warmup and schedule. It does not identify a driver call for the prefill outlier.

The separate model thread also lost time on the same step. From the first QKV call through the beginning of the next step's preparation, the thread used 1,276.717 ms of CPU over 1,345.676 ms of wall time. The difference was **68.959 ms**, compared with 0.020–0.148 ms at the same step in the other seven entry runs. Charging **all** that thread's CPU time to the shorter interval ending at commit synchronization still leaves at least 54.194 ms of wall time in that interval. Both calculations use the thread's own CPU clock and adjacent monotonic timestamps. The interval includes the entire forward pass. Sleeping, scheduling and waiting on a driver can all produce a gap here. These counters do not establish an overlap with the listener's wait.

### Timing three recurrences

The local job IDs put the start of two verification jobs on the same host about 0.96–2.05 seconds before receipt of `pe1 / 50`. The IDs give the UTC second of the launcher's check before it starts Python. We also allow the entire difference between the enclosing wall clock interval and the worker's monotonic interval on either side. This comparison assumes no wall clock adjustment during the job. The overlap suggested a way to reproduce the delay.

We added [host markers](launch_live.py) to the listener and model thread, with no CUDA activity collector. The listener bracket starts immediately before `cudaGraphLaunch` and ends after the success check and sequence update. It precedes arming the pause request. The model bracket begins on entry to the vocabulary projection and ends before making the first TMA descriptors. The probes keep the same device instruction sequence as the balanced challenge, use the first relay and keep ordinary GPU gates during preparation. The local witness ran at a mean 48 Hz.

The first two runs (`pw1 pw2`) yielded 8,756 replies with a maximum launch interval of 71.0 µs. The next four tested [shutdown of a separate verifier](#when-inference-stops-and-replies-continue). Then we started two fresh verifiers on other GPUs near the beginning of serving. We left the witness arrival process unchanged. In `pq5` the launchers started when the witness opened its log. The model thread spent 0.603 ms in setup for the second step's vocabulary projection. We advanced the start cue in `pq6` to account for the launchers' device checks. The corresponding interval grew to **82.410 ms**. We kept that cue and [timed the output allocation and flag clear separately](allocation.py) in `pa1`.

The [three timed recurrences](../results/answer_time/report.html#launchPanel) are below, alongside the original. Each answered on step 2 after one commit, at gate `64805`. Full reply time includes the two local endpoints. Launch is part of readiness. A dash means the call lacked a timer. All durations are in milliseconds.

| Job / reply | Full | Readiness | Launch | Listener CPU in launch | GPU challenge | Model setup | Output allocation |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pe1 / 50` | 52.127 | 50.165 | — | — | 1.815 | — | — |
| `pq6 / 118` | 49.574 | 47.642 | 47.074 | 0.071 | 1.784 | 82.410 | — |
| `pa1 / 141` | 102.251 | 100.309 | 99.810 | 0.075 | 1.798 | 118.317 | 118.000 |
| `pa2 / 135` | 31.335 | 29.405 | 28.712 | 0.068 | 1.780 | 98.175 | 97.723 |

All three listener launches recorded one voluntary context switch, no involuntary switch and no minor faults. Each launch fit wholly inside the corresponding model setup. In `pq6` setup started 35.123 ms before listener receipt, spanned 1.279 ms of model thread CPU and recorded six voluntary switches. Once that launch returned, the listener saw a park within 558 µs. None of the three runs retried. A launch can be blocked before a waiting kernel starts its timeout.

In `pa1`, the [output tensor](../live/vocabulary.py) for three rows of 151,936 BF16 values requested 911,616 bytes. The PyTorch allocator counters advanced by one device allocation and one small segment. Reserved memory rose by 2 MiB. This was the only output allocation among the 60 steps to request memory from the device allocator. Its CPU time was 0.816 ms with five voluntary switches. It began 18.185 ms before the listener received the nonce. The launch bracket ended 1.74 µs before the allocation bracket ended on the same clock. The flag clear took another 81.3 µs.

After the warmup controls below we returned to the original allocation path in `pa2`. Again exactly one device allocation occurred for the output and the reservation grew by 2 MiB. This time the listener received the nonce 68.988 ms into the 97.723 ms call. Its entire 28.712 ms launch fit inside the remaining time. The allocation bracket ended 21.25 µs after the launch bracket.

These were the only launches lasting at least a millisecond among 49,566 replies in the 12 prefill jobs with these launch markers. All three occurred around the second vocabulary projection. We targeted the startup timing in several of these jobs, so this fraction is unsuitable for estimating the frequency in ordinary serving.

The two direct observations locate the listener stall during allocation. The timers cannot identify a specific driver lock or a call in the other processes. The observations support the same explanation for `pe1` but cannot retroactively measure its launch.

### Warming the allocator

The [experimental launcher](allocation.py) optionally creates and releases one uninitialized output tensor before opening the witness. It uses as many complete BF16 rows as fit in 1 MiB, which for this vocabulary gives three rows. The tensor is gone before serving starts. The cache can reuse the storage without another device allocation. The real output tensor is still created by the original projection. We recorded allocator counters on both sides of each allocation and used separate timers for the output and the flag clear. We did not change sampling, the projection kernel or the response code.

The test kept two independent verifier startups on separate boards at the same early cue. The wrappers started 1.825–1.865 seconds before the first step, measured on the same host monotonic clock. The device availability checks and Python startup followed. Each serving job ran the full workload with fresh nonces. We compare the allocation directly even if no challenge arrived while it ran. The witness chooses when to challenge, so a change in maximum reply time alone would be a weak test of this intervention.

| Job in order | Warm | Step 2 output, µs | Output allocations from device | Replies | Slowest launch, ms | Full p50 / p99 / max, ms |
|---|---|---:|---:|---:|---:|---:|
| `pa1` | No | 118,000.1 | 1 | 4,113 | 99.810 | 2.086 / 2.933 / 102.251 |
| `pn1` | Yes | 16.0 | 0 | 4,115 | 0.161 | 2.082 / 2.891 / 3.263 |
| `pn2` | Yes | 18.2 | 0 | 3,940 | 0.050 | 2.081 / 2.903 / 3.173 |
| `pa2` | No | 97,723.4 | 1 | 4,010 | 28.712 | 2.068 / 2.840 / 31.335 |

PyTorch reported exactly the same peaks in all four live sections, 96,392,851,456 allocated bytes and 97,209,286,656 reserved bytes. The worker resets the peak counters before serving. These are allocator statistics during this workload. They exclude memory outside PyTorch and any peak before the listener starts.

The two warmed runs moved the 2 MiB reservation into setup. After the temporary tensor was released the amount of storage occupied by live tensors had returned to its prior value. None of the 120 vocabulary outputs needed a device allocation. The longest challenge launch among 8,055 replies took 161 µs. Neither warmed run had an arrival at the second step's vocabulary gate. This is evidence for removing the slow allocation, with no bound on future launch times.

Warmup leaves another source of interference. In `pn1` the subsequent free-memory query at step 2 blocked for 34.574 ms. All three challenges during that call finished within 1.974 ms. In `pn2` a similar query at step 7 blocked for 365.594 ms while 18 challenges completed within 2.072 ms. The distinction is important because that query runs after the new state has been published.

## When inference stops and replies continue

[Compare arrivals during each pause](../results/answer_time/report.html#post). The model worker records two timestamps after each forward. The first is just after the GPU stream synchronizes the commit and the second is at the end of the hook. Between them the [worker](../live/online.py) sends the commitment, finishes bookkeeping, queries free GPU memory and writes the step record. The native listener runs independently.

We checked this interval in every completed live run, selecting all intervals at least one second long. **None occurred in the ten uninstrumented 4 Hz comparisons.** In those 11,604 steps the longest interval was 13.300 ms. The two probed decode comparisons each had one multi-second interval. Excluding arrivals inside them changes the ordinary and balanced sample sizes from 951 and 914 to 934 and 892. Device p99 remains 2.040 and 1.917 ms respectively.

Across the diagnostic jobs, 1,844 challenges arrived in 15 such intervals. All used the newly committed image. Full reply median / p99 / maximum were 1.938 / 2.045 / 2.230 ms. The listener observed completion inside the interval for 1,843 of them. One crossed the end of the hook.

We bracketed the calls on the model thread and ran four more 48 Hz prefill jobs. In the first and fourth, an independent replay on another device finished while the worker was serving. In the middle two, the worker ran alone. Each job made 60 calls to [`torch.cuda.mem_get_info()`](../live/online.py). This telemetry tracks the low point in available memory between steps. We kept it enabled in all four runs.

| Job | Overlapping replay | Query median [quartiles], µs | Longest query, ms | Model thread CPU during that call, ms | Replies during a query over 1 s | Their longest time, ms |
|---|---|---:|---:|---:|---:|---:|
| `pq1` | `pw1` | 251.2 [163.8, 261.5] | 4,581.744 | 0.480 | 209 | 2.042 |
| `pq2` | None | 268.7 [262.7, 270.7] | 0.277 | 0.277 | 0 | — |
| `pq3` | None | 253.3 [161.2, 267.6] | 0.281 | 0.281 | 0 | — |
| `pq4` | `pw2` | 267.4 [257.7, 269.7] | 5,480.957 | 0.437 | 280 | 2.011 |

One query in each overlap run blocked for seconds. Both calls recorded one voluntary context switch, no involuntary switch and no minor faults. Both started after the other job had produced its replay result. They returned **4.55 and 4.58 ms** before the job wrapper finished. All 489 challenges received during those calls had completed on the listener by the time the query returned. In each call even the slowest graph launch took under 28 µs.

This identifies the blocking call and links both stalls to the time of replay teardown on another GPU. These measurements do not identify a particular driver lock or establish where every earlier gap occurred. Keep replay separate from throughput measurement. A deployment could move this free-memory observation off the critical path if it can give up an exact sample after every step. The experiment retains the original telemetry throughout.

## Controls and excluded attempts

Reserving 81,920 bytes of extra shared memory per block also limited occupancy to two blocks. The compiled chain instructions matched the corresponding unrestricted builds. During every parked reply of `pk1` and `dk1` the samples used fewer than 132 SMs and the final two blocks began after another sampled block finished. All 337 parked prefill and 383 parked decode replies showed that delay. In the 2 and 55 stable replies respectively it never happened. The affected runs had GPU medians of 3.076 ms and 2.625 ms. This method made the tail worse. It remains a diagnostic control.

Two attempts to capture CUDA activity in the current live process yielded no usable timing. The new prefill collector returned no records. With context-specific collection enabled, the decode process reported an asynchronous unspecified launch failure at synchronization in the vocabulary read. Neither the originating kernel nor the collector's role in the failure was established. The run was stopped. After a device health check, subsequent jobs used the per-block probes or ran without probes. The [checks file](../results/answer_time/checks.json) lists the excluded job IDs and log hashes. The successful archived traces above are separate, earlier jobs with the same short tags.


A separate synthetic pilot (`last3`) timed out waiting for a reply. The harness could submit both its single projection and fallback gate before the listener raised the flag. There was then no next step to service the request. The failing arm was not recorded. We added an explicit wait for either arming or a reply before the fallback and repeated every synthetic condition, including the reduced checks. None of the pilot timings enter the estimates.

The first verification process for `dv2` terminated after reporting 750 of 2,811 steps and 154 replies checked. That process produced no accepted verification record. We kept its log and restarted verification at the beginning against the original receipt.

### A challenge at shutdown

The second ordinary prefill attempt (`pu2`) ended with an open challenge. The sealed log contained 60 commits and 312 completed replies. The next arrival was due 6,156.9 µs after the final commit and issued 6,324.6 µs after it. The listener recorded no completion for that challenge. The live worker rejected the incomplete exchange. We exclude the whole attempt, including the completed replies. There is no response latency to assign to the last nonce.

[The worker](../live/online.py) stops its listener before sending the close frame. [The local witness](../src/witness_proc.py) may still issue a challenge until it reads that frame, then seals its log even if a reply is outstanding. A [CPU framing test](test_close.py) reproduces the open log by leaving a post-commit nonce queued at shutdown. Answering it first yields a complete exchange. This test uses placeholder bytes and the witness's designated test schedule. The failed run lacks a timestamp for listener shutdown, so we cannot tell whether that nonce reached the listener before it stopped. A coordinated drain of outstanding challenges at shutdown remains open.

## What the tests establish

The new live data covers 46 accepted serving jobs, 74,204 verified answers and 27,519 replayed steps. This count includes timing probes and deliberate interventions. Use the [ten ordinary rounds](#full-runs-without-timing-probes) for the comparison at 4 Hz. Replaying a receipt again for concurrent load contributes no additional serving samples.

All measured live jobs used the combined coverage plan and the same prepared workload, including every commitment and response. For each job an independent process checked the receipt, recreated the model and memory state, recomputed the ledger and responses, and compared the model outputs and token records. The CPU exporter also checks the step schedule, the job and evidence hashes, the generated projection variants, the responder binaries and the stage arithmetic before retaining relative durations. The [job index](JOBS.md) distinguishes fresh measurements, diagnostic controls, reconstructed trials and earlier sources. Replay is a plaintext consistency check.

The original published tail is real device time. The later study demonstrates two ways the memory calculation can take longer and a separate way the worker can take longer to pause. It does not identify a unique cause for each old challenge. We did not isolate a particular driver routine or OS task, change the power limit, establish a deadline, measure a network connection or test a different model. The same issue could appear in other schedules with a single late polling block. That remains an open question.

## Running it

From `accounting_protocol`, the public tables, tests and self-contained HTML need only Python and NumPy. Download and open the HTML locally if the code hosting service displays its source.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
python answer_time/test_cpu.py
python answer_time/tables.py
python answer_time/tables.py --jobs | cmp - answer_time/JOBS.md
scratch=$(mktemp -d)
python answer_time/report.py --out "$scratch/report.html"
cmp results/answer_time/report.html "$scratch/report.html"
```

For new measurements use the [demo environment, inputs, calibration and previously tested inference kernels](../coverage_lab/DEMO.md#reproducing-the-results). In that environment, `CUDA_VISIBLE_DEVICES='' python answer_time/test_close.py` runs the separate CPU framing control. The serving board, power limit and software stack are part of the conditions. Use one job per idle device through [the local launcher](../live/job.sh) with memory bound to its NUMA node. Use new run directories. The runner stops on an error. A device fault calls for stopping and investigating the affected board.

Run the reduced responder checks before timing any changed implementation. Checks 5 and 6 verify both variants of the balanced launch. Checks 7 and 8 build that same device code with a new host entry point or listener brackets. The other tests cover the probe and the shared memory control with and without probes. The original implementation was already checked in the published work.

```bash
umask 077
export POE_BOARD_LABEL=check
export PYTHONPATH="$PWD/live:$PWD/src" OMP_NUM_THREADS=4
private=$(mktemp -d "$POE_SCRATCH/answer.XXXXXXXX")
mkdir -p "$private/logs"
check_responder() {
    local name=$1
    shift
    live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 86 \
        python -u "$@" "$private/$name.json" >"$private/logs/$name.log" 2>&1
    grep 'ERROR SUMMARY: 0 errors' "$private/logs/$name.log"
}
check_responder check1 answer_time/check.py
check_responder check2 answer_time/check.py --limit
check_responder check3 answer_time/check.py
check_responder check4 answer_time/launch.py --check-graph
check_responder check5 answer_time/balance.py --sampled --check-graph
check_responder check6 answer_time/balance.py --check-graph
check_responder check7 answer_time/entry.py --open --check-graph
check_responder check8 answer_time/launch_live.py --check-graph
```

Run the synthetic tests on otherwise idle boards. Each reduced job uses a smaller projection, the real relay and a host pause probe. Memcheck can serialize CUDA calls, so those checks exclude the arm that waits for a future signal on a different stream. The live responder has its own reduced tests above.

```bash
mkdir -p "$private/admission"
relay_test() {
    local tag=$1
    shift
    local prefix=() label='board c'
    if [[ $tag == sc* ]]; then
        label=check
        prefix=(compute-sanitizer --tool memcheck --error-exitcode 86)
    fi
    POE_BOARD_LABEL="$label" live/job.sh "$GPU" numactl --membind="$NODE" \
        "${prefix[@]}" python -u answer_time/admission.py \
        "$private/admission/$tag.json" "$@" >"$private/logs/$tag.log" 2>&1
    if [[ $tag == sc* ]]; then
        grep 'ERROR SUMMARY: 0 errors' "$private/logs/$tag.log"
    fi
}
relay_test sc1 --small --rounds 1 --relay last
relay_test sc2 --small --rounds 1 --relay last --trace
relay_test sc3 --small --rounds 1 --relay first
relay_test sc4 --small --rounds 1 --relay first --trace
relay_test front1 --relay first --rounds 101
relay_test back1 --relay last --rounds 101
relay_test back2 --relay last --rounds 101 --seed 944
relay_test front2 --relay first --rounds 101 --seed 944
relay_test backt --relay last --trace --rounds 101
relay_test frontt --relay first --trace --rounds 101
POE_BOARD_LABEL='board c' live/job.sh "$GPU" numactl --membind="$NODE" \
    python -u answer_time/entry_test.py "$private/entry-test.json" --rounds 101 \
    >"$private/logs/entry-test.log" 2>&1
```

Use the anonymized `POE_BOARD_LABEL` and the matching `GPU` and `NODE` for serving, and a separate verifier job on a free board. The tags select the role, implementation and round. These commands show the serving order for completed jobs, followed by serial exhaustive verification. For diagnostic measurements, one or two replays could overlap another live job on separate devices. The ten fresh rounds at 4 Hz without probes all ran separately from verification. We replaced the rejected `pu2` with `pu3`. Controls and repeats ran between some pairs. The exact sequences and timings are in the job metadata. Each process starts fresh.

```bash
study=(bash answer_time/study.sh "$GPU" "$NODE" "$BANK" "$private")
export POE_BOARD_LABEL='board c'
runs=(pm1 dm1 pk1 dk1 pb1 db1 db2 pb2 dm2 pm2 pf1 pf2 px1 py1 py2 px2
      pu1 dv1 pv1 pz1 du1 pz2 du2 pv2 dv2 pu3
      pe1 ph1 ph2 pe2 pe3 ph3 ph4 pe4)
"${study[@]}" live "${runs[@]}" pw1 pw2
POE_BOARD_LABEL=verifier bash answer_time/study.sh "$VERIFY_GPU" "$VERIFY_NODE" \
    "$BANK" "$private" verify "${runs[@]}"
```

The runs below locate delays in the memory query. In each outer round a replay job on another GPU started about 40 seconds before the instrumented worker. The two middle rounds ran without replays. The timing target is to have replay exit during the live part of the serving job. Verify the actual overlap from the recorded clocks. The markers in `paired.py` run outside the verifier and span from noticing the result file to the return of the job wrapper. Replays use other GPUs on the same host.

```bash
paired_close() {
    local run=$1 ref=$2 pid
    POE_BOARD_LABEL=verifier python -u answer_time/paired.py "$VERIFY_GPU" "$VERIFY_NODE" \
        "$BANK" "$private" "$ref" &
    pid=$!
    sleep 40
    "${study[@]}" live "$run"
    wait "$pid"
}
paired_close pq1 pw1
"${study[@]}" live pq2 pq3
paired_close pq4 pw2
```

For the separate startup test use two idle verification devices on that host. In the first round, start the verifiers when the new witness opens its log. For subsequent rounds aim a little earlier to account for the device availability check. The cue we used on this pinned build was four seconds after a log message in warmup. This changes the launch times without controlling any challenge nonce or gate. Check the observed offsets after the run.

The allocation comparison maintains that load with a second full replay of `pq6` in a separate directory for each round that needs it. Those replays use new job IDs, the same recorded evidence and the same receipt. They contribute no new serving replies. Complete the series with verification of the last worker.

```bash
prefill_with_verifiers() {
    local run=$1 a=$2 b=$3 main first second status=0 other="$private"
    if [[ $run == pn* || $run == pa2 ]]; then
        other="$private/companions/$run"
        mkdir -p "$other/endpoints"
        ln -s "$private/$b" "$other/$b"
        ln -s "$private/endpoints/$b.json" "$other/endpoints/$b.json"
    fi
    test ! -e "$private/$run"
    POE_BOARD_LABEL='board c' bash answer_time/study.sh "$GPU" "$NODE" "$BANK" "$private" live "$run" &
    main=$!
    while [[ ! -e "$private/$run/witness.log" ]]; do
        if ! kill -0 "$main" 2>/dev/null; then wait "$main"; return 1; fi
        if [[ $run != pq5 ]] && grep -q 'Passing raw prompts' "$private/logs/$run.log" 2>/dev/null; then
            sleep 4
            break
        fi
        sleep 0.02
    done
    POE_BOARD_LABEL=verifier python -u answer_time/paired.py "$VERIFY_GPU" "$VERIFY_NODE" \
        "$BANK" "$private" "$a" &
    first=$!
    POE_BOARD_LABEL='verifier 2' python -u answer_time/paired.py "$SECOND_GPU" "$SECOND_NODE" \
        "$BANK" "$other" "$b" &
    second=$!
    wait "$main" || status=$?
    wait "$first" || status=$?
    wait "$second" || status=$?
    return "$status"
}
prefill_with_verifiers pq5 pq1 pq2
prefill_with_verifiers pq6 pq3 pq4
prefill_with_verifiers pa1 pq5 pq6
prefill_with_verifiers pn1 pa1 pq6
prefill_with_verifiers pn2 pn1 pq6
prefill_with_verifiers pa2 pn2 pq6
POE_BOARD_LABEL=verifier bash answer_time/study.sh "$VERIFY_GPU" "$VERIFY_NODE" \
    "$BANK" "$private" verify pa2
```

The historical challenges require the original private openings, raw timing and input bank. A fresh live run produces different nonces. Set `DEMO_PRIVATE` to the original evidence directory containing `pl2` and `pl3`. Each replay checks the original receipt before repeating any responses.

```bash
export DEMO_PRIVATE
SEED=701 "${study[@]}" repeat r2s
SEED=857 "${study[@]}" repeat r2h
SEED=703 "${study[@]}" repeat r3s
SEED=858 "${study[@]}" repeat r2d
SEED=704 "${study[@]}" repeat r3u
SEED=702 "${study[@]}" repeat r2u
```

[The private export](export.py) also needs the archived `older/commit-timing` and `older/rare-latency` subdirectories, the locally built responder modules and the earlier Git objects. With those available, run `python answer_time/export.py "$private" "$private/rows" --demo "$DEMO_PRIVATE"` with CUDA hidden. This is a one-time extraction of the evidence for this study. Public readers can reproduce the analysis from the stripped rows without the original images, secrets, absolute clock values, trace symbols or private logs.

### Files

* [Study runner](study.sh), [initial probe](clock_live.py), [subsequent worker](probe_live.py), [witness timing](witness_clock.py), [SM clock samples](cycles.py) and [NVML observer](monitor.py).
* [Ordinary probe checks](check.py), [shared memory limit](limit.py), [plain limit check](launch.py) and [balanced launch](balance.py).
* [Forward submission markers](feed.py), [host and stream timing](progress.py), [relay timing](relay.py) and [live projection stamps](relay_live.py).
* [Synthetic arrival-order test](admission.py), [per-grid checks](admission_rows.py), [relay tables](relay_tables.py) and [unprobed combination](candidate.py).
* [First prefill gate](entry.py), [synthetic test of opening and closing](entry_test.py) and [preparation timing](entry_rows.py).
* [Host launch markers](launch_live.py), [launch intervals](launch_rows.py) and [CPU close test](test_close.py).
* [Timing after synchronization](post_live.py), [independent replay lifetime](paired.py) and [comparison with listener arrivals](post_rows.py).
* [Projection allocation and allocator warmup](allocation.py) and [intersections with challenge launches](allocation_rows.py).
* [Same-input trials](condition.py) and [repeated forwards](history.py).
* [Activity matching](activity.py), [timing validation](metrics.py), [export](export.py), [tests](test_cpu.py), [tables](tables.py), [report generator](report.py) and [template](template.html).

## Differences from the measured code

The early concurrent replay observations used the [launcher](study.sh) at `25432329208db0d584286592bc55397c336e02cc`. The subsequent change adds the two tags for the allocation comparison. The exporter checks both revisions. The observer that times replay runs outside the measured process.

The serving and protocol sources are unchanged. The instrumentation, alternate challenge launches and relay selection are confined to this study. GPU experiments use their own entry points. The dispatch recorded for each live variant is checked against its generated kernel source digest. The first reduced probe wrapper preceded the option for the shared memory limit. `check3` reran that configuration with the current wrapper and the same generated CUDA digest. The first repeated-forward experiment used the history wrapper at `e01736a86ca864c5a705edf90bef220fffe491d1`. The current wrapper adds the unprobed rest sweep and keeps the original measured branch. The analysis and display code run offline.
