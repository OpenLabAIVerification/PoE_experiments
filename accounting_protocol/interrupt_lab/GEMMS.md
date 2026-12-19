# Repeated pauses in prefill and decode GEMMs · synthetic microbenchmarks

The [first comparison](README.md#faster-first-pass-with-repeatable-pauses) left two slow prefill projections. On an NVIDIA H100 NVL at 400 W (board c), a more specialized first pass brings both within our test goals of less than 2% median extra time and less than 200 µs for every **observed** pause. The decode vocabulary projection can also pause repeatedly. It misses the tighter goals of less than 1% and 100 µs across the demo's batch mix under sustained load.

These are isolated operations on synthetic tensors at Qwen3-32B dimensions. Serving, the witness, challenge computation and verification are outside the measurements. The two experiments below time the normal path and probe pauses in separate trials. A small or negative cost against stock can include gains from changing the underlying GEMM.

## Prefill at 8,192 rows

The FP8 GEMMs have a reduction length of 5,120. QKV has 10,240 output columns and gate-up has 51,200. Both use the installed vLLM operation as the reference. [The confirmation run](../results/interrupt_lab/interval/it02.json) used 61 paired rounds and 256 request sequences per shape, with up to five requests per sequence.

| Projection | Stock ms | With pauses enabled, ms | Paired change, % | Parks / issued | Local wait in µs, median / p99 / max |
|---|---:|---:|---:|---:|---:|
| QKV | 1.559 [1.451, 1.605] | 1.562 [1.459, 1.607] | +0.132 [0.108, 0.156] | 888 / 896 | 91.15 / 126.40 / 164.84 |
| Gate-up | 7.690 [7.517, 7.764] | 7.636 [7.477, 7.747] | −0.705 [−0.718, −0.693] | 1,046 / 1,047 | 95.47 / 132.86 / 158.70 |

Of 1,934 parks, 1,877 left work unfinished and 1,506 occurred on resumed passes. Both maxima occurred during resumes. First-pass waits reached 118.42 µs for QKV and 118.77 µs for gate-up. Nine issued requests missed the final gate. A caller would need a later gate to handle them. These sample maxima give no guarantee for a request spanning two operations.

### What made the difference

[The first sweep](interval/first.py) varied the number of complete output tiles allowed between checks. Checking every two tiles shortened the wait but increased the cost. [Moving the decision](interval/late.py) into the lane that issues the tensor memory accelerator (TMA) loads helped a little. Most of the gain came from [specializing the tile assignment](interval/direct.py). The regular grid allows a mask and shift to compute the same coordinates as the general scheduler. The final variant also moved polling to the last block, which has less work on these shapes.

| First pass and interval | QKV change, % | Gate-up change, % | QKV / gate-up max wait, µs |
|---|---:|---:|---:|
| Original, 8 | +2.706 [2.669, 2.777] | +1.648 [1.552, 1.741] | 312.67 / 309.49 |
| Original, 4 | +3.029 [2.983, 3.116] | +1.998 [1.912, 2.445] | 204.05 / 200.17 |
| Original, 2 | +3.757 [3.690, 3.950] | +2.769 [2.675, 3.000] | 153.27 / 164.78 |
| Later decision, 2 | +3.585 [3.531, 3.633] | +2.535 [2.387, 2.859] | 136.75 / 167.50 |
| Direct mapping, 2 | +0.177 [0.123, 0.203] | −0.666 [−0.768, −0.654] | 143.88 / 148.10 |
| Direct mapping, last block polls, 2 | +0.093 [0.078, 0.109] | −0.707 [−1.091, −0.701] | 157.32 / 148.75 |

Each sweep used 31 paired rounds and 96 sequences per shape and interval. The [existing continuation](resume/pp_resume_ext.py) still consumes the original tile cursors and uses the same check interval. The progress buffer occupies 2,048 device bytes. Forced cuts checked written prefixes, untouched suffixes and a five-pass graph. The confirmation repeated the experiment with the same input seed. Every checked final result matched the reference byte for byte.

## Decode vocabulary projection

The [earlier demo trace](../results/commit_time/dq2.json) supplied the batch histogram. [A standalone dispatch check](vocab/identify.py) matched the kernel symbol, grid and block dimensions of the BF16 linear layer and the preallocated matrix multiplication across all 27 sizes. Weighting by the 2,811 observed steps recovers the counts of all four recorded dispatches. This study concerns the final projection to 151,936 logits from 5,120 hidden values. It leaves the shorter FP8 layer projections unchanged.

[Splitting stock GEMM into ranges](vocab/bands.py) works without a custom multiplication kernel. At batch 27, eight groups cost +23.923% [19.319, 25.261] over stock and had a 93.41 µs maximum across 57 parks. Reading a mapped host word in every block was worse. At the same batch size, [that version](vocab/row_loop.py) with schedule `pipe` cost +359.000% [358.724, 359.319].

The selected [Triton kernel](vocab/bulk.py) uses TMA loads and [a device flag](vocab/relay.py) to relay requests. Schedule `k` assigns 128 vocabulary rows to each block, takes 128 reduction elements per iteration, uses four warps and five pipeline stages, and polls the host from one in 16 blocks. Each block either writes its complete logit range or marks it pending. The [conditional graph](resume/loop.cu) parks after submitted work drains and repeats for pending blocks. The mask and control buffer use 5,772 device bytes. Both experiments also use a small pinned request buffer. These counts exclude CUDA graph storage, compiler resources and driver allocations.

### Why the short run was misleading

The tuning sweep used batches 2, 15, 23 and 27. Two subsequent jobs covered every batch size with different synthetic inputs and batch orders. The compiled first and resume projections matched by shape across both jobs. The short job compared two schedules and the longer one ran only `k` alongside the stock control. The jobs therefore differ in load as well as length.

| Batch sizes and rounds per size | Stock µs | Interruptible µs | Paired change, % | Parks / issued | Local wait in µs, median / p99 / max |
|---|---:|---:|---:|---:|---:|
| [All, 31](../results/interrupt_lab/vocab/vall01.json) | 463.48 [461.60, 505.40] | 462.99 [460.71, 551.80] | −0.033 [−0.153, 9.025] | 4,543 / 4,603 | 45.58 / 79.61 / 513.03 |
| [All, 241](../results/interrupt_lab/vocab/vlong01.json) | 504.64 [491.08, 507.30] | 547.42 [498.62, 560.34] | +8.600 [1.420, 10.357] | 5,906 / 6,027 | 44.64 / 66.35 / 111.36 |
| 1–16, 241 | 486.07 [470.22, 489.71] | 489.25 [468.21, 496.93] | +0.629 [−0.463, 1.448] | 3,636 / 3,716 | 43.76 / 62.51 / 81.98 |
| 17–27, 241 | 517.87 [503.87, 519.66] | 587.18 [517.54, 603.69] | +13.046 [2.539, 16.140] | 2,270 / 2,311 | 46.21 / 73.14 / 111.36 |

For each round index, the time columns average the separate batch measurements weighted by the demo histogram. The change column summarizes the paired ratios of those averages. This estimates the projection cost for that mix under the test load. Actual serving interleaves many other operations. Pause counts and quantiles pool the observed requests without reweighting.

The short job went from −0.166% [−0.213, −0.112] in the first ten rounds to +9.818% [9.157, 10.393] in the last ten. Its median hid this change. In the longer job the median of stock versus a second stock capture was −0.004% [−0.074, 0.057]. Weighting per-shape median times instead gave +7.931% for the interruptible projection. The timings alone cannot tell us how much of the variation comes from clocks or power.

In the short run, 13 parks took at least 100 µs. The 513.026 µs outlier was a first-pass park at batch 4, requested 41.331 µs after enqueue returned, with work still pending. The original sender recorded no host polling gaps. The [instrumented sender](vocab/watch.py) in the longer run recorded the longest interval between host polls and the sender's thread CPU time. The only two waits of at least 100 µs were 111.362 µs at batch 27 and 104.341 µs at batch 25. Their longest host gaps were 0.17 and 0.18 µs. A long descheduling of the polling thread cannot explain these two waits. The earlier outlier remains unattributed.

### How much time comes from interruptibility?

[A separate comparison](vocab/ablate.py) removed the flag handling, conditional graph, mask and gate while retaining the same TMA tile dimensions, data types, loop and output layout. It checked the binary hashes of the interruptible projection against the long run. Each comparison had 121 paired rounds. These are three direct comparisons. Their medians need not add.

| Batch | Plain TMA vs stock, % | Interruptible vs plain TMA, % | Interruptible vs stock, % |
|---:|---:|---:|---:|
| 2 | −2.939 [−3.056, −2.806] | +2.650 [2.459, 2.816] | −0.334 [−0.545, −0.215] |
| 15 | −2.755 [−3.066, −2.389] | +3.801 [3.117, 4.208] | +0.578 [−0.038, 1.634] |
| 16 | −2.968 [−3.182, −2.573] | +3.765 [3.277, 4.118] | +0.649 [−0.140, 1.262] |
| 17 | −1.590 [−1.981, −0.756] | +4.642 [4.302, 4.942] | +2.794 [2.091, 4.069] |
| 23 | −0.544 [−1.913, 2.284] | +4.643 [2.693, 6.527] | +4.323 [0.581, 8.853] |
| 27 | +5.825 [−0.825, 7.978] | +8.947 [3.835, 10.175] | +14.313 [3.134, 17.591] |

The replacement itself can be slower at large batches. The extra cost of supporting pauses also changes with shape. The comparison includes any changes to compiler scheduling caused by adding control flow. It cannot isolate the time spent fetching a flag.

Three further sweeps used 61 paired rounds per shape with 96 request sequences each. Each included `k` because costs varied across runs. These are the batch 27 comparisons.

| Sweep | Paired change for k, % | Alternative and paired change, % | Max wait for k / alternative, µs |
|---|---:|---|---:|
| [More frequent host reads](vocab/stride.py) | +3.837 [1.248, 6.358] | Every 4 blocks, +10.159 [9.021, 12.193] | 79.02 / 80.82 |
| [Fewer host reads](vocab/sparse.py) | +10.092 [1.511, 12.828] | Every 128 blocks, +8.868 [1.668, 13.629] | 63.20 / 109.63 |
| [Share input loads](vocab/shared.py) | +5.696 [1.369, 10.268] | 192 columns, four stages, +4.305 [0.894, 8.509] | 64.64 / 116.10 |

## What transfers to other models

The reusable part is the division into independent output tiles, recording finished work and returning to a gate before replaying unfinished tiles. A split along the reduction dimension would also need to preserve or reconstruct partial sums and their rounding order. Model identity is secondary to matrix shape, layout, data type, scaling, fusion and the target GPU.

* **Prefill.** The direct mapping assumes 128 × 128 tiles, a two-block cluster along the row dimension, no swizzle and the original traversal order. The wrapper accepts only 4,096 rows for the reduced pilot or 8,192 rows for timing, the two tested output widths and a reduction length of 5,120. An irregular last chunk or a different projection needs a compatible scheduler or a fallback. Only full chunks were timed.
* **Decode.** The selected code accepts contiguous BF16 tensors, at most 32 input rows, a hidden width of 5,120 and a vocabulary width divisible by 128. It uses different tile heights on either side of 16 rows. Only rows 1 through 27 were timed. The plain library split is easier to port, but the library may choose a different reduction order. A quantized or sharded output head needs its own reference and checks.

For another model, use its actual local tensor dimensions after sharding, verify partial and final output bytes against its installed kernels and measure the batch distribution under sustained load. The most useful next experiment here is a faster large-batch decode projection with comparable pause coverage.

## Method and reproduction

CUDA events measured individual graph replays. In each round we shuffled comparisons, then timed both ABBA and BAAB orders, randomizing which came first. We summed each arm's four times to calculate the paired percent change. Brackets give the lower and upper quartiles around the median. Negative change means faster. The split-library and early blocked tests synchronized after each operation. Later tests queued the eight replays together after a stock warm-up call.

The [prefill](interval/run.py) and [decode](vocab/replay.py) tests issued local requests from a native thread after enqueue returned. The first request swept fractions of the candidate's median duration, with extra early requests for prefill. After each acknowledgment cleared, subsequent requests followed in 30–90 µs for prefill or 12–40 µs for decode. Decode used up to three requests per sequence, with 64 sequences per size in the short run and 96 in the long run. Each park held the request for 2 ms as a stand-in for a reply. The earlier split tests used a single prearmed request per replay.

Wait time starts at the host request and ends at the observed park. It excludes the hold, network and release-to-resume delay. It includes terminal parks after the output is complete. A request can miss the final gate, particularly when an isolated operation runs faster than in continuous timing. Misses have no observed wait and remain in the issued count. Deterministic decode tests checked partial logits, the pending mask and untouched output regions. Each stressed replay checked the complete output against BF16 linear and required the pending mask to clear.

From the repository root, run the CPU checks with Python assertions enabled and NumPy installed.

```bash
python accounting_protocol/interrupt_lab/interval/tables.py
python accounting_protocol/interrupt_lab/vocab/tables.py
```

For GPU reproduction use the [live software environment](../live/README.md#run-locally) with the matching vLLM and CUTLASS headers, Triton, CUDA toolkit, CUPTI and Compute Sanitizer. Set `POE_SCRATCH`, `POE_MODEL_CACHE`, `POE_BOARD_LABEL` and the allocated device index `GPU`. The shipped hardware checks expect board c. [The runner](gemms.sh) writes to a fresh scratch directory and runs each job through the [local scheduler](../live/job.sh). It uses the committed trace summary and synthetic tensors. No model worker or network is needed.

```bash
bash accounting_protocol/interrupt_lab/gemms.sh
```

## Job records

The reduced checks ran under Compute Sanitizer before timing. The stock dispatch job used the installed operations only. Each linked JSON includes the command, versions and source hashes. The tables also check generated prefill source digests and compare compiled decode kernels between the reduced and full runs.

| Study | Reduced memory check | Full job |
|---|---|---|
| Prefill interval | [imcheck01](../results/interrupt_lab/interval/imcheck01.json) `local-20261217-134411-2912134` | [im01](../results/interrupt_lab/interval/im01.json) `local-20261217-134435-2912309` |
| Later decision | [ilcheck01](../results/interrupt_lab/interval/ilcheck01.json) `local-20261217-134506-2913309` | [il01](../results/interrupt_lab/interval/il01.json) `local-20261217-134527-2913692` |
| Direct mapping | [ixcheck02](../results/interrupt_lab/interval/ixcheck02.json) `local-20261217-134949-2921810` | [ix02](../results/interrupt_lab/interval/ix02.json) `local-20261217-135010-2922135` |
| Last block polls | [itcheck01](../results/interrupt_lab/interval/itcheck01.json) `local-20261217-134902-2917999` | [it01](../results/interrupt_lab/interval/it01.json) `local-20261217-134923-2918647`<br>[it02](../results/interrupt_lab/interval/it02.json) `local-20261217-135253-2924708` |
| Decode stock dispatch | — | [vid01](../results/interrupt_lab/vocab/vid01.json) `local-20261217-134145-2908217` |
| Library ranges | [vbcheck01](../results/interrupt_lab/vocab/vbcheck01.json) `local-20261217-134335-2910274` | [vb01](../results/interrupt_lab/vocab/vb01.json) `local-20261217-134353-2910471` |
| Blocked ranges | [vtcheck01](../results/interrupt_lab/vocab/vtcheck01.json) `local-20261217-134612-2915064` | [vt01](../results/interrupt_lab/vocab/vt01.json) `local-20261217-134635-2915344` |
| Per-block polling | [vrcheck02](../results/interrupt_lab/vocab/vrcheck02.json) `local-20261217-135153-2923218` | [vr01](../results/interrupt_lab/vocab/vr01.json) `local-20261217-135211-2923433` |
| Device relay | [vscheck01](../results/interrupt_lab/vocab/vscheck01.json) `local-20261217-135324-2925438` | [vs01](../results/interrupt_lab/vocab/vs01.json) `local-20261217-135343-2925769` |
| TMA loads | [vmcheck01](../results/interrupt_lab/vocab/vmcheck01.json) `local-20261217-135446-2927614` | [vm01](../results/interrupt_lab/vocab/vm01.json) `local-20261217-135507-2927867` |
| TMA schedules | [vpcheck01](../results/interrupt_lab/vocab/vpcheck01.json) `local-20261217-135646-2931805` | [vp01](../results/interrupt_lab/vocab/vp01.json) `local-20261217-135706-2932143` |
| All batches | [vallcheck01](../results/interrupt_lab/vocab/vallcheck01.json) `local-20261217-135804-2935160` | [vall01](../results/interrupt_lab/vocab/vall01.json) `local-20261217-135821-2935446` |
| More host reads | [vwcheck01](../results/interrupt_lab/vocab/vwcheck01.json) `local-20261217-140313-2941427` | [vw01](../results/interrupt_lab/vocab/vw01.json) `local-20261217-140329-2941634` |
| Fewer host reads | [vqcheck01](../results/interrupt_lab/vocab/vqcheck01.json) `local-20261217-140438-2944275` | [vq01](../results/interrupt_lab/vocab/vq01.json) `local-20261217-140453-2944487` |
| Extended all batches | [vlongcheck01](../results/interrupt_lab/vocab/vlongcheck01.json) `local-20261217-140540-2947847` | [vlong01](../results/interrupt_lab/vocab/vlong01.json) `local-20261217-140601-2948216` |
| Wider tiles | [vgcheck01](../results/interrupt_lab/vocab/vgcheck01.json) `local-20261217-140832-2954511` | [vg01](../results/interrupt_lab/vocab/vg01.json) `local-20261217-140850-2954940` |
| Without pause logic | [vacheck02](../results/interrupt_lab/vocab/vacheck02.json) `local-20261217-141022-2958056` | [va01](../results/interrupt_lab/vocab/va01.json) `local-20261217-141036-2958184` |

## Differences from the measured code

Published rows retain their measured sources. In an earlier reduced decode check, the CUDA runtime returned an invalid device function error when the host graph builder tried to query launch parameters for a Triton driver kernel. The conditional graph never ran. The replacement verifies the node type and passes the block count from the binding. An initial reduced comparison with the plain kernel also failed a host output check because the test poisoned the output before asking an empty pending mask to resume. The corrected test marks every tile pending for that check. The published pilots completed with zero Memcheck errors. Neither failed test supplied a timing.

The sender diagnostics in the later decode jobs extend the host event record with the maximum polling gap and sender CPU time. The measured wait includes this instrumentation. The graph uses control words for diagnostics that a live responder would need to coordinate. No worker, protocol or verifier changes are part of these runs.
