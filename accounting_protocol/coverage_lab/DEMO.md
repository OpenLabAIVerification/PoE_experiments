# Qwen3-32B inference and full witness replay on one H100 NVL

[Open the offline report](../results/coverage_demo/report.html) to inspect an individual challenge, compare the prefill and decode distributions, or check a pause against the replayed state. The [hashing benchmarks](#how-much-time-went-into-hashing) compare prefill and decode. The report also opens directly to [hashing](../results/coverage_demo/report.html#hashing) or the [decode controls](../results/coverage_demo/report.html#ablation). Save the HTML locally if your repository viewer shows source.

This single-node simulation tests the [coverage schedule](README.md) with the existing accounting protocol. The question is whether a second worker can reproduce **every** observed response and commitment during real serving, including pauses halfway through a reset, transfer or layer. A stock comparison measures the cost across the entire worker.

## Result

The independent replay reproduced **all 1,502 replies, 5,742 step commitments and 3,478,176 token records** in the four timed live runs. Every ledger root matched on CPU and GPU. Every final output matched the corresponding live worker. Prefill throughput rose **4.45%** relative to stock. Decode throughput fell **8.20%**. The longest observed wait to start answering was **293.2 µs**. These maxima describe the sample at 4 Hz. They place no upper bound on a future arrival.

### Serving the same queues

Two interleaved pairs per role ran in separate processes on board c, NVIDIA H100 NVL at 400 W. Prefill ran stock, live, live, stock. Decode reversed the order. Rates and times show median [min, max]. Percentage changes are computed within pairs. The measure is forward tokens divided by serving seconds. Imported tokens are excluded from the count. Their transfer time stays on the clock.

| Role | Stock forward tokens/s | Live forward tokens/s | Paired throughput change | Stock elapsed, s | Live elapsed, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 6,091.45 [6,090.75, 6,092.14] | 6,362.42 [6,348.39, 6,376.45] | 4.45 [4.23, 4.67]% | 80.138 [80.129, 80.148] | 76.726 [76.557, 76.895] |
| Decode | 487.27 [487.06, 487.48] | 447.30 [446.70, 447.89] | −8.20 [−8.29, −8.12]% | 104.256 [104.211, 104.300] | 113.574 [113.422, 113.726] |

* Each prefill run processed 488,159 new and 561,152 imported tokens across 64 requests. All 64 first tokens matched stock. The synchronous worker took 60 steps and stock took 61. The custom worker finished 3.413 seconds earlier on average.
* Each decode run produced 50,801 tokens from 48 requests with 638,976 imported tokens. The live worker took 2,811 steps and stock took 2,813. It used 9.318 extra seconds, an elapsed time increase of 8.94% [8.84%, 9.04%]. The two runs of each configuration agreed on all output digests. **None of the 48 full sequences matched across stock and live.** The controls below examine the role of attention grouping. Verification checks the declared worker's outputs.

### Witness timing

| Role | Replies | Ready p50 / p99 / max, µs | GPU answer p50 / p99 / max, ms | Full p50 / p99 / max, ms |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 601 | 47.6 / 159.3 / 262.0 | 1.979 / 2.750 / 3.448 | 2.174 / 2.966 / 3.690 |
| Decode | 901 | 53.0 / 150.8 / 293.2 | 1.860 / 2.064 / 2.096 | 2.104 / 2.359 / 2.639 |

Readiness measures local receipt to the start of the answer. Full reply includes both local endpoints and the challenge computation. The GPU answer interval accounted for 0.796% [0.779%, 0.814%] of prefill time and 0.752% [0.707%, 0.796%] of decode time. These intervals include work that can overlap other activity.

| Visible state | Prefill replies | Prefill max ready, µs | Prefill max reply, ms | Decode replies | Decode max ready, µs | Decode max reply, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| between steps | 5 | 1.8 | 2.681 | 42 | 3.4 | 2.307 |
| decode preparation | 0 | — | — | 23 | 2.9 | 2.174 |
| reset | 8 | 141.0 | 2.827 | 4 | 69.3 | 2.179 |
| incoming KV | 14 | 97.5 | 2.761 | 15 | 127.6 | 2.317 |
| QKV | 32 | 172.6 | 2.764 | 41 | 61.5 | 2.300 |
| inside attention | 232 | 262.0 | 2.817 | 431 | 150.5 | 2.390 |
| after attention | 12 | 187.3 | 3.252 | 35 | 100.4 | 2.291 |
| output | 18 | 63.3 | 2.426 | 29 | 63.7 | 2.251 |
| gate-up | 196 | 161.4 | 2.998 | 166 | 162.8 | 2.639 |
| down | 81 | 84.1 | 3.119 | 90 | 109.0 | 2.334 |
| vocabulary | 0 | — | — | 6 | 77.2 | 2.260 |
| commit | 3 | 118.9 | 3.690 | 17 | 293.2 | 2.529 |
| after commit | 0 | — | — | 2 | 100.6 | 2.222 |

Each maximum is taken independently. The longest prefill reply, `pl2` challenge 21, reached a commitment gate in 118.9 µs and then took 3,448.2 µs on the GPU. The longest local wait was in decode. Both workloads received challenges during resets and transfers. The eager prefill FA3 implementation repeated 206 query groups. Six decode replies used the vocabulary gate, and 23 were served during preparation. Two decode challenges had to wait for the next commitment after passing the final gate.

### Comparison with the earlier live worker

The [original combined runs](../live/COMBINED.md) and [warmed runs](../tails/README.md#check-at-the-demo-rate) used the same board, inputs, output digests and 4 Hz mean rate. They used different arrival draws. The warmed runs also used the local host memory policy and startup priming used here. These are historical observations from separate jobs. They cannot isolate the effect of a specific change.

| Worker | Runs | Replies | Ready p99 / max, µs | Full p99 / max, ms | Ready ≥1 ms |
|---|---:|---:|---:|---:|---:|
| Original prefill | 2 | 569 | 3,094.8 / 37,509.9 | 6.792 / 43.231 | 14 |
| Warmed prefill | 1 | 279 | 1,915.8 / 8,618.0 | 4.165 / 10.757 | 4 |
| Coverage prefill | 2 | 601 | 159.3 / 262.0 | 2.966 / 3.690 | 0 |
| Original decode | 2 | 911 | 943.0 / 9,358.7 | 3.218 / 15.181 | 9 |
| Warmed decode | 1 | 449 | 885.9 / 1,262.8 | 3.078 / 3.456 | 2 |
| Coverage decode | 2 | 901 | 150.8 / 293.2 | 2.359 / 2.639 | 0 |

## Where the time went

### Decode controls

Two changes each accounted for about a third of the 9.318 extra seconds. The separate model gates added **2.869 seconds** (30.79%) with the pause flag clear. Enabling the rest of the live worker added **2.900 seconds** (31.12%). The change from asynchronous stock to the synchronous V1 control added **2.308 seconds** (24.77%), including differences in warmup and token collection.

With attention grouped and splits capped, the control reproduced **all 50,801 live tokens** with accounting disabled. With default attention on the same V1 runner, 45 of 48 first generated tokens agreed with live, yet none of the complete sequences agreed. The shared prefix was 17 [0, 93] tokens per request. These checks locate a source of divergence. They do not measure answer quality.

| Decode configuration | Elapsed, s | Change from row above, s | Match stock | Match live |
|---|---:|---:|---:|---:|
| Stock, async V2 | 104.256 [104.211, 104.300] | — | 48 | 0 |
| Synchronous V1, default attention | 106.563 [106.503, 106.624] | 2.308 [2.293, 2.323] | 45 | 0 |
| V1, grouped and capped FA3 | 107.338 [107.297, 107.379] | 0.774 [0.673, 0.875] | 0 | 48 |
| V1, model hooks without separate gates | 107.804 [107.802, 107.807] | 0.467 [0.423, 0.510] | 0 | 48 |
| V1, model hooks with gates | 110.674 [110.667, 110.680] | 2.869 [2.860, 2.879] | 0 | 48 |
| Live, complete protocol | 113.574 [113.422, 113.726] | 2.900 [2.741, 3.059] | 0 | 48 |

Each control used the same 48 requests, initial inputs, output budgets, batch sizes and host connector. Each observation used a fresh process. The four controls ran in the order shown, then in reverse. The endpoints come from the earlier timed comparison. Elapsed times and paired changes show medians [min, max]. Output matches count requests with identical complete sequences. The controls collected tokens for comparison, warmed 25 requests and left accounting off. Stock warmed six requests and used the asynchronous V2 runner. Differences between series can include drift.

* The [standard control](../live/decode_control.py) compares default attention with groups of four requests and a one-wave split cap. Grouping and the split cap change together. Greedy generation feeds each sampled token back into the next forward. A single difference can therefore change everything that follows.
* The [model controls](decode_cost.py) retain the same grouping and install the full model hooks, including the masked vocabulary projection. Both keep the pause flag clear. The first omits separate gate launches. The second includes them in the graph and at vocabulary checkpoints. The integrated polls within the vocabulary kernel remain in both. The launch counters cover capture and eager calls. Actual CUDA graph replay bypasses Python.
* The last increment combines the live connector, scheduler bookkeeping, pauses, reset and commitment work, challenge service and other differences between the control and live workers. Its size depends on the order in which the features were turned on.

From the observed batch sizes and [graph padding](../live/reply_stages.py), the gated control calls for 1,007,488 attention gates, 719,616 projection gates and 2,811 vocabulary gates. The computed attention counts match every step in the [earlier quiet trace](../results/commit_time/dq2.json). Dividing the paired time change by all **1,729,915 planned gate launches** gives **1.659 [1.653, 1.664] µs per launch**. This estimate includes effects on CUDA graph execution and scheduling. There was no kernel trace in this comparison.

| Control | First job | Second job |
|---|---|---|
| Synchronous V1, default attention | [local-20261217-215518-3313463](../results/coverage_demo/controls/default.json) | [local-20261217-222224-3322244](../results/coverage_demo/controls/default2.json) |
| V1, grouped and capped FA3 | [local-20261217-215856-3314813](../results/coverage_demo/controls/grouped.json) | [local-20261217-221838-3321498](../results/coverage_demo/controls/grouped2.json) |
| V1, model hooks without separate gates | [local-20261217-220242-3316793](../results/coverage_demo/controls/clear.json) | [local-20261217-221441-3320652](../results/coverage_demo/controls/clear2.json) |
| V1, model hooks with gates | [local-20261217-220637-3317609](../results/coverage_demo/controls/gates.json) | [local-20261217-221039-3319170](../results/coverage_demo/controls/gates2.json) |

### Intervals measured during serving

Seconds per run, median [min, max]. These clocks overlap. The connector also transfers incoming KV during stock serving. A paired difference for the whole queue cannot be decomposed by subtracting all the rows in this table.

| Interval | Prefill, s | Decode, s |
|---|---:|---:|
| GPU challenge answer | 0.611 [0.599, 0.623] | 0.854 [0.802, 0.906] |
| Incoming KV stream | 1.527 [1.527, 1.528] | 1.736 [1.735, 1.736] |
| KV reset stream | 0.549 [0.527, 0.571] | 0.374 [0.372, 0.376] |
| Host preparation and announcement | 0.481 [0.466, 0.495] | 0.946 [0.943, 0.949] |
| End of forward submission through commitment | 0.364 [0.362, 0.367] | 1.743 [1.715, 1.772] |
| Of that, after synchronization | 0.046 [0.046, 0.047] | 0.562 [0.552, 0.572] |

The [worker clocks](../live/online.py) charge the tail of any in-flight forward to the interval through commitment. That interval also includes publication, the ledger root, the stream synchronization, the chain commitment and evidence writes. The post-synchronization clock starts after the commitment kernels and chain computation return.

### How much time went into hashing?

The [earlier commitment timings](../commit_time/README.md#timing-the-commitment-calls) isolated the token records and the ledger root with CUDA events. The [reducer](demo_cost.py) checks that the two archived runs per role had the same inputs, outputs, bank, per-step forward, import and reset counts as the live runs above. The implementation then used unsplit record calls. The table shows **historical measurements**, as a percentage of the earlier live serving time, with medians [min, max].

| Earlier worker | Imported records | New records | Ledger root | GPU records + root | CPU commitment chain |
|---|---:|---:|---:|---:|---:|
| [Prefill](../results/commit_time/p1.json) · [repeat](../results/commit_time/p2.json) | 0.222 [0.221, 0.222] | 0.175 [0.175, 0.176] | 0.006 [0.006, 0.006] | 0.403 [0.402, 0.403] | 0.026 [0.025, 0.027] |
| [Decode](../results/commit_time/d1.json) · [repeat](../results/commit_time/d2.json) | 0.110 [0.109, 0.111] | 0.126 [0.124, 0.127] | 0.137 [0.136, 0.138] | 0.373 [0.369, 0.376] | 0.178 [0.155, 0.200] |

For the isolated [BLAKE3 kernel comparisons](../interrupt_lab/README.md#imported-and-new-records), see the [cost breakdown for new prefill records](../results/interrupt_lab/pn02.json). The record kernel fused KV and hidden-state hashes with header handling and record writes. It cannot provide a KV-only split. The earlier GPU records and root took 0.3038 [0.3026, 0.3050] s per prefill run and 0.4210 [0.4201, 0.4220] s per decode run. The latter is equivalent to 4.52% of this demo's extra decode time. A small total cost can still cause long waits when an entire batch has to finish before responding.

The current staged path has an [isolated benchmark](README.md#commitment) with synthetic tensor contents and real placements. The [nine rounds](../results/coverage_lab/publish/trace528b.json) measured both paths in alternating order. For decode, count every import or reset once. For the other steps, weight each clean batch size by the number of times it ran. This maps 102 placements onto the full decode schedule. Adding the separately timed CPU preparation to the call through commitment submission gives an **estimate** of 0.875 [0.874, 0.879] s per run, or 0.770% [0.770%, 0.774%] of live time and 9.388% [9.379%, 9.436%] of the time difference. These brackets are quartiles. The isolated benchmark omits some prefill reset shapes, so we skip that projection.

Run `python coverage_lab/demo_cost.py` from `accounting_protocol` to print just these comparisons. The timed demo itself measures the GPU challenge answer separately. That includes memory reads and response reduction. The staged commitment estimate includes hashing and publication. Neither the earlier hashing times nor the isolated timings can be added to the observed time difference. Scheduling and overlap can change the elapsed cost.

## Memory

The account includes challenged pages for weights, KV, ledger, hidden digests and filler. The measured free low point is sampled between steps. Extra CUDA usage compares live with paired stock after pinning the bank, before warmup and protocol setup. It includes engine, code loading and graph differences. Entries are in MiB, with median [min, max] for the last two columns. Each role's two live runs received the same account decision.

| Role | Challenged, MiB | Share | Remainder, MiB | Limit, MiB | Free at low, MiB | Extra before setup, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill | 90,208 | 94.13% | 5,622 | 5,641.44 | 150.56 [150.56, 150.56] | 1,562.00 [1,562.00, 1,562.00] |
| Decode | 91,808 | 95.80% | 4,022 | 4,051.44 | 140.56 [140.56, 140.56] | 1,132.00 [1,132.00, 1,132.00] |

Prefill challenged 480 MiB less than the earlier warmed worker. The [remainder breakdown](../live/remainder.py) shows 472 MiB more outside the PyTorch allocator, which includes context, graph executables, modules, library handles and other direct allocations. PyTorch's reported private graph pool was unchanged at 366 MiB. The isolated [persistent tensor estimate](README.md#explicit-memory-estimate) omits these other costs. These measurements do not identify the incremental cost of each kernel. Decode challenged 32 MiB less than the earlier warmed worker.

## What ran together

Prefill and decode ran separately on one board. Each served Qwen3-32B in vLLM with FP8 weights and KV, the repository's prose corpus, a pinned input bank and continuous batching. The engine allows up to 8,192 new tokens per batch. A prefill request can have a fresh prompt or extend an imported prefix. Decode receives prepared FP8 KV and a first token from the bank. The model's own prefix cache was disabled. The bank emulates a transfer between workers. There was no live network handoff.

The stock worker used vLLM's asynchronous V2 runner and the same host connector. Live used synchronous V1 and the [role-specific schedule](../live/combined.py) selected by `--combined --coverage`. Both ran with local host memory binding. The live [launcher](../tails/warm.py) primed both commitment paths and warmed larger decode batches. Stock used six warmup requests, live prefill used six and live decode used 25. Loading, compiling, pinning, warmup, setup and verification were outside the serving clock. The queue clock included admission, imports, forward passes, generation, resets, bookkeeping, commitments and challenge handling where applicable.

The live worker announced work before changing challenged bytes. It regenerated expired KV in groups of up to 64 slots, pulled imported KV in groups of 32 rows, and hashed the destination bytes. A pending reply used the previous ledger and hidden digests with exactly the visible prefix of KV writes. [Publication](../live/publication.py) prepared token records privately in groups of 528 before a short final commit. A request past the last gate waited for the new commitment.

Prefill used repeatable GEMMs, the eager retry path for custom FA3, the generated fused operation hooks and an eager submission window of two checkpoints. Decode used grouped, capped attention in CUDA graphs and could answer during preparation of an eligible step. Both used the masked vocabulary projection for the observed serving batches. The repository's [earlier graph failure](README.md#failure-record) concerns a removed FA3 retry implementation. The replacement reuses the one-wave device code and checks progress on the host.

### How verification works

The witness chose each nonce in a separate process. The worker bound a pending reply to its gate as specified in the [protocol](../SPEC.md). The scheduled challenge used the native two-lane responder. The exported summary and endpoint row retain the witness receipt separately from the private run directory. The witness and the prover shared this host. This procedure assumes a trusted copy of the receipt, the incoming bank, the calibration record and the pinned model and software.

The [complete replay](full_replay.py) opens a fresh model, authenticates the incoming bank, regenerates the filler, checks the public layout against genesis, and reads the entire sealed witness transcript. For each announced step it checks block ownership, token positions, slot expiry, active and inactive counts, and the announcement and commitment chain. It reconstructs the CPU ledger independently. It then executes the model once, checks greedy output tokens and their feedback, and recomputes every record and ledger root with the worker's original unsplit record and root path. The output comparison includes each request's last token, which never becomes a later forward input.

For repeated challenges during one forward, the verifier preserves the overwritten KV rows before and after the forward. In layer order it exposes the appropriate prefix of new bytes, computes the reference response for each witness nonce and restores the completed step. Resets and imports use the same prefix rule before the forward. Commitments and replies between steps are checked against the final image. Step replay time excludes worker construction and setup. It includes the model, token checks, records, CPU and GPU ledgers and challenge responses.

The original [window verifier](../live/audit.py) also checks selected replies in separate workers. Each run gets an independent random draw after the witness closes and its slowest reply. The [selection rule](demo_tables.py) adds observed reset, transfer, attention, vocabulary, commitment and between-step cases across each role. Overlap is counted once per run. These are additional checks of some of the same replies. They use the existing bounded reconstruction logic.

Both verifiers use plaintext inputs and the same model dispatch settings. This tests consistency of the recorded execution and the observed challenge responses. It provides no zero-knowledge proof, independent network timing, or exhaustive test of unobserved interruption points.

### Clocks and labels

* **Ready** starts when the local listener has received the complete request and ends when the responder can read the challenged image. It includes lock time, any wait for a commitment, and launch and pause time. It can include host stalls and retries.
* **GPU answer** is the event interval for the challenge and response reduction. **Answer on the host clock** includes completion handling. They overlap.
* **Full reply** runs from nonce issue to receipt of the response at the witness. The [endpoint calculation](../live/combined_endpoints.py) gives lower limits on pickup and return, plus shared uncertainty from different clock origins. The two lower limits, uncertainty, readiness and host answer sum to the witness duration per reply. Percentiles need not add.
* The step clock includes work through synchronization, then the remaining work through the end of the step. The native synchronization point is **after** commitment kernels. The time after synchronization alone cannot measure commitment cost. Reset and import event spans can overlap other work.
* Labels describe the state visible to a reply. The decode preparation label also uses the native observation of whether a park was necessary. The on-wire gate is shared with the first QKV projection. Python counters observe host dispatch and capture. They cannot count individual graph nodes during replay. The clocks do not isolate the delay from releasing a gate to the next useful GPU instruction.

The [CPU cross-check](check_workers.py) reconstructs the conservative activation declaration from the recorded forward and sampled row counts. It takes the larger of the residual plus gate/up tensors and the sampled hidden rows plus logits, with no credit for padding or fused intermediates. It also checks the time-weighted active and inactive KV counts and regenerates the serving exports from private evidence for a byte comparison. The activation workspace is accounted for by inference under [section 3.1](../SPEC.md#31-the-activation-workspace) and remains outside the directly challenged pages.

No CUPTI trace, per-kernel callback or new serving synchronization was enabled. The witness had no timeout or retry filter. All issued challenges are included. Timed distributions pool replies by role and exclude calibration, controls and verifier runs.

## Calibration and the rejected setup

The first pair of fixed-budget references compiled from source. Both completed and passed exhaustive replay. The first attempted live prefill comparison then rejected the memory profile at setup. It had loaded a cached compilation. The log shows `out-of-profile uncovered memory` before the witness started. There is no transcript or latency sample for that attempt. The earlier completed stock run is retained outside the comparison. A new interleaved series used fresh, independently verified fixed-budget references that loaded the cache.

| Preliminary work | Serving job | Full replay job | Commitments | Replies |
|---|---|---|---:|---:|
| [Prefill reference](../results/coverage_demo/reference/pc01.json) | local-20261217-201017-3205447 | local-20261217-202252-3209057 | 60 | 308 |
| [Decode reference](../results/coverage_demo/reference/dc01.json) | local-20261217-201622-3207307 | local-20261217-202822-3212898 | 2,811 | 467 |
| [Stock prefill](../results/coverage_demo/rounds/pb1.json) | local-20261217-203503-3226351 | — | — | — |
| [Rejected setup](../results/coverage_demo/validation/workers.json) | local-20261217-203812-3227746 | — | — | — |

The exact free memory on the failed attempt was never exported. The following **reconstruction** applies the existing sizing rule to the two successful prefill snapshots. The reference leaves room for observed growth and a margin. It rounds the challenged allocation down to a whole group. Values are in MiB. Estimated target and remainder describe a subsequent profiled worker under the stated snapshot. Both reference jobs themselves ran with fixed budgets.

| Snapshot | Reference used for sizing | Free before pad | Target challenged | Remainder | Limit including tolerance | Decision |
|---|---|---:|---:|---:|---:|---|
| Compiled | Compiled | 8,546.56 | 90,240 | 5,590 | 5,621.44 | Accept |
| Cached | Compiled | 8,524.56 | 90,208 | 5,622 | 5,621.44 | Reject |
| Cached | Cached | 8,524.56 | 90,208 | 5,622 | 5,641.44 | Accept |

The 22 MiB drop in free space moves the target down one 32 MiB group. With the earlier profile, the modeled excess is 0.56 MiB. This reproduces the rejection on the second snapshot. The difference between process starts does not isolate a causal effect of the cache. Neither the specification nor the sizing, tolerance or acceptance rules changed. The profile hashes bind each accepted schedule to its own reference.

### Verifier memory and launch diagnostics

Two preliminary prefill replays logged allocator warnings and continued. The first attempt to verify the profiled `pl2` run (job `local-20261217-212346-3254259`) stopped during the model forward. PyTorch requested 800 MiB with only 756.56 MiB free. The serving job had completed and its evidence was unchanged.

The [prefill verifier launcher](replay_prefill.py) now releases unused vLLM graph captures and cached allocator blocks after startup. This freed 820 MiB and 822 MiB in the two full profiled prefill replays. All 60 forwards per run used the same uncaptured, unpadded dispatch as the reference. The launcher fails before a forward if its dispatch would require a graph. It retains all challenged bytes, the full batch sizes and all original checks. Decode replays still use full CUDA graphs.

The first selective audit command (`local-20261217-214312-3285626`) put a diagnostic line in the receipt argument. Verification rejected it before engine startup. The launcher now checks the argument format and reads the retained receipt. The [worker diagnostics](../results/coverage_demo/validation/workers.json) keep the failed log digests separate from the successful jobs.

### Reduced device checks

Before the new series, the three [operator checks](operators.py) ran under NVIDIA memcheck on the same board. All outputs matched the references. The [sanitizer summary](../results/coverage_demo/validation/sanitizer.json) records zero errors for each job. The attention check forced multiple pauses in every tested group.

| Check | Job | Cases |
|---|---|---:|
| [Eager FA3](../results/coverage_lab/fa/eagercheck01.json) | local-20261217-200848-3204933 | 2 |
| [Masked vocabulary](../results/coverage_lab/vocab/maskcheck01.json) | local-20261217-200909-3205089 | 6 |
| [Fused bindings](../results/coverage_lab/fused/bindcheck01.json) | local-20261217-200920-3205187 | 6 |

## Runs and source records

All jobs used board c, NVIDIA H100 NVL at 400 W, with vLLM `0.28.1rc1.dev472+gd9105ea80` and PyTorch `2.13.0+cu129`. Every serving and replay row contains the exact job, command and source hashes. The custom FA3 build used revision `506341a143fcabd4bb79052a7605ada727d6b3f5` and CUTLASS `62750a2b75c802660e4894434dc55e839f322277`. The two fixed-budget jobs `pc02` and `dc02` checked CPU headers against GPU inputs before their results were used for memory profiles. Their times include those checks. All timed workers omitted them.

| Worker | Job | Steps | Seconds | Forward tokens/s | Full replay job | Matched replies | Replay, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [pc02](../results/coverage_demo/reference/pc02.json) | local-20261217-204018-3228558 | 60 | 76.685 | 6,365.78 | [local-20261217-204751-3231588](../results/coverage_demo/replay/pc02.json) | 300 | 82.732 |
| [pb2](../results/coverage_demo/rounds/pb2.json) | local-20261217-205513-3246540 | 61 | 80.129 | 6,092.14 | — | — | — |
| [pl2](../results/coverage_demo/rounds/pl2.json) | local-20261217-205825-3247696 | 60 | 76.557 | 6,376.45 | [local-20261217-213623-3282511](../results/coverage_demo/replay/pl2.json) | 307 | 82.484 |
| [pl3](../results/coverage_demo/rounds/pl3.json) | local-20261217-210150-3248609 | 60 | 76.895 | 6,348.39 | [local-20261217-213947-3284256](../results/coverage_demo/replay/pl3.json) | 294 | 82.651 |
| [pb3](../results/coverage_demo/rounds/pb3.json) | local-20261217-210516-3249509 | 61 | 80.148 | 6,090.75 | — | — | — |
| [dc02](../results/coverage_demo/reference/dc02.json) | local-20261217-204341-3229655 | 2,811 | 114.161 | 445.00 | [local-20261217-205115-3233866](../results/coverage_demo/replay/dc02.json) | 473 | 115.461 |
| [dl2](../results/coverage_demo/rounds/dl2.json) | local-20261217-210827-3250268 | 2,811 | 113.726 | 446.70 | [local-20261217-212839-3257433](../results/coverage_demo/replay/dl2.json) | 477 | 114.013 |
| [db2](../results/coverage_demo/rounds/db2.json) | local-20261217-211232-3251240 | 2,813 | 104.300 | 487.06 | — | — | — |
| [db3](../results/coverage_demo/rounds/db3.json) | local-20261217-211608-3252235 | 2,813 | 104.211 | 487.48 | — | — | — |
| [dl3](../results/coverage_demo/rounds/dl3.json) | local-20261217-211935-3253238 | 2,811 | 113.422 | 447.89 | [local-20261217-213219-3269772](../results/coverage_demo/replay/dl3.json) | 424 | 115.443 |

### Additional window checks

| Run | Audit job | Window checks | Records checked | Total rebuild, s |
| --- | ---: | ---: | ---: | ---: |
| [pl2](../results/coverage_demo/audits/pl2.json) | local-20261217-214354-3285953 | 3 | 204,745 | 26.877 |
| [pl3](../results/coverage_demo/audits/pl3.json) | local-20261217-214533-3287079 | 4 | 215,330 | 29.655 |
| [dl2](../results/coverage_demo/audits/dl2.json) | local-20261217-214717-3287911 | 5 | 1,672,756 | 188.605 |
| [dl3](../results/coverage_demo/audits/dl3.json) | local-20261217-215153-3304514 | 4 | 1,295,810 | 121.879 |

The 16 replies, including 4 independent random draws, rebuilt 3,388,641 records across overlapping windows. Two prefill examples show which bytes mattered. In `pl2`, reply 44 saw 34,880 of 35,840 slots reset. In `pl3`, reply 68 saw 2,304 of 20,480 incoming rows copied. The corresponding decode checks reached 1,664 of 7,744 resets in `dl2` and 1,696 of 8,192 incoming rows in `dl3`. Both verifiers kept the previous bytes in the untouched suffix when computing the challenge response.

Rebuild time excludes engine initialization and setup. The original selective verifier and the chronological verifier agree on the state at each sampled stop. The [worker diagnostics](../results/coverage_demo/validation/workers.json) also record logs by digest and any PyTorch allocator warnings without exposing private log contents.

## Reproducing the results

Run from `accounting_protocol` with the dependencies in the [live setup](../live/README.md#run-locally). The [public rows](../results/coverage_demo) and CPU analysis require no model download or GPU. The table script checks job identity, software and source hashes, dispatch, memory accounting, timing identities, pause prefixes, every recorded replay result and the cross-checks. The private evidence is required to recompute the model and cryptographic responses.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/live:$PWD/src" OMP_NUM_THREADS=4
python coverage_lab/demo_cost.py
python coverage_lab/demo_tables.py
python coverage_lab/demo_report.py | cmp - results/coverage_demo/report.html
python -m unittest discover -s coverage_lab -p 'test_*.py'
```

For new measurements use a single idle scheduled board, the [pinned FA3 sources](../fa3_stop/README.md), the corresponding CUTLASS submodule and the matching [generated worker cache](README.md#remaining-inference-work). Set `POE_BOARD_LABEL` to the board label from the repository. Set `GPU` to its index and `NODE` to the GPU-local NUMA node with enough available host memory. Use the same prepared bank across every process. If needed, create it once with `live/job.sh "$GPU" python live/prepare.py "$BANK" --count 32`. The branch uses the pinned vLLM runner and generated file signatures. A change of architecture, software or cache requires a separate compatibility check.

Before taking references, make sure both serving schedules have populated their compilation caches. On a new installation run the same fixed-budget commands once in a separate private directory, after memcheck. Use empty private directories for the reported series. Run the existing [reduced checks](../live/COMBINED.md#reproducing-the-comparison) for the underlying kernels and the following checks for the integrated replacements before measurement. Retain the logs and all raw openings, keys, prompts, records and bank files outside the repository. Each invocation of [job.sh](../live/job.sh) reserves the device and starts a fresh process. Stop after a GPU fault.

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/live:$PWD/src" OMP_NUM_THREADS=4
private=$(mktemp -d "$POE_SCRATCH/coverage.XXXXXXXX")
rows="$private/rows"
mkdir -p "$private/logs" "$rows/validation"
for op in attention vocabulary fused; do
    live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 \
        python -u coverage_lab/operators.py "$private/$op.json" --operator "$op" --check \
        > "$private/logs/$op.log" 2>&1
    grep 'ERROR SUMMARY: 0 errors' "$private/logs/$op.log"
done
args=("$GPU" "$NODE" "$BANK" "$private" "$rows")
export PREFILL_REF=pc02 DECODE_REF=dc02
bash coverage_lab/end_to_end.sh "${args[@]}" pc02 dc02
bash coverage_lab/check_all.sh "${args[@]}" pc02 dc02
bash coverage_lab/end_to_end.sh "${args[@]}" pb2 pl2 pl3 pb3 dl2 db2 db3 dl3
bash coverage_lab/check_all.sh "${args[@]}" dl2 dl3 pl2 pl3
bash coverage_lab/cross_check.sh "${args[@]}" pl2 pl3 dl2 dl3
bash coverage_lab/cross_check.sh "${args[@]}" default grouped clear gates gates2 clear2 grouped2 default2
python coverage_lab/check_workers.py "$rows" "$private/logs" "$rows/validation/workers.json"
export POE_COVERAGE_ROWS="$rows"
python coverage_lab/demo_tables.py
python coverage_lab/demo_report.py > "$private/report.html"
```

Use the same board label and software profile as the published rows for these checks. The [serving launcher](end_to_end.sh) exports only summary and relative timing rows. The [replay launcher](check_all.sh) compares each retained receipt with the endpoint export. The [cross-check launcher](cross_check.sh) runs the original window verifier and separate output controls. The controls collect token data privately and are excluded from throughput. The bundled report checks the archived operator logs and historical comparisons in addition to the worker rows. The override reads a new worker series and omits the archived comparisons. The historical numbers, random challenge times and audit samples are specific to their original jobs.

## Differences from the measured code

The serving program, dispatcher, CUDA and Triton kernels, protocol specification and acceptance rules match their recorded versions. Row files retain their original job IDs and source digests. The additional replay launcher only frees unused CUDA graphs in the profiled prefill verifier. The decode verifier always keeps its graph captures. The outer shell printed an error after the two successful decode verifier processes returned because the file had been updated for later prefill jobs. Both complete decode rows and their individual logs were checked independently.

The launch scripts reflect the final run names and the successful order. The first calibration pair, unused stock timing, failed profile check and failed prefill allocation remain recorded separately. The [historical timings](../commit_time/README.md) and [isolated benchmarks](README.md) describe their own implementations. The table and HTML generators run offline.
