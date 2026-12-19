# Pausing during KV transfers, commitment and inference

For the complete worker, see [inference and full witness replay](DEMO.md). For the isolated benchmarks, [explore commitment latency](../results/coverage_lab/report.html) in a browser. The standalone chart opens on the slow decode request. Select a run, arrival time and endpoint to compare the paired distributions.

## What works today

The existing [combined demo](../live/COMBINED.md) already commits every step. This experiment asks how much of that work can pause and which bytes the verifier should see during a pause. The experimental worker uses `--combined --coverage` for prefill or decode. The ordinary combined path and [protocol specification](../SPEC.md) are unchanged.

**The first reduced test of a conditional FA3 graph failed under memcheck.** The graph was removed. The [subsequent validation](DEMO.md) uses eager FA3 retries and covers the integrated worker, fresh memory calibration and replay. The isolated timings below describe individual operations. They cannot establish a full-worker latency guarantee.

| Area | Evidence in this study | Integrated check in the follow-up |
|---|---|---|
| Imported KV and commitment | Archived CPU replay, isolated GPU correctness, interleaved timing and forced arrivals | Worker dispatch and a fresh computation of every committed record |
| Fused prefill and vocabulary | Static checks on the archived worker, offline compilation, CPU dispatch tests and earlier kernel measurements | Reduced memcheck, dispatch counts and output verification |
| FA3 retries | CPU simulations with the existing one-wave entry point | Forced pauses, eager retries and workload throughput. The individual cost of stream synchronization remains open |
| Replay boundaries | CPU schedule replay, synthetic marker images and malformed transcripts | Fresh worker verification at the observed pauses |

## Can an imported prefix reuse a commitment?

The [round-one layout](https://github.com/NaciCankaya/hardware_rounding_error_zkp_poc/blob/main/poc/r1.py) allows a later proof to refer to an earlier request. Its [opening logic](https://github.com/NaciCankaya/hardware_rounding_error_zkp_poc/blob/main/poc/b3commit.py) authenticates pieces of a flat message containing tokens, hidden states and layer-ordered BF16 inputs. Here a receiver needs a keyed record for each token, including its own physical slot, FP8 KV in the pool and a zero-output digest for an import. A previous root cannot supply those records.

[CPU replay](import_reuse.py) read the immutable bank, cached per-token KV digests under each run's own record key, rebuilt the imported records, and checked every announcement, ledger root and commitment. The existing forward records were retained. This did not recompute the model. The connector imports external prefixes or prefill output from a local pinned bank. The engine's own prefix cache is disabled.

| Archive | Steps | Imported rows | Repeated source rows | Repeat share | Repeats in a different slot | Identical records |
|---|---:|---:|---:|---:|---:|---:|
| [Prefill](../results/commit_time/p1.json) | 60 | 561,152 | 135,168 | 24.09% | 135,152 | 0 |
| [Decode](../results/commit_time/d1.json) | 2,811 | 638,976 | 212,992 | 33.33% | 212,944 | 0 |

For each source the test also streamed the layers in order, changed the key, moved the slot, reversed the layer order and flipped one destination byte. Ordered streaming gave the same digest. The cached source digest could still reproduce the old record after the simulated corruption. Hashing the destination caught it. The [worker](../live/publication.py) therefore hashes the resident bytes, including repeated imports. These percentages describe potential source-side reuse under a same-key, immutable-source assumption. They do not measure avoided work on the receiver.

## KV transfers

The [connector](../live/transfer.py) reconciles the announced rows with the scheduler and the prepared [copy](../live/ingress.py). The worker prepares private headers and transfer descriptors while the preceding image remains answerable. It announces before any reset or write. On clean decode it retains the earlier [entry path](../interrupt_lab/decode_entry/README.md). A reset gate exposes a prefix of reset slots. A transfer gate exposes all resets and exactly the received prefix, with every other slot unchanged. Groups of 32 rows can span source boundaries. Transfer groups beyond 803 use a separate range to avoid colliding with the first QKV gate. These are recorded dispatch settings.

**Measured on board c, NVIDIA H100 NVL at 400 W.** The [full run](../results/coverage_lab/import/full01.json) used synthetic bytes and every physical import placement from [prefill](../results/commit_time/pq2.json) and [decode](../results/commit_time/dq2.json). It compares the worker's previous 256-row copy with a 32-row mapped-host pull. Each of five interleaved sweeps sums all cases of one role. The event window includes submission and validation stalls. Entries are median [Q1, Q3]. The change is paired by sweep.

| Role | Steps | Previous copy, ms | Pull, ms | Time change | Estimated change as share of archived elapsed time |
|---|---:|---:|---:|---:|---:|
| Prefill | 24 | 1,728.27 [1,726.65, 1,732.22] | 1,515.48 [1,515.44, 1,515.91] | −12.32% [−12.49, −12.23] | −0.28% [−0.29, −0.28] |
| Decode | 48 | 2,055.69 [2,053.49, 2,058.06] | 1,721.45 [1,721.27, 1,721.85] | −16.23% [−16.40, −16.17] | −0.28% [−0.28, −0.28] |

A native host thread requested a pause at sampled offsets, held a successful park for 2,000 µs, and released it. The separate [early-arrival test](../results/coverage_lab/import/arrival01.json) prepared the copy first, then targeted the first gate at offsets of 0 and 25,000 ns in three rounds. These are waits from the host request until a park is observed. No challenge hash or witness round trip is included.

| Role | Sampled waits per path | Previous p50 / p99 / max, µs | Pull p50 / p99 / max, µs | Early waits | First pull gate p50 / p99 / max, µs |
|---|---:|---:|---:|---:|---:|
| Prefill | 48 | 375.8 / 1,040.8 / 1,041.0 | 41.8 / 86.1 / 86.8 | 144 | 161.5 / 207.9 / 213.2 |
| Decode | 96 | 367.8 / 983.1 / 1,054.6 | 42.8 / 86.0 / 87.9 | 288 | 136.4 / 183.0 / 189.2 |

The sampled offsets can miss a slow first interval. In the full run the largest pull event intervals were 878.2 µs and 566.8 µs including validation. The early-arrival test timed validation separately. The reduced connector test checked the whole pool at each of five prefixes across five sources. Full-size checks compared a partial prefix, the untouched suffix, the finished copy and neighboring slots.

## Commitment

[Publication](../live/publication.py) hashes records in private groups of 528 rows, exports the evidence and computes the step digest. It reuses the existing KV digest and ledger reduction scratch arrays. The challenge sees the previous ledger and hidden digests throughout this work. The native responder can answer at the same precommit gate repeatedly. Only the last handoff closes that window. After it, the worker applies metadata resets, publishes records, computes the ledger root and sends the chain commitment. Late requests wait for that handoff to finish.

The [largest paired run](../results/coverage_lab/publish/trace528b.json) used the same board and power cap, synthetic KV and hidden states, and a real native responder over 16 challenge pages and a local socket. The stock comparator is the existing accounting worker's unsplit commitment. The experiment used 131 placements, all imports, all decode resets, a representative of every clean decode batch size and additional prefill steps. Each of nine rounds per placement comprised two calls per path in alternating order. Times sum each placement's pair mean and include separate CPU preparation. The projection divides the time difference by the archived role's elapsed time. It assigns zero savings to unsampled prefill steps and weights clean decode by batch frequency. This assumes unchanged scheduling and no overlap.

| Role | Placements | Previous commitment, ms | Staged, ms | Paired time change | Estimated change as share of archived elapsed time |
|---|---:|---:|---:|---:|---:|
| Prefill | 29 | 173.45 [173.41, 173.51] | 151.50 [151.46, 151.61] | −12.67% [−12.69, −12.53] | −0.0292% [−0.0293, −0.0289] |
| Decode | 102 | 175.36 [175.30, 175.45] | 149.93 [149.89, 150.08] | −14.50% [−14.50, −14.36] | −0.0236% [−0.0276, −0.0208] |

Clean decode alone changed by −0.32% [−0.40, −0.04]. Imports and resets dominate the measured savings. Transfer and commitment projections use different archives and cannot establish the integrated throughput.

### Response readiness and full replies

**Ready** measures from local responder receipt until the challenge can read the correct image. **Reply** ends when the responder finishes sending the result. It includes challenge computation. Each placement had 12 sampled offsets during staged work, an arrival near the last gate and a forced arrival just after it. Both paths received those tests. The last arrival follows each path's own gate. Every placement also received a separate pair of precommit requests. All 3,930 replies matched the appropriate image, including late arrivals. The table shows the paired trials. Values are p50 / p99 / maximum in µs.

| Role | Trials per path | Previous ready | Staged ready | Previous reply | Staged reply |
|---|---:|---:|---:|---:|---:|
| Prefill | 406 | 3,278.9 / 9,201.2 / 9,819.0 | 52.7 / 126.1 / 140.0 | 4,268.0 / 10,189.5 / 10,809.2 | 1,268.1 / 1,344.7 / 1,349.9 |
| Decode | 1,428 | 827.7 / 4,460.2 / 5,527.6 | 54.6 / 157.5 / 194.9 | 1,815.7 / 5,450.0 / 6,518.0 | 1,263.2 / 1,352.7 / 1,361.7 |

For the forced pairs, staged readiness was 34.7 / 103.4 / 164.1 µs in prefill and 30.5 / 55.8 / 56.6 µs in decode. For forced arrivals immediately after the final gate it was 99.6 / 128.7 / 129.2 µs and 85.2 / 169.9 / 170.0 µs respectively.

**The earlier outlier remains unexplained.** In [ready528](../results/coverage_lab/publish/ready528.json) the staged decode distribution was 64.2 / 165.3 / 2,153.8 µs. At step 1,781 with 15 forward rows and 9,328 resets, the responder saw a park 2,150.5 µs after launching the challenge, waited 0 µs for commit and sent its reply after 3,382.3 µs. In [trace528](../results/coverage_lab/publish/trace528.json), a quiet call on the same placement took 2,428.8 µs to reach the final gate. The largest observed overlap of a garbage collection with a readiness interval was 99.2 µs in that run and 81.3 µs in the larger repeat. The outlier itself lacked those timestamps. The worker now defers automatic cyclic collection until a committed image is available. The effect on live tails is unknown.

## Remaining inference work

* [Fused operations](../live/prefill_fused.py) check the generated caller, kernel syntax, launch dimensions, strides, alignment, data types and disjoint buffers. Q/K preparation pauses before KV insertion. The original writer remains whole. A separate gate follows that write. The remaining operations repeat the last visible layer count. Unrecognized calls use the original implementation.
* [Vocabulary projection](../live/vocabulary.py) uses the earlier BF16 TMA program for supported small batches. A private mask tracks unfinished tiles. Only the count returns to the host on each eager pass. Both branches are warmed before the witness starts. Larger supported batches and graph capture use library matrix multiplies over vocabulary bands. Weight sharding, bias and unsupported layouts retain stock dispatch.
* [FA3](../live/prefill_stop.py) retains the previous one-wave kernel. In the new eager path, a [host loop](../live/fa3_replay.py) checks completion after a layer and reruns groups with negative active cursors. It can pause again during those passes. Reading status introduces a stream synchronization. During graph capture, the previous single-resume path can still leave an uninterrupted tail.
* [The worker](../live/serve.py) reports post-warmup observations under `dispatch_check`. Look for missing hooks, interpreter fallbacks, captured attention and missing announcements. Python counters cannot observe CUDA graph replays. A clean report alone cannot establish time coverage.

[Static inspection](../results/coverage_lab/sites.json) found 319 replacement sites across 65 generated segments. All five fused binaries matched the earlier selections. Ten vocabulary specializations compiled offline. Both first and retry binary hashes matched the [earlier isolated run](../results/interrupt_lab/vocab/vlong01.json) for all 27 observed decode batch sizes. The last two specializations cover a larger batch. The [worker comparison](DEMO.md) checks output agreement across the system. Isolating each wrapper's cost remains open.

The [binding simulation](bindings.py) used each archived call's sizes, strides, data types and allocation aliases at 257, 4,831 and 8,192 rows. It exercised both source lookup paths and the real host argument packers with synthetic addresses. All 1,914 dispatches produced the expected pointer offsets and 4,340 matching gate calls. The [embedding and final normalization](../interrupt_lab/fused/README.md) remain unsplit. This test assumes disjoint, aligned inputs and does not execute the generated files or any device instructions.

[CPU replay](../results/coverage_lab/boundaries.json) checked 2,871 original steps and forced 11,135 reset and 37,504 imported-KV prefixes, including 1,419 in the extended range. It checked the layer count of each of the 51,457 distinct model gate IDs and ran representative pending and final windows through the verifier. These counts describe the schedule. Actual GPU challenge hits are a separate measurement. The [marker simulation](test_rebuild.py) exercised the real selective replay logic at every layer, across source and reset boundaries, before publication and after commitment. It rejected a damaged pending record. The simulation uses a marker byte for each KV slot and layer.

### Failure record

Job `local-20261217-185638-3097680` stopped at the first quiet comparison of a separate conditional FA3 graph under memcheck. The earlier single-resume path had matched the reference on those inputs. The [diagnostic](../results/coverage_lab/fa/aborted.json) records CUDA error 716 at stream synchronization and again on error retrieval. The log does not identify a faulting instruction. That test series stopped and the graph was removed. The environment reference comes from the preceding successful job. The failure record contains post-failure source hashes. The subsequent [device checks](DEMO.md#reduced-device-checks) used the eager replacement.

### Explicit memory estimate

[These estimates](../results/coverage_lab/inspection.json) count additional persistent tensors relative to the role's earlier optional schedule. The commitment path reuses full-pool scratch and adds a digest key, a host result and a CPU table for checking slot uniqueness. The transfer reads the existing pinned bank. Allocator reservations, graph storage, module loads, temporary tensors and Python objects are outside this calculation. A worker memory profile needs a fresh fixed-budget reference.

| Feature | Device bytes | Pinned host bytes | Other host bytes |
|---|---:|---:|---:|
| Publication | 32 | 32 | 1,572,864 |
| Attention | 421,348 | 421,872 | 0 |
| Vocabulary | 5,772 | 4 | 0 |
| Total | 427,152 | 421,908 | 1,572,864 |

## Reproducing the results

Run from `accounting_protocol`. [The reducer](tables.py) uses NumPy and the [public rows](../results/coverage_lab). [Validation](rows.py) checks source hashes, job metadata, physical case counts, paired order, timings, gate IDs and reply branches. The CPU tests also need PyTorch, BLAKE3 and a C++ compiler. They use no model weights.

```bash
python coverage_lab/tables.py
python coverage_lab/report.py | cmp - results/coverage_lab/report.html
CUDA_VISIBLE_DEVICES='' PYTHONPATH=live:src OMP_NUM_THREADS=4 \
  python -m unittest discover -s coverage_lab -p 'test_*.py'
```

The optional CPU regeneration uses private evidence and the matching Inductor cache. The archive contains the original per-run directories. The scripts store aggregate counts and hashes. Use a fresh output directory and keep bank files, raw logs, keys and private evidence out of the repository.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=live:src
mkdir -p "$OUT"
python coverage_lab/import_reuse.py "$BANK" "$CT" "$OUT/reuse.json"
python coverage_lab/boundary.py "$CT" "$OUT/boundaries.json"
python coverage_lab/sites.py "$INDUCTOR_CACHE" "$OUT/sites.json"
python coverage_lab/bindings.py "$INDUCTOR_CACHE" "$OUT/bindings.json"
python coverage_lab/failure_record.py "$LOGS/fa" "$OUT/aborted.json"
python coverage_lab/inspection.py "$LOGS" "$OUT/inspection.json"
```

For the isolated GPU tests the original commands and versions are in each row's `meta`. They used [job.sh](../live/job.sh) with the archived placements in `CT` and a fresh output path. The following table identifies the successful runs and the two failures. The [operator harness](operators.py) compares output bytes, exercises deterministic cutoffs or prefixes, and supports interleaved timing with a native pause probe. Its reduced checks and the combined benchmark have [separate reproduction commands](DEMO.md#reproducing-the-results).

| Study | Run | Job |
|---|---|---|
| Publication | CPU reference failure during memcheck | `local-20261217-183735-3054954` |
| Publication | check02 | `local-20261217-183752-3055056` |
| Publication | pilot01 | `local-20261217-183804-3055151` |
| Publication | full01 | `local-20261217-183817-3055364` |
| Publication | check03 | `local-20261217-184719-3063965` |
| Publication | full02 | `local-20261217-184732-3064165` |
| Publication | ready528 | `local-20261217-184851-3071634` |
| Publication | trace528 | `local-20261217-185035-3079674` |
| Publication | trace528b | `local-20261217-185145-3087227` |
| Import | check01 | `local-20261217-183906-3062560` |
| Import | pilot01 | `local-20261217-183933-3062748` |
| Import | full01 | `local-20261217-183954-3062918` |
| Import | arrival01 | `local-20261217-184935-3078856` |
| Attention | aborted memcheck | `local-20261217-185638-3097680` |

## Differences from the measured code

* The first publication check failed in its CPU reference when the BLAKE3 binding received a typed integer buffer. The corrected check passes bytes. The earlier failure and the sanitizer summaries are retained in the [log inspection](../results/coverage_lab/inspection.json).
* The first full run gathered headers and checked uniqueness in NumPy. Its staged maximum ready waits were 1,816.7 µs for prefill and 1,986.8 µs for decode. The second full run used the host C++ gather and averaged the same paired call pattern, with maxima of 436.6 µs and 315.9 µs. Both used groups of 1,056 records and did preparation inside the tested interval.
* The prepared runs explicitly selected 528 records, which became the worker default for the experimental schedule. They moved CPU preparation ahead of announcement and charged that time in the quiet comparison. The first prepared run predates the optional garbage collection recorder. All timing rows predate the worker's automatic collection deferral.
* The transfer jobs predate extra consistency checks on the connector and the final dispatch bookkeeping. The first-gate test used prevalidated lists. The paired transfer test included validation. Neither tested the final integrated runner.
* The shared schedule module subsequently gained the final inference options and stricter replay checks. The archived jobs keep their original hashes. The failed graph is absent from both the serving code and the isolated harness.
