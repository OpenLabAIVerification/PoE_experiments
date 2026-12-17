# Interruptible FA3 prefill · synthetic GPU microbenchmarks

Can a long-context attention kernel give the GPU back quickly when a memory challenge arrives?
What does that option cost when there is no challenge?

**Use the one-wave hook and the smaller p2 launch for this shape.** The attention graph finished
sooner than both stock chunked attention and a single uncut vLLM call. It still cost time compared
with the fastest custom kernel without interruption. Reordering the matrix products paid for most
of the improvement. Checking less often on the original schedule saved little.

![Attention time, wait to park and full p2 reply at the longest tested context](attention.svg)

[Compare contexts offline](attention.html) · [All experiments, failures and job IDs](TABLES.md) ·
[Recorded rows](../results/fa3_stop/)

<!-- measured tables -->

**NVIDIA H100 NVL, 400 W, board c** · job `local-20261217-023449-2578879`. 31 paired timing rounds and 384 scheduled requests per shape, variant and request source. Values are medians [25th, 75th percentiles]. Tail columns show the empirical p99 and maximum.

### Uninterrupted attention

At 40,960 keys, **the interruptible build ran faster than stock FA3**. Its median was 17.57 ms against 20.98 ms for uncut vLLM without a gate. In the separate direct comparison the fastest custom ungated schedule used 6.98 [6.69, 7.29]% less time than the interruptible build. Adding just the chunk gates to that ungated schedule cost 1.13 [0.46, 1.28]%. The full difference includes the stop checks, replay machinery and a different warp schedule.

Each graph covers 32 query chunks, except the single uncut call. Stock chunking has a gate after each chunk. The one-wave hook checks each key block, parks on request and replays interrupted tiles. Fast plain uses staggered consumers with the same chunking and no gate. Uncut has no gate either.

| Keys | Queries | Uncut stock, ms | Chunked stock, ms | Old hook, ms | One wave, ms | Fast plain, ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32,768 | 8,192 | 16.05 [15.85, 16.15] | 17.00 [16.80, 17.26] | 18.26 [18.09, 18.45] | 13.62 [13.45, 13.77] | 12.68 [12.56, 12.75] |
| 40,960 | 8,192 | 20.98 [20.85, 21.37] | 22.14 [21.75, 22.32] | 23.29 [23.05, 23.68] | 17.57 [17.46, 17.75] | 16.46 [16.27, 16.60] |
| 40,952 | 8,184 | 20.98 [20.78, 21.33] | 22.07 [21.73, 22.31] | 23.29 [23.11, 23.48] | 17.51 [17.38, 17.65] | 16.42 [16.12, 16.57] |

A negative change means the one-wave hook finished sooner. Chunked stock and fast plain are direct paired comparisons. Other comparisons divide the two timings after each has been normalized to its flanking stock pair in the same round.

| Keys | vs chunked stock, % | vs uncut stock, % | vs old hook, % | vs fast plain, % |
| --- | --- | --- | --- | --- |
| 32,768 | -19.86 [-20.14, -19.52] | -15.13 [-15.60, -14.64] | -26.48 [-27.20, -26.24] | 8.07 [7.85, 8.32] |
| 40,960 | -20.55 [-20.95, -20.20] | -16.95 [-17.23, -16.41] | -26.81 [-27.07, -26.60] | 7.51 [7.17, 7.86] |
| 40,952 | -20.91 [-21.06, -20.51] | -17.04 [-17.64, -16.48] | -27.33 [-27.44, -26.94] | 7.37 [7.03, 7.87] |

### Waiting for attention and getting the reply

The high-priority p2 graph uses 4,224 lanes, 600 rounds, 256 threads per block and an 80 GiB synthetic image. Park time runs from the GPU request to a chunk gate. Full replies run through keyed BLAKE3 root publication to host memory. All scheduled GPU trials count for replies. The idle control has no forward or gate.

| Keys | Variant | Parks | Park, µs | p99 / max, µs | Reply, ms | p99 / max, ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32,768 | Idle | — | — | — | 2.085 [2.075, 2.096] | 2.138 / 2.161 |
| 32,768 | Chunked stock | 371 | 251.2 [125.2, 378.6] | 530.5 / 566.8 | 2.319 [2.187, 2.445] | 2.601 / 2.652 |
| 32,768 | One wave, hook | 372 | 18.1 [17.6, 18.7] | 23.3 / 28.1 | 2.092 [2.085, 2.099] | 2.121 / 2.126 |
| 40,960 | Idle | — | — | — | 2.092 [2.083, 2.104] | 2.147 / 2.178 |
| 40,960 | Chunked stock | 376 | 339.4 [166.4, 494.2] | 688.1 / 746.2 | 2.411 [2.237, 2.574] | 2.781 / 2.841 |
| 40,960 | One wave, hook | 374 | 18.3 [17.8, 18.8] | 26.2 / 29.7 | 2.098 [2.090, 2.104] | 2.128 / 2.134 |
| 40,952 | Idle | — | — | — | 2.088 [2.079, 2.097] | 2.138 / 2.155 |
| 40,952 | Chunked stock | 373 | 345.3 [198.8, 518.1] | 694.1 / 725.7 | 2.428 [2.257, 2.594] | 2.779 / 2.808 |
| 40,952 | One wave, hook | 370 | 18.2 [17.7, 18.8] | 22.1 / 23.5 | 2.095 [2.088, 2.102] | 2.123 / 2.130 |

Across all shapes 1,116 of 1,152 requests to the one-wave hook parked at a chunk gate. The longest of those waits was 29.7 µs. Another 1 reached the final marker. Of 35 requests with no park, 35 arrived after the graph closed.

### Replay work and independent host requests

The first columns cover GPU requests that discarded a tile. Duplicated work counts discarded causal key-block iterations as a share of the entire graph. On separate trials, a native thread sets the flag and waits for acknowledgement. The host timing starts when the flag is set.

| Keys | Interruptions | Tiles replayed | Duplicated, % | Host parked / issued / scheduled | Host park, µs | p99 / max, µs |
| --- | --- | --- | --- | --- | --- | --- |
| 32,768 | 361 | 128 [128, 128] | 1.44 [0.65, 2.29] | 371 / 371 / 384 | 15.7 [15.2, 16.3] | 22.0 / 24.4 |
| 40,960 | 368 | 128 [128, 128] | 1.42 [0.66, 2.34] | 375 / 375 / 384 | 15.8 [15.4, 16.3] | 23.4 / 24.6 |
| 40,952 | 360 | 128 [128, 128] | 1.58 [0.72, 2.31] | 370 / 371 / 384 | 15.9 [15.4, 16.4] | 21.9 / 26.6 |

<!-- end measured tables -->

## What the comparison means

The experiment covers the attention part of one Qwen3-32B-shaped layer in a CUDA graph. The query chunks
share a permuted paged FP8 KV pool. Their causal mask uses the bottom-right alignment for the prefix.
The shapes, strides, prepared single-split metadata and installed FA3 call come from the
[pause lab](../pause_lab/layer.py). An uncut installed call on the same inputs supplies the reference
output and softmax log-sum-exp values. All timings use warm graphs. Allocation, graph capture, input
generation and result checking are outside the timed span.

For uninterrupted timing, each round shuffles the variants. Each variant runs twice between two
measurements of its reference. The paired statistic divides the sum of the two test times by the sum
of the two reference times. A ratio of displayed medians can differ. The final job repeats the
comparison directly against the fastest ungated control selected by the isolated screens. This keeps
the opportunity cost visible even though the hook beats stock. It includes both the interruption
logic and any change of kernel schedule. A compiler can schedule a plain build differently even when
the only source change is removing a branch. The faster of the plain schedules makes a better
deployment comparison than the slower plain build with the same synchronization as the hook.

The final run uses a fresh attention seed and shuffled midpoint offsets across each variant's
calibrated span. The high-priority control graph waits for the scheduled offset. It asks for a park
and runs the complete memory challenge once the attention graph parks or finishes. A late request
can reach the terminal marker or miss all gates. Its reply is still timed. Each trial schedules at most one challenge. A separate native host
thread exercises the mapped flag, acknowledgement and timed release without a challenge. The host
can fail to issue a request before the graph finishes. Counts for every case are in the
[supporting tables](TABLES.md). Sample maxima and p99s describe those runs. They give no worst-case
guarantee.

## How interruption works

- The private kernel keeps FA3's first assignment of query tiles, including the ordering of KV heads
  for cache reuse. Each chunk fits in one wave. The one-wave build drops the search for more work
  and the corresponding counter resets. A static schedule with a different tile order was slower.
- Normally FA3 starts the next query-key product (QK) while it still needs the previous probability-value
  product (PV). The optimized path finishes PV and the FP32 addition first. This shortens the time
  both sets of intermediate values need registers. It preserves the within-output accumulation order.
  Independent consumer groups wait for their own K and V data. The staggered comparison keeps FA3's
  turn-taking barrier.
- A spare thread block relays the mapped flag into device memory. The attention blocks can finish even
  if that relay never runs. One producer lane per tile polls the device flag. In the recommended build
  it overlaps the read with loading the current K and V and publishes the decision for the next key
  block in shared memory. All warps drain the same granted prefix. Denial freezes the last granted
  key index so that a late consumer still processes every key the producer issued.
- A stopped tile releases the output barrier without writing output or log-sum-exp. The hardware
  block index records its status and work count. A stream gate between the passes publishes the park
  only after the entire first pass has returned. Resume skips finished tiles and recomputes each
  interrupted tile from the beginning. Even an empty resume costs a graph launch. A small duplicated
  work fraction need not imply a small elapsed cost when the restarted tiles occupy a whole wave.
- The [p2 challenge](p2.py) keeps the [two-chain kernel](../side_by_side/chain.cu) and uses smaller
  thread blocks. In the earlier sweep, a resident gate could cost the original launch an SM. Changing
  block size recovered coverage without having to predict which gate would park. Each tested size
  had to match the reference checkpoints and keyed root. The timed replies use poisoned checkpoint
  storage and each root is checked against the CPU reference.

## Scope and open questions

The graph has read-only KV and uses synthetic data. A prearmed test challenge uses a known nonce
on a separate image. The witness chooses the unpredictable nonce in the protocol.
[Answering](../SPEC.md#63-answering) also binds the reported gate into the challenge input when a
gate is present. The [live responder](../live/responder.py) does this when it observes the park.
The gate identifies how far KV writes have progressed. Where the workspace is challenged, its
last-writer map can also depend on the exact point inside a layer.
No live nonce processing, network path, KV writes, weight reads by a model, other layer operations
or witness deadline are measured here. No serving or protocol code changed.

The next test would be to combine the selected kernel with the other prefill operations and measure
the whole step, including the actual responder path, before proposing a deadline.

## Running it

Run from `accounting_protocol/`. The audit needs only standard Python. The reports also use NumPy.
The unit tests use the study environment with torch. Source-generation checks additionally
use the pinned external checkout.

```bash
python fa3_stop/audit.py
python fa3_stop/tables.py
python fa3_stop/tables.py --check
python fa3_stop/test_op.py -q
python fa3_stop/p2_test.py -q
python fa3_stop/test_results.py -q
```

`tables.py --all` prints the supporting tables. `--write` regenerates the measured section here,
the extended tables and both charts. The offline audit reconstructs schedules, paired ratios, work
counts, interrupt and gate ordering, hashes and reduced/full job correspondence. The row flags
record the online byte comparisons. The audit cannot reconstruct tensors from their digests.

For GPU reproduction use the software and FA3 revisions in the [ledger](TABLES.md#reproduction-ledger).
Set `POE_SCRATCH`, `POE_MODEL_CACHE`, `POE_BOARD_LABEL` and an available GPU index `GPU` as for the
[local launcher](../live/job.sh). Set `FA3_SOURCE` to a clean checkout of
[vllm-flash-attn](https://github.com/vllm-project/flash-attention) at the pinned revision with its
`csrc/cutlass` submodule initialized. The pinned checkout and the vLLM installation are read-only
inputs. The first build writes private sources and extensions in scratch.

Use fresh names. First run the reduced check through the launcher. Inspect its log and the completed
row before timing. Stop on any GPU fault or hang.

```bash
set -eo pipefail
out=$(mktemp -d "$POE_SCRATCH/fa3-repeat.XXXXXXXX")
live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 \
  python fa3_stop/q32.py "$out/check.json" --small --wave 2>&1 | tee "$out/check.log"
python fa3_stop/memcheck.py "$out/memcheck.json" "$out/check.json=$out/check.log"
```

After a clean check on the same code, run the full graph.

```bash
live/job.sh "$GPU" python fa3_stop/q32.py "$out/full.json" --wave
```

## Files and differences from the measured code

- [build.py](build.py), [launch.cu](launch.cu) and [stop.cuh](stop.cuh) generate and bind the narrow
  FA3 specialization. [op.py](op.py) checks geometry, inputs, work maps and completed-tile canaries.
  [bench.py](bench.py) tests the final chunk and [q32.py](q32.py) captures all chunks.
- [schedule.py](schedule.py) changes PV and QK order and the scheduler barrier.
  [one_wave.py](one_wave.py) adds the recommended `combined` build and the `stagger` control.
  [tune.py](tune.py) times uninterrupted controls and forces cuts outside timing.
  [stage.py](stage.py) and [cutoff.py](cutoff.py) retain slower alternatives. Manually backing up part
  of the FP32 accumulator in shared memory, lowering compiler register usage and replacing repeated
  grants with a single cutoff all lost to the selected build. The forced first-step cutoff in
  the single-cutoff diagnostic assumes every tile has a subsequent key block, as in its measured shapes.
- [handoff.py](handoff.py) compares a parked gate with prearranged event release. Reserving extra
  shared memory to constrain p2 placement was slower. [p2.py](p2.py) reuses the prearmed
  [fast-start probe](../fast_start/probe.py) with the full p2 launch. Per-trial `threads` and `blocks`
  give the actual launch. The challenge metadata describes its original default.
- The final full job uses `q32.py --wave`. Use `--schedule` for the preceding PV-first comparison
  and neither option for the original launch sweep. The [ledger](TABLES.md#reproduction-ledger)
  identifies the exact revision and job for each earlier result. Those include a static scheduler,
  a V-pipeline lookahead, a static resume, an earlier accumulator staging scheme, interior-only
  offsets and a shared-memory reservation. The current default paths do not reproduce all of
  those earlier variants. The initial incomplete reduced run exposed a strided Python comparison
  and is retained with the corrected run. No past timings were edited.
