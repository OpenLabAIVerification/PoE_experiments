# Repeatable prefill GEMMs · synthetic live hook microbenchmark

The [live projection hook](../../live/gemm_stop.py) parked on all **480 of 480 requests** at the two row counts in the prefill demo. Every projection at those sizes handled five interruptions in the same GEMM, finished on the sixth pass and produced exactly the installed vLLM output bytes. The longest observed host wait was **154.9 µs** at 8,192 rows and **22.8 µs** at 4,831 rows. These samples cover the projection call alone. Serving, challenge computation, the network and verification remain outside the experiment.

## How it works

The [launcher](../../live/repeat_gemm.py) uses the [direct ping-pong first pass](../interval/direct.py) for QKV and gate-up with 4,096 or 8,192 rows. The [cooperative first pass](../../fast_start/tile_ext.py) handles the other eligible calls, including irregular tails. Both [ping-pong](../resume/pp_resume_ext.py) and [cooperative](../resume/resume_ext.py) continuations poll for another pause. The stock path still handles up to 256 rows and incompatible layouts, scales or projection shapes.

After each pass the [gate](../../live/repeat_gemm.cu) chooses a thread block with unfinished work to poll the host on the next pass and clears the relay. The gate can park even if the GEMM just finished. It always reports the same layer and projection ID. The passed-step counter and adjacent reserved word stay untouched. A CUDA graph WHILE node runs another pass only if work remains. Whole output tiles stay committed. A cooperative pass discards the incomplete tile and recomputes it after release.

One serial forward stream shares 2,048 bytes of progress scratch. Eager calls use one graph executable per schedule. Every call updates the parameters of both GEMMs and gates, including the tensor memory descriptors. This accommodates different weights, scales, outputs, gate IDs and row counts. The timed job's live object instantiated two executables, updated them 1,696 times and inserted the nodes into 11 caller-owned graph captures. The executable storage and captured graph metadata are additional to the progress buffer. Their memory cost was not measured.

## Pause requests

A [native thread](probe.cpp) waits 50 µs after enqueue returns, sets the mapped flag, waits for the matching gate ID, samples both adjacent words and holds the park for 2,000 µs. It waits another 50 µs after seeing the acknowledgment clear before repeating. The host wait runs from setting the flag to observing the park. These waits include polling and scheduling delay. They exclude the hold and release. The sample maxima give no deadline.

| Rows | Projection coverage | Bursts | Parks / requests issued | Wait µs, median / p99 / max |
|---:|---|---:|---:|---:|
| 4,096 | QKV | 12 | 36 / 48 | 96.3 / 101.2 / 101.4 |
| 4,831 | All four | 48 | 240 / 240 | 11.0 / 22.1 / 22.8 |
| 8,192 | All four | 48 | 240 / 240 | 41.2 / 149.2 / 154.9 |

The additional 4,096-row QKV test finished in four passes. Each burst had three parks and one unanswered request at the end of the isolated call. There was no later projection to catch that request. Each of the 516 observed parks across all sizes left work for a subsequent pass. Of those, 408 parks occurred after a previous release in the same GEMM. Their median, p99 and maximum waits were 11.4, 148.6 and 154.9 µs.

## Uninterrupted cost against stock

The [timed job](../../results/interrupt_lab/live_gemm/main01.json), `local-20261217-172808-3026280`, used board c, NVIDIA H100 NVL at 400 W. Each shape had 31 interleaved rounds. Each round enqueued a lead stock GEMM, then stock, repeat, repeat, stock or the reverse. All operand addresses and gate IDs alternated between distinct sets. The reference calls the installed vLLM scaled FP8 CUTLASS operator directly. The candidate uses the live mutating custom op. Both write preallocated outputs.

CUDA events surround each eager call. CPU submission time measures the host call separately and can overlap earlier GPU work. Each round averages the two calls per arm. The table shows median paired changes and median submission times with [25th, 75th percentiles]. Positive changes mean longer execution. The [CPU script](tables.py) also prints the raw event times.

| Rows | Projection | CUDA event time change % | Host submit stock µs | Host submit repeat µs | Largest park wait µs |
|---:|---|---:|---:|---:|---:|
| 8,192 | QKV | +0.32 [+0.06, +0.40] | 11.080 [10.815, 11.460] | 43.531 [41.543, 45.466] | 147.4 |
| 8,192 | Output | +1.57 [+1.33, +1.64] | 11.005 [10.780, 11.255] | 40.806 [39.173, 42.448] | 23.6 |
| 8,192 | Gate-up | −0.69 [−0.73, −0.66] | 12.415 [12.113, 13.078] | 66.696 [63.838, 72.876] | 154.9 |
| 8,192 | Down | +0.57 [+0.49, +0.58] | 11.845 [11.538, 12.445] | 50.481 [48.266, 55.020] | 19.1 |
| 4,831 | QKV | +12.28 [+11.33, +12.87] | 10.986 [10.538, 11.200] | 39.380 [38.081, 41.517] | 17.0 |
| 4,831 | Output | +8.44 [+6.39, +9.32] | 10.665 [10.470, 11.005] | 38.906 [37.918, 40.504] | 22.7 |
| 4,831 | Gate-up | +12.55 [+12.39, +12.77] | 11.361 [11.065, 11.840] | 51.501 [49.936, 53.348] | 22.8 |
| 4,831 | Down | +16.24 [+15.89, +16.36] | 11.435 [11.008, 12.033] | 44.986 [42.546, 46.913] | 17.3 |

### Estimated change for the four projection kernels

The [demo prefill row](../../results/commit_time/p1.json), job `local-20261217-120059-2857538`, gives 59 full steps and one partial step. For each round index, sum the four separately measured CUDA event means per arm and row count. Weight each sum by its step count before forming the percentage change. This assumes the isolated ratios carry over. It excludes host submission, scheduling, capture, challenge processing and all other operations.

| Step mix | Estimated paired change %, median [quartiles] |
|---|---:|
| Full steps alone | −0.17 [−0.41, −0.08] |
| Partial steps alone | +13.04 [+12.35, +13.22] |
| Demo counts | −0.07 [−0.29, +0.03] |

The demo predominantly uses the fast full-step schedules. A workload dominated by partial steps could pay considerably more.

## Checks and reproduction

The [reduced memcheck](../../results/interrupt_lab/live_gemm/check01.json), job `local-20261217-172743-3026059`, ran before timing. The [benchmark](bench.py) exercises the installed vLLM post-load hook, a cold default-stream call, eager address changes, offline dispatch with a permanently clear word and graph capture on a side stream. Forced cuts check four repeated interruptions and output bytes on every shape, including QKV at 257 rows and output at 512 rows. The captured call sits between output poisoning and a dependent copy. Separate host-request bursts use unforced kernels. The CPU validator checks source hashes, matching generated builds, dispatch counts, recorded gate IDs, sentinels, park order and timings.

From the repository root with Python and NumPy, keep assertions enabled.

```bash
python accounting_protocol/interrupt_lab/live_gemm/tables.py
```

For GPU reruns use the [live environment](../../live/COMBINED.md), an idle scheduled device `dev` and a fresh directory `out`. Run the full job only after the reduced check passes.

```bash
cd accounting_protocol
export POE_BOARD_LABEL='board c'
mkdir -p "$out"
live/job.sh "$dev" compute-sanitizer --tool memcheck --error-exitcode 77 \
  python -u interrupt_lab/live_gemm/bench.py "$out/check01.json" --small
live/job.sh "$dev" python -u interrupt_lab/live_gemm/bench.py "$out/main01.json"
POE_INTERRUPT_ROWS="$out" python interrupt_lab/live_gemm/tables.py check01 main01
```

## Differences from the measured code

The measured GPU sources are unchanged. The CPU validator and this report were added after the runs.
