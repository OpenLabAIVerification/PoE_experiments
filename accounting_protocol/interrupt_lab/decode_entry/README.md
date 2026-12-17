# Answering during synthetic decode preparation

Can the responder answer a nonce before the host submits a decode graph? **Yes, on a clean step.** With a 1.5 ms synthetic preparation interval, median time from native nonce receipt to reply send fell from 3.451 to 1.743 ms. The host could prepare inputs while the challenge ran. It waited another 250 µs at model dispatch for the reply to finish. With no nonce, the extra host work cost 2.437 µs per step.

The [historical screen](history.py) found no resets or imports on any of the 7 first-QKV waits of at least 1 ms in the [second event run](../../results/commit_time/d2.json). Both event runs had 2,736 of 2,811 steps meeting those two conditions. The archive lacks the other eligibility flags and the dispatch timestamp. It cannot say which nonces would have arrived before the close.

## What protects the image

The previous commit synchronizes the worker stream. In the pinned synchronous V1 worker, [Online](../../live/online.py) announces the step after input preparation starts. The [entry hook](../../live/decode_entry.py) requires a pure decode batch with no resets, imports, block zeroing or copies, encoder inputs or speculative tokens. It also checks the connector metadata. Other steps and unfamiliar workers keep the ordinary GPU gates. The hook is installed after warmup and removed when serving exits.

On eligible steps, the [native responder](../../live/responder.py) can claim the stable image under the same mutex used to announce the step. The bytes are the ones replayed at gate 804, after the first QKV projection and before any KV write. The responder uses the usual gate-dependent nonce and replies with the previous commit number and gate 804. There is no new wire format, CUDA kernel or device buffer.

Before calling the worker's `_model_forward`, the engine closes entry under that mutex. If a reply is in progress, it releases the mutex and the Python GIL and waits until the responder has sent the reply. A nonce that loses this race uses the existing GPU gates. This covers preparation **up to dispatch**. A long delay inside model dispatch, graph launch or the GPU queue can still delay a reply.

For an opted-in worker, `protocol.responder.entry_supported` records whether the hook was available. Supported workers report eligible steps, closes that found a claimed reply and early replies as `entry_steps`, `entry_waits` and `entry_replies`. In the stage array, early replies have a pending step, gate 804 and no GPU park (last column −1).

## Measurements

The [main run](../../results/interrupt_lab/decode_entry/main01.json) used a 400 W NVIDIA H100 NVL, job `local-20261217-172802-3026206`. The [microbenchmark](bench.py) runs a local socket pair, the native two-lane responder and a synthetic CUDA graph containing gate 804 followed immediately by a page write. The challenge reads an 8 GiB synthetic image with 4,224 lanes, 600 rounds per lane and 16 slices. After every trial the benchmark independently computes both possible roots with the Python challenge, verifies they differ, and checks the response against the correct image, nonce, gate and commit number. There is no model execution, witness process, external network traffic or commitment hashing.

Times are µs, reported as median [Q1, Q3] across 9 interleaved rounds. Each round alternates the order of the outer pair in an ABBA comparison. The control is the same responder with ordinary GPU gates only. For the preparation test, each arm receives 72 nonces across all rounds, one per step before the injected delay. We compare within-round medians. All 72 control replies reached the GPU gate and all 72 enabled replies used the early path.

| Interval | GPU gates only | Entry enabled | Paired change |
|---|---:|---:|---:|
| Native receive to reply send | 3450.740 [3414.684, 3473.540] | 1743.485 [1740.861, 1748.710] | −1709.879 [−1718.545, −1674.644] |
| Challenge GPU work | 1928.656 [1895.136, 1954.272] | 1722.144 [1721.568, 1730.336] | −206.512 [−222.240, −177.040] |
| Dispatch call to graph submission | 0.940 [0.825, 1.075] | 250.083 [247.758, 251.843] | +249.258 [247.038, 250.768] |
| Announcement through synthetic commit | 3499.646 [3473.370, 3521.565] | 1818.281 [1812.556, 1824.281] | −1685.760 [−1695.810, −1656.794] |

Part of the measured reply gain came from a shorter GPU challenge with the early path. The experiment does not isolate the cause. The table script's `ready` timestamp marks the host decision to start answering. For an early reply it precedes the CUDA graph launch, so it cannot measure time to first GPU execution.

The no-nonce control includes 2,304 steps per arm. We compare within-round means to include the full host cost of the eligibility check and the dispatch wrapper. The synthetic step is much shorter than an inference step, so its relative overhead applies only to this fixture.

| Quiet interval | GPU gates only | Entry enabled | Paired change |
|---|---:|---:|---:|
| Announcement and dispatch host work | 4.064 [4.027, 4.418] | 6.442 [6.359, 7.173] | +2.437 [2.332, 2.662] |
| Synthetic step | 31.866 [31.797, 32.147] | 34.654 [34.432, 35.391] | +2.697 [2.370, 3.077] |

Across all 180 challenge steps, the benchmark verified 198 replies, 89 closes found an answer in progress and there were no retries. Each of 9 pairs queued before close yielded an early reply followed by a GPU reply. Each of 9 pairs with the window deliberately held open received two early replies. All 9 arrivals forced just after close went through GPU gate 804. In the immediate submission race, 8 replies took the early path and 1 reached the GPU gate.

## Reproduction

Run the CPU checks and tables from the accounting protocol directory. The worker source inspection requires the pinned vLLM package and skips when it is unavailable.

```bash
PYTHONPATH=live:src python interrupt_lab/decode_entry/test_cpu.py
python interrupt_lab/decode_entry/tables.py
python interrupt_lab/decode_entry/history.py
```

For a fresh scheduled run use an empty output directory. The [reduced check](../../results/interrupt_lab/decode_entry/check01.json), job `local-20261217-172721-3025612`, exercises repeated early replies without arming a GPU pause under memcheck. The [pilot](../../results/interrupt_lab/decode_entry/pilot01.json), job `local-20261217-172734-3025894`, also exercises the ordinary gates and races.

```bash
live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 \
  python -u interrupt_lab/decode_entry/bench.py "$rows/check01.json" --check
live/job.sh "$GPU" python -u interrupt_lab/decode_entry/bench.py "$rows/pilot01.json" --rounds 2 --trials 1 --silent 8
live/job.sh "$GPU" python -u interrupt_lab/decode_entry/bench.py "$rows/main01.json"
POE_INTERRUPT_ROWS="$rows" python interrupt_lab/decode_entry/tables.py
```

## Differences from the measured code

The benchmark, entry helper and native responder match their recorded source hashes. The CPU tables and this note were added afterward. The live integration has only been checked offline.
