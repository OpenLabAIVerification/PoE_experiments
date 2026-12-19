# Interrupting commitment · isolated microbenchmark

**Keep the last gate available while hashing.** The [original worker](../../live/online.py) closes its final gate before either record kernel. A nonce that misses it waits for both kernels, ledger work, host transfers and the CPU chain. In the [isolated experiment](../../results/interrupt_lab/commit_gate/main01.json), shifting that boundary cut the longest observed interval from the final gate passing to commitment from **9.863 ms to 0.488 ms**. All 2,358 replies had the right image, commitment order and digest, with zero responder retries.

I would use staging for prefill and for decode steps with imports or resets. On ordinary decode, keeping the original path avoids a small regression and still gives a short median interval after the gate.

## No-challenge cost

The run used one 400 W NVIDIA H100 NVL, board c, job `local-20261217-162658-3002506`. Each of 131 placements had 9 interleaved rounds. Each round timed stock, staged, staged, stock or the reverse, alternating by round and placement. Time starts at commitment dispatch after announcement and ends when the native commit call returns. An independent native thread timestamps the first host observation of the device's pass word. Delayed polling can underestimate time after the gate.

Times are medians across placements of the median two-call mean per round. Changes use the median paired ratio per placement, then the median [25th, 75th percentiles] across placements. The last column is the largest individual staged interval. The reference is the original accounting implementation.

| Steps | Placements | Stock µs | Staged µs | Change % | After gate, stock µs | After gate, staged µs | Staged max µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefill with imports | 24 | 7,068.4 | 5,342.4 | −24.46 [−25.20, −23.10] | 7,044.5 | 209.7 | 406.3 |
| Prefill controls without imports | 5 | 2,023.3 | 1,602.5 | −20.51 [−23.24, −13.95] | 2,000.7 | 191.1 | 200.7 |
| Decode with imports | 48 | 2,774.7 | 2,251.5 | −18.67 [−21.15, −15.71] | 2,751.6 | 205.1 | 487.9 |
| Decode with resets | 27 | 831.1 | 465.5 | −44.22 [−53.87, −29.00] | 808.4 | 286.0 | 436.3 |
| Ordinary decode | 27 | 267.6 | 282.6 | +5.88 [5.13, 6.52] | 246.2 | 109.8 | 134.0 |

The ordinary decode cases cover 1–27 new rows with neither imports nor resets. At up to 4 rows, staging cost 10.54 [9.94, 10.71] µs extra. Across all ordinary sizes it cost 15.63 [13.76, 17.42] µs. Weighting each size by its frequency in [d1](../../results/commit_time/d1.json) and counting each measured import and reset placement once gives an **estimated −0.0345% of elapsed decode time** for staging only imports and resets. Staging every decode step gives +0.0027%. This adds median paired time differences to the original duration with all other costs held fixed.

## Which image answered?

The native thread timestamps nonce pickup through readiness to start computing the response. This includes any wait for commitment. At a park the challenge has already launched and waits for its start word. After publication the timestamp is just before dispatching the answer without a gate. These times exclude challenge execution and delivery of the reply.

| Nonce target | Requests per path | Staged pre-commit replies | Staged post-commit replies | Stock ready µs, median / p99 / max | Staged ready µs, median / p99 / max |
|---|---:|---:|---:|---:|---:|
| During staged work | 786 | 781 | 5 | 1,189.8 / 6,869.2 / 8,420.4 | 111.8 / 352.0 / 395.2 |
| Near last gate | 131 | 41 | 90 | 682.2 / 2,712.1 / 2,817.0 | 125.0 / 349.1 / 372.1 |
| Immediately after last gate | 131 | 0 | 131 | 1,853.8 / 9,496.1 / 9,808.9 | 195.1 / 358.2 / 373.0 |

The first two rows use matched target delays relative to each placement's median staged time to the last gate. Targets ranged from 5–90% for six requests per placement and 98–102% for the near-gate request. The final row triggers independently upon each implementation's gate passing. The 131 additional forced pairs on the staged path are correctness checks and do not enter the timing table.

The responder challenged a focused 32 MiB page map, including the complete 12 MiB ledger and 12 MiB hidden digest array. The lowest readiness times need not give the lowest complete response times. In ordinary decode the sampled median through reply send rose from 1,168.0 to 1,311.1 µs on this small image. Full-model witness latency remains unmeasured for this change.

## What changes

The [candidate](fixture.py) leaves the gate open while computing the records of incoming and newly generated tokens. All intermediate gates use the native responder's commit park word for gate −1. They leave its passed-step counter unchanged. The step has finished its KV changes. The ledger and hidden-output digests still reflect the prior commitment. Nothing in the private record or digest scratch participates in the challenge. A responder can read this same image at any of these gates.

Each [staged kernel](../records/staged.cu) handles at most 2,112 records. It parks between groups, including the boundary between imported and new records. For whole BLAKE3 chunks large enough for the existing GPU root kernel, that kernel also computes the step's record digest in advance. Other sizes keep the original CPU calculation. The bulk record copy to pinned host memory happens before the last gate. Additional hidden digest scratch cost 1.375 MiB at the largest measured placement.

Only the original [final gate](../../live/responder.py) advances the passed-step counter. If a request parks, the native thread answers for the previous commitment and gate −1, sends the reply and releases the gate. If the gate passes first, the responder waits for commitment or finds it already sent. It answers for the new step without a gate. The original thread handles any already queued challenge as a no-op if it must wait for commitment. This prevents a waiting challenge from blocking the engine's synchronization.

After passing, the candidate clears ledger slots with one indexed operation, regenerates hidden metadata with the existing bf512 kernel and publishes the staged rows. It hashes the ledger, synchronizes, constructs the original chain and sends the commitment. The responder's exclusion period makes this appear atomic to a reader. The individual device stores are separate. A reader that bypassed the responder could observe partial updates.

## Method and checks

* Real incoming and new row headers, physical slot placements, releases, bindings and reset lists come from the [prefill](../../results/commit_time/p1.json) and [decode](../../results/commit_time/d1.json) event runs. KV, hidden states, initial metadata and keys are synthetic. Each call starts from a restored fixture with a fresh step number and a fixed synthetic predecessor. This checks individual transitions.
* The reference calls the original final gate, [Image.commit](../../live/image.py) and [Step.commit](../../live/state.py). The candidate reuses the position column after hashing for the indexed clear. It charges an upload for reset slot IDs, even though the earlier KV reset could leave them resident. The hidden reset intervals must equal the original per-run list. Every call checks all records, KV digests, ledger entries, hidden digests, ledger root, chain and cleared gate words against the reference. CPU BLAKE3 independently checks the ledger root and sampled records on both sides of the import boundary.
* The unmodified two-lane responder exchanges frames with a local Unix socket pair. The challenge page map covers the entire ledger and hidden digest array plus a small slice of KV. Its size increases sensitivity to individual changes and gives different cache behavior from the full model. Each reply must have the expected step and gate in the right frame order. The stock challenge using the same nonce and gate must distinguish the two images, and the reply must match the right one.
* Two forced challenges in a single staged commitment exercise release and another park. The harness checks the unchanged arrays immediately before the final gate. Separate native-thread trials send a nonce at a random time during hashing, close to the estimated last opportunity, or immediately after the device's pass word changes. The final case tests the late-arrival race even on very short steps.
* These are microbenchmarks. They omit inference, replay, an external witness and network delays. The local responder's challenge execution time is specific to the small page map. Sample maxima depend on load and scheduling.

## Running it

From the repository root with Python and NumPy, keep assertions enabled.

```bash
python accounting_protocol/interrupt_lab/commit_gate/tables.py
```

For GPU reruns use the environment of the [combined study](../../live/COMBINED.md). Set `CT` to the private parent of the original event runs, `dev` to an idle scheduled device and `out` to a new directory. The reduced sanitizer test uses start-before-launch challenges because memcheck can serialize launches that wait for a later host signal.

```bash
cd accounting_protocol
export CT POE_BOARD_LABEL='board c'
mkdir -p "$out"
live/job.sh "$dev" compute-sanitizer --tool memcheck --error-exitcode 77 \
  python -u interrupt_lab/commit_gate/bench.py "$out/check02.json" --check
live/job.sh "$dev" python -u interrupt_lab/commit_gate/bench.py "$out/pilot04.json" --pilot --rounds 2 --trials 2
live/job.sh "$dev" python -u interrupt_lab/commit_gate/bench.py "$out/main01.json"
POE_INTERRUPT_ROWS="$out" python interrupt_lab/commit_gate/tables.py check02 pilot04 main01
```

## Differences from the measured code

The CPU tables pin the original hashes of `live/combined.py`, `live/image.py` and `live/responder.py`
at `1d7e658`. Their subsequent changes for optional schedules are outside this study.

The [first reduced check](../../results/interrupt_lab/commit_gate/check01.json) predates the explicit commitment frame in the forced pair and prewarming the two gate launch paths. The first pilot attempts stopped at host-side checks. One waited for that missing frame. The other saw unexpected frame order at cold startup. After prewarming, the [first completed pilot](../../results/interrupt_lab/commit_gate/pilot03.json) used the original per-run metadata clear. The later fixture batches these clears and expands the decode placements. The [reduced check](../../results/interrupt_lab/commit_gate/check02.json), [second completed pilot](../../results/interrupt_lab/commit_gate/pilot04.json) and [timed job](../../results/interrupt_lab/commit_gate/main01.json) used the current measured sources. The CPU tables check the earlier source hashes separately. No live worker, protocol or verifier files changed.
