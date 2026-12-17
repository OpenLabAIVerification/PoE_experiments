# Combined Qwen3 inference and witness replay

[Open the offline report](../results/combined/report.html) to switch between roles, inspect the latency distributions and see the replayed challenges. Download the HTML and open it locally if your repository viewer displays its source.

## Question

How much throughput does a worker retain when it accounts for memory, commits every step and pauses to answer challenges while serving real requests? Can a fresh process reproduce a reply halfway through a reset, a transfer or a forward?

This is a single-node simulation with separate prefill and decode runs. Both use a real GPU, real model weights and prompts, continuous batching and a local witness process. The decode side imports saved FP8 KV and the first token of each request from the [prepared bank](README.md#run-locally). There is no live network handoff or zero-knowledge proof. The verifier has plaintext access to the private replay data and the same incoming bank.

The serving results below use the original `--combined` schedule. For the later `--combined --coverage` worker, see [inference and full witness replay](../coverage_lab/DEMO.md). The [optional schedules](#optional-schedules) also have separate microbenchmarks.

## Prefill results

On the 400 W H100 NVL the live worker processed **6.28% more prefill tokens per second** across two interleaved pairs. This measures the complete worker and scheduler. The individual kernels' contributions remain unresolved. Each configuration received the same 64 requests, including fresh prompts and extensions, with up to 24 clients and 30,721 tokens of context. Each run processed 488,159 new tokens and received 561,152 earlier KV rows. All 64 first-token outputs agreed across all four runs.

| Prefill | Stock median [min, max] | Live median [min, max] |
|---|---:|---:|
| Forward tokens/s | 6,074.77 [6,070.17, 6,079.38] | 6,456.13 [6,453.48, 6,458.78] |
| Time to drain, s | 80.36 [80.30, 80.42] | 75.61 [75.58, 75.64] |
| Median request time, ms | 28,042.63 [28,020.74, 28,064.51] | 26,480.68 [26,480.52, 26,480.84] |

Paired throughput changes were +6.40% and +6.15%. Stock took 61 scheduler steps and live took 60. Each live run dispatched 15,360 cooperative projections and covered all 488,159 prefill queries with the interruptible FA3 path. No prefill attention fallback was recorded. Each run reset 44.296 GiB of KV. Live challenged 88.562 GiB (94.63% of the board).

## Decode results

Live processed **7.19% fewer decode tokens per second**. The paired changes were −7.37% and −7.02%. Each run generated 50,801 tokens for 48 requests with up to 27 clients and a maximum context of 25,968 tokens. Stock took 2,813 scheduler steps and live took 2,811. Each live run reset 42.525 GiB and challenged 89.688 GiB (95.84% of the board).

| Decode | Stock median [min, max] | Live median [min, max] |
|---|---:|---:|
| Forward tokens/s | 485.48 [485.32, 485.63] | 450.55 [449.84, 451.27] |
| Time to drain, s | 104.64 [104.61, 104.68] | 112.75 [112.57, 112.93] |
| Median inter-token gap, ms | 45.03 [45.00, 45.07] | 48.91 [48.83, 49.00] |
| p99 inter-token gap, ms | 78.49 [77.92, 79.07] | 82.00 [81.61, 82.40] |

Every full decode output digest repeated within each configuration, and all 48 differed between stock and live. The comparison fixes prompt KV, first tokens and output budgets. Later tokens feed back into the model, so these runs can follow different generation trajectories.

### What changed the decode sequences?

Both controls used synchronous V1 without accounting, challenges, resets or pause gates. They had the same inputs, active-client histogram, step count and output budgets as live. The grouped control retained the attention partition and split cap while using the standard vLLM projection path. This isolates the effect of using the grouped schedule under V1. Only the cap and grouping together were tested.

| Accounting-disabled V1 attention | Full sequences matching stock | Full sequences matching live | First generated token matching live | Median shared prefix with live [min, max], tokens |
|---|---:|---:|---:|---:|
| Default | 45/48 | 0/48 | 45/48 | 17 [0, 93] |
| Groups of 4, split cap of one wave | 0/48 | 48/48 | 48/48 | 1,061 [577, 1,512] |

All 50,801 generated tokens agreed with accounting disabled under the same grouped schedule. The attention schedule alone sufficed to change every complete sequence in this sample. Different split counts can change floating-point reduction order. We did not isolate the first numerical difference or measure answer quality. Use the same dispatch schedule for verification. A requirement of exact default-vLLM decode outputs remains unmet.

## Reply times and memory

The timed workers completed 5,742 step commitments and answered 1,480 challenges drawn at a mean rate of 4 Hz. The table pools replies across both rounds for each role. The right column shows the range of the two per-run p99 values. Timings are in milliseconds. There is no deadline or retry filter.

| Role and clock | Replies | Median | p95 | p99 | Maximum | Per-run p99 range |
|---|---:|---:|---:|---:|---:|---:|
| Prefill witness | 569 | 2.056 | 2.845 | 6.792 | 43.231 | 3.349–11.879 |
| Decode witness | 911 | 2.090 | 2.338 | 3.218 | 15.181 | 3.096–3.301 |

Before warmup and the protocol's allocation, with the bank pinned, CUDA usage was 1,086 MiB higher for the live worker in all four pairs. This combines differences in engine, compilation, kernels and graph capture. The measured low point of free memory between steps was 144.56–146.56 MiB on prefill and 152.56–154.56 MiB on decode. Neither measurement isolates per-kernel memory.

## What the verifier reproduced

**All 17 sampled responses matched.** Each timed live worker was checked in a fresh process. Four samples came from independent random draws, one per worker. The other 13 added missing pause points and each run's slowest reply. Together they required 2,565,642 record checks, including repeated records when windows overlapped. This is sampled verification. No inference about the unexamined responses or a worst-case deadline follows from these counts.

| Run | Audit job | Matched replies | Records checked | Sum of rebuild times, s |
|---|---|---:|---:|---:|
| [pl1](../results/combined/audits/pl1.json) | local-20261217-051539-2776359 | 4 | 222,468 | 29.93 |
| [pl2](../results/combined/audits/pl2.json) | local-20261217-051713-2777077 | 6 | 280,778 | 31.73 |
| [dl1](../results/combined/audits/dl1.json) | local-20261217-051849-2778763 | 4 | 941,195 | 95.40 |
| [dl2](../results/combined/audits/dl2.json) | local-20261217-052139-2787225 | 3 | 1,121,201 | 125.18 |

Rebuild times exclude opening the worker, setup and checking the window metadata. They include loading previously unused incoming prefixes. The separate [calibration replay](../results/combined/audits/pc01-check.json) matched a reset after 832 of 15,968 slots. It is excluded from all timed totals.

During the first timed prefill reset replay the verifier regenerated 25,536 of 30,915 slots while all 24,576 incoming rows still held the old bytes. A separate prefill replay checked the state after 4,608 of 24,576 incoming rows. A decode replay reproduced a reset after 2,048 of 8,832 slots. At each pause the verifier checked the eventual committed records and restored the pending step's unfinished regions before recomputing the original response with the reference challenge.

## Reading the tail

[Follow-up measurements](../tails/README.md) separate first-use launch delays, CPU time spent in Linux and the wait after the final gate. The [interactive chart](../results/tails/report.html) keeps the original witness timings separate from the instrumented runs.

[Full serving traces](../commit_time/README.md) separate token-record hashing from the ledger root and time individual launches, including CUDA graph nodes and the work resumed after a park.

The local witness and native responder use the same monotonic clock with different origins. For every reply the listener time follows issue and the responder's completion check precedes witness receipt. Thus the common witness origin is at least the largest completion time minus its corresponding receipt time, and at most the smallest listener time minus its corresponding issue time, taking each difference before the extremum. `combined_endpoints.py` exports lower limits on the request and reply delays plus the shared uncertainty, with no absolute timestamps. The send return can occur after witness receipt, so the endpoint split uses the last timestamp before send.

Of 569 timed prefill challenges, 4 exceeded 10 ms. Two took 15.365 and 16.835 ms, including at least 13.309 and 14.732 ms respectively before the listener began processing the nonce. The other two took 25.661 and 43.231 ms. Both reached a step in progress and were answered after its commit. They spent 20.832 and 35.015 ms respectively in the interval covering launch, arming, waiting and any retry, excluding the separately measured commit wait. The challenge itself took 2.136 and 2.131 ms on the GPU. Host stalls can occur inside any CPU-timed interval. There were no scheduler or NUMA counters in these jobs to identify the cause. All observations count toward end-to-end latency.

Of 911 timed decode replies, 2 exceeded 10 ms. The longest took 15.181 ms, including at least 13.006 ms before the listener began and 1.993 ms on the GPU. The other took 11.431 ms, including 9.358 ms for the launch and pause interval at the commit gate. The four decode reset replies had a median of 2.054 ms and a maximum of 2.130 ms.

The four pauses in prefill resets had a median witness time of 2.214 ms and maximum of 2.324 ms. They sampled partially completed resets, including one after 36,032 of 38,906 slots. This small sample does not establish a deadline.

### Why limit the queue?

In the separate fixed-budget calibration passes, changing the eager submission window from unlimited to two checkpoints lowered the observed prefill p95 from 7.258 to 2.804 ms. Wall times were 75.393 and 75.608 s. Among positive gates, the estimated p95 time before the final challenge launch returned fell from 4.026 to 0.033 ms. This residual includes retries and other host work. The original maximum of 110.115 ms is retained. The comparison is one diagnostic pass per setting, with identical output digests and different witness draws. The timed live runs use the shorter window for prefill.

## What runs together

* Stock is the installed vLLM engine with its default scheduler and the same host connector. Live uses the synchronous V1 worker. Both warm up separately in fresh processes. Wall time covers the whole serving queue, including admission, transfers, drains and, on live, all challenges and commitments. Model loading, compilation, bank preparation, setup and subsequent verification are separate.
* The witness supplies fresh nonces. The native responder uses the [two-lane challenge](../side_by_side/README.md) and checks its checkpoint array and keyed root against the original implementation at setup. Challenge time is measured by the witness from sending the nonce to receiving the root. The pending step's gate is bound to the nonce as in [the specification](../SPEC.md).
* Before the forward, released KV is filled with [bf512](../reset_lab/README.md). Each reset chunk of up to 64 slots (8 MiB) has its own gate. Receiving a prompt prefix also has gates. Both use the announced slot order. Replay restores the exact changed prefix. The ledger and hidden digests still refer to the prior commit at a pause.
* Large prefill projections use [cooperative interruptible GEMMs](../gemm_schedules/README.md). Small or unsupported projections use stock CUTLASS plus a gate. The [one-wave FA3 path](../fa3_stop/README.md) partitions each eligible causal request and preserves its visible key prefix. Decode uses capped groups inside the captured graphs. Dispatch counts describe calls made by the host, including graph capture. A CUDA graph replay bypasses those host counters.
* The submission window limits how far eager prefill runs ahead of the GPU. The host reuses events after layer attention and periodically during long reset or receive loops. Before reusing an event it waits for the earlier recording on the forward stream. The native responder can answer and release a gate independently. CUDA graphs and replay do not require this pacing.
* A separate full-workload pass checks every step's token, position and slot mapping against GPU inputs. It also measures the footprint used by the verifier's memory profile. The challenged allocation includes model pages, KV, ledger, hidden digests and verifier filler. The measured remainder includes runtime and allocator costs. The profile leaves 128 MiB of margin above observed growth, with an additional 8 MiB allowance in the verifier check. The verifier's allowance reflects this implementation and can include reusable space.

## Runs and source records

The jobs below ran in this order on board c. Each pair compares equal work on the same board. Fresh workers reloaded the model, built the appropriate graphs, pinned the input bank and warmed up outside the timed interval. Two pairs give a spread across runs and limited evidence about rare events.

| Role | Worker | Row | Local job | Timed seconds |
|---|---|---|---|---:|
| Prefill | Stock | [pb1](../results/combined/rounds/pb1.json) | local-20261217-044157-2762923 | 80.419 |
| Prefill | Live | [pl1](../results/combined/rounds/pl1.json) | local-20261217-044458-2766099 | 75.581 |
| Prefill | Live | [pl2](../results/combined/rounds/pl2.json) | local-20261217-044809-2767586 | 75.643 |
| Prefill | Stock | [pb2](../results/combined/rounds/pb2.json) | local-20261217-045119-2768356 | 80.298 |
| Decode | Live | [dl1](../results/combined/rounds/dl1.json) | local-20261217-045421-2769534 | 112.931 |
| Decode | Stock | [db1](../results/combined/rounds/db1.json) | local-20261217-045809-2770987 | 104.608 |
| Decode | Stock | [db2](../results/combined/rounds/db2.json) | local-20261217-050133-2772030 | 104.676 |
| Decode | Live | [dl2](../results/combined/rounds/dl2.json) | local-20261217-050458-2773065 | 112.574 |

* [Reduced checks](../results/combined/checks) include NVIDIA memcheck results, forced stops, canaries and a 400-challenge responder test. [Reference passes](../results/combined/reference) include the original queue diagnostic and both profile inputs.
* [Decode output controls](../results/combined/validation) use generated-token digests and compare all but the last token directly with each live step's inputs after the bank token. The full digest also checks the final token.
* [Witness endpoint intervals](../results/combined/endpoints) contain only relative durations. [Independent audits](../results/combined/audits) include the exact challenge IDs, replay ranges and intermediate slot counts. The verification time excludes constructing the worker.

## Reproducing the comparison

From `accounting_protocol`, use the pinned software and environment in the [live setup](README.md) and [FA3 build instructions](../fa3_stop/README.md). Use a clean checkout for `FA3_SOURCE` with its CUTLASS submodule. Use a private scratch directory for the worker evidence. Keep the keys, layout openings, prompts, records and raw logs private. All commands below write to new locations.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/live:$PWD/src"
private="$POE_SCRATCH/combined-demo"
bank="$POE_SCRATCH/combined-inputs"
rows="$POE_SCRATCH/combined-rows"
umask 077
mkdir -p "$private/logs" "$rows/checks" "$rows/audits"
live/job.sh "$GPU" python live/prepare.py "$bank" --count 32
python live/test_protocol.py
python live/gemm_stop_test.py
python live/prefill_stop_test.py
memcheck() {
    live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 python -u "$@"
}
memcheck live/seedfill_test.py --out "$rows/checks/reset01.json"
memcheck live/responder_test.py kernels --p2 --out "$rows/checks/p201.json"
memcheck live/prefill_stop_test.py --small --out "$rows/checks/fa01.json"
memcheck live/gemm_stop_test.py --gpu --out "$rows/checks/gemm01.json"
live/job.sh "$GPU" python live/responder_test.py protocol --p2 --out "$rows/checks/p2proto01.json"
```

Only after all checks pass, run the two reference passes and the paired jobs. The launcher stops on errors and refuses to replace runs.

```bash
live/combined_runs.sh "$GPU" "$bank" "$private" "$rows" pc02 dc01
live/combined_runs.sh "$GPU" "$bank" "$private" "$rows" pb1 pl1 pl2 pb2 dl1 db1 db2 dl2
```

For the output controls, reuse the private serving run. These are agreement checks. They collect extra token data during execution and stay outside the timed pairs.

```bash
mkdir -p "$rows/validation"
live/job.sh "$GPU" python live/decode_control.py "$bank" "$private/dl1" "$rows/validation/v1-grouped.json" --grouped
live/job.sh "$GPU" python live/decode_control.py "$bank" "$private/dl1" "$rows/validation/v1-standard.json"
```

For offline replay, use the receipt retained by the witness for each run, the trusted reference for the same role and the private inputs. The shipped audits requested a random draw and supplemental coverage. Check the gate types present before requesting coverage in new runs. Challenge arrival times and the random audit sample change each run.

```bash
audit_run() {
    local run=$1 receipt=$2 unit=$3 ref=$4
    shift 4
    live/job.sh "$GPU" python live/audit.py "$private/$run" "$rows/audits/$run.json" \
        --unit "$unit" --receipt "$receipt" --bank "$bank" --calibration "$rows/reference/$ref.json" \
        --sample 1 --cover "$@"
}
audit_run pl1 "$receipt_pl1" prefill pc02 slowest 'inside attention' gate-up reset
audit_run pl2 "$receipt_pl2" prefill pc02 slowest 'incoming KV' QKV down output reset
audit_run dl1 "$receipt_dl1" decode dc01 slowest 'incoming KV' reset
audit_run dl2 "$receipt_dl2" decode dc01 slowest 'after attention'
python live/combined_endpoints.py "$rows/endpoints" "$private"/{pc02,dc01,pl1,pl2,dl1,dl2}
python live/combined_tables.py
python live/combined_report.py "$private/report.html"
```

The last two commands read the [shipped rows](../results/combined) on a CPU by default. To analyze the new runs, set `export POE_COMBINED_ROWS="$rows"` before those commands. Timings and reset counts come from `live/filler_rows.py`, which publishes summaries and timing arrays only. The audit rows link to their serving jobs by receipt. They disclose counts and response matches without publishing the private replay data.

## Optional schedules

[Serving](serve.py) accepts a separate option for each role. The individual options have isolated operation and CPU checks. The [integrated follow-up](../coverage_lab/DEMO.md) includes each role's option alongside the other changes in the coverage schedule.

The experimental [coverage schedule](../coverage_lab/README.md) uses `--combined --coverage` for either role.
It includes the role's option below. A reduced FA3 graph experiment faulted during memcheck and was removed.
The replacement uses eager retries. The serving results above use the original schedule.

| Live worker flags | When it can answer | Remaining wait |
|---|---|---|
| `--unit prefill --combined --repeat-gemm` | [Large FP8 projections](../interrupt_lab/live_gemm/README.md) can stop again while resuming, including on an irregular last chunk. A CUDA graph repeats the unfinished work until all output tiles are complete. | Small and unsupported projections keep a gate after stock CUTLASS. A request past the last check waits for the next gate. |
| `--unit decode --combined --decode-entry` | During [preparation](../interrupt_lab/decode_entry/README.md) of an eligible decode step, after announcement and before the worker calls `_model_forward`. | Steps with resets, imports or other possible writes use the usual gates. A request arriving after the worker closes this window can still wait through graph submission and the first QKV projection. |

Both use `--mode live`. [The recorded schedule](combined.py) selects dispatch on replay. The verifier rejects a schedule for the wrong role. Repeat passes keep the projection's gate ID because the projection only changes temporary outputs. During eligible decode preparation, the challenged bytes already match the first QKV gate (804). The responder claims that state under the announcement lock and uses the same witness nonce and gate binding as at the GPU gate. The host may continue preparing inputs while the responder works. It closes the window under the same lock and waits for any claimed reply before submitting the model. The step cannot start writing KV while the responder reads it.

Each variant needs its own fixed-budget reference before using `--account profile`. Old profiles remain valid for the original schedule. Check `dispatch.projections.repeat_dispatch` for prefill graph counts and `protocol.responder.entry_supported`, `entry_steps`, `entry_waits` and `entry_replies` for decode. The witness transcript intentionally uses the same gate for both ways of answering before the first KV write.

### Which earlier decode steps could benefit?

In the earlier [event-only runs](../interrupt_lab/graph_gaps/README.md) on the 400 W H100 NVL at 4 Hz, 2,736 of 2,811 steps per run (97.33%) had neither a reset nor a KV import. Every reply at the first QKV gate met those two conditions. The [archived timings](../results/interrupt_lab/decode_entry/historical.json) lack the exact dispatch instant and some scheduler flags. These counts give an upper limit on opportunities. They cannot establish how many delays the new path would have prevented.

| Job | Gate 804 replies | Host wait median / max, ms | Waits ≥1 ms |
|---|---:|---:|---:|
| [d1](../results/commit_time/d1.json) `local-20261217-120427-2858770` | 13 | 0.439 / 0.953 | 0 |
| [d2](../results/commit_time/d2.json) `local-20261217-121332-2861807` | 22 | 0.584 / 1.614 | 7 |

From `accounting_protocol`, run the CPU checks and reproduce the screen above. The optional extraction checks private archive hashes against the published graph analysis before writing only challenge indices and elapsed times with provenance.

```bash
PYTHONPATH=live:src python live/schedule_test.py
PYTHONPATH=live:src python live/gemm_stop_test.py
PYTHONPATH=live:src python interrupt_lab/decode_entry/test_cpu.py
python interrupt_lab/decode_entry/history.py
python interrupt_lab/decode_entry/tables.py
python interrupt_lab/live_gemm/tables.py
if [ -n "${CT:-}" ]; then
    out=$(mktemp -d)
    python interrupt_lab/decode_entry/history.py --extract "$CT" "$out/historical.json"
    cmp "$out/historical.json" results/interrupt_lab/decode_entry/historical.json
fi
```

## Differences from the measured code

The optional schedules postdate all serving measurements here. Their flags default to off. The host responder now has a claim and close operation for decode preparation, and the GEMM dispatcher can select a separate repeatable implementation. The recorded settings, gate IDs and memory profile names for the original runs are preserved.

The first diagnostic, `pc01`, predates the submission window in `live/serve.py`, `live/online.py` and `live/gates.py`. Omitting `--submission-window` retains unbounded host submission. Its original timing sidecar is preserved. The last two native timing columns are provided separately in `pc01.native.json`. The chosen reset check `pc01-check` predates the `slowest` selection option in `live/audit.py`. It selected a specific challenge ID. Neither change alters the verifier's reconstruction. The table script checks the recorded source hashes and reports differences.

The live script uses `before` in old timing sidecars for the residual outside the responder. That residual spans both endpoints. The diagnostic display now labels it accordingly. The new endpoint analysis reconstructs separate ranges from the original timestamps.
