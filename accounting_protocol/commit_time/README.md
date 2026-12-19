# Which GPU kernels can delay a witness reply?

The [combined demo](../live/COMBINED.md) can pause at the last gate before it commits a step. Once it passes that gate, a new challenge waits for commitment. The [earlier investigation](../tails/README.md) measured one such wait of **8.616 ms** in a **10.757 ms** reply. How much time goes into the token records, how much into the ledger root, and which long kernels could random challenges have missed?

**Result.** Record construction dominates the largest commitments. In prefill we also found millisecond runs of the fused activation kernel and of the GEMM resume after a challenge. In decode the only millisecond worker kernels without challenges were the imported records.

## Timing the commitment calls

The two interleaved rounds per role used one 400 W NVIDIA H100 NVL (board c), Qwen3-32B FP8 and the same vLLM build, prepared KV, calibration and live protocol as the demo. The scheduler budget stayed at **8,192 new tokens per step** across all requests. Prefill used it in 59 of 60 steps and processed 4,831 tokens in the last one. Incoming KV arrives separately in groups of 256 rows. Decode processed 1–27 new rows per step. The worker used the [warmup and local memory policy](../tails/warm.py) from the confirmation runs.

The table reports milliseconds per call. Each cell gives the median of the two within-run medians and their [min, max]. Each cell is computed separately. Steps are per round. All prefill steps with imports processed 8,192 new tokens. The last two columns separate the timed CUDA stream interval from the CPU commitment chain.

| Work in the step | Steps | Imported records | New records | Ledger root | Stream | CPU chain |
|---|---:|---:|---:|---:|---:|---:|
| Prefill, 8,192 new only | 35 | — | 2.252 [2.214, 2.289] | 0.074 [0.074, 0.075] | 2.388 [2.359, 2.417] | 0.251 [0.248, 0.253] |
| Prefill, 24,576 imported | 8 | 7.249 [7.156, 7.341] | 2.134 [2.122, 2.146] | 0.070 [0.070, 0.070] | 9.581 [9.478, 9.684] | 0.353 [0.351, 0.355] |
| Prefill, 36,864 imported | 2 | 10.870 [10.862, 10.878] | 2.076 [2.064, 2.087] | 0.073 [0.072, 0.075] | 13.105 [13.102, 13.107] | 0.469 [0.468, 0.469] |
| Decode, new only | 2,763 | — | 0.051 [0.051, 0.051] | 0.055 [0.055, 0.055] | 0.130 [0.130, 0.130] | 0.073 [0.064, 0.083] |
| Decode, any import | 48 | 2.355 [2.353, 2.358] | 0.044 [0.044, 0.044] | 0.054 [0.053, 0.055] | 2.501 [2.501, 2.502] | 0.299 [0.248, 0.351] |
| Decode, 24,576 imported | 6 | 4.984 [4.980, 4.988] | 0.044 [0.044, 0.045] | 0.052 [0.052, 0.053] | 5.136 [5.129, 5.143] | 0.334 [0.292, 0.376] |

**Step 6 in prefill** had 24,576 incoming rows and 8,192 new ones, or 4 GiB of KV. Its record calls took 9.425 [9.266, 9.584] ms, or 97.837% [97.786%, 97.889%] of the 9.633 [9.475, 9.790] ms stream interval. The root took 0.072 [0.069, 0.075] ms. The earlier witness saw only the remaining wait after its arrival. In these new runs one of 1,533 replies exceeded 10 ms. It took 10.688 ms in p1 at step 47, including 8.478 ms waiting for commitment. The largest timed stream interval reached 13.211 ms.

**Impact on serving time.** The sum of both record calls and the root divided by elapsed serving time was 0.403% [0.402%, 0.403%] for prefill and 0.373% [0.369%, 0.376%] for decode. That small fraction can still dominate an individual reply. These ratios measure time in the calls. Removing them could change scheduling.

[run.py](run.py) records CUDA events around the existing [record and root calls](../src/b3k.py), reading the events after the worker's existing stream synchronization. Each record fuses BLAKE3 over the token's 128 KiB KV, its hidden output (zeros for imports), header processing and writes to the record and persistent state. The trace cannot separate KV-only arithmetic within that kernel. The ledger root hashes the whole 12 MiB ledger every step. The stream timer runs from the beginning of the ledger and hidden-digest resets through the end of the root. It includes header transfers, record copies and submission gaps. The final root copy, synchronization, [CPU chain](../live/state.py) and witness communication fall outside this interval. A separate host timer covers the CPU chain call.

| Event run in order | Job | Serving seconds | 4 Hz replies | Max reply, ms |
|---|---|---:|---:|---:|
| [p1](../results/commit_time/p1.json) | local-20261217-120059-2857538 | 75.211 | 303 | 10.688 |
| [d1](../results/commit_time/d1.json) | local-20261217-120427-2858770 | 112.320 | 451 | 3.828 |
| [p2](../results/commit_time/p2.json) | local-20261217-120935-2860070 | 75.634 | 319 | 5.899 |
| [d2](../results/commit_time/d2.json) | local-20261217-121332-2861807 | 113.694 | 460 | 3.788 |

## Every serving kernel

[Explore the launch timings offline](../results/commit_time/report.html). Open any group to see every measured variant, including transfers and the responder. The JSON files also retain the ordinal, variant, ledger interval and duration of every activity lasting at least 1 ms.

We ran the same workload again with CUPTI concurrent kernel, memcpy and memset tracing, first without challenge arrivals, then with the 4 Hz witness. These are separate diagnostics, one run of each condition per role. The quiet test hook keeps the live protocol, gates, resets and commitments in place. It supplies an empty list of arrival times. Setup, warmup and offline replay are outside the traced interval. The profiler records individual graph nodes without kernel replay.

| Trace in order | Job | Serving seconds | GPU kernels | Kernel nodes in graphs | Copies and memsets | Replies |
|---|---|---:|---:|---:|---:|---:|
| [Prefill, quiet](../results/commit_time/pq2.json) | local-20261217-121753-2863567 | 75.374 | 463,263 | 0 | 144,777 | 0 |
| [Decode, quiet](../results/commit_time/dq2.json) | local-20261217-122114-2864906 | 120.278 | 5,659,892 | 5,543,931 | 99,375 | 0 |
| [Prefill, 4 Hz](../results/commit_time/pt1.json) | local-20261217-122523-2866351 | 76.030 | 465,153 | 1,890 | 144,777 | 315 |
| [Decode, 4 Hz](../results/commit_time/dt1.json) | local-20261217-122844-2870955 | 121.450 | 5,662,580 | 5,546,619 | 99,375 | 448 |

### All launches of at least a millisecond without arrivals

| Role | Kernel | Total launches | ≥1 ms | Max, ms | Can this invocation stop early? |
|---|---|---:|---:|---:|---|
| Prefill | Record imported tokens | 24 | 24 | 10.899 | No |
| Prefill | Gate and up projections, GEMM first pass | 3,840 | 3,840 | 5.781 | Yes |
| Prefill | Down projection, GEMM first pass | 3,840 | 3,840 | 2.814 | Yes |
| Prefill | Record new tokens | 60 | 60 | 2.508 | No |
| Prefill | Fused SiLU, multiplication and FP8 quantization | 3,840 | 1,811 | 1.419 | No |
| Prefill | QKV projection, GEMM first pass | 3,840 | 3,776 | 1.126 | Yes |
| Decode | Record imported tokens | 48 | 48 | 5.068 | No |

During quiet prefill the longest FA3 launch took **0.575 ms** and the longest KV reset kernel **0.102 ms**. During quiet decode every launch over the threshold came from an import. The maximum over all other decode kernels was **0.456 ms**, including grouped FA3 at up to 0.094 ms and FP8 projections up to 0.109 ms. No individual memcpy or memset reached 1 ms in either quiet run.

The ledger's three launches were short at both volumes. Without arrivals the chunk hash and two reductions took median times of **31.952, 20.896 and 7.488 µs** in prefill and **23.040, 14.368 and 5.344 µs** in decode. CUDA event intervals also include gaps and dispatch costs. Use the event runs for costs in the worker without CUPTI.

### What changes during challenges

A new risk appears on **resuming a projection**. The first [GEMM pass](../fast_start/tile_step.cuh) can stop within a tile. The [resume pass](../live/gemm_stop.py) uses [mode 3](../pause_lab/igemm.cu) and finishes the remaining tiles without another stop. With 4 Hz arrivals, 135 of 192 GEMM resumes following a parked gate ran for at least 1 ms, including 3 at or above 5 ms. The longest took 5.624 ms. By comparison, the longest of 110 FA3 resumes following a parked gate took 0.582 ms.

Two second challenges arrived close enough to encounter the down projection while it was still resuming. The remaining times below run from the start of the next GPU wait kernel until the resume finished. They exclude the earlier time from nonce issue to GPU launch. The wait kernel also waits for the next gate.

| Prefill challenge | Step | Resume, ms | Remaining, ms | GPU wait, ms | Witness reply, ms |
|---|---:|---:|---:|---:|---:|
| 23 | 6 | 1.882 | 1.633 | 1.896 | 4.085 |
| 87 | 17 | 2.621 | 2.510 | 2.779 | 4.991 |

The longest prefill reply in the traced run still came from commitment. Challenge 193 took 7.408 ms including a 5.315 ms wait for step 34. In decode all 48 import kernels again reached 1 ms. The only other millisecond launches there were the responder and deliberately parked gates.

The slowest traced decode reply (challenge 48) took 7.709 ms. The responder waited 5.500 ms for the first QKV gate. During that wait, no one worker activity overlapped for more than 28 µs. A 4.289 ms gap ended at the next graph node. In 16 of 18 decode GPU waits of at least 1 ms we observed a gap of at least 1 ms ending at a graph node. A gap means there was no recorded worker kernel or copy in that interval. These traces cannot attribute the gap to a particular host or driver call.

**Implication.** Prioritize a way to answer during record construction that binds the partially updated state. Splitting launches alone would leave the protocol's final gate in the same place. The next prefill targets are the uninterruptible GEMM resume and the fused activation kernel.

### Checks and limits

[export.py](export.py) verifies the sealed witness transcript's ordering and completion, reference workload, per-step forward, import and reset counts, input and output digests, calibration and responder hashes. These diagnostics did not repeat the separate verifier audit. [cpu/kernels.py](cpu/kernels.py) reconstructs the expected number of attention calls per step from the private request rows, checks all projections, resets, pause gates, record grids and ledger reductions, and checks that decode projections and attention ran as graph nodes. Across all four traces CUPTI recorded 12,250,888 kernels including 11,092,440 graph nodes and another 488,304 copies or memsets. It reported zero dropped records, and every recorded duration was positive.

Within each trace the challenge graph runs from the beginning of `rsp_wait` through the end of `rsp_end`. The table separates worker launches overlapping that whole interval from other work and from the responder stream. This conservative label includes work before a gate parks. The resume classification requires the response chain to start during the preceding gate. A wait is associated with its challenge in order only when graph counts match the replies with zero retries. A ledger interval ends at the final ledger reduction of its numbered step. Later sampling belongs to the next interval. One symbol digest can appear under several roles, including the two record calls. Times use a common GPU activity clock within a process. Only the public summary rows are required for the tables. Raw traces and private evidence stay in the local scratch directory.

Tracing changes timing. The traced 4 Hz prefill and decode runs took 0.806% and 7.471% longer, respectively, than the corresponding median time with event timers alone. The maximum reply in the two decode runs with events alone was 3.828 ms. The extra graph delay could include profiler overhead. No measured maximum here bounds future response times. A sequence of short kernels, host scheduling or the time between pause points can still delay a challenge.

## Reproduction

From the repository root on a CPU, use Python and NumPy.

```bash
python accounting_protocol/commit_time/tables.py
python accounting_protocol/commit_time/kernel_tables.py
python accounting_protocol/commit_time/report.py /tmp/serving-kernels.html
```

For fresh GPU jobs, follow the [combined demo setup](../live/COMBINED.md#reproducing-the-comparison) from `accounting_protocol`. Set `BANK`, `GPU`, and `LOCAL` (the GPU-local NUMA memory node). The collector uses the installed CUDA 12.9 CUPTI headers and library, g++ and c++filt. Keep the private run directories outside the repository. Stop after any GPU fault.

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/live:$PWD/src"
scratch=$(mktemp -d "$POE_SCRATCH/commit.XXXXXXXX")
rows="$scratch/rows"
mkdir "$rows"
live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 \
  python -u commit_time/check.py "$rows/check01.json"
live/job.sh "$GPU" python -u commit_time/collect.py --pilot "$scratch/pilot" "$rows/pilot04.json"
time_worker() {
    local label=$1 role=$2 entry=$3 ref=pc02
    shift 3
    local -a args=(--requests 64 --submission-window 2)
    if [[ $role == decode ]]; then
        ref=dc01
        args=(--requests 48)
    fi
    live/job.sh "$GPU" numactl --membind="$LOCAL" python -u "commit_time/$entry.py" "$@" \
        "$BANK" "$scratch/$label" --mode live --combined --unit "$role" "${args[@]}" \
        --rate 4 --account profile --calibration "results/combined/reference/$ref.json"
}
for round in 1 2; do
    time_worker "p$round" prefill run
    time_worker "d$round" decode run
done
time_worker pq2 prefill collect --quiet
time_worker dq2 decode collect --quiet
time_worker pt1 prefill collect
time_worker dt1 decode collect
python commit_time/export.py "$rows" "$scratch"/{p1,d1,p2,d2}
python commit_time/cpu/kernels.py "$rows" "$scratch"/{pq2,dq2,pt1,dt1}
export POE_COMMIT_ROWS="$rows"
python commit_time/tables.py
python commit_time/kernel_tables.py
python commit_time/report.py "$scratch/report.html"
```

## Differences from the measured code

The serving and protocol sources are unchanged. The [reduced check](../results/commit_time/check01.json) matched the CPU BLAKE3 implementation under compute-sanitizer (local-20261217-120049-2857474). The [collector check](../results/commit_time/pilot04.json) measured three eager launches and nine graph nodes with matching roots (local-20261217-121323-2861749). Earlier collector pilots failed during activity iteration or counted a separate zero-fill launch in the check. The first quiet prefill attempt failed before serving due to a Python module name collision. The CPU reducer now lives in a separate directory. Only completed, checked runs contribute timings. All row files retain the measurement source hashes.
