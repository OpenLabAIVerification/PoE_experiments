# Interruptible prefill GEMMs and attention memory on Hopper

## Question and answer

How much of the GEMM slowdown comes from the particular kernel we made interruptible? How much
device memory do GEMM and attention stops add? These are microbenchmarks using synthetic FP8 inputs
at the prefill shapes from the [pause lab](../pause_lab/README.md).

- **The large GEMM penalty depends on the schedule.** At every tested shape the cooperative
  in-tile variant beat its ping-pong counterpart. Making the cooperative kernel interruptible
  added little to its own time. For QKV and gate-up the plain cooperative kernel was already
  slower than installed vLLM. The earlier gate-up win on a different board did not repeat here.
- **Progress state is small.** A stopped kernel discards incomplete tiles and recomputes them on
  resume. There is no copy of weights, KV or output for the pause. A single stream can reuse its
  counters once each resume finishes. Sharing them removes the history of earlier chunks.
- **Large attention graphs have a separate device cost.** Fresh processes showed a larger
  footprint for the interruptible attention graph even with shared counters. Much of the increase
  persisted after graph destruction. A measurement that captured the stock graph second in the
  same process could therefore miss part of the cost. The GEMM graphs had equal device deltas
  at the measurement resolution.

## What changes between the kernels

The [original tile-boundary implementation](../pause_lab/igemm.cu) polls between output tiles.
The [in-tile implementation](../fast_start/tile_ext.py) consults the relay before each K step.
One producer chooses the cutoff for the cluster. Both blocks must agree on which steps to issue
and consume, then drain the outstanding work before resuming from the last complete output tile.
The cooperative kernel computes more output per decision. The comparison changes tile shape
and warp scheduling together, so it cannot identify a single instruction as the cause.

The GEMM timing graphs have no real challenge computation. Native pause trials run separately.
The memory test uses the [one-wave attention implementation](../fa3_stop/README.md) with a host
gate and masked resume. It holds a common input, output and validation reference outside each
measurement and gives both paths the same log-sum-exp lifetime. Stock allocates that tensor
during capture and the private implementation allocates it beforehand. The live allocation
columns include both. Different allocator bins and graph pools affect the reserve columns.

<!-- measured -->
## GEMM time without a request

NVIDIA H100 NVL, board c, 400 W. During the measured sections the SM clock was 675 MHz median (p5–p95 510–1770). The median power was 397.9 W. Job `local-20261217-025700-2590724` used 31 paired rounds, 2 calls per graph after 1 s of warm-up per shape. Each cell gives the median [quartiles].

Each comparison used its own reference, test, test, reference sequence in randomized order within each round. The change is the percentage difference between the two sums. Positive means slower. The plain columns include neither the stop logic nor a gate. The step columns include the in-tile checks, gate and masked resume. PP means ping-pong and CO means cooperative.

### Paired change relative to the same plain kernel

This isolates the cost of making each schedule interruptible. The last column directly compares the two interruptible builds.

| Rows and GEMM | PP step vs PP plain, % | CO step vs CO plain, % | CO step vs PP step, % |
|---|---|---|---|
| 8,192 qkv | 26.81 [26.38, 27.07] | 1.16 [0.90, 1.27] | -13.17 [-13.47, -13.01] |
| 8,192 o | 22.51 [22.31, 23.10] | 1.24 [1.10, 1.43] | -15.14 [-15.62, -14.68] |
| 8,192 gu | 32.54 [28.95, 36.25] | 1.56 [-0.16, 2.44] | -15.20 [-17.01, -12.42] |
| 8,192 down | 20.94 [20.15, 21.28] | 0.48 [0.19, 0.54] | -15.50 [-16.11, -14.89] |
| 8,184 qkv | 26.84 [26.62, 27.26] | 1.19 [1.13, 2.24] | -13.29 [-13.86, -13.12] |
| 8,184 o | 22.20 [22.08, 22.72] | 1.31 [1.15, 1.43] | -14.48 [-14.87, -14.33] |
| 8,184 gu | 34.04 [29.72, 39.75] | 0.95 [-0.63, 3.58] | -12.47 [-15.60, -10.24] |
| 8,184 down | 19.98 [19.49, 21.19] | 0.56 [0.48, 1.73] | -15.62 [-16.29, -14.61] |

At 8,192 rows the paired medians span 0.48–1.56% for cooperative and 20.94–32.54% for ping-pong. The gate-up cooperative interval crosses zero.

### Paired change relative to installed vLLM

The stock time pools the flanking vLLM observations. Each percentage uses only its own pair. The tiles have dimensions M × N × K of 128 × 128 × 128 for PP and 256 × 128 × 128 for CO.

| Rows and GEMM | N × K | Stock, ms | PP plain, % | CO plain, % | PP step, % | CO step, % |
|---|---|---|---|---|---|---|
| 8,192 qkv | 10,240 × 5,120 | 1.282 [1.234, 1.340] | -0.08 [-0.18, 0.00] | 8.59 [7.12, 9.00] | 26.97 [26.68, 27.17] | 9.85 [7.94, 10.51] |
| 8,192 o | 5,120 × 8,192 | 0.975 [0.937, 1.015] | -2.74 [-3.07, -2.01] | -0.42 [-0.75, -0.39] | 19.28 [18.67, 20.03] | 1.09 [0.76, 1.18] |
| 8,192 gu | 51,200 × 5,120 | 6.524 [6.138, 7.295] | 3.11 [-0.69, 6.96] | 13.07 [11.14, 21.40] | 33.28 [28.11, 38.01] | 16.15 [10.70, 22.09] |
| 8,192 down | 5,120 × 25,600 | 3.040 [3.036, 3.173] | -1.31 [-3.04, -1.21] | -0.14 [-0.19, 0.13] | 19.59 [19.43, 19.79] | 0.39 [0.27, 0.49] |
| 8,184 qkv | 10,240 × 5,120 | 1.308 [1.260, 1.397] | -0.05 [-0.23, 0.03] | 8.99 [8.21, 9.29] | 26.37 [24.20, 27.08] | 9.53 [8.20, 10.42] |
| 8,184 o | 5,120 × 8,192 | 1.028 [0.987, 1.030] | -0.06 [-0.10, 0.05] | 3.01 [2.74, 3.11] | 22.30 [22.07, 22.47] | 4.51 [4.17, 4.74] |
| 8,184 gu | 51,200 × 5,120 | 6.625 [6.147, 7.529] | 1.38 [-1.32, 8.16] | 15.90 [11.83, 20.02] | 34.81 [31.11, 39.70] | 13.85 [8.83, 19.54] |
| 8,184 down | 5,120 × 25,600 | 3.278 [3.134, 3.411] | -1.45 [-2.35, -0.02] | 1.13 [0.58, 2.01] | 20.40 [19.66, 21.25] | 1.72 [1.54, 2.81] |

Gate alone and tile-boundary controls, also relative to installed vLLM.

| Rows and GEMM | Stock + gate, % | PP boundary, % | CO boundary, % |
|---|---|---|---|
| 8,192 qkv | 0.25 [-0.01, 0.58] | 7.56 [7.20, 7.92] | 13.11 [11.93, 13.76] |
| 8,192 o | 0.31 [0.11, 0.37] | 3.03 [2.51, 4.08] | 3.09 [2.81, 3.24] |
| 8,192 gu | 2.75 [-1.70, 6.31] | 12.76 [8.93, 17.39] | 20.13 [16.20, 24.91] |
| 8,192 down | 0.09 [-0.05, 0.45] | 0.84 [0.00, 0.94] | 1.06 [0.99, 2.04] |
| 8,184 qkv | 0.28 [0.10, 0.52] | 7.30 [6.14, 7.71] | 13.36 [12.67, 13.82] |
| 8,184 o | 0.44 [0.34, 0.54] | 5.93 [5.66, 5.97] | 6.39 [6.13, 6.61] |
| 8,184 gu | 5.32 [-0.46, 9.70] | 14.83 [9.85, 20.22] | 20.22 [15.97, 28.64] |
| 8,184 down | -0.47 [-1.57, 0.12] | 1.84 [1.17, 1.98] | 2.28 [1.59, 3.36] |

## Pauses and correctness

All 4,096 native request trials and 16 forced resumes matched stock output byte for byte. Before forced resume each committed tile matched and all other tiles held the original poison. The dry graph checks and input hashes passed.

A native host thread targeted 128 stratified fractions of each dry median per shape and variant. It held each park for 2,000 µs. A trial can finish before the thread fires or miss the gate. The latency distributions condition on a park, retain all outliers, and measure from host request to gate acknowledgement. Rework is the discarded fraction of padded K steps among trials with a stop. The tables pool shapes within each row count.

| Rows and method | Parks / trials | Wait, µs | p99 / max, µs | Stops · redo, % |
|---|---|---|---|---|
| 8,192 pp_tile | 428/512 | 45.22 [32.90, 66.45] | 152.44 / 159.81 | — |
| 8,192 pp_step | 389/512 | 9.45 [8.26, 11.85] | 31.72 / 54.01 | 382 · 1.30 [0.53, 2.48] |
| 8,192 co_tile | 377/512 | 54.31 [39.29, 86.65] | 277.72 / 316.52 | — |
| 8,192 co_step | 386/512 | 11.72 [9.50, 14.31] | 19.84 / 30.81 | 383 · 2.68 [0.67, 5.23] |
| 8,184 pp_tile | 418/512 | 45.33 [33.46, 63.54] | 156.19 / 160.09 | — |
| 8,184 pp_step | 374/512 | 9.95 [8.36, 11.97] | 15.04 / 130.90 | 366 · 1.35 [0.48, 2.57] |
| 8,184 co_tile | 366/512 | 55.55 [39.23, 90.20] | 279.51 / 286.74 | — |
| 8,184 co_step | 373/512 | 12.80 [9.71, 14.75] | 20.48 / 2,094.23 | 371 · 2.66 [0.71, 4.97] |

The longest cooperative step wait was 2,094.23 µs. The request arrived 609.10 µs after the timer started, while the host returned from enqueue at 2,691.10 µs. This includes host submission time. Among the 754 of 759 cooperative parks requested after enqueue returned, the maximum was 30.81 µs. These are sample maxima.

## GPU memory

The attention case has 8,192 query rows, 40,960 keys, one split and 32 chunks. Each interruptible chunk uses 131 int32 words (524 bytes). The mapped host control uses 16 bytes. The table counts device memory only.

### Live tensor allocations

The installed and private attention paths both retain the same softmax log-sum-exp outputs. Each delta includes planner metadata and progress state, relative to the indicated stock control. Payload counts requested tensor bytes. Allocated counts allocator rounding too. Values agreed in both orders with one and repeated calls. No graph replay raised peak live tensor allocation.

| Test | Reference | Progress, B | Extra payload, B | Extra allocated, B |
|---|---|---|---|---|
| gu pp_tile | vllm | 1,024 | 1,024 | 1,024 |
| gu co_tile | vllm | 1,024 | 1,024 | 1,024 |
| gu pp_step | vllm | 2,048 | 2,048 | 2,048 |
| gu co_step | vllm | 2,048 | 2,048 | 2,048 |
| down co_tile | vllm | 1,024 | 1,024 | 1,024 |
| down co_step | vllm | 2,048 | 2,048 | 2,048 |
| attention stock_chunks | uncut | 0 | 1,488 | 47,616 |
| attention stop | uncut | 16,768 | 18,256 | 80,384 |
| attention reuse | uncut | 524 | 2,012 | 48,640 |
| attention stop | stock_chunks | 16,768 | 16,768 | 32,768 |
| attention reuse | stock_chunks | 524 | 524 | 1,024 |

The sequential reuse test forces a stop in each chunk during warm-up and checks both output and log-sum-exp values against the uncut reference. Only the final chunk’s counters remain available when reusing one buffer. The original timing study kept all counters for diagnostics.

### Device memory including CUDA graphs

Each graph repeats the same operation 64 times serially, sharing inputs, outputs, metadata and work buffers between repetitions. The GEMM operation runs QKV, output, gate-up and down projection in order on independent inputs. This is a graph size test, with no full model, model-wide KV cache, challenge computation or concurrent work.

Each variant ran in two fresh processes, with the second set in reverse order. Both sets gave the same deltas. The first capture column reports the decrease in free device memory from before preparation to replay. PyTorch reserve is included in that decrease. Retained measures the remaining decrease after graph release and emptying the allocator cache. Recapture gives the increment from the new baseline in that same process. Modules were already warm.

| Operation | First capture, MiB | PyTorch reserve, MiB | Retained, MiB | Recapture, MiB |
|---|---|---|---|---|
| Uncut stock FA3 | 24 | 24 | 0 | 24 |
| Stock chunks + gates | 22 | 6 | 16 | 6 |
| FA3 stop | 44 | 4 | 40 | 4 |
| FA3 stop, shared buffer | 44 | 4 | 40 | 4 |
| Four stock GEMMs | 2 | 2 | 0 | 2 |
| Four cooperative stops | 2 | 2 | 0 | 2 |

The interruptible attention graph cost 20 MiB more than uncut stock and 22 MiB more than gated chunks. The extra footprint survived sharing the progress buffer. The values outside PyTorch reserve are process-level observations. They do not identify a particular driver allocation.

### Launch resources

The profiler ran separately after the memory measurements. The table shows the main compute kernel per launch. Gate and resume launches execute separately. Shared memory here is on-chip.

| Operation | Threads / block | Registers / thread | Shared KiB / block |
|---|---|---|---|
| Uncut stock FA3 | 384 | 168 | 163 |
| Stock chunks + gates | 384 | 168 | 163 |
| FA3 stop | 384 | 168 | 163 |
| FA3 stop, shared buffer | 384 | 168 | 163 |
| Four stock GEMMs | 384 | 168 | 209 |
| Four stock GEMMs | 384 | 168 | 225 |
| Four cooperative stops | 384 | 168 | 225 |
| gu pp_plain | 384 | 168 | 209 |
| gu pp_tile | 384 | 168 | 209 |
| gu pp_step | 384 | 168 | 209 |
| gu co_plain | 384 | 168 | 225 |
| gu co_tile | 384 | 168 | 225 |
| gu co_step | 384 | 168 | 225 |

## Job records

| File stem | Job | Result |
|---|---|---|
| check01 | `local-20261217-025429-2590049` | memcheck errors 0, complete |
| check02 | `local-20261217-030119-2596753` | memcheck errors 0, failed host check, excluded |
| check03 | `local-20261217-030150-2596935` | memcheck errors 0, complete |
| check04 | `local-20261217-030432-2598520` | memcheck errors 0, complete |
| check05 | `local-20261217-030447-2598698` | memcheck errors 0, complete |
| timing01 | `local-20261217-025700-2590724` | complete |
| memory01 | `local-20261217-030208-2597096` | complete |
| uncut01 | `local-20261217-030516-2598890` | complete |
| stock_chunks01 | `local-20261217-030530-2599027` | complete |
| stop01 | `local-20261217-030544-2599168` | complete |
| reuse01 | `local-20261217-030558-2599324` | complete |
| stock401 | `local-20261217-030612-2599448` | complete |
| co401 | `local-20261217-030625-2599570` | complete |
| uncut02 | `local-20261217-030759-2600638` | complete |
| stock_chunks02 | `local-20261217-030745-2600397` | complete |
| stop02 | `local-20261217-030731-2600253` | complete |
| reuse02 | `local-20261217-030718-2600138` | complete |
| stock402 | `local-20261217-030705-2599944` | complete |
| co402 | `local-20261217-030652-2599812` | complete |

<!-- end measured -->

## Running it

Run from `accounting_protocol/`. Python and NumPy suffice to reproduce the tables from the
[recorded rows](../results/gemm_schedules). The audit checks the plans, timing order, counters,
source hashes, profiler coverage, graph lifetimes and available fingerprints. Correctness flags
record online comparisons. The saved rows do not contain the full tensors.

```bash
export CUDA_VISIBLE_DEVICES=""
python gemm_schedules/audit.py
python gemm_schedules/tables.py
python gemm_schedules/tables.py --check
python gemm_schedules/test_results.py
```

For GPU work use the [FA3 environment and source revision](../fa3_stop/TABLES.md#reproduction-ledger)
and installed vLLM CUTLASS headers. Set `FA3_SOURCE` to the clean pinned checkout with the CUTLASS
submodule initialized. Set `POE_SCRATCH`, `POE_MODEL_CACHE`, `POE_BOARD_LABEL` and an idle scheduled
GPU index `GPU` for the [launcher](../live/job.sh). All builds go in scratch. Use fresh outputs and
keep job boundaries clear of neighboring timed work. Inspect each reduced check before continuing
and stop after any GPU fault or hang.

```bash
set -euo pipefail
out=$(mktemp -d "$POE_SCRATCH/gemm-repeat.XXXXXXXX")
for mode in bench memory isolated-co4 isolated-reuse; do
    script=${mode%%-*}
    extra=()
    if [[ "$script" == isolated ]]; then extra=(--name "${mode#*-}"); fi
    live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 \
        python "gemm_schedules/$script.py" "$out/$mode.json" --small "${extra[@]}" 2>&1 | tee "$out/$mode.log"
    python fa3_stop/memcheck.py "$out/$mode-check.json" "$out/$mode.json=$out/$mode.log"
done
```

Run the full jobs only after the reduced checks pass on the same code. Each isolated graph needs
a fresh Python process. The second pass reverses the order.

```bash
live/job.sh "$GPU" python gemm_schedules/bench.py "$out/timing.json"
live/job.sh "$GPU" python gemm_schedules/memory.py "$out/footprint.json"
for order in forward reverse; do
    names=(uncut stock_chunks stop reuse stock4 co4)
    if [[ "$order" == reverse ]]; then names=(co4 stock4 reuse stop stock_chunks uncut); fi
    for name in "${names[@]}"; do
        live/job.sh "$GPU" python gemm_schedules/isolated.py "$out/$name-$order.json" --name "$name"
    done
done
```

## Files

- `bench.py` times unchanged GEMM kernels. `memory.py` measures live allocations and separate
  eager launches. `isolated.py` measures the first capture and recapture in fresh processes.
- `audit.py`, `tables.py` and `test_results.py` analyze the shipped rows offline.

## Differences from the measured code

- `check02` stopped in the host validator. It compared launch-order progress with head-major
  costs. The corrected validator reorders costs using the FA3 scheduler permutation and ignores
  inactive counter slots on reuse. `check03` and the full job use that correction. No CUDA code changed.
- Some short traces in `memory01` missed their first launch. The resource table uses its complete
  gate-up traces and the separate isolated profiles bracketed by sentinel gates. The sentinels ran
  outside the measured graphs. All raw measurement rows, including the incomplete check, remain.
- The complete measurements use the shipped scripts. There are no changes to live serving or the protocol.

An open optimization is to amortize the cluster decision over several K steps in the faster plain
schedule and remeasure the wait tail together with throughput.
