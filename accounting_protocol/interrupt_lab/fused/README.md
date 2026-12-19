# Interruptible fused prefill operations on synthetic Qwen3 data

The [quiet prefill trace](../../results/commit_time/pq2.json) reached 530.8 µs in `triton_red_fused_4`, 422.8 µs in `triton_red_fused_1` and 165.7 µs in KV insertion. The [longest interval before an FA3 launch](../../results/interrupt_lab/budget/tables.md) was 713.9 µs including intervening work and submission gaps. The measurements below isolate the operations that prepare queries and write KV, plus other recurring per-layer reductions. They exclude FA3 itself, serving, challenge computation and network delays.

## Before attention

**Use one fused launch and a gate at its end when the KV layout and scales match.** At 8,192 rows this took 89.92 µs including the gate, compared with 375.42 µs for the later-layer demo binary and unmodified KV writer without gates. The longest observed wait was 105.51 µs. A request can stop before attention, once the entire KV update is visible. There is no pause inside this launch.

[The specialized Triton kernel](qk.py) computes per-head Q/K RMSNorm, rotary embeddings and FP8 query conversion, retaining the inputs through both halves of the rotation. It preserves the BF16 K output. The direct path also quantizes K and V into the target slots. The split path leaves cache insertion to the installed vLLM extension and adds a gate before it, so a pause after Q/K computation still sees the entire pre-write cache. The gate after insertion sees the completed update.

[Measured completion times](../../results/interrupt_lab/fused/prefix01.json) compare against the stock `_4` binary plus the stock KV writer. Both columns give median [25th, 75th percentiles] in µs. Negative paired changes mean faster. All schedules shown include a gate at the end.

| Rows | Method | Stock µs | Gated µs | Paired change % | Parks / attempts | Wait µs, median / p99 / max |
|---:|---|---:|---:|---:|---:|---:|
| 8,192 | Direct, one group | 375.42 [375.22, 375.56] | 89.92 [89.81, 89.97] | −76.06 [−76.08, −76.02] | 33 / 33 | 58.39 / 104.26 / 105.51 |
| 8,192 | Split, one Q/K group | 375.32 [374.96, 375.76] | 179.12 [178.87, 179.30] | −52.26 [−52.35, −52.22] | 33 / 33 | 47.76 / 95.23 / 95.72 |
| 4,831 | Direct, one group | 222.39 [222.30, 222.46] | 55.88 [55.78, 55.95] | −74.87 [−74.92, −74.84] | 33 / 33 | 36.14 / 64.09 / 64.81 |
| 4,831 | Split, one Q/K group | 222.60 [222.43, 222.68] | 108.44 [108.29, 108.50] | −51.28 [−51.33, −51.24] | 33 / 33 | 31.92 / 58.13 / 58.73 |

For a pause inside the Q/K calculation with no intermediate KV writes, two Q/K groups plus the separate writer took 185.50 µs [185.36, 185.70] at 8,192 rows. Of 33 parks, 9 came after the first group, 8 before KV insertion and 16 after insertion. Waits were 37.64 / 91.51 / 92.33 µs (median / p99 / maximum).

With the first-layer `_1` binary, the one-group direct comparison at 8,192 rows gave −76.06% [−76.09, −76.04]. The unsplit direct kernel without any gate took 87.15 µs [87.03, 87.26] in the `_4` comparison. Most of the saving comes from the kernel replacement.

**Partial KV publication needs a replay rule.** Two direct groups at 8,192 rows took 97.06 µs [96.92, 97.21]. All 33 requests parked and 17 parked after the first group. The longest wait was 57.07 µs. That intermediate gate exposes just the written slots, so a verifier would have to know which group completed. The separate writer and one-group direct options avoid exposing a partially updated cache at a gate. None of these tests changes the verifier.

[The harness](bench.py) uses synthetic finite inputs, per-token positions, permuted physical KV pages within a 24,576-block allocation, Q scale 0.03125 and unit K/V scales. It tests unique, valid slots. The direct kernel specializes that layout and unit KV scales. Padded or aliased slots, alternate layouts and other KV scales are outside this result. The test compares every FP8 Q byte, BF16 K byte and the entire cache, including untouched pages, at each group boundary and after resuming. Both stock binaries produced identical reference bytes on the tested inputs. Input digests also matched at the end.

## Packing and residual normalization

[The other recurring reductions](packing.py) pack the attention output for the output projection, normalize a residual sum for the gate-up projection, and form the next layer’s residual and normalized inputs before QKV. The specialized kernels keep row values in registers through quantization. They reduce absolute values without computing a maximum index. Both norms preserve the cached FP32 accumulation order. The next-layer variant takes the maximum in FP32, then quantizes the BF16-rounded values. [The harness](norm.py) checks the FP8 outputs, FP32 scales and both additional BF16 outputs where present, including untouched suffixes and resumed results.

[Two-group measurements](../../results/interrupt_lab/fused/norm01.json) include one internal gate and one terminal gate. Each comparison uses that operation’s original demo binary. Columns use the same units and statistics as above.

| Rows | Operation | Stock µs | Gated µs | Paired change % | Parks / attempts | Wait µs, median / p99 / max |
|---:|---|---:|---:|---:|---:|---:|
| 8,192 | Pack attention | 134.40 [134.24, 134.99] | 67.43 [67.28, 67.52] | −49.86 [−50.10, −49.75] | 33 / 33 | 18.94 / 43.62 / 44.38 |
| 8,192 | Gate-up norm | 164.43 [156.82, 164.86] | 75.36 [75.17, 75.49] | −54.04 [−54.21, −51.94] | 33 / 33 | 27.09 / 46.38 / 46.64 |
| 8,192 | Next-layer residual | 195.23 [186.92, 216.22] | 152.82 [150.50, 157.23] | −21.93 [−27.02, −19.53] | 33 / 33 | 41.39 / 84.20 / 84.22 |
| 4,831 | Pack attention | 80.90 [80.73, 81.10] | 45.50 [45.40, 45.56] | −43.77 [−43.87, −43.70] | 33 / 33 | 17.04 / 29.33 / 29.71 |
| 4,831 | Gate-up norm | 88.61 [88.53, 88.69] | 50.58 [50.43, 50.68] | −42.91 [−43.04, −42.79] | 33 / 33 | 16.67 / 33.54 / 33.94 |
| 4,831 | Next-layer residual | 132.10 [128.81, 133.24] | 99.09 [97.57, 99.60] | −24.71 [−25.31, −23.97] | 32 / 33 | 29.41 / 70.03 / 76.90 |

One of 96 CUDA event intervals for the two-group gate-up norm at 8,192 rows reached **2,510.62 µs**. It was the first group in that event trial. The measurement includes any gap in launch submission and does not isolate GPU execution. The longest observed pause in the separate request trials was 46.64 µs for that schedule. Four groups gave −42.21% [−42.55, −40.08] against stock, a 29.47 µs maximum interval, and 32 parks in 33 attempts. The eight-group next-layer residual cost +6.29% [2.09, 8.03] against stock on full chunks, so finer splits have a cost.

The per-step embedding and final normalization together accounted for 0.025% of quiet prefill time and peaked at 241.2 µs and 131.6 µs. They remain unchanged. The separate [SiLU study](../README.md#fused-silu-multiplication-and-fp8-quantization) covers the other large prefill reduction.

## Estimated effect on prefill

The [CPU projection](impact.py) estimates **3.172% less elapsed prefill time** from these substitutions alone. It uses one direct Q/K and KV group, two groups for packing, four for gate-up normalization and two for the next-layer residual. Four groups avoid the long interval observed in the two-group normalization sample. That choice was made after examining the timings.

| Operation | Original share % | Weighted paired change % | Estimated change in elapsed time, pp | Projected share % |
|---|---:|---:|---:|---:|
| Q/K and KV write | 2.610 | −76.04 [−76.06, −76.01] | −1.985 | 0.646 |
| Pack attention | 0.987 | −49.80 [−50.04, −49.70] | −0.492 | 0.512 |
| Gate-up norm | 1.043 | −42.05 [−42.42, −39.94] | −0.439 | 0.624 |
| Next-layer residual | 1.169 | −21.96 [−26.98, −19.59] | −0.257 | 0.942 |

Within each round index, the calculation weights the two-call means by the number of invocations in the quiet trace, with 59 full steps and one partial step. It divides the weighted gated time by the weighted stock time for each operation. Each original share is adjusted by the median of those paired changes. The projected shares use the adjusted total. All other work and gaps stay fixed. These figures assume the isolated ratios carry over under serving load. They exclude the other studies' proposed changes.

## Measurement method

The timed jobs used one NVIDIA H100 NVL at 400 W, board c. The prefix job was `local-20261217-161922-2992047` and the packing job was `local-20261217-162548-3000025`. Each shape ran 21 interleaved rounds per comparison. Each round timed reference, candidate, candidate, reference with CUDA events, each averaged over four calls on resident data. The reference had no gates. The change in each round divides the sum of the two candidate times by the sum of the two reference times and subtracts one. Separate measurements covered ungated specializations and stock with gates. The original trace includes the rest of the model and had different timings. These isolated ratios do not measure throughput in serving.

Separate CUDA event probes sampled the intervals through each gate. In pause trials a native listener published requests at shuffled time offsets spanning a typical gated operation, plus one immediate request. It held each observed park for 2 ms as a stand-in for a reply. Wait is from the local request to observing the park, excluding the hold. A late request can miss the final gate. The table scripts show misses, internal versus terminal parks and the largest sampled intervals and waits. The sample maxima give no guarantee about later runs.

## Running it

From the repository root with Python, NumPy and assertions enabled, validate the row pairs and print all schedules, commands and job IDs on a CPU.

```bash
python accounting_protocol/interrupt_lab/fused/tables.py
python accounting_protocol/interrupt_lab/fused/norm_tables.py
python accounting_protocol/interrupt_lab/fused/impact.py
```

For GPU reproduction use the [live software environment](../../live/README.md#run-locally) with the private demo worker cache under `XDG_CACHE_HOME` and the matching `TRITON_CACHE_DIR`. The loader requires the worker's selected binary digests and launch contracts. The packing references are also matched byte-for-byte to the cached AOT worker artifact without deserializing it. The CPU tables need neither cache.

Set `GPU` to an allocated idle device index and `POE_BOARD_LABEL` to its anonymized label. Use a fresh output directory and stop on failure. The table checks expect the same board and power cap as the measurements.

```bash
set -e
cd accounting_protocol
export POE_INTERRUPT_ROWS="$(mktemp -d "$POE_SCRATCH/interrupt-XXXXXXXX")"
out="$POE_INTERRUPT_ROWS/fused"
mkdir "$out"
live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 python -u interrupt_lab/fused/bench.py --check "$out/check02.json"
live/job.sh "$GPU" python -u interrupt_lab/fused/bench.py "$out/prefix01.json"
python interrupt_lab/fused/tables.py
live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 python -u interrupt_lab/fused/norm.py --check "$out/ncheck02.json"
live/job.sh "$GPU" python -u interrupt_lab/fused/norm.py "$out/norm01.json"
python interrupt_lab/fused/norm_tables.py
```

## Differences from the measured code

The first reduced prefix pilot (`check01`) rejected a signed-zero difference. The replacement explicitly flips the sign of the rotary product before the fused multiply-add, matching the stock instruction. The first normalization pilot (`ncheck01`) rejected differing FP32 scale bytes. Its replacement contracts the reciprocal multiply and epsilon addition in the RMS calculation as in the cached machine code. Neither failed pilot produced a timing row. Byte checks stayed strict.

The [reduced prefix check](../../results/interrupt_lab/fused/check02.json) and [reduced packing check](../../results/interrupt_lab/fused/ncheck02.json) passed before the timed runs. The measured kernel and harness files are unchanged since their respective successful checks. The CPU readers compare the measured source hashes and cubin digests between each reduced and full run. No worker, protocol or model code changed.
