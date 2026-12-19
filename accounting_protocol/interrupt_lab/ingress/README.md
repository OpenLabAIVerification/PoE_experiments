# Pausing incoming KV transfers with synthetic bytes

The challenge responder can pause the transfer stream only at the next gate. The original connector combines several pinned host-to-device copies before launching that gate. Shortening a group reduces how long a request can wait. It can also split efficient long copies into many short ones.

## Direct reads from pinned host memory

**I would first integrate the 48-row direct read.** This group size was fastest in both roles and fits the existing gate count for every measured placement. It reduced transfer time even against the ungated connector. All sampled native waits, including separate requests at submission, were below 200 µs. Three of the 11,696 instrumented prefill intervals reached at least 200 µs, all at the first gate. The longest was 216.3 µs. For a tighter interval target, the uniform 32-row version kept all measured intervals below 200 µs and needs more gate IDs on some prefill steps.

The [full direct-read sweep](../../results/interrupt_lab/ingress/pull01.json) used five interleaved sweeps on board c, a 400 W NVIDIA H100 NVL, job `local-20261217-162212-2994901`. All 2,304 page samples were local to the GPU before and after the test. The prefill cases cover 561,152 incoming rows and the decode cases 638,976. The table gives paired timing changes in percent with quartiles for the comparison against the live 256-row copy. The last columns project changes in elapsed role time and the transfer share after that change, using the [quiet time ledger](../budget/README.md).

| Role | Rows | vs ungated % | vs live % [quartiles] | Est. Δ role pp | Est. new share % |
|---|---:|---:|---:|---:|---:|
| Prefill | 48 | −16.00 | −17.19 [−17.71, −17.09] | −0.406 | 1.961 |
| Prefill | 32 | −13.31 | −14.55 [−15.03, −14.43] | −0.343 | 2.022 |
| Prefill | 16 | −6.49 | −7.76 [−8.31, −7.72] | −0.183 | 2.180 |
| Decode | 48 | −20.01 | −20.98 [−21.09, −20.92] | −0.370 | 1.400 |
| Decode | 32 | −17.58 | −18.58 [−18.74, −18.57] | −0.328 | 1.442 |
| Decode | 16 | −11.11 | −12.19 [−12.34, −12.15] | −0.215 | 1.554 |

Placements matter. The 48-row kernel improved the median time against live on 23 of 24 prefill steps and 31 of 48 decode steps. Its slowest relative results were +1.43% and +10.84% respectively. The sweep total weights each placement by its actual time.

The following waits use independently timed native requests during each import. Every arm saw 48 prefill and 96 decode acknowledgments. The last column separates the first instrumented interval from subsequent intervals in the same transfer. All durations are in µs.

| Role | Path | Rows | Native median / p99 / max | Interval p99 | First / later interval max |
|---|---|---:|---:|---:|---:|
| Prefill | Live copy | 256 | 398.8 / 980.1 / 986.0 | 1,102.9 | 1,727.1 / 1,105.1 |
| Prefill | Direct read | 48 | 54.2 / 121.0 / 121.2 | 130.1 | 216.3 / 138.0 |
| Prefill | Direct read | 32 | 37.4 / 77.9 / 79.0 | 91.2 | 183.2 / 92.3 |
| Prefill | Direct read | 16 | 28.9 / 47.3 / 47.6 | 51.6 | 138.5 / 63.0 |
| Decode | Live copy | 256 | 378.1 / 954.6 / 958.4 | 1,313.8 | 1,579.3 / 1,146.0 |
| Decode | Direct read | 48 | 59.4 / 121.3 / 126.3 | 128.3 | 184.3 / 140.0 |
| Decode | Direct read | 32 | 50.0 / 85.8 / 86.2 | 89.3 | 143.7 / 100.9 |
| Decode | Direct read | 16 | 23.1 / 47.7 / 48.5 | 49.9 | 109.5 / 62.1 |

## Requests during submission

The [entry test](../../results/interrupt_lab/ingress/entry01.json) issued the request at launch or 25 µs later. It deliberately included steps with long first intervals. Each arm saw 12 first-gate acknowledgments per role over two rounds on three placements. The table gives measured median and maximum wait in µs. The copy path checks the destination layout and prepares its runs on the host. The direct read path checks each group in the native launcher as it goes. The dispatch difference is part of these numbers.

| Implementation | Rows | Prefill median / max | Decode median / max |
|---|---:|---:|---:|
| Live copy | 256 | 1,605.3 / 1,713.0 | 1,421.6 / 1,477.0 |
| Smaller copies | 48 | 1,012.6 / 1,440.5 | 633.2 / 671.5 |
| Direct read | 48 | 159.0 / 188.2 | 156.6 / 172.8 |
| Direct read | 32 | 130.8 / 147.8 | 109.2 / 127.8 |
| Direct read | 16 | 87.4 / 118.8 | 78.7 / 111.5 |

Job `local-20261217-162057-2993686` sampled 2,304 local pages and no remote pages before and after the test. The step selection was deliberate. The results describe early requests on these placements only.

## Cost of changing only the group size

Shortening the existing connector's groups to 48 rows brought the sampled random-phase waits below 200 µs. The extra copy calls had a measurable cost. The first interval including submission remained long. No random-phase request in this sweep hit the first gate.

| Role | Rows | Cost vs ungated % | Cost vs live % | Est. Δ role pp | Native p99 / max µs | First / later interval max µs |
|---|---:|---:|---:|---:|---:|---:|
| Prefill | 256 | +1.78 | 0.00 | 0.000 | 827.2 / 891.5 | 1,353.4 / 1,012.6 |
| Prefill | 48 | +12.92 | +10.91 | +0.257 | 178.2 / 179.3 | 714.6 / 209.7 |
| Prefill | 32 | +18.82 | +16.74 | +0.395 | 126.4 / 127.8 | 765.8 / 145.7 |
| Decode | 256 | +1.59 | 0.00 | 0.000 | 919.4 / 963.3 | 1,353.1 / 1,014.0 |
| Decode | 48 | +11.30 | +9.55 | +0.169 | 189.2 / 191.0 | 699.5 / 210.3 |
| Decode | 32 | +16.51 | +14.69 | +0.259 | 117.1 / 120.1 | 728.4 / 147.2 |

The [copy sweep](../../results/interrupt_lab/ingress/sweep01.json) used five interleaved sweeps in job `local-20261217-161228-2986189`. The table shows medians of paired changes. [tables.py](tables.py) prints quartiles, all widths, interval counts and job IDs. There were 48 prefill and 96 decode requests per width. The measured gate waits exclude delivery and any actual challenge computation.

## What was measured

Both paths use the actual import order, host request lengths, destination slots, cache layer stride and submission checkpoints from the [combined demo](../../live/COMBINED.md). The [quiet traces](../budget/README.md) supply every placement in each role. A placement is a complete step's list of incoming rows. No prompt text, original KV bytes or model weights are needed. Separate roles ran on one board with no concurrent serving. These are isolated microbenchmarks.

[bench.py](bench.py) uses the original [transfer connector](../../live/transfer.py) and [strided copy](../../live/engine.py). The bare arm calls the ungated connector, which coalesces consecutive destinations within each request. The live arm calls the grouped connector with the existing chunk width. Smaller groups use that same connector. The benchmark splits invocations only when the step needs more IDs than the combined plan allows. Source slices preserve the original layer stride.

[pull.cu](pull.cu) uses the streaming multiprocessors to read directly from the same mapped pinned pages and write the target cache slots. Each block descriptor supplies a source pointer, layer pitch and destination slot. Passing these descriptors as kernel arguments avoids a device staging tensor. This path uses execution resources that the copy engines leave available. Concurrent compute could change its cost.

[pull.py](pull.py) reuses the benchmark's allocation, checks, timing, gate launcher and native requester. It samples host page placement before and after each job relative to the GPU's NUMA node. The original copy-only job did not sample page placement. The host allocation is a reusable slab sized for the largest import. The live connector has a larger persistent input bank. Compare arms within a job.

### What the direct launcher checks

Before each launch, the native host function checks request lengths, whole-block alignment, group bounds, nonzero pointers and the group's descriptor capacity. For each block it checks that the destination starts outside the reserved block, fits inside a cache layer and consists of consecutive slots. It picks the source pointer and layer stride for the corresponding request. The GPU copies that group and the unchanged live gate follows on the same stream. A group can cross a request boundary. A block cannot.

The microbenchmark validates complete placements and uniqueness when reading the recorded steps. It prepares the input buffers, acquires mapped addresses and checks tensor layout before timing. These checks are prerequisites. The native launcher receives raw addresses, trusts the array lengths and storage layout, and does not check for duplicate destinations across groups. An error in a later group can occur after earlier writes. The original connector checks the complete destination layout before submitting its first copy.

A worker would need a validated complete announcement, agreement between scheduler fills and requested sources, disjoint owned destination slots, and verified source identity and byte lengths before writing. It would also need the expected contiguous cache layout, contiguous mapped pinned inputs kept alive and unmodified until completion, the same stream ordering and a plan for steps outside this prototype's one or two sources. Mapped addresses could be obtained once when loading the bank. The reported cost excludes bank loading and pinning, scheduler and announcement checks, resets, actual challenge work, commitment and verification. No worker integration or network measurement was performed.

### Checks and clocks

* Every arm starts from a known destination pattern in a separate validation pass. The program compares every imported byte against an independent contiguous reference and checks neighboring free slots. At one interior gate of each gated placement it also checks the entire completed prefix and untouched suffix before submitting later copies. Native requests use separate trials.
* A sweep sums uninstrumented calls across all placements of a role. Only the two outside CUDA events surround a call. At each placement the arms run in shuffled order and the following sweep reverses that order. The cost statistic is the median and interquartile range of paired sweep changes. The first pilot used shortened placements for diagnostics.
* The interval probe records a CUDA event at entry and another after each gate. The first interval includes initial host dispatch and validation. Later intervals include any launch gap. The historical trace started at the first device copy. The instrumented intervals have a different boundary and event overhead.
* The [native requester](../../pause_lab/park.cpp) arms before submission, requests at a random fraction of that arm's measured duration and independently releases the pause. The same fraction is used in each matched trial. [entry.py](entry.py) separately requests at or just after submission on a subset of long placements, including steps with slow first intervals in the copy sweep. Wait runs from flag write to host observation of the acknowledgment. It excludes the hold, challenge work, release and resumption. A late request may miss the last gate. These samples do not establish a deadline.
* Estimated percentage-point changes multiply the quiet trace's transfer-plus-gate share by the measured fractional change against the live connector. The projected transfer share divides its revised time by the revised role total. All other stages and gaps remain fixed. This is a one-stage estimate and excludes the other changes in the budget report.

### Replay dependency

The [combined plan](../../live/combined.py) fixes the chunk width at 256 and reserves only 803 ingress gate IDs before the first QKV gate. Width 48 fits all measured placements. Width 32 overflows on seven prefill placements. This lab uses a separate range for overflow and keeps the original monotonically increasing progress count. The table counts affected steps. Any width change needs an agreed schedule for serving and replay. Overflow also needs an ID allocation and explicit prefix decoding. The live connector, responder, verifier and protocol are unchanged.

A CPU projection applies the existing width formula with a minimum of 32 rows. Selecting the corresponding measured calls gives 17 prefill steps at width 32 and seven at 48. The maximum gate count is 768. Estimated prefill transfer time falls 15.63% against live, with the largest selected interval still 216.3 µs. Every decode step uses 32. The adaptive policy was not run as a separate GPU job.

## Running it

From `accounting_protocol`, the CPU script requires only Python and NumPy. It checks hashes, hardware, source receipts, all step row counts, arm order, clock records, checked prefix lengths, gate sequences and request pairing. Optionally compare destination hashes against the private steps too.

```bash
python interrupt_lab/ingress/tables.py
python interrupt_lab/ingress/tables.py --ct "$CT"
```

For GPU reruns use the [live job environment](../../commit_time/README.md) on an idle scheduled device. Set `CT` to the private timing root containing `pq2` and `dq2`. Set `dev` to the allocated device index. Use a fresh output directory and export the same board label. Run one command at a time and inspect the sanitizer result before a timed run. Stop after any GPU fault.

```bash
export CT POE_BOARD_LABEL
out=$(mktemp -d)
lab=interrupt_lab/ingress
bash live/job.sh "$dev" python -u "$lab/bench.py" "$out/pilot.json" --pilot --rounds 2 --trials 2 --warm-s 0.1
bash live/job.sh "$dev" python -u "$lab/bench.py" "$out/sweep.json" --widths 128 96 64 48 32 16
```

[pullcheck01](../../results/interrupt_lab/ingress/pullcheck01.json) is the reduced memory-check run. Inspect the sanitizer output separately for errors. The row captures the benchmark checks. [pullpilot01](../../results/interrupt_lab/ingress/pullpilot01.json) compares stripe counts on shorter transfers and happened to sample remote pages only. The first geometry was sufficient on this pilot. For the full run and early-arrival trials set `local_node` to the CPU NUMA node attached to the allocated GPU. The `numactl` options are outer wrappers. The rows record the inner executable and its arguments.

```bash
bash live/job.sh "$dev" compute-sanitizer --tool memcheck --error-exitcode 77 \
  python -u "$lab/pull.py" "$out/check.json" --check --widths 128 64 48 32 16
bash live/job.sh "$dev" python -u "$lab/pull.py" "$out/tune.json" --pilot --rounds 2 --trials 2 --warm-s 0.05
bash live/job.sh "$dev" numactl --cpunodebind="$local_node" --membind="$local_node" \
  python -u "$lab/pull.py" "$out/pull.json" --stripes 1 --widths 48 32 16
bash live/job.sh "$dev" numactl --cpunodebind="$local_node" --membind="$local_node" \
  python -u "$lab/entry.py" "$out/entry.json"
python "$lab/tables.py" --ct "$CT" "$out"/*.json
```

## Differences from the measured code

The rows record the producing source digests and command. The CPU tables pin the original hashes for
`live/combined.py`, `live/online.py` and `live/transfer.py` at `1d7e658`. Those modules gained optional schedules
after this study. The [coverage experiments](../../coverage_lab/README.md) include a later connector with
prevalidated destination slots and a separate range for longer transfers.
