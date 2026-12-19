# Interruptible kernels for Qwen3-32B · microbenchmarks

How quickly can the long kernels in the [serving trace](../commit_time/README.md) stop, and how much does that cost when there is no request? These are isolated GPU microbenchmarks on one 400 W NVIDIA H100 NVL (board c), using synthetic inputs at the demo's FP8 shapes. The prefill budget stays at 8,192 new tokens. This study makes no changes to serving or the protocol.

**Result.** Each long operation has an interruptible implementation. The three record operations and the fused activation took less time with gates than stock took without them. The cooperative GEMM can accept another pause while resuming at low additional cost. It met the timing target for output and down projections. The original ping-pong version with repeated pauses still cost **2.84% and 1.54%** over installed vLLM for QKV and gate-up.

**[Follow-up GEMM microbenchmarks](GEMMS.md)** bring both prefill projections within the cost and pause targets on full chunks. They also cover the BF16 decode vocabulary projection across the demo's batch sizes. The cost of the decode replacement increased with batch size and sustained load.

**[Delay and serving-time breakdown](budget/README.md)** compares the measured demo, stock operations and proposed replacements. The [offline report](../results/interrupt_lab/budget/report.html) includes both roles, intervals between gates, commitment timing, witness latency and the assumptions used for projections.

## Follow-up on the remaining delays

These are separate microbenchmarks and a reanalysis of archived traces. The original serving measurements and the projections above predate them.

| Delay | What the follow-up measures |
|---|---|
| [Incoming KV](ingress/README.md) | Smaller copy groups and direct GPU reads from pinned memory, including requests at the start of submission |
| [Commitment](commit_gate/README.md) | Pauses during record hashing, visibility across the final gate and the time until a missed request can use the next image |
| [Decode graph gaps](graph_gaps/README.md) | Locations of the long waits in both traces and a [paired synthetic test of the profiler](graph_probe/README.md) |
| [Fused prefill operations](fused/README.md) | Query and key normalization, rotary embeddings, FP8 packing and the KV write, with complete and partial updates distinguished |

## Optional worker changes tested in isolation

Two [worker options](../live/COMBINED.md#optional-schedules) follow these studies.
[Repeated prefill pauses](live_gemm/README.md) exercise the projection hook on full and partial chunks.
[Decode preparation](decode_entry/README.md) tests the responder when a challenge races with model dispatch.
The original serving results exclude both options.

The [protocol](../SPEC.md#64-after-the-reply) allows the prover to continue as soon as the reply is sent. The [live responder](../live/responder.py) clears the local request word after sending. It does not need a witness acknowledgement. All waits below measure the opposite direction, from a local pause request to the GPU stopping.

## Method

The working target is at most 1% median cost over stock without a request, with observed stops well below 1 ms. Sample maxima cannot bound future latency. Record timing includes publishing all outputs to their final slots. GEMM timing uses the installed vLLM FP8 operation as stock. Activation timing uses the demo's selected Triton binary. We also compare against the existing cooperative GEMM when isolating the cost of making a resume interruptible.

Each timing round runs reference, candidate, candidate, reference on the same inputs. One sweep also reverses that order. We divide the total candidate time by the total reference time in each round and subtract one. Negative changes mean faster. Tables give the median [25th, 75th percentiles] of these paired changes in percent. The placement holdout summarizes medians per placement. Comparisons are interleaved within each shape.

Separate native-thread trials write the mapped request flag and hold an acknowledged pause for 2 ms as a stand-in for a reply. The wait is from setting the flag to observing the parked word, excluding the hold. A request can miss the last gate, particularly toward the end of a short operation. We report the number of parks separately. These timings do not include a network, a challenge computation or a full forward pass. They do not measure release-to-resume latency.

## Imported and new records

[The staging kernel](records/staged.cu) specializes the existing keyed BLAKE3 calculation for the demo's 128 KiB KV and 10 KiB hidden rows. A 160-thread block replaces a 288-thread block. It writes the record, KV digest and hidden digest to per-row buffers. Each group of rows has a pause gate. A small final kernel publishes the records and hidden digests by slot. This keeps both persistent arrays unchanged until publication. Scratch for the extra hidden digest costs 32 bytes per row. The largest tested import needs 1,152 KiB. No large tensor is copied for a pause.

The sweep tried different chunk sizes and a double-buffered load. We chose the plain build with 2,112 rows per chunk for all three cases before using the remaining placements. First-use rows came from the first matching step in each [prefill](../results/commit_time/p1.json) or [decode](../results/commit_time/d1.json) size group selected for tuning. The holdout visits the other steps in shuffled order with different synthetic data and a fresh synthetic key per placement. Each placement uses 9 paired rounds and 6 pause attempts. The holdout on new rows has only full steps, as the one partial step was in the sweep.

| Held-out operation | Placements | Cost vs stock, % | Parks / attempts | Wait in µs, median / p99 / max |
|---|---:|---:|---:|---:|
| [Prefill import](../results/interrupt_lab/ph01.json) | 21 | −26.13 [−26.80, −25.34] | 126 / 126 | 137.5 / 304.2 / 306.0 |
| [Decode import](../results/interrupt_lab/dh01.json) | 44 | −21.52 [−23.72, −18.46] | 264 / 264 | 169.0 / 307.2 / 314.7 |
| [Prefill new](../results/interrupt_lab/nh01.json) | 58 | −15.52 [−15.69, −15.37] | 348 / 348 | 171.2 / 311.0 / 392.2 |

All 738 requests in this holdout parked, including 698 before the last chunk finished. The rest parked just before publication. Requests targeted a random time from 5% to 85% of the median candidate duration. On every tested schedule the resumed records, KV digests, ledger and hidden-digest array matched stock byte for byte. The pre-publication check compared the complete ledger and hidden-digest array with the starting image before publishing.

The [separate cost breakdown](../results/interrupt_lab/pn02.json) checked all 13,023 new records against CPU BLAKE3. In 31 paired rounds at 8,192 rows, staging alone reduced time by 23.16% [22.60, 23.56] versus stock. Splitting the work into four pieces cost 7.82% [7.64, 8.23] relative to unsplit staging. Adding four gates to those pieces cost another 11.84 µs [6.54, 15.38], or 0.96% [0.53, 1.26]. The direct comparison of gated staging to stock gave −16.23% [−16.63, −15.54] for 8,192 rows and −8.27% [−8.62, −7.78] for 4,831.

## Fused SiLU, multiplication and FP8 quantization

[Splitting the original binary](../results/interrupt_lab/a01.json) into two groups at 8,192 rows cost 2.66% [2.56, 2.76] with a final gate. The [specialized Triton kernel](activation/optimized.py) computes the activation once, retains the products for quantization and reduces exactly 25,600 values per row. It writes the same FP8 output and FP32 scales directly. Without gates, the unsplit specialized kernel already saved 45.85% [45.31, 46.66] at 8,192 rows. This speedup pays for splitting and polling.

The [four-group measurements](../results/interrupt_lab/aopt01.json) include the gate after the last group. Both activation jobs used 31 paired rounds. Every tested group boundary and resumed output matched the stock bytes on these inputs. The two latest delay targets for each four-group case missed the final gate.

| Rows | Stock µs | Four groups µs | Cost vs stock, % | Parks / attempts | Wait in µs, median / p99 / max |
|---|---:|---:|---:|---:|---:|
| 8,192 | 744.17 [725.87, 769.93] | 440.40 [434.92, 446.74] | −41.10 [−42.05, −40.09] | 47 / 49 | 58.57 / 120.96 / 121.35 |
| 4,831 | 436.42 [417.27, 453.83] | 272.04 [266.90, 277.51] | −37.66 [−38.86, −36.09] | 47 / 49 | 38.51 / 85.71 / 88.19 |

Separate CUDA event probes measured intervals between gates, including possible gaps in submission. The largest intervals for the four-group kernel were 126.43 µs and 84.80 µs respectively. Other schedules had rare long intervals. The two-group specialized kernel reached 2,261.76 µs once in 128 intervals at 8,192 rows. The three-group stock split reached 2,421.41 µs at 4,831 rows. The probes alone cannot attribute those delays to GPU execution.

## Repeated pauses during a GEMM

The previous cooperative kernel can stop during its first pass, then its resume runs to completion. The [conditional CUDA graph](resume/loop.cu) follows each pass with a gate and repeats while unfinished tiles remain. A saved cursor names the next complete output tile to compute. Incomplete tiles are recomputed. The next pass resets its local pipeline and uses a pending block to relay requests. No fixed retry count is needed. The test stresses up to five consecutive requests and checks every output against the installed vLLM reference. It also checks intermediate tile prefixes after forced stops, including one deterministic five-pass replay.

The [repeated-resume experiment](../results/interrupt_lab/g01.json) ran 31 paired rounds and 40 request sequences per shape. Across 160 sequences, 615 of 616 issued requests parked, including 485 while resuming. For those 485, wait times were **13.89 / 22.94 / 24.94 µs** (median / p99 / maximum). The largest observed pass count was six. The full-resume comparison forces an initial stop before any useful tile work. Both methods then have an entire projection left. The other two columns use no requests or forced stops.

| Projection | Loop vs stock, % | Loop vs existing interruptible GEMM, % | Full resume vs previous full resume, % |
|---|---:|---:|---:|
| QKV | +7.22 [1.53, 8.37] | +0.13 [0.08, 0.17] | +1.63 [1.50, 1.67] |
| Output | +0.98 [0.84, 1.17] | +0.33 [0.21, 0.40] | +2.20 [2.00, 2.34] |
| Gate-up | +6.16 [4.51, 8.13] | −0.01 [−0.77, 0.71] | +0.39 [0.22, 1.28] |
| Down | +0.36 [0.31, 0.42] | +0.09 [0.00, 0.15] | +0.64 [0.58, 0.70] |

## First-pass GEMMs

The [earlier first pass](../fast_start/README.md) already accepts interruptions. The remaining question is whether the faster stock scheduling of QKV and gate-up can be retained. [Splitting the rows](../results/interrupt_lab/i01.json) required no new GEMM implementation. [Splitting the columns](../results/interrupt_lab/ix01.json) used a CUTLASS wrapper with the full output row stride. The best median cost on gate-up was +13.97% [11.43, 21.56] for eight row groups and +8.39% [6.65, 16.04] for eight column groups. The single-band controls have no internal stop.

The [ping-pong first pass](initial/ahead_ext.py) lets a producer issue permission for a group of whole output tiles before the consumers need them. Each pair of blocks in a cluster gets the same cutoff. This lets the kernel stop without leaving a partial tile. The [first experiment](../results/interrupt_lab/iy01.json) includes a gate and a continuation that runs to completion. The visible extra state in this harness was 2,048 device bytes for progress and diagnostics and 16 bytes of pinned host control. PyTorch reported zero extra allocated bytes during replay. This excludes graph storage and driver memory.

Each of the three sweeps used 31 interleaved rounds per shape, with two operations per timed graph. Native requests used a single operation. Their target delays cover the median continuous timing. A single graph after an idle gap can finish earlier. The internal count excludes parks after the last group or tile. All observed waits, including terminal parks, contribute to the last column. A late request that misses the last gate would need another gate in the caller.

| Projection | Method | Cost vs stock, % | Parks / attempts | Internal | Wait in µs, median / p99 / max |
|---|---|---:|---:|---:|---:|
| QKV | Two row groups | +2.82 [1.93, 3.05] | 47 / 65 | 24 | 241.4 / 566.8 / 621.1 |
| QKV | Four tiles per check | +3.38 [3.27, 3.55] | 51 / 65 | 46 | 140.4 / 218.8 / 240.8 |
| QKV | Eight tiles per check | +3.09 [2.86, 3.20] | 50 / 65 | 41 | 189.8 / 347.6 / 384.2 |
| Gate-up | Eight column groups | +8.39 [6.65, 16.04] | 49 / 65 | 41 | 369.2 / 798.7 / 855.0 |
| Gate-up | Four tiles per check | +3.68 [2.92, 4.28] | 47 / 65 | 46 | 148.7 / 215.9 / 249.5 |
| Gate-up | Eight tiles per check | +3.74 [2.39, 3.97] | 48 / 65 | 44 | 220.2 / 337.5 / 381.4 |

One four-way row split of the output projection took 1,981.9 µs from request to park. The request arrived 539.664 µs after arming. Graph submission returned at 2,329.978 µs and the park followed 191.621 µs later. The 47 parks requested after submission returned took at most 186.5 µs. A request can therefore span a slow submission. These measurements do not identify which part of the submission stalled.

## Faster first pass with repeatable pauses

In the [specialization sweep](../results/interrupt_lab/iz01.json), each of 31 rounds included both the normal and reverse comparison order, randomly choosing which came first. Two captures of stock served as a control. The best median on both shapes came from fixing the reduction length and the eight-tile check interval, then unrolling the consumer loop by three (`mma3`). It retained the original tile assignment and the previous continuation. One slower variant (`both`, which also unrolls the producer) recorded an unexplained 1,614.962 µs terminal park on gate-up. The maximum for an internal stop on that variant was 395.6 µs.

| Projection | Stock vs stock, % | Dynamic, % | Fixed and unrolled, % | Fixed and unrolled wait in µs, median / p99 / max |
|---|---:|---:|---:|---:|
| QKV | +0.07 [−0.07, 0.16] | +3.02 [2.95, 3.23] | +2.71 [2.54, 2.82] | 187.7 / 338.9 / 368.9 |
| Gate-up | +0.02 [−0.39, 0.27] | +2.62 [2.02, 3.05] | +1.65 [1.49, 2.36] | 225.3 / 347.0 / 388.1 |

The [repeatable ping-pong implementation](resume/pp_resume_ext.py) uses the same conditional graph as the cooperative kernel. Each pass saves an even number of completed tiles, so the pair of consumers can start together on the next pass. Both [dynamic](../results/interrupt_lab/gp01.json) and [specialized](../results/interrupt_lab/gf01.json) first passes used the same resumption kernel. Each job measured 31 paired rounds with a single operation per graph, then 64 request sequences per shape. The two stock comparisons below include all checks, the final gate and the conditional graph. The last column changes only the continuation of the specialized kernel. All three are timed with no request.

| Projection | Dynamic loop vs stock, % | Specialized loop vs stock, % | Specialized loop vs single-stop version, % |
|---|---:|---:|---:|
| QKV | +3.312 [3.127, 3.683] | +2.837 [2.674, 3.038] | +0.314 [0.192, 0.378] |
| Gate-up | +1.994 [1.774, 2.152] | +1.542 [1.460, 1.660] | +0.032 [−0.006, 0.138] |

In the specialized run the stock vs stock controls gave −0.230% [−0.417, −0.047] and −0.095% [−0.536, 0.009]. Small changes near this scale are hard to distinguish from drift. Each request sequence attempted up to five pauses. The input, forced intermediate prefixes, and final outputs passed the byte checks.

| Projection | Parks / requests issued | All waits in µs, median / p99 / max | Parks during resumes | Resume-pass waits in µs, median / p99 / max |
|---|---:|---:|---:|---:|
| QKV | 127 / 129 | 213.45 / 318.96 / 330.79 | 77 | 219.64 / 308.65 / 317.63 |
| Gate-up | 217 / 217 | 241.58 / 333.58 / 340.81 | 169 | 243.40 / 334.12 / 340.81 |

Forcing an early cut after the first pair of tiles per block gives the continuation most of the work. Compared with the same cut followed by the old one-shot continuation, making the remainder interruptible then cost +2.089% [1.987, 2.163] for QKV and +0.596% [0.484, 1.289] for gate-up. These are execution costs for the whole operation with an artificial cut and no challenge hold.

## Running it

The CPU tables use Python and NumPy. They check the recorded hardware, hashes, reduced checks, matching input and output digests and completeness of the timings. They print all schedules, commands and job IDs. Run from the repository root with assertions enabled.

```bash
python accounting_protocol/interrupt_lab/tables.py
```

For GPU reproduction use the [live software environment](../live/README.md#run-locally), including the matching CUTLASS headers, Triton and CUDA toolkit. The [runner](rerun.sh) executes only standalone microbenchmarks. It uses [the job launcher](../live/job.sh) to reserve one idle GPU at a time, checks each new kernel at reduced size with Compute Sanitizer before timing it, and stops on failure. Set the private scratch and hub cache variables as in the live setup, the allocated device index in `GPU` and the anonymized board label in `POE_BOARD_LABEL`. The table checks here expect board c at 400 W.

Two GPU fixtures are private. The record tests read only the step headers and run metadata from the existing [commit timing](../commit_time/README.md) runs. Set `CT` to the directory containing `p1` and `d1`, each with `summary.json`, `index.bin` and `steps.bin`. The activation reference needs the original Inductor selection and Triton cache under `XDG_CACHE_HOME` and `TRITON_CACHE_DIR`. The [loader](activation/stock.py) checks the selected binary, ABI and launch parameters. The committed tables need neither private fixture.

```bash
cd accounting_protocol
export POE_INTERRUPT_ROWS="$(mktemp -d "$POE_SCRATCH/interrupt-XXXXXXXX")"
bash interrupt_lab/rerun.sh
python interrupt_lab/tables.py
```

## Job records

Each entry identifies the raw JSON file under [results/interrupt_lab](../results/interrupt_lab) and its local job ID. The first three sweeps used 15, 21 and 21 rounds respectively. The other round counts are given with each comparison above.

| Study | Reduced memory check | Timed jobs |
|---|---|---|
| Record sweeps | [rcheck01](../results/interrupt_lab/rcheck01.json) `local-20261217-124756-2877710` | [pi01](../results/interrupt_lab/pi01.json) `local-20261217-124931-2879068`<br>[di01](../results/interrupt_lab/di01.json) `local-20261217-125003-2879653`<br>[pn01](../results/interrupt_lab/pn01.json) `local-20261217-125118-2881127` |
| Held-out records | [rcheck01](../results/interrupt_lab/rcheck01.json) `local-20261217-124756-2877710` | [ph01](../results/interrupt_lab/ph01.json) `local-20261217-125208-2882153`<br>[dh01](../results/interrupt_lab/dh01.json) `local-20261217-125156-2881726`<br>[nh01](../results/interrupt_lab/nh01.json) `local-20261217-125223-2882541` |
| Record cost breakdown | [rcheck01](../results/interrupt_lab/rcheck01.json) `local-20261217-124756-2877710` | [pn02](../results/interrupt_lab/pn02.json) `local-20261217-125636-2886230` |
| Stock activation groups | [acheck01](../results/interrupt_lab/acheck01.json) `local-20261217-124842-2878097` | [a01](../results/interrupt_lab/a01.json) `local-20261217-124850-2878257` |
| Specialized activation | [aoptcheck01](../results/interrupt_lab/aoptcheck01.json) `local-20261217-125730-2887976` | [aopt01](../results/interrupt_lab/aopt01.json) `local-20261217-125934-2888785` |
| Cooperative resumes | [gcheck01](../results/interrupt_lab/gcheck01.json) `local-20261217-125026-2880288` | [g01](../results/interrupt_lab/g01.json) `local-20261217-125046-2880638` |
| GEMM row groups | [icheck01](../results/interrupt_lab/icheck01.json) `local-20261217-125243-2883007` | [i01](../results/interrupt_lab/i01.json) `local-20261217-125651-2886410` |
| GEMM column groups | [ixcheck01](../results/interrupt_lab/ixcheck01.json) `local-20261217-130000-2889997` | [ix01](../results/interrupt_lab/ix01.json) `local-20261217-130028-2890692` |
| First-pass checks | [iycheck02](../results/interrupt_lab/iycheck02.json) `local-20261217-130249-2893202` | [iy01](../results/interrupt_lab/iy01.json) `local-20261217-130317-2893477` |
| Fixed reduction length | [izcheck01](../results/interrupt_lab/izcheck01.json) `local-20261217-130704-2896916` | [iz01](../results/interrupt_lab/iz01.json) `local-20261217-130721-2897190` |
| Ping-pong resumes | [gpcheck01](../results/interrupt_lab/gpcheck01.json) `local-20261217-130805-2898271` | [gp01](../results/interrupt_lab/gp01.json) `local-20261217-130826-2899066` |
| Specialized first pass and resumes | [gfcheck01](../results/interrupt_lab/gfcheck01.json) `local-20261217-130850-2899424` | [gf01](../results/interrupt_lab/gf01.json) `local-20261217-130909-2899650` |

## Differences from the measured code

All published rows retain their measured sources. The first small ping-pong check ended at a host assertion because the input could finish without an internal stop for a long check interval. Memcheck found no errors. The published replacement increased the reduced input size, exercised both deterministic cuts for each interval, and retained the assertion. No timing from the failed coverage check is used.

The record trials use positive gate numbers to distinguish groups. The no-request path uses the commit sentinel. The loop stress tests use spare control words to report the current pass. A live implementation would need to coordinate these with the responder, preserve the committed image across publication and validate replay at the new stop points. This study leaves the worker, challenge, protocol and verifier unchanged. The open questions include the decode overhead, other matrix shapes and whether these isolated results survive actual serving and independent replay.
