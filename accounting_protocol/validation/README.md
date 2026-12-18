# Live validation of the combined Qwen3-32B worker

[Explore the deadlines](../results/combined_validation/report.html) · [Memory budget proposal](TOLERANCE.md) · [Timing rows and job metadata](../results/combined_validation/rounds.json) · [Tables](tables.py)

**All 1,494 replies, 5,742 step commitments and 3,478,176 token records matched in full replay.** One prefill reply took 4.857 ms. The two decode rounds stayed below 3 ms. No deadline was enforced.

The combined worker had lower measured p99 latency than the earlier live worker in both roles. Its worst prefill observation took longer than the worst published one. The experiments used different arrival draws. There is no demonstrated hard latency bound.

## How long did replies take?

The table pools all nonce-to-reply durations within each role across two full runs. Percentiles use linear interpolation. Throughput is the median [min, max] of forward tokens per serving second. Imports are on the clock and excluded from the token count. The [earlier rows](../coverage_lab/DEMO.md#serving-the-same-queues) are a historical live comparison on the same board. There was no new stock arm.

| Worker | Replies | Full p50 / p99 / max, ms | Forward tokens/s |
|---|---:|---:|---:|
| Published prefill | 601 | 2.174 / 2.966 / 3.690 | 6,362.42 [6,348.39, 6,376.45] |
| Combined prefill | 651 | 2.150 / 2.843 / 4.857 | 6,353.99 [6,326.80, 6,381.18] |
| Published decode | 901 | 2.104 / 2.359 / 2.639 | 447.30 [446.70, 447.89] |
| Combined decode | 843 | 2.075 / 2.184 / 2.503 | 449.61 [447.93, 451.29] |

All three replies above 3 ms reached a gate shared by the gate-up projection and a fused operation. In total 202 prefill replies stopped at such gates. The gate describes the reported state. It cannot identify which preceding operation or thread delayed the response.

| Run / challenge | Gate | Ready, µs | GPU, µs | Full, µs |
|---|---:|---:|---:|---:|
| p1 / 6 | 53802 | 1,889.5 | 2,837.6 | 4,857.2 |
| p2 / 193 | 61802 | 115.8 | 3,025.8 | 3,342.7 |
| p2 / 284 | 59802 | 257.7 | 2,798.0 | 3,198.0 |

* In the first prefill step, `p1 / 6` arrived 76.327 ms after the preceding reply. The listener saw the response graph start 6.1 µs after launch returned and observed the model park 1,872.5 µs after launch returned. This is the only readiness interval above 1 ms. The run has no timestamps inside the projection or CPU scheduling trace. We cannot assign the delay to the relay, a GPU operation or host scheduling.
* In `p2 / 193` the GPU answer alone exceeded 3 ms. The two component intervals above exclude endpoints and host time in the answer phase.
* The longest decode reply, `d1 / 275`, took 2.503 ms. Readiness took 79.7 µs, the GPU 1,861.9 µs, host time in excess of that interval 363.5 µs and both endpoints together 197.5 µs.

## How much lateness would a deadline admit?

These are retrospective counts of **valid, fully replayed** replies strictly over each threshold. The percentages in parentheses are illustrative one-sided 95% upper limits on a population rate for a fixed independent sample. The actual jobs ended with the workload. Repeated cutoffs on the same runs are exploratory.

| Hypothetical deadline | Prefill over / 651 (upper limit) | Decode over / 843 (upper limit) |
|---|---:|---:|
| 3 ms | 3 (1.1867%) | 0 (0.3547%) |
| 3.5 ms | 1 (0.7266%) | 0 (0.3547%) |
| 4 ms | 1 (0.7266%) | 0 (0.3547%) |
| 5 ms | 0 (0.4591%) | 0 (0.3547%) |

The [memory budget example](TOLERANCE.md) would target late rates of 0.06059% in prefill and 0.07147% in decode under its smaller reference and full sensitivity. Even the zero-late rows are too small to establish those rates. No measured sensitivity connects these deadlines to a bound on missing memory.

A separate issue is **when the witness can issue a nonce**. Ten prefill arrivals and seven decode arrivals were due before the previous reply. The longest delay from scheduled time to actual issue was 2.317 ms in prefill and 2.167 ms in decode. Those delays are outside the protocol response clock. The exported durations distinguish total issue lag from time already overdue at the preceding reply.

## Job records

| Run | Serving job | Full replay job | Commitments | Replies |
|---|---|---|---:|---:|
| p1 | local-20261218-103546-1098798 | local-20261218-105052-1126326 | 60 | 322 |
| d1 | local-20261218-103911-1099956 | local-20261218-105050-1126260 | 2,811 | 412 |
| d2 | local-20261218-104318-1101555 | local-20261218-105051-1126292 | 2,811 | 431 |
| p2 | local-20261218-104712-1113989 | local-20261218-105053-1126358 | 60 | 329 |

The layout challenged 90,208 MiB per prefill run and 91,808 MiB per decode run. The corresponding remainders were 5,622 MiB and 4,022 MiB. The [budget note](TOLERANCE.md#compare-memory-over-time) distinguishes total remainder from potential reuse.

## What ran together

The [opt-in launcher](serve_combined.py) uses the [coverage worker](../coverage_lab/DEMO.md#what-ran-together) with its existing live timers and three changes from the [reply investigation](../answer_time/README.md).

* [Balanced launch](../answer_time/balance.py) limits the response kernel to two resident blocks per streaming multiprocessor on this build. The original active threads compute the same checkpoints.
* [First-block relay](../answer_time/candidate.py) moves the pause check to the first block in the affected prefill matrix multiplications. Decode uses its own existing projection schedule.
* Before starting the witness, each worker allocates and releases a temporary vocabulary output. In each run this moved a 2 MiB reservation into startup. The launcher checks that allocated tensor bytes return to their previous level before opening the witness. Peak PyTorch allocation and reservation during serving were identical to the earlier live runs for the same role.

We ran in order `p1 d1 d2 p2` on board c, NVIDIA H100 NVL at 400 W, with NUMA-local host memory. Each process used the same prepared KV bank and role-specific calibration as the published live demo. The engine allows 8,192 new tokens per batch. Decode starts with prepared KV and receives the first token from the bank. The queue clock includes transfers, forward passes, expiry resets, commitments and challenges. It excludes engine opening, warmup and replay.

The [witness](../src/witness_proc.py) runs on the same host with fresh random arrival times at a mean 4 Hz, one outstanding nonce and no timeout. The measurements have no network leg, per-block probes, profiler or deliberately added delays. Waiting starts with local receipt. GPU time covers the challenge and response reduction. The witness measures from nonce issue to receipt of the reply. Its clock excludes any delay issuing a scheduled nonce. The [stage definitions](../answer_time/README.md#which-clock-measures-what) explain why individual percentiles cannot be added.

After timed serving, separate [replay workers](../coverage_lab/full_replay.py) read the sealed logs and rebuilt the model execution and the challenged state at each gate. Each replay checked all token records, announcements, commitments, scheduler labels, occupancy, CPU and GPU ledger roots, outputs and responses. The [CPU export](export_rows.py) checks the source digests, the previously tested responder and generated projection hashes, the frozen memory profiles, input and per-request output digests against the corresponding published live worker, and the per-reply timing identities. It independently reconstructs the ledger. This is a plaintext replay check. It cannot certify memory residency between samples or predict the next tail event.

## Running it

From `accounting_protocol`, the released tables, tests and report use Python and NumPy on a CPU. Download the HTML and open it locally if your source viewer displays markup.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s validation
python validation/tables.py
scratch=$(mktemp -d)
python validation/report.py "$scratch/report.html"
cmp "$scratch/report.html" results/combined_validation/report.html
```

For a fresh measurement use the [pinned environment, caches, tested kernels, calibration and prepared bank](../coverage_lab/DEMO.md#reproducing-the-results). The launcher reuses the [tested balanced and first-relay builds](../answer_time/README.md#running-it). Use the relevant reduced memcheck first for any changed GPU code. Use an empty private directory outside the checkout and one job per idle device. The [job runner](../live/job.sh) reserves each device. Stop after a GPU fault. Keep inputs, logs, receipts, setup material and raw execution evidence private.

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/live:$PWD/src" OMP_NUM_THREADS=4
export POE_BOARD_LABEL='board c'
bash validation/run.sh "$GPU" "$NODE" "$BANK" "$PRIVATE" live p1 d1 d2 p2
```

Once serving ends, run the following verification command once per tag with its assigned idle device, local NUMA node and anonymous label. The table above identifies each job. Keep the original private directory and bank. The launcher takes the receipt from the separately retained endpoint row.

```bash
export POE_BOARD_LABEL="$VERIFIER_LABEL"
bash validation/run.sh "$VERIFY_GPU" "$VERIFY_NODE" "$BANK" "$PRIVATE" verify "$TAG"
```

After all replays, export to a fresh destination. The public file contains relative durations, aggregate counts and hashes. The private evidence is needed to redo the replay.

```bash
export CUDA_VISIBLE_DEVICES=''
python validation/export_rows.py "$PRIVATE" "$OUT/rounds.json"
python validation/tables.py "$OUT/rounds.json"
python validation/report.py "$OUT/report.html" --rows "$OUT/rounds.json"
```

## Differences from the measured code

The validation launcher and runner are the versions used for these jobs. No changes to the protocol, default worker, verifier or earlier rows. All deadlines and memory budgets in this study are offline illustrations.
