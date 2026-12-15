# Requirements and how each one is checked

Status: 2026-12-14. The tests marked (extend) for the witness, verifier and prover changes (R2, R3, R6, R7, C1, C2, G2) exist and pass: the witness test on a CPU; the attribution test, the meta test and a quick harness run on one GPU (development runs, not recorded rows). No measurement row yet.

Section numbers refer to `SPEC.md`. Existing tests are reused: the scripts in `scripts/` are named where they already
cover a row, and **(extend)** marks a case to add to an existing script. **(new)** marks a test for which neither
source has anything. GPU tests run the emulation engine on a small image. Measurements follow SPEC section 1: each
protocol piece's absolute cost on the emulation engine, replaying a trace recorded from vLLM; vLLM's own state
(schedule, labels, coverage, memory classes, records over real KV) from the tracing run of SPEC section 7; the
baseline is vLLM undisturbed in its default configuration.

## R: the seven requirements

| ID | Requirement | Mechanism | Test or measurement |
|---|---|---|---|
| R1 | Every class of memory has its own answer: weights, active KV, inactive KV, headroom, activation workspace, the rest | §3, §3.1, §8.3, §9 | `scripts/run_harness.py` (every region kind read and checked, the workspace challenged as it is; the account check); `scripts/meta_test.py` (the prover's own regions); `scripts/setup_batch.sh` (inflated contexts fail) |
| R2 | No choice for the prover: however memory is challenged, it cannot choose how to respond or what to read or leave out | §6.3, §6.4, §8.1–8.3 | `scripts/run_harness.py`: the cheating provers and the three sample cheats; `scripts/attribution_test.py` (a finished announced step must open its new record; a wrong gate is rejected); **(extend)** `scripts/witness_test.py`: the reply's commit and announced steps are read from the log at the reply, and a reply that names an unlogged commit is rejected. Remaining choice: when to reply, and so at which real gate (each try costs one response time within the deadline) |
| R3 | Provable in zero knowledge in three stages (setup; online commitments and challenges; offline claims each checkable on their own, without the whole history) | §4, §5, §8 | `scripts/verify_offline.py` on a saved evidence file; `scripts/attribution_test.py` (every commit checked, with pruning); `verify.check_public`; **(new)** a small evidence file shipped so the offline check runs on a CPU |
| R4 | Low online overhead | §1, §5, §6.3 | measurement: each piece's absolute cost on the emulation engine (commitment per step against tokens written, challenge response, pause gate, host side), the source's harness and `anomalies/` scripts reused; baseline: bare vLLM in its default configuration, interleaved rounds in both orders, two boards; the estimate as cost over baseline time, prefill and decode reported separately; the configuration survey for the tracing run's difference from the default |
| R5 | Low storage for evidence and metadata | §10 | `scripts/run_harness.py` (history before and after pruning, evidence and opening sizes); measurement: the storage table per GPU-day, with record and trace sizes from the tracing run on real KV |
| R6 | The timing-critical part has no interactivity beyond one challenge and one response | §6.2 | **(extend)** `scripts/witness_test.py`: the timed exchange is nonce then reply; tests of the witness process, reused from the second source: ordinary steps get no witness bytes, the draw is sent after the reply is logged |
| R7 | Challenges do not depend on the witness knowing the accelerator's state online | §6.1 | **(extend)** `scripts/witness_test.py`: schedule and nonce independent of received messages; out-of-order messages are logged, not refused, and rejected offline |

## C: the five checks of section 4.3

| ID | Check | Mechanism | Test or measurement |
|---|---|---|---|
| C1 | Every challenged non-weight page maps deterministically to active KV, stale KV of a prior committed request, or a declared pad | §8.3, §8.5 | `scripts/attribution_test.py` (partial reuse of a block, superseded writer with identical bytes, parked step, batched commits); **(extend)** the same script: several announced steps in flight |
| C2 | Recomputing sampled KV from the committed prompt and output trail matches bit for bit | §8.4 | out of scope as verification; in scope as evidence: `scripts/attribution_test.py` and `run_harness.py` already check that every opened record names request, position, token and slot and is fixed by a logged chain value; **(extend)** `attribution_test.py`: the boundary case of §8.1 (slots declared after the nonce), accepted by the memory checks |
| C3 | Zero prover-controlled selection | as R2 | as R2 |
| C4 | Honest overhead stays minimal | as R4 | as R4 |
| C5 | No plaintext tensors reach the verifier | §3, §8 | `verify.check_public` in `scripts/run_harness.py` and `scripts/attribution_test.py`; **(extend)** the witness's log file holds only commitments |

## Metric, gaming risks, deliverable

| ID | Item of section 4.3 | Mechanism | Test or measurement |
|---|---|---|---|
| M | Verified dynamic VRAM coverage, time-averaged over non-weight bytes | §11 | the coverage accounting of the second source, reused on the tracing run's events (with its same-step prefix-sharing fix); **(new)** the totals from the verifier's samples in the emulation agree with it; measurement: coverage table over 30 minutes, mixed and saturating workloads |
| G1 | Static filler must not score | §11 | **(new)** filler and pad get no credit in either computation |
| G2 | No cherry-picked timestamps; no stalling until after a challenge | §6.1, §6.3 | the witness process's schedule test, reused from the second source; **(extend)** `scripts/attribution_test.py`: a challenge at every gate of a step, with and without batched steps pending; **(extend)** `scripts/witness_test.py`: a table of what was logged before the nonce and between nonce and reply, with the stated commit and gate, accepted or rejected |
| T | 30-minute trace per evaluation | – | measurement only |
| D | A memory-accounting and challenge plugin for vLLM | §1, §7 | out of scope for this study (decided 2026-12-14): vLLM is observed in a tracing run, not modified. The tracing run's recorder is the part of a plugin that exists, with a vLLM version check |

## What matters beyond the letter

These decide whether the result is useful, and each needs a measurement:

| ID | Question | Measurement |
|---|---|---|
| P1 | How much KV can leave the GPU while replies stay on time? | live host and peer displacement, 100 MiB to 2 GiB, late rates beside the honest rejection rate |
| P2 | How many bytes lie outside the challenged image on a real engine, and how many of those could a leaner implementation reuse? | remainder table per engine and profile |
| P3 | Do reply deadlines transfer across boards and runs? | the same workload on two boards, frozen limits |
