# Requirements and how each one is checked

The tables below record the emulation as of 2026-12-16. The later [live vLLM study](coverage_lab/DEMO.md)
exercises engine integration (D) for separate prefill and decode workers. Its
[verification procedure](coverage_lab/DEMO.md#how-verification-works) checks every observed reply and commitment
in plaintext. The proof system and network handoff remain open.

Section numbers in the Mechanism columns refer to `SPEC.md`. The Status columns refer to `tables.py` unless
named otherwise.

**Two versions of the protocol are recorded.**
- **The current protocol** is the revision of 2026-12-15 (night) (`SPEC.md` section 13, amendments 11–17): no draw;
  an age limit per KV slot with resets to the verifier's filler, restores and injected prompt KV; scheduler events in
  the chain value; records kept; verification by replay of the committed inference behind the memory at a challenge,
  with a rerun of the whole challenge. It runs in `scripts/run_replay.py` on the traces of emulated busy prefill and
  decode units, with stand-ins for the model. Rows: `results/replay_v1/` (full runs, short honest and cheating runs,
  setup runs; `tables.py` sections 21, 22) and `results/tests/2026-12-15_replay/` (the older paths rechecked on the
  changed modules).
- **The protocol before it** (a draw after the reply, openings, commit-update checks, no age limit) runs in
  `scripts/run_harness.py`. Its rows (`results/harness/layout_board_{a,b}`, `results/challenge_stall/layout_r6_1hz_board_{a,b}`,
  `results/offline_evidence_layout/`, `results/setup/meta_honest_{1,2}`, `results/tests/2026-12-15_layout/` and the
  earlier ones) still answer the parts that did not change: the layout commitment, the account check, the stall
  with the witness as a separate process, the cost of one commit per step.

Each Status cell leads with the current protocol; "Before the revision" follows where the earlier rows still bear on
the row. `tables.py` section 0 compares every row's recorded code with the shipped code (the replay runs record
`run_replay.py` before the account check was added: `README.md`, Differences). P1 and P3 are parked (decided
2026-12-15); D stays out of scope.

Existing tests are reused: the scripts in `scripts/` are named where they cover a row. GPU tests run the emulation
engine. Measurements follow SPEC section 1: each protocol piece's absolute cost on the emulation engine, replaying a
schedule recorded from vLLM; vLLM's own state (schedule, labels, coverage, memory classes, records over real KV) from
the tracing runs of SPEC section 7; the baseline is vLLM undisturbed in its default configuration.

## R: the seven requirements

| ID | Requirement | Mechanism | Test or measurement | Status (2026-12-16) |
|---|---|---|---|---|
| R1 | Every class of memory has its own answer: weights, active KV, inactive KV, headroom, activation workspace, the rest | §3; §3.1 (workspace); §3.2 (inactive KV and workspace residue reset to filler past the age limit); §8.2, §8.3 (every challenged byte rebuilt: weights, replayed KV or filler, workspace, ledger and digest pages, pad); §9 (the remainder bounded by the account check) | `scripts/run_replay.py verify`: the image rebuilt and the whole challenge rerun; the account check on the committed record; `run_replay.py prove --setup-only`: the remainder's parts measured | Every verified challenge accepted on both units: prefill 409 of 409 and 165 of 165, decode random samples of 100 of 335 and 100 of 748 (section 21). The account check passes with 29.4 MiB of room on every replay record and in the setup runs of both units on both boards (`results/replay_v1/setup`, section 21). On vLLM: the weight digests of all 515 tensors (`results/vllm_trace_v1_30min`, `vllm_trace_v1_tables.py` section 7); the workspace is accounted by inference only. **Before the revision:** every region kind read and checked in the full runs (sections 2, 8, 16); inflated contexts fail (`results/setup/`, older code) |
| R2 | No choice for the prover: however memory is challenged, it cannot choose how to respond or what to read or leave out | §6.3; §6.4 (no draw; a proof's sample is drawn offline by the verifier, never from the reply); §8.1–8.3 | `scripts/run_replay_tests.sh`: the cheats `keep` (both units), `unannounced`, `hide`, `garbage`; `scripts/witness_test.py`: the reply's commit and announced steps are read from the log at the reply. Remaining choice: when to reply, and so at which real gate | Each cheat rejected at its first chance (`results/replay_v1/tests`, section 21): old KV kept after an announced reset and other bytes put into a slot that holds filler, at the first challenge after the cheat; resets neither announced nor done and a row's KV replaced before its record, by the pass over the commitments. The remaining choice is not tested. **Before the revision:** every cheating prover and the three sample cheats rejected (section 7); a layout of the prover's choosing rejected offline by its form, the account check and the filler digests (`tests/2026-12-15_layout/offline_test.json`) |
| R3 | Provable in zero knowledge in three stages (setup; online commitments and challenges; offline claims each checkable on their own, without the whole history) | §4 (the committed public record); §5 (commitments with events, resets, restores, injected rows); §8 (the offline statement: §8.1 the log, §8.2 the replay, §8.3 the image); §6.4 (a proof checks a sample of whole lanes) | `scripts/run_replay.py verify`, the plaintext stand-in for the proofs: one pass over the commitments, then per challenge the replay set's window replayed and the challenge rerun; `scripts/offline_test.py` (the record's form, account check, filler digests); `scripts/replay_cost.py` (the replay on the real model, estimated) | Measured with stand-ins (section 21): the pass over all commitments 1.6–25.5 s per run; per challenge, the protocol's own work median 0.155–1.340 s and the stand-in inference 0.366–1.629 s; the replay reaches back a median of 3 to 7,992 steps. On the real model, estimated (section 22): a median of 2.8–4.8 s of one GPU per challenge on the prefill unit and 14.1–16.2 s on the decode unit. The proof system is not built (out of scope). **Before the revision:** evidence files accepted by `verify_offline.py` on a CPU (section 8); the shipped small file and 36 tampered, forged or malformed cases rejected (`offline_test.py`, section 15) |
| R4 | Low online overhead | §1, §3.2, §5, §6.3 | measurement: each piece's absolute cost on the emulation engine (the age limit's GPU and host work, the commitment per step, the challenge response, the pause gate); baseline: bare vLLM in its default configuration, interleaved rounds in both orders, two boards | The age limit's GPU work: 5.18–6.28% of a prefill unit's traced engine time at `kv_age` 0 (mostly resets copied from the host copy of the filler, if none of it overlaps the forward) and 0.16–0.32% of a decode unit's at 256; host work per step, medians: the rule 0.44–8.86 ms, the commit 0.24–2.93 ms (section 21). **Before the revision:** one commit per step 0.449–0.685% of A's bare wall time per workload (`baseline/tables.py` section 5); commitment, challenge and gate costs (sections 4, 5, 9; `anomalies/tables.py`); the tracing configuration's difference from the default (section 13) |
| R5 | Low storage for evidence and metadata | §10 (records, 32 B per write; headers, step boundaries, events, resets and restores; the witness's log; retention assumption of 2026-12-15: kept indefinitely) | `scripts/run_replay.py prove`: the kept metadata per step; measurement: per GPU-day at the traced rates | 4.2–565.6 KB of kept metadata per step, of it records 2.3–261.9 KB; 10.2–38.0 GB per GPU-day at the unit traces' rates (section 21). The reset and restore lists could go: the verifier recomputes them from the rule. **Before the revision:** 3.05–4.33 GB per GPU-day kept on the colocated workloads (section 17) |
| R6 | The timing-critical part has no interactivity beyond one challenge and one response | §6.2 | `scripts/witness_test.py`: the timed exchange is nonce then reply, and nothing follows | One nonce and one reply per challenge, nothing after (`tests/2026-12-15_replay/witness_test.json`; the runs of section 21). No reply deadline is set; response times are reported: median 2.4–3.2 ms; 99th percentile 14–41 ms on the decode unit and 689–713 ms on the prefill unit, where a challenge that arrives while a step that already had one finishes waits for that step (the harness parks a forward once) |
| R7 | Challenges do not depend on the witness knowing the accelerator's state online | §6.1 | `scripts/witness_test.py`: schedule and nonce independent of received messages; out-of-order messages are logged, not refused, and rejected offline | The witness's own Poisson schedule in every run of section 21 (1 Hz in the full runs, faster in the short ones); `tests/2026-12-15_replay/witness_test.json`. **Before the revision:** the stall runs, 0 missed, 0 stray (section 14) |

## C: the five checks of section 4.3

| ID | Check | Mechanism | Test or measurement | Status (2026-12-16) |
|---|---|---|---|---|
| C1 | Every challenged non-weight page maps deterministically to active KV, stale KV of a prior committed request, or a declared pad | §3.2, §8.2, §8.3, §8.5 | `scripts/run_replay.py verify`: each page rebuilt from the records, events, resets, restores and filler; `scripts/attribution_test.py` (partial reuse of a block, superseded writer, parked step, several announced steps) | Every verified challenge's image rebuilt and accepted, and a slot holding other bytes than its filler rejected (section 21). **Before the revision:** the attribution test's cases (`tests/2026-12-15_layout/attribution_test.json`) |
| C2 | Recomputing sampled KV from the committed prompt and output trail matches bit for bit | §8.4 | out of scope as verification; in scope as evidence: every record names request, position, token and slot, binds the slot's KV digest and the token's output-row digest, and is fixed by a logged chain value; the plaintext replay recomputes the replay set's records | The replay recomputes the records of every verified challenge's replay set, with stand-in KV (section 21). On real vLLM: records over its KV in every step of both tracing runs, 0 failed checks (`vllm_trace_v1_tables.py` section 1). The second source's replay of a whole recording on a second GPU matched bit for bit (cited, its own protocol: `second_source/README.md`). Recomputation with the real model is not run; its cost is estimated (R3) |
| C3 | Zero prover-controlled selection | as R2 | as R2 | as R2 |
| C4 | Honest overhead stays minimal | as R4 | as R4 | as R4 |
| C5 | No plaintext tensors reach the verifier | §3, §4, §8 | `verify.check_public`; `scripts/witness_test.py`: the witness's log holds only commitments | The witness's log holds only commitments (`tests/2026-12-15_replay/witness_test.json`); the verifier gets the committed public record (layout, sizes, filler digests: no tensor contents) and the prover's kept metadata. In the emulation the plaintext replay stands in for the proofs |

## Metric, gaming risks, deliverable

| ID | Item of section 4.3 | Mechanism | Test or measurement | Status (2026-12-16) |
|---|---|---|---|---|
| M | Verified dynamic VRAM coverage, time-averaged over non-weight bytes | §11 | the coverage accounting of the second source on the tracing runs' events; the totals from the verifier's samples against it; coverage over 30 minutes, mixed and saturating workloads | Measured: coverage over 30 minutes (`results/vllm_trace_v1_30min`, `vllm_trace_v1_tables.py` section 3b). The verifier's samples against the scheduler's labels: 204 honest challenges of runs before the layout commitment (`results/coverage_check/2026-12-15`, section 18); not redone for the revision |
| G1 | Static filler must not score | §11 | filler and pad get no credit in either computation | `replay_test.py` and the attribution test's section 1g (`tests/2026-12-15_layout/`); the coverage tables credit no headroom and no remainder; under the age limit, reset slots hold filler and score nothing |
| G2 | No cherry-picked timestamps; no stalling until after a challenge | §6.1, §6.3 | the witness process's schedule test; a challenge at every gate of a step (`scripts/attribution_test.py`) | Challenges on the witness's own Poisson schedule in every run of section 21, parked at the next gate of the running forward or answered between steps. **Before the revision:** the stall runs (section 14); a challenge at every gate (`tests/2026-12-15_layout/attribution_test.json`) |
| T | 30-minute trace per evaluation | – | measurement only | Measured: `results/vllm_trace_v1_30min`, mixed and saturating (`vllm_trace_v1_tables.py` sections 1–6), each about 30 minutes bare in vLLM's default configuration (`results/vllm_config/w30_default_r*`); the unit traces of section 20 (`results/vllm_trace_v1_w30_{prefill,decode}`) |
| D | A memory-accounting and challenge plugin for vLLM | §1, §7 | out of scope for this study (decided 2026-12-14): vLLM is observed in tracing runs, not modified | Out of scope. The tracing runs' recorder is the part of a plugin that exists; the second source's hooks into vLLM's forward pass are archived, not used (`second_source/README.md`) |

## What matters beyond the letter

These decide whether the result is useful, and each needs a measurement:

| ID | Question | Measurement | Status (2026-12-16) |
|---|---|---|---|
| P1 | How much KV can leave the GPU while replies stay on time? | live host and peer displacement, 100 MiB to 2 GiB, late rates beside the honest rejection rate | Parked (decided 2026-12-15). Timing only, older code: part of the challenged space read from a peer GPU or host memory (`results/relocate.json`, section 10). The second source's placement attack is archived with its rows, not rerun (`second_source/README.md`) |
| P2 | How many bytes lie outside the challenged image on a real engine, and how many of those could a leaner implementation reuse? | remainder table per engine and profile | Measured: section 16 (the emulation's remainder at setup; vLLM's at the end of serving); the replay prover's remainder, the same 1,494.0 MiB (section 21) |
| P3 | Do reply deadlines transfer across boards and runs? | the same workload on two boards, frozen limits | Parked (decided 2026-12-15). No deadline is set in the current protocol. Partial data: response times on two boards (sections 5, 14, 21) |
