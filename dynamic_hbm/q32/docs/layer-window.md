# Can we check actual replies in one time interval?

The ledger marks a boundary every 128 forwards. A commitment at that boundary identifies which bytes should occupy each KV slot. Recomputing a memory challenge requires access to the actual bytes. This experiment separates producing an opening from checking it.

## Inputs

* A trusted copy of one witness packet, or a separately retained SHA-256 of that packet. It contains the initial commitment, public metadata, opening boundary, all 128 schedule and step commitments and every challenge and reply for those forwards. The export validates the complete log against the expected receipt first. The check of a selected interval needs only its pinned packet. These pins have to come from the witness. There is no signature or remote authentication in this prototype.
* A **private** opening of the directory, active requests and KV arena at the start. In this experiment a separate GPU replay prepares these inputs. It also retains the 128 intervening write batches, final hidden rows, scheduler changes and commitments' private key. No snapshot or opening goes to the witness.
* The static model image, the original issuer corpus and the fixed synthetic request plan. The checker regenerates the plan from its parameters. The experiment has a bounded, predeclared workload. Verification for a service accepting new private requests indefinitely would need a way to authenticate just the new admissions.

## Algorithm

1. Recompute the public setup using the private key. Recompute the starting directory commitment, including the predecessor and the active request state. Compare with the pinned witness record. Rehash every one of the 127,488 physical KV rows, including unbound positions and never-written slots. Check both fixed files against the setup commitments.
2. On each forward, predict the physical destinations from the scheduling event. Compare the advance commitment and the actual slot list. Check the tokens, raw KV and hidden rows against the journal. Recompute the step commitment and, on the last forward, the next boundary.
3. For each pause, derive its challenge context from the previous root, the schedule, the current step and the completed layer count. Copy the completed layer prefix into the current memory image. The remaining layers keep the preceding values. Recompute every lane and the final digest with the independent [integer CPU implementation](../src/hbm32/host.cpp). Compare against the witness reply. If there are multiple pauses, progress through the forward in order. Apply the remaining writes before the next forward.
4. Reject a missing or extra journal entry, an empty challenge interval, a changed row or an inconsistent digest. The final state is tied to the same closing boundary as the next interval.

## Two short recordings

| Private CPU interval | Pilot | Extracted prototype |
| --- | ---: | ---: |
| Checked forwards | 385–512 | 513–640 |
| Updated KV and hidden rows | 12,652 | 15,035 |
| Replies recomputed and matched | 5 | 6 |
| Witness packet | 42,223 B | 42,650 B |
| Private opening | 36.88 GB | 37.53 GB |
| Fixed model and issuer inputs | 99.88 GB | 99.88 GB |
| CPU time, elapsed | 187.15 s | 131.36 s |

These are different workloads within two short recordings, with different random challenges. The first interval used two CPU threads and included three checkpointed chunk responses and two scatter responses. The second used 20 CPU threads, three scatter responses, two checkpointed chunk responses and one bulk response. Bulk alone took 89.75 s. These times are elapsed durations, with other work on the host. The second check ran in a separate extracted directory with only the witness packet, the corresponding opening, and the two static files available as input data. The fixed plan parameters were inside the opening. The full journal and original log were absent from the checker directory.

The public CPU demo is much faster because it checks only record structure and consistency with a supplied digest. Neither the per-window sizes nor the CPU times are included in the online overhead. The windows are examples selected to exercise the verification procedure. They do not form a random sample for estimating a population error rate.

[Pilot results](../results/layers_pilot/window-384-cpu.json) · [Standalone results](../results/standalone/window-512-cpu.json) · [Standalone witness interval](../results/standalone/window-512.json)

## High-demand recording

Before running the private check, we selected the first complete window beginning at or after 4,096 that had all three recipes and a bulk pause strictly inside a forward. This was steps **4,097–4,224**. The previously pinned 42,771-byte witness interval let the CPU authenticate 9,324 KV and hidden rows and reconstruct all five replies. The private opening took 35,969,621,452 bytes, or 35.97 GB. The fixed model and issuer inputs remained the same size as above.

| Forward | Completed layers | Recipe | CPU check |
| ---: | ---: | --- | --- |
| 4,127 | 16 | Checkpointed chunk | Matched |
| 4,129 | 52 | Checkpointed chunk | Matched |
| 4,132 | 44 | Bulk | Matched |
| 4,160 | 8 | Scatter | Matched |
| 4,169 | 36 | Scatter | Matched |

At forward 4,132 the checker used the new bytes for layers 1 through 44 of each scheduled slot and the old bytes for layers 45 through 64. The bulk calculation read the entire logical image. Its reply agreed with the digest logged during the pause. The CPU check took 125.47 seconds on 20 threads. Checking the static inputs and opening state took 20.06 seconds, and recomputing the bulk reply took 89.33 seconds. This is a deliberately expensive reference calculation. The witness performed none of it online.

[Pinned packet](../results/layers/window-4096.json) · [CPU reconstruction](../results/layers/window-4096-cpu.json)

## Scope of the result

This is a private **consistency check** of the actual data opened by the prover. It does not derive KV and hidden rows from transformer arithmetic, prove the validity of the state before the opening boundary or show that the bytes were physically on the GPU. The CPU check uses plaintext locally. Any external disclosure of this material would violate the intended privacy boundary. The original, much smaller [accounting restart](retention.md) checks only the state transitions. Its 9.82 MB figure excludes these raw openings.

The capture is deliberately dense. An actual production strategy would have to weigh retaining selected snapshots and subsequent writes against generating them by replay. The experiment does not include that production cost in the online overhead. The witness only learns a small amount of metadata per forward, regardless of the size of the private opening.

[Witness packet](../src/hbm32/layer_packet.py) · [Private checker](../src/hbm32/layer_window.py) · [Command](../scripts/interval.py) · [Tests](../tests/test_layer_window.py)
