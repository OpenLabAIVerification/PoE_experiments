# Which witness messages make inference wait?

The large difference is **when the GPU must wait for new information**. A record sent to the witness does not by itself require a reply. All three implementations use commitments to avoid telling the witness the KV values or token history.

| Operation | Original Qwen service | Claude's HBM harness | Four-layer experiment |
| --- | --- | --- | --- |
| Before the model starts a step | No message | 32-byte commitment to the ordered slot list | 32-byte commitment to the prior root and pending release, mapping and write schedule, including slots |
| At a settled step | Send one chained root, with an additional directory root every 128 steps | Send a 32-byte group root. Eligible decode steps can be grouped, up to 8 in the cited runs | Same roots as original |
| Must the next ordinary step wait for an acknowledgement? | Yes, the local process answers after every cut | No protocol acknowledgement. Calls execute synchronously in the same process | No protocol acknowledgement. Local socket sends can still block if buffers fill |
| Random challenge | Witness waits for a settled cut, sends recipe and nonce, receives digest | Witness sends nonce, receives commit index, gate position and digest, sends a second draw | Witness requests pause, receives the fixed step and layer, sends recipe and nonce, receives digest |
| When can a paused GPU resume? | After the local witness closes that cut, including any queued probes | After the second draw returns in this implementation | After sending the digest. The timing test omits the later evidence draw |
| GPU model for the pause | No interior pause | CUDA stand-in forward, real weights and vLLM scheduling trace | Eager vLLM running the full Qwen3-32B model |

## Why the order matters

Claude's witness chooses the second draw **after** it receives the digest. That draw tells the prover which parts of an already committed answer to explain. The answer cannot depend on the draw. The current harness calls the witness before resuming the forward. Its host response timer stops just before the call and its witness timer stops on receipt. Neither measures the cost of waiting for a remote draw. A service could resume earlier if it preserves everything needed to answer the later draw, including checkpoints and any about-to-be-overwritten bytes.

The different exchange in the [four-layer design](layer-pause.md) fixes the position before disclosing the nonce. For example, the prover may declare step 700, after layer 24. It then learns which challenge to compute. In Claude's implementation the prover learns the nonce first and the claimed gate enters the hash and the reply. A consistent but inaccurate position could require sampled checks to expose it. The two designs pay for different properties. Even if the position is bound first, the witness cannot independently tell whether the service delayed the pause, skipped an earlier gate or selected a convenient execution schedule.

The four-layer protocol adds one pause-and-position exchange to a challenge and sends no acknowledgements on ordinary steps. It gives the service some warning that a challenge is coming. The clock from the random timer to the reply must include that warning interval. Both prototypes use a local witness. Transmission to a distant witness could dominate the GPU time for a sparse challenge.

## Private journal, online traffic and witness storage

On the original high-demand [run](../results/extended/record.json) the engine ran 53,080 forwards and produced 2,331 challenge replies in 2,371.66 seconds. There were 53,082 cuts including setup and final release. At the application layer, before any networking overhead, the two directions were as follows.

* Prover to witness used 73 bytes per cut plus 32 bytes per answer, totaling **3,949,578 bytes**. The cut packet reserves space for the directory even when empty.
* Witness to prover used one ready byte, one completion per cut and 33 bytes per challenge, totaling **130,006 bytes**. The ordinary timing path logged its second draw at the witness. Sending that draw for openings is optional in the original implementation.
* The witness's local JSON log occupied **8,852,726 bytes** including clocks, draws and the seal. The private journal occupied **295,992,184 bytes**. It contains every event, accepted token and 72-byte write record. The private plan, setup corpus, full KV image and any archived challenge openings are separate. No per-token journal was sent over this socket.

Claude's 32-byte announcements and 32-byte group roots cost 36 commitment bytes per forward when eight eligible steps share a group. A lone step costs 64 bytes. These counts omit framing, identifiers and challenges. An early flush can be necessary upon slot reuse, a new prefill, a size limit or a challenge. The harness writes the messages through in-process function calls. It does not measure a transport.

For scale, use the same event counts and add one millisecond of unavoidable waiting. Waiting that extra millisecond per forward costs 53.08 seconds, or 2.19% of throughput. Paying it once per challenge costs 2.33 seconds, or 0.098% of throughput. This arithmetic isolates the single added wait, keeps the number of probes fixed and assumes no overlap. It is not a network benchmark.

The asynchronous version still requires a consistently ordered, authenticated record at the witness. The local prototype uses one ordered socket. A sender could queue messages faster than a remote witness receives them. A deployment needs a maximum reporting delay, stable ordering across the schedule and reply paths, and an explicit policy for a stalled connection. Removing the routine acknowledgements does not certify the physical time of an event.

## What the two records establish

The Qwen service records allocation, release, request position, actual worker slot, token, hidden digest and full KV row digest. It updates a physical last-writer directory and separately tracks live request mappings and lengths. A release leaves the last writer in the directory. Reusing the first two positions in a block does not overwrite the other fourteen. A rolling checkpoint commits to both the directory and live request state. The long-context trials check for absence of shared active positions.

Claude commits to a GPU ledger of per-slot records, a digest of the group's writes and a compact map of which forward last wrote each part of the designated workspace. It can challenge portions of the ledger, digest array and previous reply's checkpoint buffer. Its active label uses whether the request that wrote a row wrote in the last commit, plus in-flight writes. An already finished request can still qualify and an older prefix read by a different active request can be missed. Its active share therefore answers a different question from the live KV fraction in this study.

Claude's newer local run `full_final_every` checks all commit updates since the previous challenge in the clear. It then prunes earlier step lists while retaining current slot information, the ledger base and the writers needed for the workspace. Its pressure case reports 19,709,584 bytes before and 12,713,272 bytes after that pruning, with three commits retained. These are selected data structures. They exclude memory for an archived evidence bundle. Selecting only a sample of updates in that implementation requires longer retention.

A purpose-built contiguous workspace with predictable prefix writes makes the compact last-writer map possible. A vLLM allocation trace alone does not determine the contents of every temporary buffer. This study continues to charge unassigned space in full. Preallocating the response path, announcing the ordered writes and adding stream gates are the parts applied to real inference here.

## How to read the timing and capacity figures

Claude's `full_final_every` single-decode challenge reports 1.611 ms read-only and 1.862 ms with the lane computation, followed by 0.060 ms for the response hash. The witness observed 2.947 ms. That kernel uses its own integer fold, 16 slices and a checkpoint every round. Our [response](../REPORT.md#3-what-the-witness-measures) also uses tensor operations and keeps a separate raw-byte contribution. Our bulk and sparse recipes have different read volumes. A ratio between the two harnesses cannot isolate the cost of a gate or a commitment.

Claude's 17:29 CET run assigned 98,884,911,104 bytes, leaving 1,600,126,976 bytes relative to NVML. The check used an unbatched profile and failed by 15,269,888 bytes. The subsequent batched profile allows the 20 MiB staging buffer for eight-step grouping. Both honest setup repeats passed that check with 5,701,632 bytes of slack. The challenged byte count stayed the same. The slack is relative to an assumed honest software configuration. A smaller implementation could put otherwise declared resources to a different use.

The separately reported 20.6 MiB of free CUDA space excludes substantial allocated space outside the challenge. Our ordinary image assigns 98,994,792,448 bytes, leaving 956,913,664 bytes relative to CUDA and 1,490,245,632 bytes relative to NVML. These are layout differences. Neither number is an upper bound on usable spare capacity.

The two later setup repeats tested only the memory budget against the harness's stated allowances.

## Sources and scope

On 14 December 2026 we inspected Claude's HBM accounting design, prover, witness and verifier, including the pause and pruning logic. We read the saved results for `full_final_ws_b8` and `full_final_every` without rerunning that harness. The comparison applies to the version reviewed on that date. See this study's [ordinary witness](../src/hbm32/witness.py), [state](../src/hbm32/state.py), [layer witness](../src/hbm32/layer_clock.py) and [pause worker](../src/hbm32/layer_gate.cu).
