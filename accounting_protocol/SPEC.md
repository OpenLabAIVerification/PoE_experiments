# Serving accounting protocol: specification (v2 draft)

Status: restructured on 2026-12-16 into rules and implementation examples (section 13, "2026-12-16"). The protocol
is that of the revision of 2026-12-15 (night); where a rule is now stated more generally than before, section 13
says where.

**How to read this document.** Each section states the **rule**: what any implementation must do, on any engine
and hardware. Paragraphs marked **Example** show how an implementation does it, with its parameters and methods;
those values and methods are not part of the protocol. Two implementations exist:
- the **emulation** (`src/`, `scripts/run_replay.py`): vLLM's recorded schedules replayed on one H100 NVL with
  stand-in KV and a stand-in forward pass;
- the **live demo** (`live/`): the protocol inside vLLM serving Qwen3-32B on one H100 NVL, prefill and decode units
  separate.

`REQUIREMENTS.md` maps every requirement to a test or a measurement. Which rows record which version of the code is in
section 16. Where an implementation does not yet do what a rule says, its README lists it under "Differences from the
measured code".

## 1. Objectives and scope

A prover serves one model replica on one GPU. A witness next to it receives 32-byte commitments and sends timed
memory challenges. An offline verifier later checks, in zero knowledge, that the GPU's memory held what the prover
committed. The target is section 4.3 of the research document ("Attribution of dynamic & ephemeral data") under the
seven requirements of `REQUIREMENTS.md`:
- **R1** every class of memory has its own answer;
- **R2** the prover has no choice in how it responds or what is read;
- **R3** provable in zero knowledge in three stages: setup, online commitments and challenges, offline claims each
  checkable without the whole history;
- **R4** low online overhead;
- **R5** low storage for evidence and metadata;
- **R6** the timing-critical part is one challenge and one response;
- **R7** challenges do not depend on the witness knowing the accelerator's state online.

In scope: what is committed, what is challenged, what the timed exchange looks like, and the statement the offline
proof must establish. The statement is checked in the clear, by a replay of the committed inference that stands in
for the inference proofs (section 8.2); no proof system is built.

Out of scope: compression of weights, KV or activations (every byte count assumes the declared representation is
not compressible); the proof system; **retroactive verification of inference** (the randomly sampled zero-knowledge
proofs that a committed record is what the model computes); challenging an NVLink domain as a whole. Disaggregated
serving (prefill and decode on different GPUs) is a stated extension: a unit commits the KV it receives (section 5),
and the provenance of that KV is the sending unit's committed inference (section 14). This document covers the process
that generates the evidence which makes that verification possible (section 8.4).

## 2. Sources and how the code is reused

Implementation provenance, not protocol. Existing code is reused, not rewritten.

- **This folder is the emulation study** of branch `claude/serving-accounting-protocol` at commit `fcf868b` (called
  **the source** below), with its history. Its protocol code (`src/`), harness and tests (`scripts/`) are amended in
  place, as section 13 lists.
- **Observation of vLLM** comes from `dynamic_hbm/` on branch `codex/dynamic-hbm-qwen3-32b` at commit `ac2b665`
  (called **the second source**; archived unchanged, without its large logs, in `second_source/dynamic_hbm/`): the
  per-step scheduler recorder (releases, binds, writes), the slot-state replay and the coverage accounting, the
  enumeration and layout checks of vLLM's tensors, the memory meter around startup, and the weight digests in vLLM's
  fused layout. Also reused: the separate witness process and its sealed log, and the statistics. Files are copied
  from that commit with their names and adapted. Not reused, but kept in the archive with their rows: its placement
  attack (live KV served from host memory while serving) and its test of deadlines across boards
  (`second_source/README.md`).
- Not used from the second source: its witness exchange (an acknowledgement per step, or a pause handshake before the
  nonce), which does not meet R6 and R7; its per-layer pause gates, which need CUDA graphs off; its challenge kernels
  and KV hash, which the source's replace; and its second-GPU replay, which is verification (out of scope).
- The live demo (`live/`) builds on both and on vLLM's own worker API; `live/README.md` describes it.

## 3. Parties, memory classes and the layout

**Parties.**
- The **prover** runs the engine, computes commitments and answers challenges.
- The **witness** is online and verifier-owned. It is a clock, a source of nonces and an append-only log. It checks
  framing only (section 6.1).
- The **verifier** is offline and untrusted by the prover. It sees the witness's log and what the prover proves about
  its public record (section 4). Keys, openings and every byte read are private inputs of the proof.

**Memory classes.** Every byte of the GPU belongs to exactly one class, and every class has a rule (R1).

| Class | Region kind | Answer |
|---|---|---|
| Weights | `w` | Challenged. Bound to per-tensor digests under the weights root. |
| KV, active | `kv` | Challenged. The slot's record under the chained ledger root; label *active* (section 8.5). |
| KV, inactive | `kv` | Challenged. The same; label *inactive*. Only within the age limit after its release (section 3.2); then filler. |
| KV, headroom | `kv` | Challenged. Filler (ledger entry zero): never written, or reset by the age limit. |
| Pad | `pad` | Challenged. Filler. |
| Prover's own buffers | `led`, `hid` | Challenged. Ledger pages, output-digest array. |
| The challenge's working memory | none | Not challenged: overwritten by every challenge. Declared in the remainder (section 9). |
| Activation workspace | `act` | Accounted on every engine; challenged where the engine can attribute its bytes (section 3.1); stale bytes reset by the age limit (section 3.2). |
| Remainder | none | Not challenged. Bounded by the account check (section 9). |

**Layout.** The challenged space is an ordered list of regions in whole pages. A page table maps each logical page to
a device address. The layout is fixed at setup (kinds, sizes, order; no addresses). The prover holds it and commits to
it (section 4); nothing about it reaches the witness but the commitment. Bytes outside whole pages count in the
remainder; bytes of a weight tensor outside whole pages are still bound by the tensor's digest.

**Example (emulation and live demo).** Pages of 2 MiB; regions in the order weights (by tensor name), `kv`, `led`,
`hid`, `pad`, `act`; a page count that is a multiple of the slice count G; one checkpoint buffer for the challenge. In
vLLM, Qwen3-32B has 257 weight tensors under one page (1,353,728 B) and 2 tails past a last whole page (3,670,016 B)
(`scripts/vllm_trace_v1_tables.py`, section 7). The live demo has no `act` region (section 3.1).

### 3.1 The activation workspace

The workspace is accounted on every engine, in one of two ways.

- **Declared by inference.** The committed steps fix how many tokens each forward pass processed, and the model's
  architecture fixes the activations that needs. Under the one assumption of section 1, that activations are not
  compressible, a workspace of that size was occupied by the forward. It counts as accounted memory. This is the
  minimum on any engine, and it is what section 4.3 allows ("accounted for without direct challenge"). The credit is
  the activation that the step's token count and the architecture require, computed, not measured: the largest set of
  tensors a forward must hold at once.
- **Challenged as it is.** Where the engine can say which forward last wrote each part of the workspace, the
  workspace is a challenged region: live and stale activations, each byte attributed to the forward that last wrote
  it through the chained last-writer map and recomputed by replay (stale bytes only within the age limit, section
  3.2). This is the target. It also covers the time between steps and the part of the workspace a small step does not
  use.

**Example (emulation).** Both ways, with a fixed `act` region and the last-writer map (`src/vllm_obs/coverage.py`,
`declared_activation`, for the credit).

**Example (vLLM).** Declared by inference: for Qwen3-32B the largest set is the MLP of a decoder layer or, for steps
with few tokens, the logits of the sampled rows; the tracing run records each step's sampled rows. The allocations
vLLM makes outside its graph pool are no measure of it: the layers' activations of graph-replayed steps stay in the
graph pool, unseen, while the logits are computed outside the graph. The measured footprint is never below the
declared credit, in every step of both tracing runs (`scripts/vllm_trace_v1_tables.py`, section 3c). In vLLM's
default mode (FULL_AND_PIECEWISE), decode steps replay full CUDA graphs whose activations stay in the graph pool; mixed
and prefill steps of up to 512 tokens run captured graph pieces from the same pool, with attention and some buffers
outside it; larger steps run without graphs and allocate from PyTorch's general pool (measured,
`results/vllm_trace_v1`). The two ways to a fixed region are to run every step as a full CUDA graph, or to give the
forward pass its own memory pool. The live demo declares the workspace by inference.

### 3.2 The age limit

Inactive data has an age limit, counted in engine steps. Memory whose content inference no longer holds, and that
inference has not overwritten within the age limit, is overwritten with filler. Then what memory holds at any time
is explained by a bounded stretch of committed inference, and the replay of section 8.2 needs no older history
(except shared prefixes kept alive by hits, section 14).

- **KV, per slot.** A slot is *held* while a request's block table maps its block and the slot lies within that
  request's positions, written by the request or reached through a prefix-cache hit. Otherwise its content is
  *inactive*, from the step whose events released its last holder. A block that is bound again keeps the age of the
  slots its new holder has not written yet (its stale tail), also when the release and the new bind fall in the same
  step. A slot inactive for more than `kv_age` steps holds filler: the step in which it would exceed the limit resets
  it, lists it in its announcement (section 5) and sets its ledger entry to zero. With `kv_age` 0, the step after a
  slot's release resets it.
- **Workspace.** Bytes whose last writer in the last-writer map (section 5) is more than `ws_age` steps old hold
  filler. The prover resets them at the commit and the map drops them. No list is needed: the map's update rule says
  which bytes expire.
- **The limits** are stated per unit in the public record (section 4).
- **Content needed again after its reset** (a prefix-cache hit on a reset block) is brought back as a committed
  restore (section 5) or recomputed.

**Example (age limits, emulation and live demo).** A prefill unit `kv_age` 0, a decode unit `kv_age` 256, both
`ws_age` 0; a colocated engine states its own. They
come from tracing runs of emulated busy units (README; `tables.py` section 20). On a busy prefill unit vLLM reuses
every freed block within about 10 steps, and below that a reset costs about the KV write rate at any limit, so 0
costs little more than a few steps. On a busy decode unit, 256 resets little and loses no prefix-cache hit.

**Example (reset method, emulation and live demo).** The prover keeps a host copy of the filler it received at setup
and copies the needed slots in over PCIe, in the forward's stream, before the forward. A method that generates the
filler on the GPU from a seed is being evaluated (`reset_lab/`; section 14).

**Example (restores, emulation).** The emulation regenerates the restored KV on the GPU from its keyed stand-in rows
instead of copying it from host; the copy is not timed. The live demo runs with prefix caching off and has no
restores.

## 4. Setup

Before any step:
1. The weights are bound by digests of the tensors and a root over them.
2. All challenged memory that does not hold committed data holds **filler**: the KV pool, the pad, the unused parts
   of the prover's own buffers, and the workspace where it is challenged. The filler is fixed at setup. The prover can
   neither choose it nor compute it before setup; it is not compressible; rebuilding any part of it a challenge reads
   takes the prover much longer than reading it; and the verifier can check it.
3. The layout is fixed.
4. The prover commits to its keys.
5. Everything the prover will touch is allocated before the pad is sized. Nothing is allocated afterwards.

**The public record.** The prover holds its public record and commits to it at the end of setup, before any step,
with a hiding commitment sent with R_0 in its genesis message. The record is: the layout and sizes, the weights root,
the key commitment, the engine's dispatch settings, where the filler lies and what binds it, the software profile
the prover declares for the account check, the unit's role (colocated, prefill or decode) and its age limits. The
witness logs the commitment as opaque bytes and keeps no layout. Offline, the statement is about the record behind the
logged commitment: its form (regions in order and in whole pages, a KV region of the pool's size, the filler where
the layout puts it), the account check (section 9), and the filler. Committing the record rather than publishing it
keeps the option of proving these properties in zero knowledge without revealing the layout.

**Engine settings.** A step's kernels follow from the number of tokens it wrote, n, which every commit carries
(section 5), and the engine's fixed dispatch settings, which the record holds. A replay of one step then needs neither
the batch's other requests nor the steps around it.

**Example (commitment).** `C_L = SHA-256("accounting-layout/1\n" ‖ salt ‖ canonical JSON of the record)`, the salt 32
bytes from the prover's secret (a layout has little entropy). The witness checks only the length. In the emulation the
evidence file opens the record and the salt, and the verifier checks the properties in the clear, a stand-in for the
proofs.

**Example (filler, emulation and live demo).** Keyed BLAKE3 XOF output under keys only the verifier holds
(`b3k.py`: `fill_ref`); the prover receives filler bytes, never the keys. The record binds them by a digest of the
filler bytes the prover holds: keyed BLAKE3 of each 16 MiB segment, a root over the segments' digests, checked
against the verifier's own filler keys. In the live demo a separate CPU process supplies the bytes (`live/authority.py`).

**Example (dispatch settings, emulation).** The emulation pads a step to a multiple of 16 rows, as vLLM pads batches
to its CUDA-graph sizes, and cuts its gate GEMM into a number of pieces that depends on n.

## 5. Online commitments

For every engine step, with no pause:

1. **Before the step changes memory**, the step's announcement goes to the witness as one 32-byte commitment
   S_{t,j}: the slots the step writes, the slots it resets to filler under the age limit (section 3.2), the slots it
   restores, and the slots it receives from outside the unit.
2. **After the forward pass**, each written token gets a record: its KV digest over all layers, read in place, its
   output-row digest, and a header of request, position, token and slot. The records go into the ledger, a ledger
   root Λ_t is computed, the workspace's last-writer map is updated (hash W_t), and the prover sends the chain value

   R_t = H(R_{t−1} ‖ t ‖ n ‖ D_t ‖ Λ_t ‖ W_t ‖ E_t),

   with D_t the digest of the step's records in row order. In detail:
   - The ledger update first sets the reset slots' entries to zero, then writes the step's records.
   - A restored slot gets a record like a written one: its header names the slot it now occupies, its KV digest is
     that of the restored bytes, and its output digest is the original write's (the output row is gone, so the prover
     keeps the 32-byte output digest with the block's copy). The step lists the slot with the write it restores
     (request, position): the verifier checks that its KV digest equals that write's.
   - The map's update drops writers older than `ws_age` (section 3.2).
   - KV that arrives from outside the unit (a decode unit's prompt KV from a prefill unit) is committed in the step
     that first holds it, as the step's first rows: records like written ones, with the digest of a zero output row,
     and the received blocks listed in E_t.
   - E_t binds the step's **scheduler events**: its releases (requests whose blocks the scheduler freed: finished or
     preempted), its binds (request, logical block, physical block, prefix-cache hit or not), its restores and its
     received blocks. The block tables they give are what the replay needs to recompute attention and what the
     verifier needs to know which slots are held.
3. **One commit per step.** Every local check then stays within one forward pass: a challenge's state and each commit
   update are relative to the last commit.

Both messages are one-way. Nothing waits for the witness.

**Example (emulation and live demo).** One GPU kernel computes the records and writes them into the ledger; a second
computes Λ_t. Resets and restores are done in the forward's stream before the forward. With vLLM's own prefix cache a
hit lands in the slot the block left (vLLM reports no hit on a block it gave to another request), so the record that
comes back is the old one unchanged, as in the emulation; a host-memory cache tier that loads a block into another
slot needs the new header. The emulation can also group several decode steps under one commit (harness `--batch k`,
the rows before 2026-12-15; section 13).

## 6. The challenge

### 6.1 The witness

The witness holds a secret key and a monotonic clock. Its whole online behaviour:

- **Log.** Every message from the prover is appended with its arrival time. The witness checks length and message type
  only. It does not check indices, order or content; the verifier does that offline (section 8.1).
- **Schedule.** Challenge times are unpredictable to the prover and do not depend on anything received (R7).
- **One challenge open at a time.** An arrival while a challenge is open is queued and issued when that one closes.
- **Nonce.** 32 bytes the prover cannot predict.
- **Response time.** The reply's arrival minus the nonce's send time, on the witness's clock. How a slow reply is
  judged (a deadline, or a test over many replies) is open (section 14).
- After logging a reply the witness sends nothing (section 6.4).

**Example (emulation and live demo).** A Poisson process with exponential gaps of mean `1/rate`, rate 1 per second,
drawn from the operating system's random source. Nonce: keyed BLAKE2b of the challenge id under the witness's key, as
in the source; a deployment may use fresh random bytes. A deadline `reply_timeout_ns` closes an unanswered challenge
and logs it as missed; none is set, and response times are reported.

### 6.2 Messages

| Direction | Message | Content | Timed |
|---|---|---|---|
| prover → witness | genesis | R_0 and the commitment to the public record, once, at the end of setup | no |
| prover → witness | announcement | t, j, S_{t,j} (32 bytes) | no |
| prover → witness | commit | t, R_t (32 bytes) | no |
| witness → prover | **nonce** | challenge id, nonce (32 bytes), kind | start of the clock |
| prover → witness | **reply** | challenge id: t, the pause point (gate), kind, response root | end of the clock |

The timed exchange is exactly nonce then reply (R6), and nothing follows it. The prover's messages travel one way over
one ordered channel, so the witness logs them in the order they were sent. Nothing is acknowledged.

### 6.3 Answering

The prover answers for the state it is in when the nonce reaches it. Any state that is attributable to committed
inference is a valid one; it need not be the state the witness had on record when it sent the nonce.

**No step announced since the prover's last commit.** The reply states t, the number of commits the prover has sent,
and no gate.

**One or more steps announced since then.** All of them but the last have finished and wait for their commit; the
last may be running. The prover pauses the running step at its next **gate**, a point in the step's announced work,
and the reply states t and the gate. A gate defines the state: the step's announced work before the gate is complete
and none after it has started, so the verifier knows from the gate which version each slot holds (section 8.3). The
gate −1 says the running step has finished its memory changes too. The prover sends the commit of those steps after
the reply.

Every address of the challenge depends on the **effective nonce**, which binds the witness's nonce and the gate. The
gate is therefore fixed before any byte is read.

**The chain.** The challenge reads the whole challenged layout through the page table, in an order that depends on
the data just read and on the effective nonce, and the response root binds everything it read. The response gets its
timing asymmetry from those dependent reads: a prover that must fetch or rebuild what is read falls behind.

**Example (gates).** Gate id = 1000 · (number of layers whose KV rows the running step has written) + (position inside
the layer, < 1000); −1 as above. A gate is a tiny kernel in the forward's stream that parks while a challenge is
pending. The emulation places one after every GEMM piece and every KV write; the live demo one after each layer's
attention. Effective nonce: the witness's nonce when no gate is stated, else `nonce ‖ "|parked-at-gate|" ‖ le64(gate)`.
Resets and restores done before the forward (section 5, example) are complete at every gate.

**Example (the chain).** The lane chain (`memory_challenges/lane_chain/`): kinds `lane128` and `kb`; `lane128` runs
4,224 lanes of 600 rounds, 16 reads of 128 bytes per round, with addresses from a keyed fold of the data just read and
a checkpoint after every C rounds. The response root is the keyed BLAKE3 root over all checkpoints. On an idle H100
NVL it takes about 1.9 ms.

### 6.4 After the reply

The prover resumes at once: a challenge creates its asymmetry in the time from nonce to reply, and anything after the
reply only adds serving time. Nothing else happens online: no draw, no opening. The prover keeps nothing from the
challenge's working memory, which the next challenge overwrites. Everything the offline statement needs follows from
commitments and kept metadata (section 10): the image the challenge read is rebuilt by replay, and the challenge is
rerun over it (section 8.2).

**Sampling is offline.** A proof that checks only part of a challenge checks a sample that the verifier draws with its
own randomness when the challenge is proven, never one derived from the reply. A sample derived from the reply would
let a prover try many replies before sending one, changing a value it made up and recomputing one hash path each time,
until the sample avoids what it lacks. The elements of such a sample are whole chains of dependent reads, from start to
last checkpoint: a wrong read shows only in the element that reads it, since every later read of that chain checks out
on its own. An honest prover rebuilds any checkpoint by replay and a rerun of the challenge, and keeps none.

**Which challenges are proven:** a random sample, drawn by the verifier after the fact. A chosen challenge that cannot
be proven counts as failed.

**Example.** The emulation's plaintext verifier reruns the whole challenge, with no sample. The live demo's audit
(`live/audit.py`) reruns a uniform random sample of whole challenges, drawn after the witness closed its log.

### 6.5 The witness's log

The log is append-only and sealed: its last line is a hash over every earlier line, the **receipt**. The verifier
obtains the receipt from the witness, not from the prover.

**Example (emulation and live demo).** One JSON object per line, ASCII, keys sorted, no spaces, bytes as lowercase
hex. Times are nanoseconds on the witness's monotonic clock since it started.

| `type` | Other fields | Logged when |
|---|---|---|
| `plan` | `version`, `rate_hz`, `kind`, `reply_timeout_ns`, `test` (the earlier rows also `m`) | first line |
| `genesis` | `R`, `L`, `t_ns` | the prover's R_0 and C_L arrive |
| `sched` | `t`, `j`, `S`, `t_ns` | an announcement arrives |
| `commit` | `t`, `R`, `t_ns` | a commit arrives |
| `nonce` | `cid`, `nonce`, `scheduled_ns`, `t_ns` | the witness sends a challenge (`t_ns`: send time) |
| `reply` | `cid`, `reply`, `t_ns` | the reply to the open challenge arrives |
| `missed` | `cid`, `t_ns` | the open challenge times out |
| `draw` | `cid`, `nonce2`, `t_ns` | earlier rows only: the witness sent the draw |
| `stray` | `raw`, `t_ns` | a well-framed message that fits no open challenge (logged, not refused) |
| `close` | `entries`, `sha256` | last line; SHA-256 over every earlier line (the receipt) |

## 7. The engine interface

An engine owns the model, the scheduler and the forward pass. The protocol code owns the ledger, the records, the
chain, the challenge and the evidence. The seam:

```
Engine provides at setup
    regions              ordered list of (kind, index, pages, device address)
    geometry             layers, slot bytes, number of slots, block size, output row bytes

Engine calls into the prover, in this order, for every step
    announce(slots, resets, restores, received)   before the step changes memory; S_{t,j}
    gate(gate_id)                                  at every gate; parks if a challenge is pending
    commit(req, pos, tok, slots, out_rows, events) after the forward; records, ledger, map, E_t, R_t

Engine provides to the verifier's side (the stand-in for the inference proofs)
    replay(step, rows)            the KV rows and output rows of those rows of that committed step
```

**What the replay requires.** Kernels whose results do not depend on warp scheduling: no races, such as atomic
additions in an order the scheduler picks. Everything else that changes the bits is recorded or reproduced, whichever
is cheaper. The step's token count n and the engine's dispatch settings (both committed) reproduce the kernel choice
and the padding. Where activations lie is recorded where the workspace is challenged: the last-writer map. A request's
context comes from its block table, which the committed events give.

**Example (the emulation).** The source's GPU harness (`src/prover.py`, `scripts/run_harness.py`,
`scripts/run_replay.py`) replays a schedule recorded from vLLM with stand-in KV and a stand-in forward, and is used for
the protocol tests at small and full size, the cheating provers, and the absolute costs of each protocol piece. Its
verifier side also provides `act_oracle(forward, n, stop)`, the workspace bytes of that forward. vLLM is observed, not
modified, in a separate tracing run whose timing is not used:
- The second source's recorder logs, per step, what the scheduler released, bound (fresh or prefix-cache hit) and
  wrote, which requests finished, were preempted or resumed. That gives the trace the emulation replays, the exact
  labels and the coverage of section 11.
- The source's record kernel runs on vLLM's real KV after each step. vLLM's KV pool has the geometry the kernel
  assumes (one allocation, layer-major, contiguous bytes per layer and slot), so it runs unchanged. That gives the
  records and the storage of section 10 on real data.
- The second source's tensor enumeration and memory meter give the classes of section 3 on real vLLM, at each startup
  stage and over serving. vLLM's own memory grows after startup.
- The recorder needs vLLM's V1 model runner and synchronous scheduling, which differ from vLLM's defaults. A survey of
  bare vLLM measured the difference (`results/vllm_config`, two boards; `tables.py` section 13): this configuration
  took 1.007–1.037 times the default's time per workload and 1.016–1.017 times in total.

**Example (the live demo).** `live/`: vLLM's in-process engine with hooks around its model runner (no installed vLLM
file changes), Qwen3-32B with FP8 weights and FP8 KV, separate prefill and decode units; gates after each layer's
attention, inside vLLM's CUDA graphs; the record kernel on vLLM's real KV; an offline audit that reruns sampled
challenges with the model on a fresh worker (`live/README.md`).

**Example (tests of the emulation).** `scripts/witness_test.py` (CPU), `attribution_test.py`, `meta_test.py`,
`chal_test.py`, `chal_kb_test.py`, `gate_test.py` and the cheating provers of `run_harness.py` (GPU, small image);
`scripts/offline_test.py`, `scripts/replay_test.py` and `scripts/coverage_check.py` on a CPU; `scripts/run_replay_tests.sh`
for the revision of 2026-12-15 (night). `REQUIREMENTS.md` says which test covers which requirement.

## 8. The offline statement

Anything malformed or missing is a rejection, never an exception. The statement includes the public record behind the
commitment of the genesis line, with the properties of section 4 (its form, the account check, the filler). It is
checked by replay (section 8.2).

The statement has two kinds of check. **Local:** each committed state follows from the one before (the commit
updates). **Global:** the memory image the challenge read holds only valid data, that is, data that committed
inference explains, and the reply is what that image gives.

### 8.1 The witness's log is well-formed and the reply fits it

The witness only logs; the verifier applies these rules to the log:

- Commits are logged for t = 1, 2, … in order. Each commit t is preceded by its announcements (t, 0), (t, 1), … in
  order, all logged after commit t−1.
- For the challenge: T = the commits logged before the reply; the announced steps are the announcements for commit
  T+1 logged before the reply.
- The reply states t = T. If no step was announced: no gate. Otherwise: a gate, or −1.
- The response time is the reply's arrival time minus the nonce's send time, both on the witness's clock, and is
  judged by the rule for slow replies (section 6.1).

The state is read at the reply, not at the nonce. With a witness in another process a message can cross the nonce on
the wire, and the prover cannot know which side of it the witness logged. Reading the log at the reply needs no
acknowledgement and no extra field.

What this gives up, and what covers it: a prover may announce a step, or commit, after it has seen the nonce and
before it replies. It could declare slots that hold other data as "being written" and later commit records over
whatever is there. The memory checks of this section accept that: the records match memory and the chain. They are
not what inference on the committed trail produces, and that is for the sampled inference proofs to find (section
8.4). The same holds without this rule for a prover that commits records over other data in an ordinary step; real
KV for those slots would take a forward pass, which is longer than a reply.

### 8.2 The replay

The verifier replays the committed inference that explains the memory at the challenge, and checks the local and the
global statement with it. For a challenge with T commits logged before the reply, and the announced steps of commit
T+1 (section 8.1):

1. **The replay set.** From the committed events E_u the verifier rebuilds every request's block table. The replay
   set is: the requests that hold a slot at the reply (at T, or in a step in flight up to its gate); those whose
   released slots are still within `kv_age` steps of their release; and, recursively, the requests that wrote the
   blocks these reached through prefix-cache hits. Each is replayed from its first step. The age limit bounds the
   second group; the first is bounded by the requests' own lifetimes; shared prefixes kept alive by hits are bounded
   only once they are exempt (section 14).
2. **Records.** For every step u from the replay set's first step to T (and T+1 up to the gate), the verifier
   recomputes the KV rows and output rows of the replay set's tokens in that step: from the committed tokens, the
   step's n and dispatch settings, and the context KV the block tables give (section 7). From them it computes their
   records, the headers coming from the kept metadata. D_u must be the digest of the step's records in row order. The
   other rows' records are the prover's kept records (section 10), not recomputed: their KV is not in memory at the
   challenge.
3. **Local checks.** The verifier starts from the ledger and the last-writer map at the first replayed step,
   rebuilt from the kept records and metadata and checked against the logged Λ and W of that step. It applies each
   step's resets, restores, received rows, records, events and map update, and checks S_{u,j}, Λ_u, W_u, E_u and R_u
   against the log.
4. **Global checks.** At T every ledger entry is zero, or it is the latest record written into its slot, and a
   request holds that slot or released it no more than `kv_age` steps before. Every reset was announced in the step
   the age limit requires, and no reset hits a held slot. Every restore's KV digest equals the write it restores. The
   workspace map names no writer older than `ws_age`.
5. **The image.** From these the verifier rebuilds the image the challenge read, byte by byte (section 8.3).
6. **The challenge.** The verifier reruns the challenge over that image with the effective nonce (section 6.3),
   computes the response root, and compares it with the reply's.

The replay of the replay set is the inference work that proving the memory at the challenge needs anyway. With small
age limits it is little more than the KV that is live at the challenge. The rest is hashing (records, roots, the
chain) and one rerun of the challenge. The local checks come with the replay.

### 8.3 The image, byte by byte

| Byte lies in | It is |
|---|---|
| A weight tensor | The tensor's bytes, whose digests are under the weights root (checked once, at setup). |
| A KV slot, ledger entry zero | Filler. |
| A KV slot with a record | The KV that the replay computes for the record's request and position; the record is the slot's ledger entry under Λ_T and its header names this slot. |
| A slot an announced step changes (writes, resets, restores, receives) | Exactly one version, the one the gate gives (section 6.3): the new version for a finished step and for the running step's work before the gate, the content at T otherwise. |
| The pad | Filler. |
| The ledger and digest-array pages | The ledger at T and the output digests of its records; filler in the unused tails. |
| The workspace, where challenged | The bytes of the forward the map names (replayed), or filler. |

Several announced steps in flight are accepted; the fourth row covers them.

### 8.4 What the evidence gives the inference proofs (check 2 of section 4.3)

Proving that committed KV is what the model computes, in zero knowledge, is retroactive verification and is not
built here. The replay of section 8.2 does the same recomputation in the clear, as its stand-in. What this protocol
must do is leave evidence that makes it possible for any record the memory at a challenge holds:

- Every record names its request, position, token and slot, and binds the digest of all the slot's KV rows and the
  digest of the token's output row.
- Every record is fixed by a chain value the witness logged, and every ledger entry the image holds is such a record.
- So a verifier can ask, for the records in memory at a chosen challenge, for a proof that the model, on that
  request's committed tokens up to that position, produces exactly that KV digest. A record over other data fails
  that proof. A prover hiding data in KV slots has to keep such records in the ledger, and every proven challenge
  covers all of them.

**Example (vLLM).** Two facts matter to whoever builds those proofs. vLLM is not batch-invariant by default, so the
bits of a KV row can depend on the step's batch: the step's n and the dispatch settings are committed for that reason,
and what else matters is recorded (section 7). And a preempted request recomputes its positions into other slots, so
request and position alone do not name one write; the slot does. The second source replayed a whole recording on a
second GPU with every KV row and reply matching bit for bit (eager mode, steps repeated exactly;
`second_source/dynamic_hbm/q32/REPORT.md`, section 8, and its `results/*/replay.json` rows); that result is the reason
to expect the recomputation is possible. Its replies are those of its own challenge, not this protocol's. The live
demo's audit recomputes sampled challenges' records with the model on a fresh worker (`live/README.md`).

### 8.5 Labels

The labels are exact, from the block tables of the committed events. *Active*: a request holds the slot (section
3.2), or an announced step is writing it. *Inactive*: a record whose slot no request holds, within `kv_age` of its
release. *Headroom*: the ledger entry is zero.

## 9. The account check

The verifier knows the GPU's total memory and the challenged bytes, and rejects when the remainder exceeds the
expected remainder of the prover's declared software profile plus a tolerance. A profile is measured per engine and
software stack and published with it. The check runs on the committed record alone: the profile it declares, and what
the layout shows of that profile's configuration.

The check bounds the remainder. It does not bound how much of the remainder a leaner implementation could reuse; the
README must state both numbers.

**Example (emulation).** `src/account.py`: `check_public`; the profile's configuration is the KV blocks, the weights,
C, the workspace region and its size, and the meta regions.

## 10. Storage

The prover keeps what a replay needs (section 8.2), and the witness keeps its log. Every engine reports, in bytes,
for the storage table of its README (R5):

| Quantity | Kept by | Bound aimed for |
|---|---|---|
| Record headers and step boundaries | prover | 16 B per write and 4 B per step |
| Scheduler events (releases, binds, restores, received blocks) and resets | prover | per step; measured with the records (README, `tables.py` section 21) |
| Workspace placements (the last-writer map's updates), where challenged | prover | per step; to be measured |
| Records | prover | 32 B per write: the preimages of D_u that the replay does not recompute |
| What the reset method needs | prover | for example a copy of the filler (section 3.2) |
| Evidence per challenge | none | the reply is in the witness's log; checkpoints are rebuilt by replay |
| Witness log | witness | grows with steps (open item: a rolling head plus one snapshot per challenge) |

Retention (assumption of 2026-12-15): the metadata a replay needs (record headers, step boundaries, events, resets,
placements) and the commitments sent to the witness (its log) are kept indefinitely. Records are kept as long as a
challenge whose replay needs them may still be chosen; rebuilding them by replay would mean replaying every request
of those steps, not only the replay set.

## 11. The coverage metric

Section 4.3's metric is the time-averaged fraction of non-weight bytes attributable to committed inference work.
It is reported as a table, never one number:

| Row | Credit |
|---|---|
| KV, active | yes |
| KV, inactive | yes, reported separately |
| Activation workspace | yes: the part declared by inference, and all of it where it is challenged (section 3.1) |
| KV headroom, pad, prover's buffers | none (challenged, but not inference work) |
| Remainder | none |

Two computations:
- **From the engine's scheduler accounting**: exact, private. It gives the active and inactive split over time.
- **From the verifier's replay**: at each proven challenge, the exact share of each class in the rebuilt image, with
  the exact labels of section 8.5.
The two must agree on the totals. Denominators: non-weight bytes of the CUDA-visible total and of the board total,
both stated.

**Example (emulation).** The scheduler accounting is the second source's coverage code, reused.

## 12. Reference definitions

Implementation reference, not protocol: the examples' encodings are defined by these functions in `src/`.

| Object | Source |
|---|---|
| Keyed BLAKE3 chunk values, parents, paths, roots | `b3k.py`: `chunk_cv_ref`, `parent_ref`, `subtree_cv`, `root_from_path`, `path_from_levels` |
| Filler bytes and tags | `b3k.py`: `fill_ref`, `TAG_*` |
| Records, header | `b3k.py`: `header`, `record_from_digests`, `record_ref`; the record kernel |
| Stand-in KV rows (emulation only) | `b3k.py`: `row_ref` |
| Chain value, announcement, last-writer map | `verify.py`: `chain_value`, `sched_commitment`, `stair_hash`, `stair_update`, `stair_owner`, `act_end`, `parked_end`, `fid` |
| Lane chain: nonce words, lane start, addresses, fold, fold keys | `chal.py`, `chal_kb.py`: `nonce_words`, `lane_x0`, `round_addrs`, `round_fold`, `fold_keys` |
| Effective nonce, layers of a gate | `chal_kb.py`: `gate_nonce`, `layers_of_gate` |
| Reply bytes, nonce | `witness.py`: `reply_bytes`, `Witness.issue`, `Witness.reply` (nonce2 and `draw`: earlier rows only) |
| Element and transition checks, labels | `verify.py`: `verify_element`, `verify_transition`, `check_sample`, `_meta_read`, `active_requests` |
| Public fields | `verify.py`: `PUBLIC_FIELDS`, `WITNESS_FIELDS`, `check_public` |
| Account check | `account.py` |
| The age limit's rule: resets, restores, the replay set | `agelimit.py`: `AgePolicy.step`, `AgePolicy.replay_set`, `injected_rows` |
| Events hash E_t, announcement with resets and restores, map expiry | `verify.py`: `events_hash`, `sched_commitment`, `stair_expire` |
| The replay, the rebuilt image and the challenge rerun | `verify_replay.py`: `ReplayVerifier.run`, `ReplayVerifier.challenge` |

## 13. History

**Amendments to the source (made in place).**

Forced by running the witness as a separate process with no acknowledgements:
1. **The witness validates nothing but framing.** The source's index rules move to the verifier and are restated over
   the log. Sections 6.1, 8.1.
2. **The witness is a separate process** with a Poisson schedule and a sealed log file, adapted from the second
   source. Sections 6.1, 6.5.
3. **The reply answers for the prover's current state, and the log is read at the reply.** Steps waiting for a grouped
   commit count as announced steps that have finished; the source's "commit after the nonce" case goes. The source
   required the steps in flight to be announced before the nonce. Sections 6.3, 8.1.

Forced by challenges arriving at any time:
4. **Several announced steps in flight are accepted** by the verifier (the source refuses more than one, and its
   harness commits pending steps before a step it is about to challenge). Sections 6.3, 8.3.
5. **The prover stays parked until the draw** or its timeout, and opens from memory as the challenge read it.
   Superseded on 2026-12-15: the prover resumes at the reply (policy reply); hold an option; both gone with the draw.

For robustness, and for an engine that cannot place its activations:
6. **Malformed evidence is a rejection.** Section 8.
7. **The workspace is accounted by inference** on an engine that cannot yet attribute its bytes. Section 3.1.

Made on 2026-12-15 (decisions of that day):
8. **The prover commits its public record** (layout, engine settings, filler map and digests, account profile) with
   R_0; the verifier checks the record behind the logged commitment. Section 4. This replaces the verifier's setup
   record (a hash of the public record and the filler keys the verifier kept), made the same day.
9. **One checkpoint buffer, not challenged**, instead of two with the previous checkpoints challenged. Until then the
   previous challenge's checkpoints were a challenged region `ckp`: each challenge read the checkpoints of the one
   before, which kept one challenge's output in memory and in every later explanation of it. Section 3.
10. **One commit per step** by default. The source's "batching" (commit grouping) committed several decode steps at a
    time (j = 0 … k−1 under one commit t); this is not the inference batch, which is all the sequences of one step.
    Section 5.

Made on 2026-12-15 (night), implemented the same night with stand-ins (`scripts/run_replay.py`):
11. **No draw.** The exchange is nonce then reply and nothing else; the prover keeps nothing per challenge. Until then
    the witness sent a draw (nonce2, from its key and the reply) right after logging the reply, and the prover opened
    the m drawn elements, built after the step from snapshots and replays (policy reply) or from memory kept as the
    challenge read it (policy hold, with `draw_timeout_ns`). Any sample is now drawn offline by the verifier, of whole
    lanes; which challenges are proven is a random sample. Sections 6.2, 6.4.
12. **Verification by replay.** Until then the verifier checked the witness's draw of m elements, each read opened
    against commitments, and every commit update since the previous challenge through openings (the commit-update
    openings). Now it replays the committed inference behind the memory at the challenge, checks every commit update
    in that stretch, and reruns the whole challenge over the rebuilt image, every byte rather than the drawn reads.
    Sections 8.2, 8.3.
13. **An age limit per slot** on inactive KV and on workspace bytes, with values per unit in the public record; resets
    listed in the announcement. Sections 3.2, 4, 5.
14. **Scheduler events in the chain value** (E_t: releases, binds, restores). Section 5.
15. **Restores** (prefix-cache hits served from host memory) committed like writes and checked against the write they
    restore. Section 5.
16. **What the replay requires:** kernels free of warp-scheduling races; everything else recorded or reproduced,
    whichever is cheaper. Section 7.
17. **Records kept** (32 B per write) as the preimages of D_u. Section 10. Until then the prover also kept each
    challenge's drawn checkpoints and the commit-update openings until the challenge was proven.
18. **Exact labels** from the block tables of the committed events. Until then the verifier labelled drawn reads by a
    coarse rule (*active*: the record's request wrote in the last commit), under which a finished request could count
    as active and a cached prefix read by a running request as inactive; the earlier rows use it. Section 8.5. The
    coverage shares at a challenge likewise come from the rebuilt image instead of the drawn reads. Section 11.

Made on 2026-12-16:
19. **Rules and examples separated.** Each section states the rule; the methods and values of the emulation and the
    live demo are examples. Three rules are now stated more generally than the text they replace:
    - **Filler** (section 4): properties (fixed at setup, neither chosen nor computable by the prover before setup,
      not compressible, far slower to rebuild for the reads of a challenge than to read, checkable by the verifier)
      instead of "the prover receives filler bytes, never the filler keys", which is now the example.
    - **Gates** (section 6.3): a gate is a point in the running step's announced work, before which the work is
      complete and after which none has started; the gate id's encoding, the gate kernel and its placement are now
      examples. Section 8.3's row for slots an announced step changes now names resets, restores and received slots
      and refers to the gate, instead of "below the gate's layer count".
    - **Resets** (sections 3.2, 5): the reset slots are announced before the step changes memory; "in the forward's
      stream before the forward" is now the example.
    Also: the witness's schedule is any schedule unpredictable to the prover and independent of what it receives (the
    Poisson process is the example); how slow replies are judged is an open item instead of the parameter
    `reply_timeout_ns`; integrating the protocol into an engine is no longer out of scope (the live demo is an
    example of it).

Unchanged throughout: records and their header, the ledger, the chain value's other fields, the announcement's slot
list, the challenge kernels.

## 14. Open items

Left for later, with a stand-in where an implementation needs one:

- **How slow replies are judged:** a deadline, or a test over many replies, and its value. Not prescribed for now
  (decided 2026-12-16); response times are reported. P3 (deadlines across boards) is parked.
- **Shared prefixes checked once.** Common system prompts exempt from the age limit and verified once, so that a
  prefix kept alive by hits does not make the replay reach back to its first writer. Not specified. Until then, a
  shared prefix kept alive by hits makes the replay reach back to its first writer.
- **Disaggregated serving** (a stated extension): a decode unit's received KV would be committed like a restore from
  another unit's write (request, position, that unit's record), and its provenance is the prefill unit's committed
  inference. Not specified; the tracing runs of emulated units give the age limits; the live demo commits received KV
  as rows with a zero output digest (section 5).
- **Filler generated on the GPU** from a seed instead of a copy (section 3.2): candidates measured in `reset_lab/`, not
  adopted.
- **Pausing inside a layer** on a real engine (section 6.3): pieces of GEMMs and attention, or interruptible kernels;
  microbenchmarks in progress.
- **The cost of resetting stale tails** (the per-slot rule of section 3.2) is not yet computed; the computed costs of
  section 20 of `tables.py` reset whole unheld blocks.
- **The cost of the replay** on the real model: estimated from the traces (the tokens of the replay set per
  challenge, over the prefill unit's measured rate; `tables.py` section 22), and measured on sampled challenges in the
  live demo's audit; the rest of the verifier's work is measured in the emulation (section 21). Replaying several
  challenges of one stretch together, which shares their replay, is not specified.
- **A zero-knowledge proof of a challenge** that checks a sample of whole chains: the sample size for a given
  soundness. Not built (out of scope).
- A challenge kind with a 128-bit lane state. Section 4.1 of the research document asks for it where a digest is
  accepted on its own; here the whole challenge is rerun against commitments. Needs a kernel change and a timing.
- Pruning of the witness's log, and the receipt: the verifier applies the rules of section 8.1 over the replayed
  stretch, and the earlier lines of the log are bound only by the receipt, which must come from the witness.
- Recording where a real engine's activations lie (section 3.1), and the contention between protocol work and
  inference. vLLM's mixed and prefill steps of up to 512 tokens allocate about one attention output per layer outside
  the graph pool, which buffer is not identified (`scripts/vllm_trace_v1_tables.py`, section 3c).
- KV moved off the GPU while replies stay on time (P1): parked (decided 2026-12-15). Challenging an NVLink domain as a
  whole.

Closed on 2026-12-15 (night): exact labels (from the committed events); the growth of commit-update openings, and
rebuilding drawn reads at proving time (both gone with the replay); a bulk challenge opened by sampling (the whole
challenge is rerun; any sample is drawn offline); `draw_timeout_ns` (no draw). Same-step prefix sharing, a hit on a
block filled in the same step, occurs in the tracing runs of emulated units, and the replay accepts it (`tables.py`
section 20).

## 15. Parameters of the examples

| Parameter | Value in the examples | Meaning |
|---|---|---|
| `lanes`, `rounds`, `C`, `G` | 4,224, 600, 1, 16 | lane chain geometry |
| `kind` | `lane128` | or `kb` |
| `kv_age` | prefill unit 0, decode unit 256 | steps a KV slot may stay inactive (section 3.2) |
| `ws_age` | 0 | steps a workspace byte may keep a writer's activations (section 3.2) |
| `rate` | 1 per second | mean challenge rate |
| `reply_timeout_ns` | none set (reply times reported) | a reply deadline; the witness closes an unanswered challenge |
| commit grouping (`--batch`) | off (1 step per commit) | decode steps per commit; 8 in the rows before 2026-12-15 |
| `m` | earlier rows: 128 | drawn elements per challenge (no draw since 2026-12-15, night) |
| `draw_timeout_ns` | none (earlier rows: unset) | prover resumed without a draw (policy hold) |

## 16. Status and rows

The revision of 2026-12-15 (night) is implemented in the emulation with stand-ins for the model, on the traces of
emulated busy units (`scripts/run_replay.py` with `src/agelimit.py` and `src/verify_replay.py`; rows
`results/replay_v1`), and in the live demo (`live/`, rows `results/live`). The full runs
`results/harness/v1trace_setup_board_{a,b}`, the stall runs `results/challenge_stall/v1trace_setup_r6_1hz_board_{a,b}`,
`results/tests/2026-12-15/` and `results/coverage_check/2026-12-15` record the code before that revision; the previous
full runs `results/harness/v1trace_board_{a,b}`, stall runs `results/challenge_stall/v1trace_r6_1hz_board_{a,b}` and
`results/coverage_check/coverage_check.json` were measured with the amended code of section 13 before the verifier
fixes of 2026-12-15; the other rows in `results/`, `baseline/` and `anomalies/` predate the amendments. `tables.py`
section 0 compares every row's recorded code with the shipped code.

**How costs are measured in the emulation (decided 2026-12-14).** Each protocol piece is measured on its own, as an
absolute cost on the same GPU (for example the GPU time of one commitment over n tokens, one challenge response, one
pause gate), on the steps of a trace recorded from vLLM. The baseline is vLLM serving the same workloads undisturbed,
in its default configuration. Overhead is then an estimate: the pieces' cost over the baseline's time, under the
stated assumption that they run in line with inference. The live demo measures serving time with the protocol against
stock vLLM on the same work (`live/README.md`).
