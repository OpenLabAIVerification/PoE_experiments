# Serving accounting protocol: specification (v1 draft)

Status: draft of 2026-12-14, status updated 2026-12-15. **Revision of 2026-12-15 (night):** the challenge has no
draw; the offline statement is checked by replaying the committed inference that explains the memory at the
challenge, and the whole challenge is rerun over the rebuilt image; inactive content has an age limit per unit; each
step's commit carries its scheduler events (amendments 11–17, section 13). Implemented the same night with stand-ins
for the model, on the traces of emulated busy units (`scripts/run_replay.py` with `src/agelimit.py` and
`src/verify_replay.py`; rows `results/replay_v1`); the README's "Differences from the measured code" lists what that
code does not do. The harness rows listed next record the code before the revision. This document is the contract between the protocol code in
`src/`, the engines that run it, and the tests. `REQUIREMENTS.md` maps every requirement to a test or a measurement
and gives each row's status. The full runs `results/harness/v1trace_setup_board_{a,b}`, the stall runs
`results/challenge_stall/v1trace_setup_r6_1hz_board_{a,b}`, `results/tests/2026-12-15/` and
`results/coverage_check/2026-12-15` record the shipped code;
the previous full runs `results/harness/v1trace_board_{a,b}`, stall runs
`results/challenge_stall/v1trace_r6_1hz_board_{a,b}` and `results/coverage_check/coverage_check.json` were measured with the amended code
of section 13 before the verifier fixes of 2026-12-15; the other rows in `results/`, `baseline/` and `anomalies/`
predate the amendments (`tables.py`
section 0 compares every row's recorded code with the shipped code). Where the code does not yet do what this
document says, the README lists it under "Differences from the measured code".

## 1. Purpose and scope

A prover serves one model replica on one GPU. A witness next to it receives 32-byte commitments and sends timed
memory challenges. An offline verifier later checks, in zero knowledge, that the GPU's memory held what the prover
committed. The target is section 4.3 of the research document ("Attribution of dynamic & ephemeral data") under the
seven requirements R1–R7 of `REQUIREMENTS.md`.

The protocol is the one this folder already implements. This document restates it, and specifies only what has to
change so that it runs beside a real serving engine with a witness in a separate process (section 13).

In scope: what is committed, what is challenged, what the timed exchange looks like, and the statement the offline
proof must establish. The statement is checked in the clear here (`src/verify.py`), by a replay of the committed
inference that stands in for the inference proofs (section 8.2); no proof system is built.

Out of scope: compression of weights, KV or activations (every byte count here assumes the declared representation
is not compressible); the proof system; **retroactive verification of inference** (the randomly sampled
zero-knowledge proofs that a committed record is what the model computes); calibration of the reply deadline (a
stand-in value, section 15);
challenging an NVLink domain as a whole; disaggregated serving (prefill and decode on different GPUs: a stated
extension, section 14); **integration of the protocol into an inference engine** (a vLLM plugin:
announcing, gating and committing inside vLLM's step, and making that efficient). This study covers the process that
generates the evidence which makes that verification possible (section 8.4).

**How costs are measured (decided 2026-12-14).** Each protocol piece is measured on its own, as an absolute cost on
the same GPU (for example the GPU time of one commitment over n tokens, one challenge response, one pause gate), on the
steps of a trace recorded from vLLM. The baseline is vLLM serving the same workloads undisturbed, in its default
configuration. Overhead is then an estimate: the pieces' cost over the baseline's time, under the stated assumption
that they run in line with inference. The cost of contention between protocol work and inference on a real engine is
not measured (section 14).

## 2. Sources and how the code is reused

Existing code is reused, not rewritten.

- **This folder is the emulation study** of branch `claude/serving-accounting-protocol` at commit `fcf868b` (called
  **the source** below), with its history. Its protocol code (`src/`), harness and tests (`scripts/`) are amended in
  place, as section 13 lists. Where this document is silent, the behaviour of the files in `src/` is the definition.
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
- New code is written only where neither branch has anything: the rules over a separate witness's log (section 8.1)
  and the glue between the two.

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
| Weights | `w` | Challenged. Opened against per-tensor digests under the weights root. |
| KV, active | `kv` | Challenged. The slot's record under the chained ledger root; label *active* (section 8.5). |
| KV, inactive | `kv` | Challenged. The same; label *inactive*. Only within the age limit after its release (section 3.2); then filler. |
| KV, headroom | `kv` | Challenged. Verifier filler (ledger entry zero): never written, or reset by the age limit. |
| Pad | `pad` | Challenged. Verifier filler. |
| Prover's own buffers | `led`, `hid` | Challenged. Ledger pages, output-digest array. |
| Checkpoint buffer | none | Not challenged: the challenge's own working memory, overwritten by every challenge. Declared in the remainder (section 9). |
| Activation workspace | `act` | Accounted on every engine; challenged where the engine can attribute its bytes (section 3.1); stale bytes reset by the age limit (section 3.2). |
| Remainder | none | Not challenged. Bounded by the account check (section 9). |

**Layout.** The challenged space is a list of regions in whole 2 MiB pages, in the order weights (by tensor name),
`kv`, `led`, `hid`, `pad`, `act`. The page count is a multiple of the slice count G. A page table maps each
logical page to a device address. The layout is fixed at setup (kinds, sizes, order; no addresses). The prover holds
it and commits to it (section 4); nothing about it reaches the witness but the commitment.

Until 2026-12-15 the previous challenge's checkpoints were a challenged region `ckp`, in a second buffer: each
challenge read the checkpoints of the one before. That kept one challenge's output in memory and in every later
explanation of it; the rows of that time record it.
A weight tensor under one page, and the tail past a tensor's last whole page, get no region: they are bound by the
tensor's digest and the weights root only, and their bytes count in the remainder (Qwen3-32B in vLLM: 257 tensors
under one page, 1,353,728 B, and 2 tails, 3,670,016 B; `scripts/vllm_trace_v1_tables.py`, section 7).

### 3.1 The activation workspace

The workspace is accounted on every engine, in one of two ways.

- **Declared by inference.** The committed steps fix how many tokens each forward pass processed, and the model's
  architecture fixes the activations that needs. Under the one assumption of section 1, that activations are not
  compressible, a workspace of that size was occupied by the forward. It counts as accounted memory. This is the
  minimum on any engine, and it is what section 4.3 allows ("accounted for without direct challenge").
- **Challenged as it is.** Where the engine can say which forward last wrote each part of the workspace, the
  workspace is a challenged region: live and stale activations, each byte attributed to the forward that last wrote
  it through the chained last-writer map and recomputed by replay (stale bytes only within `ws_age`, section 3.2). This is the source's design and stays the target. It also covers
  the time between steps and the part of the workspace a small step does not use.

The emulation engine does both today. On real vLLM, the tracing run (section 7) records each step's token and request
counts, which give the first; the part of the workspace a given step does not use is reported as such. The
second needs the protocol inside vLLM, which is out of scope (section 1). For reference, in vLLM's default mode
(FULL_AND_PIECEWISE): decode steps replay full CUDA graphs whose activations stay in the graph pool; mixed and prefill
steps of up to 512 tokens run captured graph pieces from the same pool, with attention and some buffers outside it;
larger steps run without graphs and allocate from PyTorch's general pool (measured, `results/vllm_trace_v1`). The two
ways to a fixed region are to run every step as a full CUDA graph, or to give the forward pass its own memory pool.

The credit "declared by inference" is the activation that the step's token count and the architecture require,
computed, not measured (`src/vllm_obs/coverage.py`, `declared_activation`): the largest set of tensors a forward must
hold at once, which for Qwen3-32B is the MLP of a decoder layer or, for steps with few tokens, the logits of the
sampled rows. The tracing run records each step's sampled rows for it. The allocations vLLM makes outside its graph pool are
no measure of it: the layers' activations of graph-replayed steps stay in the graph pool, unseen, while the logits
are computed outside the graph. The measured footprint is never below the declared credit, in every step of both
tracing runs (`scripts/vllm_trace_v1_tables.py`, section 3c).

### 3.2 The age limit (new, 2026-12-15, night; implemented with stand-ins)

Inactive content is reset to verifier filler once it has been inactive for a fixed number of engine steps. Then what
memory holds at any time is explained by a bounded stretch of committed inference, and the replay of section 8.2
needs no older history (except shared prefixes, below).

- **KV, per slot.** A slot is *held* while a request's block table maps its block and the slot lies within that
  request's positions, written by the request or reached through a prefix-cache hit. Otherwise its content is
  *inactive*, from the step whose events released its last holder. A block that is bound again keeps the age of the
  slots its new holder has not written yet (its stale tail), also when the release and the new bind fall in the same
  step. A slot inactive for more than `kv_age` steps holds filler: the prover resets it at the step boundary before the
  step in which it would exceed the limit, before that step's forward, sets its ledger entry to zero, and lists it in
  that step's announcement (section 5). With `kv_age` = 0 every slot is reset at the boundary after its release.
- **Workspace.** Bytes whose last writer in the last-writer map (section 5) is more than `ws_age` steps old hold
  filler. The prover resets them at the commit and the map drops them. No list is needed: the map's update rule says
  which bytes expire.
- **Values per unit**, in the public record (section 4): a prefill unit `kv_age` 0, a decode unit `kv_age` 256, both
  `ws_age` 0; a colocated engine states its own. They come from tracing runs of emulated busy units (README; `tables.py`
  section 20). On a busy prefill unit vLLM reuses every freed block within about 10 steps, and below that a reset costs
  about the KV write rate at any limit, so 0 costs little more than a few steps. On a busy decode unit, 256 resets
  little and loses no prefix-cache hit.
- **The filler for resets** is the verifier's. Stand-in: the prover keeps a host copy of the filler it received at
  setup and copies the needed part in (over PCIe). Generating filler on the GPU from a verifier seed would need a filler
  that is cheap to make in bulk but slow to make at an arbitrary position, as in proofs of space; not specified.
- **Prefix-cache hits on reset content** are served from host memory, the block copied out before the reset and
  copied back as a committed restore (section 5), or recomputed. Stand-in: the emulation regenerates the restored KV
  on the GPU from its keyed stand-in rows instead of copying it from host; the copy is not timed. Shared prefixes (common system prompts) are meant to
  be exempt from the limit and checked once; not specified (section 14). Until then, a shared prefix kept alive by
  hits makes the replay reach back to its first writer.

## 4. Setup

As in the source:
1. Keyed BLAKE3 digests of the weight tensors and a root over them.
2. The verifier's filler in the whole KV pool, the pad, the workspace and the unused parts of the prover's own buffers.
   The prover receives filler bytes, never the filler keys.
3. The layout.
4. A commitment to the prover's keys.
5. Everything the prover will touch is allocated before the pad is sized. Nothing is allocated afterwards.

New (2026-12-15): **the prover holds its public record and commits to it.** The record is the layout and sizes, the
weights root, the key commitment, the engine's dispatch settings, where the verifier's filler lies with a digest of
the filler bytes the prover holds (keyed BLAKE3 of each 16 MiB segment, a root over the segments' digests), and the
software profile it declares for the account check. New (2026-12-15, night): the record also holds the unit's role
(colocated, prefill or decode) and its age limits `kv_age` and `ws_age` (section 3.2). At the end of setup, before any
step, the prover sends

```
C_L = SHA-256("accounting-layout/1\n" ‖ salt ‖ canonical JSON of the record)
```

with R_0 in its genesis message. The salt (32 bytes from the prover's secret) makes the commitment hiding: a layout
has little entropy. The witness logs C_L as opaque bytes; it keeps no layout and checks only the length. Offline, the
statement is about the record behind the logged C_L: its form (regions in order and in whole pages, a KV region of the
pool's size, the filler where the layout puts it), the account check (section 9), and the filler digests against the
verifier's own filler keys. Holding the record and committing it, rather than publishing it, keeps the option of
proving these properties in zero knowledge without revealing the layout. In the emulation the evidence file opens it
(the record and the salt) and the verifier checks the properties in the clear, a stand-in for those proofs.

**Engine settings.** A step's kernels follow from the number of tokens it wrote, n, which every commit carries
(section 5), and the engine's fixed dispatch settings: the emulation pads a step to a multiple of 16 rows, as vLLM pads
batches to its CUDA-graph sizes, and cuts its gate GEMM into a number of pieces that depends on n. With both in the
committed record, a replay of one step needs neither the batch's other requests nor the steps around it.

## 5. Online commitments

As in the source. For every engine step, with no pause:

1. **Before the forward pass**, the step's slot list goes to the witness as one 32-byte commitment S_{t,j}. New
   (2026-12-15, night): S_{t,j} also covers the slots the step resets to filler under the age limit (section 3.2) and
   the slots it restores from host memory. Resets and restores are done in the forward's stream before the forward.
2. **After the forward pass**, one GPU kernel computes each written token's record (KV digest over all layers read in
   place, output-row digest, header of request, position, token and slot) and writes it into the ledger; a second
   kernel computes the ledger root Λ_t; the host updates the workspace's last-writer map (hash W_t) and sends the
   chain value R_t = H(R_{t−1} ‖ t ‖ n ‖ D_t ‖ Λ_t ‖ W_t). New (2026-12-15, night):
   - The ledger update first sets the reset slots' entries to zero, then writes the step's records.
   - A restored slot gets a record like a written one: its header names the slot it now occupies, its KV digest is
     that of the restored bytes, and its output digest is the original write's (the output row is gone, so the prover
     keeps the 32-byte output digest with the block's host copy). The step lists the slot with the write it restores
     (request, position): the verifier checks that its KV digest equals that write's. With vLLM's own prefix cache a
     hit lands in the slot the block left (vLLM reports no hit on a block it gave to another request), so the record
     that comes back is the old one unchanged, as in the emulation. A host-memory cache tier that loads a block into
     another slot needs the new header.
   - The map's update drops writers older than `ws_age` (section 3.2).
   - Prompt KV that arrives from outside (a decode unit's transfer from a prefill unit) is committed in the step that
     first holds it, as the step's first rows: records like written ones, with the digest of a zero output row, and
     the injected blocks listed in E_t. Their provenance is outside this unit (section 14, disaggregated serving).
   - The chain value also binds the step's **scheduler events**, E_t: a hash of its releases (requests whose blocks
     the scheduler freed: finished or preempted), its binds (request, logical block, physical block, prefix-cache
     hit or not), its restores and its injected blocks. The block tables they give are what the replay needs to recompute attention and
     what the verifier needs to know which slots are held:
     R_t = H(R_{t−1} ‖ t ‖ n ‖ D_t ‖ Λ_t ‖ W_t ‖ E_t).
3. **One commit per step** (default since 2026-12-15). The source's "batching" commits several decode steps at a
   time (j = 0 … k−1 under one commit t); this is not the inference batch, which is all the sequences of one step.
   It remains an option (harness `--batch k`, the earlier rows). One commit per step keeps every local check within
   one forward pass: a challenge's state and each commit update are relative to the last commit.

Both messages are one-way. Nothing waits for the witness.

## 6. The challenge

### 6.1 The witness

The witness holds a secret key and a monotonic clock. Its whole online behaviour:

- **Log.** Every message from the prover is appended with its arrival time. The witness checks length and message type
  only. It does not check indices, order or content; the verifier does that offline (section 8.1).
- **Schedule.** Challenge times come from a Poisson process (exponential gaps, mean `1/rate`, default 1 s) drawn from
  the operating system's random source. The schedule does not depend on anything received (R7).
- **One challenge open at a time.** An arrival while a challenge is open is queued and issued when that one closes. A
  challenge with no reply within `reply_timeout_ns` is closed and logged as missed. `reply_timeout_ns` is the reply
  deadline (section 15).
- **Nonce.** 32 bytes the prover cannot predict. Reference derivation: keyed BLAKE2b of the challenge id under the
  witness's key, as in the source. A deployment may use fresh random bytes.
- **No draw** (changed 2026-12-15, night). After logging a reply the witness sends nothing (section 6.4).

### 6.2 Messages

| Direction | Message | Content | Timed |
|---|---|---|---|
| prover → witness | genesis | R_0, C_L (32 bytes each), once, at the end of setup | no |
| prover → witness | announcement | t, j, S_{t,j} (32 bytes) | no |
| prover → witness | commit | t, R_t (32 bytes) | no |
| witness → prover | **nonce** | challenge id, nonce (32 bytes), kind | start of the clock |
| prover → witness | **reply** | challenge id, 64 bytes: t, gate, kind, response root | end of the clock |

The timed exchange is exactly nonce then reply (R6), and nothing follows it. Until 2026-12-15 a draw message (nonce2)
followed the reply; the earlier rows record it.

The prover's messages travel one way over one ordered channel, so the witness logs them in the order they were
sent. Nothing is acknowledged.

### 6.3 Answering

The prover answers for the state it is in when the nonce reaches it. Any state that is attributable to committed
inference is a valid one; it need not be the state the witness had on record when it sent the nonce.

**No step announced since the prover's last commit.** The reply states t, the number of commits the prover has sent,
and no gate.

**One or more steps announced since then.** All of them but the last have finished their forward and wait for their
commit (with commit grouping); the last may be running. The running forward parks at its next **gate**, a tiny kernel placed in
the forward's stream. The reply states t and the gate id:

```
gate = 1000 · (number of layers whose KV rows the running step has written) + (position inside the layer, < 1000)
gate = -1 : that forward has finished too
```

Slots of the finished steps hold their new content. Slots of the running step hold new content below the gate's layer
count and the content at t above it. The prover sends the commit of those steps after the reply.

Every address and fold key of the challenge depends on the **effective nonce**: the witness's nonce when no gate is
stated, else `nonce ‖ "|parked-at-gate|" ‖ le64(gate)`. The gate is therefore fixed before any byte is read.

**The chain.** As in the source: the challenge reads the whole layout as lane chains through the page table, with
addresses from a keyed fold of the data just read and a checkpoint after every C rounds. Kinds `lane128` and `kb`.
The response root is the keyed BLAKE3 root over all checkpoints.

### 6.4 After the reply (changed 2026-12-15, night)

The prover resumes at once: a challenge creates its asymmetry in the time from nonce to reply, and anything after the
reply only adds serving time. Nothing else happens online. There is no draw and no opening, and the prover keeps
nothing from the checkpoint buffer, which the next challenge overwrites. Everything the offline statement needs follows
from commitments and kept metadata (section 10): the image the challenge read is rebuilt by replay, and the
challenge is rerun over it (section 8.2).

**Sampling is offline.** The plaintext verifier reruns the whole challenge. A proof that checks only part of a challenge
(a zero-knowledge proof, later) checks a sample that the verifier draws with its own randomness when the challenge is
proven, never one derived from the reply. A sample derived from the reply would let a prover try many replies before
sending one, changing a value it made up and recomputing one hash path each time, until the sample avoids what it
lacks. The elements of such a sample are whole lanes, from the lane's start to its last checkpoint: a wrong read shows
only in the element that reads it, since every later round of that lane checks out on its own. An honest prover rebuilds
any checkpoint by replay and a rerun of the challenge, and keeps none.

**Which challenges are proven:** a random sample, drawn by the verifier after the fact. A chosen challenge that cannot
be proven counts as failed.

Until 2026-12-15 the witness sent a draw (nonce2, from its key and the reply) right after logging the reply, and the
prover opened the m drawn elements, built after the step from snapshots and replays (policy reply) or from memory kept
as the challenge read it (policy hold, with `draw_timeout_ns`). The earlier rows record both.

### 6.5 The witness's log

One JSON object per line, ASCII, keys sorted, no spaces, bytes as lowercase hex. Times are nanoseconds on the
witness's monotonic clock since it started.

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
| `close` | `entries`, `sha256` | last line; SHA-256 over every earlier line |

The `close` line's hash is the **receipt**. The verifier obtains it from the witness, not from the prover.

## 7. The engine interface

An engine owns the model, the scheduler and the forward pass. The protocol code owns the ledger, the records, the
chain, the challenge and the evidence. The seam is what `src/prover.py` already asks of its stand-in forward:

```
Engine provides at setup
    regions              ordered list of (kind, index, pages, device address)
    geometry             layers L, slot_bytes, nslots, block size 16, output row bytes

Engine calls into the prover, in this order, for every step
    announce(slots, resets, restores)        before the forward; resets and restores in the forward's stream; S_{t,j}
    gate(gate_id)                            at every gate, in the forward's stream; parks if a challenge is pending
    commit(req, pos, tok, slots, out_rows, events)   after the forward; records, ledger, map, E_t, R_t

Engine provides to the verifier's side (the stand-in for the inference proofs, emulation engine only)
    replay(step, rows)            the KV rows and output rows of those rows of that committed step
    act_oracle(forward, n, stop)  the workspace bytes of that forward
```

**What the replay requires (decided 2026-12-15, night).** Kernels whose results do not depend on warp scheduling: no
races, such as atomic additions in an order the scheduler picks. Everything else that changes the bits is recorded
or reproduced, whichever is cheaper. The step's token count n and the engine's dispatch settings (both committed)
reproduce the kernel choice and the padding. Where activations lie is recorded: the last-writer map. A request's
context comes from its block table, which the committed events give.

One engine implements it: the **emulation**, the source's GPU harness (`src/prover.py`, `scripts/run_harness.py`). It
replays a schedule recorded from vLLM with stand-in KV and a stand-in forward, and is used for the protocol tests at
small and full size, the cheating provers, and the absolute costs of section 1.

vLLM is **observed, not modified**, in a separate tracing run whose timing is not used:
- The second source's recorder logs, per step, what the scheduler released, bound (fresh or prefix-cache hit) and
  wrote, which requests finished, were preempted or resumed. That gives the trace the emulation replays, the exact
  labels and the coverage of section 11.
- The source's record kernel runs on vLLM's real KV after each step. vLLM's KV pool has the geometry the kernel
  already assumes (one allocation, layer-major, 4,096 contiguous bytes per layer and slot), so it runs unchanged. That
  gives the records and the storage of section 10 on real data.
- The second source's tensor enumeration and memory meter give the classes of section 3 on real vLLM, at each startup
  stage and over serving. vLLM's own memory grows after startup.
- The recorder needs vLLM's V1 model runner and synchronous scheduling, which differ from vLLM's defaults. A survey of
  bare vLLM measured the difference (`results/vllm_config`, two boards; `tables.py` section 13): this configuration
  took 1.007–1.037 times the default's time per workload and 1.016–1.017 times in total; its step counts are in the
  same section. The baseline of section 1 is the default configuration.

**Tests.** The source's test scripts stay the tests: `scripts/witness_test.py` (CPU), `attribution_test.py`,
`meta_test.py`, `chal_test.py`, `chal_kb_test.py`, `gate_test.py` and the cheating provers of `run_harness.py` (GPU,
small image). The attribution test's section 1g checks G1 (sampled reads of KV filler, the pad and workspace filler
get no credit); its sections 6–9 check several announced steps in flight, a challenge at every gate, the boundary
case of section 8.1 and malformed evidence. On a CPU: `scripts/offline_test.py` runs `verify_offline.py` on the
small evidence file shipped in `results/offline_evidence/` (accepted with its receipt; tampered and malformed copies
rejected); `scripts/replay_test.py` tests the replay of the scheduler's events (G1 included);
`scripts/coverage_check.py` compares the verifier's sampled labels with the scheduler's (section 11). These tests check the code
before the revision of 2026-12-15 (night); they change with it (no draw, the replay, resets).

## 8. The offline statement

As in the source (`src/verify.py`), with the changes marked new. Anything malformed or missing is a rejection, never
an exception (new). New: the public record behind the C_L of the genesis line, with the properties of section 4 (its
form, the account check, the filler digests against the verifier's own filler keys). Changed 2026-12-15 (night): the
statement is checked by replay (section 8.2), with no sample and no openings.

The statement has two kinds of check. **Local:** each committed state follows from the one before (the commit
updates). **Global:** the memory image the challenge read holds only valid data, that is, data that committed
inference explains, and the reply is what that image gives.

### 8.1 The witness's log is well-formed and the reply fits it (new)

The source's witness enforced these rules online. Here the witness only logs, and the verifier applies them to the
log:

- Commits are logged for t = 1, 2, … in order. Each commit t is preceded by its announcements (t, 0), (t, 1), … in
  order, all logged after commit t−1.
- For the challenge: T = the commits logged before the reply; the announced steps are the announcements for commit
  T+1 logged before the reply.
- The reply states t = T. If no step was announced: no gate. Otherwise: a gate id, or −1.
- The response time is the reply's arrival time minus the nonce's send time, both on the witness's clock. It must
  not exceed `reply_timeout_ns`.

The state is read at the reply, not at the nonce. The source required the steps in flight to be announced before
the nonce; with a witness in another process a message can cross the nonce on the wire, and the prover cannot know
which side of it the witness logged. Reading the log at the reply needs no acknowledgement and no extra field.

What this gives up, and what covers it: a prover may now announce a step, or commit, after it has seen the nonce and
before it replies. It could declare slots that hold other data as "being written" and later commit records over
whatever is there. The memory checks of this section accept that: the records match memory and the chain. They are
not what inference on the committed trail produces, and that is for the sampled inference proofs to find (section
8.4). The same holds without this rule for a prover that commits records over other data in an ordinary step; real
KV for those slots would take a forward pass, which is longer than the reply deadline.

### 8.2 The replay (changed 2026-12-15, night)

Until 2026-12-15 the verifier checked the witness's draw of m elements, each read opened against commitments, and
every commit update since the previous challenge through openings (the commit-update openings). Both go. The
verifier replays the committed inference that explains the memory at the challenge instead, and checks the local and
the global statement with it. For a challenge with T commits logged before the reply, and the announced steps of
commit T+1 (section 8.1):

1. **The replay set.** From the committed events E_u the verifier rebuilds every request's block table. The replay
   set is: the requests that hold a slot at the reply (at T, or in a step in flight up to its gate); those whose
   released slots are still within `kv_age` steps of their release; and, recursively, the requests that wrote the
   blocks these reached through prefix-cache hits. Each is replayed from its first step. The age limit bounds the
   second group; the first is bounded by the requests' own lifetimes; shared prefixes kept alive by hits are bounded
   only once they are exempt (section 3.2).
2. **Records.** For every step u from the replay set's first step to T (and T+1 up to the gate), the verifier
   recomputes the KV rows and output rows of the replay set's tokens in that step: from the committed tokens, the
   step's n and dispatch settings, and the context KV the block tables give (section 7). From them it computes their
   records, the headers coming from the kept metadata. D_u must be the digest of the step's records in row order. The
   other rows' records are the prover's kept records (section 10), 32 bytes each, not recomputed: their KV is not in
   memory at the challenge.
3. **Local checks.** The verifier starts from the ledger and the last-writer map at the first replayed step,
   rebuilt from the kept records and metadata and checked against the logged Λ and W of that step. It applies each
   step's resets, restores, records, events and map update, and checks S_{u,j}, Λ_u, W_u, E_u and R_u against the log.
4. **Global checks.** At T every ledger entry is zero, or it is the latest record written into its slot, and a
   request holds that slot or released it no more than `kv_age` steps before. Every reset was announced in the step the age limit
   requires, and no reset hits a held slot. Every restore's KV digest equals the write it restores. The workspace map
   names no writer older than `ws_age`.
5. **The image.** From these the verifier rebuilds the image the challenge read, byte by byte (section 8.3).
6. **The challenge.** The verifier reruns the challenge over that image with the effective nonce (section 6.3),
   computes the response root over all checkpoints, and compares it with the reply's.

The replay of the replay set is the inference work that proving the memory at the challenge needs anyway. With
`kv_age` and `ws_age` small, it is little more than the KV that is live at the challenge. The rest is hashing (records,
roots, the chain) and one rerun of the challenge. The local checks come with the replay.

### 8.3 The image, byte by byte

The source's table of what each drawn read must be, now the definition of the rebuilt image (changed 2026-12-15,
night: every byte, not the drawn reads):

| Byte lies in | It is |
|---|---|
| A weight tensor | The tensor's bytes, whose digests are under the weights root (checked once, at setup). |
| A KV slot, ledger entry zero | Verifier filler. |
| A KV slot with a record | The KV that the replay computes for the record's request and position; the record is the slot's ledger entry under Λ_T and its header names this slot. |
| A slot an announced step is writing | Exactly one version: the new record (from commit T+1) for a finished step and below the gate's layer count for the running step, the content at T otherwise. |
| The pad | Verifier filler. |
| The ledger and digest-array pages | The ledger at T and the output digests of its records; filler in the unused tails. |
| The workspace | The bytes of the forward the map names (replayed, or from `act_oracle` in the emulation), or filler. |

New: the source's verifier refuses a challenge with more than one announced step in flight. That refusal goes; the
table's fourth row covers the case.

### 8.4 What the evidence gives the inference proofs (check 2 of section 4.3)

Proving that committed KV is what the model computes, in zero knowledge, is retroactive verification and is not
built here. The replay of section 8.2 does the same recomputation in the clear, as its stand-in (in the emulation,
over the stand-in forward). What this protocol must do is leave evidence that makes it possible for any record the
memory at a challenge holds:

- Every record names its request, position, token and slot, and binds the digest of all the slot's KV rows and the
  digest of the token's output row.
- Every record is fixed by a chain value the witness logged, and every ledger entry a challenge opens is such a
  record.
- So a verifier can ask, for the records in memory at a chosen challenge, for a proof that the model, on that
  request's committed tokens up to that position, produces exactly that KV digest. A record over other data fails
  that proof. A prover hiding data in KV slots has to keep such records in the ledger, and every proven challenge
  covers all of them.

Two facts about vLLM matter to whoever builds those proofs. It is not batch-invariant by default, so the bits of a
KV row can depend on the step's batch: the step's n and the dispatch settings are committed for that reason, and what
else matters is recorded (section 7). And a preempted request recomputes its positions into other slots, so request
and position alone do not name one write; the slot does. The second source replayed a whole
recording on a second GPU with every KV row and reply matching bit for bit (eager mode, steps repeated exactly;
`second_source/dynamic_hbm/q32/REPORT.md`, section 8, and its `results/*/replay.json` rows); that result is the
reason to expect the recomputation is possible. Its replies are those of its own challenge, not this protocol's.

### 8.5 Labels

Changed 2026-12-15 (night): the labels are exact, from the block tables of the committed events. *Active*: a request
holds the slot (section 3.2), or an announced step is writing it. *Inactive*: a record whose slot no request holds,
within `kv_age` of its release. *Headroom*: the ledger entry is zero.

Until then the verifier labelled drawn reads by a coarse rule (*active*: the record's request wrote in the last
commit), under which a finished request could count as active and a cached prefix read by a running request as
inactive; the earlier rows use it.

## 9. The account check

As in the source (`account.py`): the verifier knows the GPU's total memory and the challenged bytes (pages × 2 MiB)
and rejects when the remainder exceeds the expected remainder of the prover's declared software profile plus a
tolerance. A profile is measured per engine and software stack and published with it. New: the check runs on the
committed record alone (`account.check_public`): the profile it declares, and what the layout shows of that profile's
configuration (KV blocks, weights, C, the workspace region and its size, the meta regions).

The check bounds the remainder. It does not bound how much of the remainder a leaner implementation could reuse; the
README must state both numbers.

## 10. Storage

Every engine reports, in bytes, for the storage table of the README (R5):

Changed 2026-12-15 (night):

| Quantity | Kept by | Bound aimed for |
|---|---|---|
| Record headers and step boundaries | prover | 16 B per write and 4 B per step |
| Scheduler events (releases, binds, restores, injected blocks) and resets | prover | per step; measured with the records (README, `tables.py` section 21) |
| Workspace placements (the last-writer map's updates) | prover | per step; to be measured |
| Records | prover | 32 B per write: the preimages of D_u that the replay does not recompute |
| Host copy of the filler | prover | the filler it received; the source of resets (stand-in) |
| Evidence per challenge | none | the reply is in the witness's log; checkpoints are rebuilt by replay |
| Commit-update openings | none | the replay recomputes the updates |
| Witness log | witness | grows with steps (open item: a rolling head plus one snapshot per challenge) |

Retention (assumption of 2026-12-15): the metadata a replay needs (record headers, step boundaries, events, resets,
placements) and the commitments sent to the witness (its log) are kept indefinitely. Records are kept as long as a
challenge whose replay needs them may still be chosen; rebuilding them by replay would mean replaying every request
of those steps, not only the replay set. Until 2026-12-15 the prover also kept each challenge's drawn checkpoints and
the commit-update openings until the challenge was proven.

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
- **From the engine's scheduler accounting**: exact, private; the second source's coverage code, reused. It gives the
  active and inactive split over time.
- **From the verifier's replay** (changed 2026-12-15, night): at each proven challenge, the exact share of each class
  in the rebuilt image, with the exact labels of section 8.5. Until then the verifier estimated the shares from its
  drawn reads, which are uniform over the layout within each slice. The two computations must agree on the totals.

Denominators: non-weight bytes of the CUDA-visible total and of the board total, both stated.

## 12. Normative definitions

Unchanged objects are defined by these functions in `src/`:

| Object | Source |
|---|---|
| Keyed BLAKE3 chunk values, parents, paths, roots | `b3k.py`: `chunk_cv_ref`, `parent_ref`, `subtree_cv`, `root_from_path`, `path_from_levels` |
| Filler bytes and tags | `b3k.py`: `fill_ref`, `TAG_*` |
| Records, header | `b3k.py`: `header`, `record_from_digests`, `record_ref`; the record kernel |
| Stand-in KV rows (emulation engine only) | `b3k.py`: `row_ref` |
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

## 13. Amendments to the source (made in place)

Forced by running the witness as a separate process with no acknowledgements:
1. **The witness validates nothing but framing.** The source's index rules move to the verifier and are restated over
   the log. Sections 6.1, 8.1.
2. **The witness is a separate process** with a Poisson schedule and a sealed log file, adapted from the second
   source. Sections 6.1, 6.5.
3. **The reply answers for the prover's current state, and the log is read at the reply.** Steps waiting for a grouped
   commit count as announced steps that have finished; the source's "commit after the nonce" case goes. Sections 6.3,
   8.1.

Forced by challenges arriving at any time:
4. **Several announced steps in flight are accepted** by the verifier (the source refuses more than one, and its
   harness commits pending steps before a step it is about to challenge). Sections 6.3, 8.3.
5. **The prover stays parked until the draw** or its timeout, and opens from memory as the challenge read it.
   Section 6.4. Superseded on 2026-12-15: the prover resumes at the reply (policy reply); hold is an option.

For robustness, and for an engine that cannot place its activations:
6. **Malformed evidence is a rejection.** Section 8.
7. **The workspace is accounted by inference** on an engine that cannot yet attribute its bytes. Section 3.1.

Made on 2026-12-15 (decisions of that day):
8. **The prover commits its public record** (layout, engine settings, filler map and digests, account profile) with
   R_0; the verifier checks the record behind the logged commitment. Section 4. This replaces the verifier's setup
   record (a hash of the public record and the filler keys the verifier kept), made the same day.
9. **One checkpoint buffer, not challenged**, instead of two with the previous checkpoints challenged. Section 3.
10. **One commit per step** by default; commit grouping is an option. Section 5.

Made on 2026-12-15 (night), implemented the same night with stand-ins (`scripts/run_replay.py`):
11. **No draw.** The exchange is nonce then reply and nothing else; the prover keeps nothing per challenge. Any
    sample is drawn offline by the verifier, of whole lanes; which challenges are proven is a random sample. The
    policy hold and `draw_timeout_ns` go. Sections 6.2, 6.4.
12. **Verification by replay.** The verifier replays the committed inference behind the memory at the challenge,
    checks every commit update in that stretch, and reruns the whole challenge over the rebuilt image. Drawn-element
    and commit-update openings go. Sections 8.2, 8.3.
13. **An age limit per slot** on inactive KV and on workspace bytes, with values per unit in the public record; resets
    listed in the announcement. Sections 3.2, 4, 5.
14. **Scheduler events in the chain value** (E_t: releases, binds, restores). Section 5.
15. **Restores** (prefix-cache hits served from host memory) committed like writes and checked against the write they
    restore. Section 5.
16. **What the replay requires:** kernels free of warp-scheduling races; everything else recorded or reproduced,
    whichever is cheaper. Section 7.
17. **Records kept** (32 B per write) as the preimages of D_u. Section 10.

Unchanged: records and their header, the ledger, the chain value's other fields, the announcement's slot list, the
challenge kernels.

## 14. Open items

Revised 2026-12-15 (night). Left for later, with a stand-in where the demo needs one:

- **Shared prefixes checked once.** Common system prompts exempt from the age limit and verified once, so that a
  prefix kept alive by hits does not make the replay reach back to its first writer. Not specified.
- **Disaggregated serving** (a stated extension): a decode unit's prompt KV arrives from a prefill unit. It would be
  committed like a restore from another unit's write (request, position, that unit's record), and its provenance is
  the prefill unit's committed inference. Not specified; the tracing runs of emulated units give the age limits.
- **Filler generated on the GPU** instead of the host copy (section 3.2). Stand-in: the host copy.
- **The cost of resetting stale tails** (the per-slot rule of section 3.2) is not yet computed; the computed costs of
  section 20 of `tables.py` reset whole unheld blocks.
- **The cost of the replay** on the real model is estimated from the traces (the tokens of the replay set per
  challenge, over the prefill unit's measured rate; `tables.py` section 22); the rest of the verifier's work is
  measured in the emulation (section 21). Replaying several challenges of one stretch together, which shares their
  replay, is not specified.
- **A zero-knowledge proof of a challenge** that checks a sample of whole lanes: the sample size for a given
  soundness. Not built (out of scope).
- **The reply deadline** (`reply_timeout_ns`). None is set in the emulation; reply times are reported (`tables.py`
  section 21). P3 (deadlines across boards) is parked.
- A challenge kind with a 128-bit lane state. Section 4.1 of the research document asks for it where a digest is
  accepted on its own; here the whole challenge is rerun against commitments. Needs a kernel change and a timing.
- Pruning of the witness's log, and the receipt: the verifier applies the rules of section 8.1 over the replayed
  stretch, and the earlier lines of the log are bound only by the receipt, which must come from the witness.
- The protocol inside a real engine (out of scope, section 1): pause gates inside vLLM's CUDA graphs, recording where
  its activations lie, and the contention between protocol work and inference. vLLM's mixed and prefill steps of up
  to 512 tokens allocate about one attention output per layer outside the graph pool, which buffer is not identified
  (`scripts/vllm_trace_v1_tables.py`, section 3c).
- KV moved off the GPU while replies stay on time (P1): parked (decided 2026-12-15). Challenging an NVLink domain as a
  whole.

Closed on 2026-12-15 (night): exact labels (from the committed events); the growth of commit-update openings, and
rebuilding drawn reads at proving time (both gone with the replay); a bulk challenge opened by sampling (the whole
challenge is rerun; any sample is drawn offline); `draw_timeout_ns` (no draw). Same-step prefix sharing, a hit on a
block filled in the same step, occurs in the tracing runs of emulated units, and the replay accepts it (`tables.py`
section 20).

## 15. Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `lanes`, `rounds`, `C`, `G` | 4,224, 600, 1, 16 | lane chain geometry |
| `kind` | `lane128` | or `kb` |
| `kv_age` | prefill unit 0, decode unit 256 | steps a KV slot may stay inactive (section 3.2) |
| `ws_age` | 0 | steps a workspace byte may keep a writer's activations (section 3.2) |
| `m` | earlier rows: 128 | drawn elements per challenge (no draw since 2026-12-15, night) |
| commit grouping (`--batch`) | off (1 step per commit) | decode steps per commit; 8 in the rows before 2026-12-15 |
| `rate` | 1 per second | mean challenge rate |
| `reply_timeout_ns` | none set (reply times reported) | the reply deadline; the witness closes an unanswered challenge |
| `draw_timeout_ns` | none (earlier rows: unset) | prover resumed without a draw (policy hold) |
