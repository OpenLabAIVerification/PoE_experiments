# Serving accounting protocol: specification (v1 draft)

Status: draft of 2026-12-14, status updated 2026-12-15. This document is the contract between the protocol code in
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
proof must establish. The statement is checked in the clear here (`src/verify.py`); no proof system is built.

Out of scope: compression of weights, KV or activations (every byte count here assumes the declared representation
is not compressible); the proof system; **retroactive verification of inference** (the randomly sampled
zero-knowledge proofs that a committed record is what the model computes); calibration of the reply deadline;
challenging an NVLink domain as a whole; **integration of the protocol into an inference engine** (a vLLM plugin:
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
  (called **the second source**): the per-step scheduler recorder (releases, binds, writes), the slot-state replay and
  the coverage accounting, the enumeration and layout checks of vLLM's tensors, the memory meter around startup, and
  the weight digests in vLLM's fused layout. Also reused: the separate witness process and its sealed log, the
  statistics, and the placement attack. Files are copied from that commit with their names and adapted.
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
- The **verifier** is offline and untrusted by the prover. It sees the public record and the witness's log. Keys,
  openings and every byte read are private inputs of the proof.

**Memory classes.** Every byte of the GPU belongs to exactly one class, and every class has a rule (R1).

| Class | Region kind | Answer |
|---|---|---|
| Weights | `w` | Challenged. Opened against per-tensor digests under the weights root. |
| KV, active | `kv` | Challenged. The slot's record under the chained ledger root; label *active* (section 8.5). |
| KV, inactive | `kv` | Challenged. The same; label *inactive*. |
| KV, headroom | `kv` | Challenged. Verifier filler (ledger entry zero). |
| Pad | `pad` | Challenged. Verifier filler. |
| Prover's own buffers | `led`, `hid`, `ckp` | Challenged. Ledger pages, output-digest array, previous checkpoints. |
| Activation workspace | `act` | Accounted on every engine; challenged where the engine can attribute its bytes (section 3.1). |
| Remainder | none | Not challenged. Bounded by the account check (section 9). |

**Layout.** The challenged space is a list of regions in whole 2 MiB pages, in the order weights (by tensor name),
`kv`, `led`, `hid`, `ckp`, `pad`, `act`. The page count is a multiple of the slice count G. A page table maps each
logical page to a device address. The layout is fixed at setup and is public (kinds, sizes, order; no addresses).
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
  workspace is a challenged region: live and stale activations, each drawn read attributed to that forward through the
  chained last-writer map and recomputed by replay. This is the source's design and stays the target. It also covers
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

## 4. Setup

As in the source:
1. Keyed BLAKE3 digests of the weight tensors and a root over them.
2. The verifier's filler in the whole KV pool, the pad, the workspace and the unused parts of the prover's own buffers.
   The prover receives filler bytes, never the filler keys.
3. The layout.
4. A commitment to the prover's keys.
5. Everything the prover will touch is allocated before the pad is sized. Nothing is allocated afterwards.

## 5. Online commitments

As in the source. For every engine step, with no pause:

1. **Before the forward pass**, the step's slot list goes to the witness as one 32-byte commitment S_{t,j}.
2. **After the forward pass**, one GPU kernel computes each written token's record (KV digest over all layers read in
   place, output-row digest, header of request, position, token and slot) and writes it into the ledger; a second
   kernel computes the ledger root Λ_t; the host updates the workspace's last-writer map (hash W_t) and sends the
   chain value R_t = H(R_{t−1} ‖ t ‖ n ‖ D_t ‖ Λ_t ‖ W_t).
3. **Batching.** Decode steps can be committed several at a time (j = 0 … k−1 under one commit t), as in the source.

Both messages are one-way. Nothing waits for the witness.

## 6. The challenge

### 6.1 The witness

The witness holds a secret key and a monotonic clock. Its whole online behaviour:

- **Log.** Every message from the prover is appended with its arrival time. The witness checks length and message type
  only. It does not check indices, order or content; the verifier does that offline (section 8.1).
- **Schedule.** Challenge times come from a Poisson process (exponential gaps, mean `1/rate`, default 1 s) drawn from
  the operating system's random source. The schedule does not depend on anything received (R7).
- **One challenge open at a time.** An arrival while a challenge is open is queued and issued when that one closes. A
  challenge with no reply within `reply_timeout_ns` is closed and logged as missed.
- **Nonce.** 32 bytes the prover cannot predict. Reference derivation: keyed BLAKE2b of the challenge id under the
  witness's key, as in the source. A deployment may use fresh random bytes.
- **Draw.** After logging a reply, the witness computes `nonce2` from its key, the challenge id and the reply bytes,
  logs it and sends it (section 6.4).

### 6.2 Messages

| Direction | Message | Content | Timed |
|---|---|---|---|
| prover → witness | announcement | t, j, S_{t,j} (32 bytes) | no |
| prover → witness | commit | t, R_t (32 bytes) | no |
| witness → prover | **nonce** | challenge id, nonce (32 bytes), kind | start of the clock |
| prover → witness | **reply** | challenge id, 64 bytes: t, gate, kind, response root | end of the clock |
| witness → prover | draw | challenge id, nonce2 (32 bytes) | no |

The timed exchange is exactly nonce then reply (R6).

The prover's messages travel one way over one ordered channel, so the witness logs them in the order they were
sent. Nothing is acknowledged.

### 6.3 Answering

The prover answers for the state it is in when the nonce reaches it. Any state that is attributable to committed
inference is a valid one; it need not be the state the witness had on record when it sent the nonce.

**No step announced since the prover's last commit.** The reply states t, the number of commits the prover has sent,
and no gate.

**One or more steps announced since then.** All of them but the last have finished their forward and wait for their
commit (batching); the last may be running. The running forward parks at its next **gate**, a tiny kernel placed in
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

### 6.4 The draw and the openings

After the reply the prover keeps memory as the challenge read it: a parked forward stays parked, and no new step
starts. When the draw arrives it copies out what the drawn elements need, then resumes. It waits at most
`draw_timeout_ns`; after that it resumes and the challenge stays unopened. None of this is on the clock.

The drawn sample is `m` elements (lane, segment), derived from nonce2 as in the source. Because nonce2 depends on the
witness's key and on the reply, the prover cannot steer it.

A challenge whose draw the witness sent within `draw_timeout_ns` of the reply and for which no valid proof exists
counts as failed. If the witness sent the draw later, the challenge is void.

### 6.5 The witness's log

One JSON object per line, ASCII, keys sorted, no spaces, bytes as lowercase hex. Times are nanoseconds on the
witness's monotonic clock since it started.

| `type` | Other fields | Logged when |
|---|---|---|
| `plan` | `version`, `rate_hz`, `kind`, `m`, `reply_timeout_ns`, `test` | first line |
| `genesis` | `R`, `t_ns` | the prover's R_0 arrives |
| `sched` | `t`, `j`, `S`, `t_ns` | an announcement arrives |
| `commit` | `t`, `R`, `t_ns` | a commit arrives |
| `nonce` | `cid`, `nonce`, `scheduled_ns`, `t_ns` | the witness sends a challenge (`t_ns`: send time) |
| `reply` | `cid`, `reply`, `t_ns` | the reply to the open challenge arrives |
| `missed` | `cid`, `t_ns` | the open challenge times out |
| `draw` | `cid`, `nonce2`, `t_ns` | the witness sends the draw |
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
    announce(slots)                          before the forward; sends S_{t,j}
    gate(gate_id)                            at every gate, in the forward's stream; parks if a challenge is pending
    commit(req, pos, tok, slots, out_rows)   after the forward; records, ledger, R_t

Engine provides to the verifier's side (a stand-in for the inference proof, emulation engine only)
    act_oracle(forward, n, stop)  the workspace bytes of that forward
```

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
`scripts/coverage_check.py` compares the verifier's sampled labels with the scheduler's (section 11).

## 8. The offline statement

As in the source (`src/verify.py`), with the changes marked new. Anything malformed or missing is a rejection, never
an exception (new).

### 8.1 The witness's log is well-formed and the reply fits it (new)

The source's witness enforced these rules online. Here the witness only logs, and the verifier applies them to the
log:

- Commits are logged for t = 1, 2, … in order. Each commit t is preceded by its announcements (t, 0), (t, 1), … in
  order, all logged after commit t−1.
- For the challenge: T = the commits logged before the reply; the announced steps are the announcements for commit
  T+1 logged before the reply.
- The reply states t = T. If no step was announced: no gate. Otherwise: a gate id, or −1.
- The response time is the reply's arrival time minus the nonce's send time, both on the witness's clock.

The state is read at the reply, not at the nonce. The source required the steps in flight to be announced before
the nonce; with a witness in another process a message can cross the nonce on the wire, and the prover cannot know
which side of it the witness logged. Reading the log at the reply needs no acknowledgement and no extra field.

What this gives up, and what covers it: a prover may now announce a step, or commit, after it has seen the nonce and
before it replies. It could declare slots that hold other data as "being written" and later commit records over
whatever is there. The memory checks of this section accept that: the records match memory and the chain. They are
not what inference on the committed trail produces, and that is for the sampled inference proofs to find (section
8.4). The same holds without this rule for a prover that commits records over other data in an ordinary step; real
KV for those slots would take a forward pass, which is longer than the reply deadline.

### 8.2 The sample and the commit updates

As in the source: the opened elements are exactly the witness's draw; every commit since the previous challenge is
checked (slot lists as announced, records write exactly those slots and turn Λ_{u−1} into Λ_u, footprints turn W_{u−1}
into W_u, R_u is the logged chain value), so each proof extends the previous one and the prover's history stays
bounded.

### 8.3 Every read of every drawn element

As in the source:

| Read lands in | It must be |
|---|---|
| A weight tensor | A chunk with its path to the tensor digest, under the weights root. |
| A KV slot, ledger entry zero | Verifier filler. |
| A KV slot with a record | The chunk under the record's KV digest; the record under the ledger root Λ_T; the header names this slot. |
| A slot an announced step is writing | Exactly one version: the new record (from commit T+1) for a finished step and below the gate's layer count for the running step, the content at T otherwise. |
| The pad | Verifier filler. |
| The ledger, digest-array and previous-checkpoint pages | Openings to Λ_T, to the records, or to the previous reply's response root; filler in the unused tails. |
| The workspace | The bytes of the one forward the chained map names, from `act_oracle`, or setup filler. |

New: the source's verifier refuses a challenge with more than one announced step in flight. That refusal goes; the
table's fourth row covers the case.

### 8.4 What the evidence gives the inference proofs (check 2 of section 4.3)

Recomputing sampled KV from the committed prompt and output trail is retroactive verification and is not built or
run here. What this protocol must do is leave evidence that makes it possible for any record a memory challenge opens:

- Every record names its request, position, token and slot, and binds the digest of all the slot's KV rows and the
  digest of the token's output row.
- Every record is fixed by a chain value the witness logged, and every ledger entry a challenge opens is such a
  record.
- So a verifier can pick, at random, records that memory challenges opened and ask for a proof that the model, on
  that request's committed tokens up to that position, produces exactly that KV digest. A record over other data
  fails that proof. A prover hiding data in KV slots has to keep such records in the ledger, and challenges keep
  opening them in proportion to the memory they cover.

Two facts about vLLM matter to whoever builds those proofs. It is not batch-invariant by default, so the bits of a
KV row can depend on which requests ran in the same step. And a preempted request recomputes its positions into other
slots, so request and position alone do not name one write; the slot does. The second source replayed a whole
recording on a second GPU with every KV row and reply matching bit for bit (eager mode, steps repeated exactly); that
result is the reason to expect the recomputation is possible.

### 8.5 Labels

As in the source: the verifier labels every drawn KV read itself. *Headroom*: the ledger entry is zero. *Active*: the
record's request wrote in the last commit, or the slot is being written by an announced step. *Inactive*: any other
slot with a record.

This rule is coarse, as the source's README says: a finished request can still count as active, and a cached prefix
read by a running request counts as inactive. Section 4.3's metric credits active and inactive KV alike, so the rule
does not change the coverage total. The exact split is reported from the engine's own scheduler accounting
(section 11). Making the verifier's labels exact is an open item (section 14).

## 9. The account check

As in the source (`account.py`): the verifier knows the GPU's total memory and the challenged bytes (pages × 2 MiB)
and rejects when the remainder exceeds the expected remainder of the prover's declared software profile plus a
tolerance. A profile is measured per engine and software stack and published with it.

The check bounds the remainder. It does not bound how much of the remainder a leaner implementation could reuse; the
README must state both numbers.

## 10. Storage

Every engine reports, in bytes, for the storage table of the README (R5):

| Quantity | Kept by | Bound aimed for |
|---|---|---|
| Retained prover state after pruning | prover | the pool (one record's contents per slot, the ledger base) |
| Evidence per challenge | prover, until proven | m elements |
| Commit-update openings | prover, until proven | grows with tokens written since the previous challenge (open item) |
| Witness log | witness | grows with steps (open item: a rolling head plus one snapshot per challenge) |
| Record headers and step boundaries | prover | 16 B per write and 4 B per step |

Retention (assumption of 2026-12-15): the metadata a replay needs (record headers, step boundaries) and the
commitments sent to the witness (its log) are kept indefinitely. The records, their contents and the commit-update
openings follow from them by a deterministic replay (8.4). The drawn elements' evidence does not: a challenge reads
the previous challenge's checkpoints (an output of that challenge, not of inference) and the verifier's filler (whose
keys the prover never has). It is built after the draw, while both are at hand, and kept until the challenge is
proven or left unchosen.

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
- **From the verifier's samples**: the drawn reads are uniform over the layout within each slice, so the share of
  drawn reads that open a record, filler, or workspace bytes estimates each class's share at that challenge. This
  needs nothing from the prover beyond the proof. The two must agree on the totals.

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
| Reply bytes, nonce, nonce2, the draw | `witness.py`: `reply_bytes`, `Witness.issue`, `Witness.reply`, `draw` |
| Element and transition checks, labels | `verify.py`: `verify_element`, `verify_transition`, `check_sample`, `_meta_read`, `active_requests` |
| Public fields | `verify.py`: `PUBLIC_FIELDS`, `WITNESS_FIELDS`, `check_public` |
| Account check | `account.py` |

## 13. Amendments to the source (made in place)

Forced by running the witness as a separate process with no acknowledgements:
1. **The witness validates nothing but framing.** The source's index rules move to the verifier and are restated over
   the log. Sections 6.1, 8.1.
2. **The witness is a separate process** with a Poisson schedule and a sealed log file, adapted from the second
   source. Sections 6.1, 6.5.
3. **The reply answers for the prover's current state, and the log is read at the reply.** Steps waiting for a batched
   commit count as announced steps that have finished; the source's "commit after the nonce" case goes. Sections 6.3,
   8.1.

Forced by challenges arriving at any time:
4. **Several announced steps in flight are accepted** by the verifier (the source refuses more than one, and its
   harness commits pending steps before a step it is about to challenge). Sections 6.3, 8.3.
5. **The prover stays parked until the draw** or its timeout, and opens from memory as the challenge read it.
   Section 6.4.

For robustness, and for an engine that cannot place its activations:
6. **Malformed evidence is a rejection.** Section 8.
7. **The workspace is accounted by inference** on an engine that cannot yet attribute its bytes. Section 3.1.

Unchanged: records and their header, the ledger, the chain value, the announcement, batching, the challenge kernels,
the draw, the labels, the account check.

## 14. Open items

- Exact active and inactive labels in the verifier. The source's README names the fix (commit block tables and
  releases per step); the second source has the scheduler events, recorded in the tracing run (section 7). How the
  verifier would check them is not designed here.
- A challenge kind with a 128-bit lane state. Section 4.1 of the research document asks for it where a digest is
  accepted on its own; here every drawn round is reopened against commitments. Needs a kernel change and a timing.
- A bulk challenge whose reply can be opened by sampling.
- Pruning of the witness's log.
- The growth of commit-update openings with tokens written.
- The protocol inside a real engine (out of scope, section 1): pause gates inside vLLM's CUDA graphs, reproducible
  placement of its activations, and the contention between protocol work and inference. vLLM's mixed and prefill
  steps of up to 512 tokens allocate about one attention output per layer outside the graph pool, which buffer is
  not identified (`scripts/vllm_trace_v1_tables.py`, section 3c).
- Reply deadlines that transfer across boards (P3) and KV moved off the GPU while replies stay on time (P1): both
  parked (decided 2026-12-15). Challenging an NVLink domain as a whole.
- Retention (section 10): decided as an assumption (metadata for replay and the witness's log kept indefinitely;
  each challenge's drawn-element evidence until proven); rebuilding records and openings by replay is neither
  implemented nor timed.
- The timeouts of section 15: `reply_timeout_ns` is unset in every row (no challenge is closed as missed), and
  `draw_timeout_ns` is not implemented (the emulation waits up to 60 s for a draw).
- Opening from what was copied while parked (section 6.4): the emulation copies the drawn reads out under
  `--policy hold` but still builds the openings from snapshots and replays, before its next step; the full runs do
  not hold. The cost of the copy-out on the serving path against resuming at the reply.
- The receipt: the verifier applies the rules of section 8.1 over the verified challenge's window, and the earlier
  lines of the log are bound only by the receipt, which must come from the witness.
- Same-step prefix sharing (a prefix-cache hit on a block filled in the same step) never occurred in the recorded
  traces; its handling in the replay is tested on synthetic events only.

## 15. Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `lanes`, `rounds`, `C`, `G` | 4,224, 600, 1, 16 | lane chain geometry |
| `kind` | `lane128` | or `kb` |
| `m` | 128 | drawn elements per challenge |
| batch | 8 | decode steps per commit |
| `rate` | 1 per second | mean challenge rate |
| `reply_timeout_ns` | to be measured | witness closes an unanswered challenge |
| `draw_timeout_ns` | to be measured | prover resumes without a draw |
