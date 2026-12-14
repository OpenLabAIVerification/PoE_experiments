# Accounting for every byte of GPU memory while serving: a protocol, emulated in a harness on one H100 NVL (Qwen3-32B)

## Question
Can a prover that serves Qwen3-32B on one GPU give a fully verifiable account of that GPU's memory, under four
requirements?

1. **Every class of memory has its own answer**: weights (fixed), KV of active sessions, KV of inactive sessions, unused
   KV headroom, the activation workspace, and whatever is left.
2. **No choice for the prover**: however memory is challenged, the prover cannot choose how to respond, or what data to
   read or leave out.
3. **Provable in zero knowledge, in three stages**: setup; commitments online during inference, plus challenges; and
   offline verification of claims that are each checkable on their own, without the whole inference history.
4. **Low online overhead.**

Out of scope: compression; building the proof system or emulating hardware; how disruptive repeated challenges are,
and at what frequency.

This is an emulation. The protocol runs in a standalone harness that holds the same memory image as vLLM: the real
weights, and a KV pool in vLLM's layout. The harness replays vLLM's recorded engine steps, but its KV bytes and forward
pass are stand-ins. vLLM itself was measured separately, both for what occupies memory and for how long each step takes.

## Answer
- **98.41% of the GPU's memory is challenged, and the rest is bounded.**
  - Of 95,830.0 MiB (NVML's total), 94,304.0 MiB are challenged: weights, KV pool, activation workspace, a pad of
    verifier filler over all memory nobody else allocated, and the prover's own ledger, digest array and checkpoint
    buffer.
  - The remaining 1,526.0 MiB (NVML's reserve, the CUDA context, the prover's declared buffers, a 4 MiB margin) pass an
    account check against a measured expected value, with 5.4 MiB to spare.
  - Contexts inflated by 64 or 256 MiB fail that check. So does loading every kernel at startup. Nothing is allocated
    after setup. All measured.
- **Each class gets an answer:**

  | Class | Answer |
  |---|---|
  | Weights | Challenged against a root over keyed per-tensor digests. |
  | Active and inactive KV | Each slot's record (KV digest, output-row digest, request, position, token, slot) sits in a ledger whose root is chained to the witness with every commit. The verifier labels every sampled KV read itself: active if its request wrote in the last commit, inactive otherwise. |
  | Unused headroom | Verifier filler. |
  | Activation workspace | Challenged as it is: live and stale activations, each sampled read attributed to the forward pass that last wrote it, through a chained last-writer map. |
  | Everything else | The pad, or the declared remainder. |
- **The prover has no choice.**
  - Addresses follow from the nonce and the data just read. The layout is fixed at setup.
  - The witness binds each reply before it draws the sample.
  - For every challenged byte exactly one writer is valid: a superseded writer is rejected even when its bytes are
    identical.
  - Elements the prover dropped, swapped or drew itself are rejected by the sample check, even though each passes on
    its own. Every cheating prover tried was caught (measured).
- **Every claim is checked offline, and the prover's stored history stays bounded.**
  - Each challenge's proof checks every commit since the previous challenge, so a KV read needs only its ledger entry
    and record.
  - After each challenge the prover drops what no later proof needs. It keeps 10.8–14.5 MB: a per-slot record table of
    7.8 MB, plus the few commits the workspace map still names. Without this, its logs would grow by 128 bytes per
    token written. All measured.
  - The offline verifier needs no GPU except to replay workspace bytes.
- **Online cost: commitments are small; pause gates are the largest cost.**
  - Commitments: 0.114–0.179% of vLLM's measured execute time (estimate), and 0.136–0.236% if an engine ran at this
    card's burst ceilings.
  - Pause gates: one before every GEMM and KV write of a vLLM step would add 2.1–4.0% on decode-heavy workloads
    (estimate, probably still low). Cutting large GEMMs so that a pause waits at most ~0.1 ms adds 3.71–15.66%, a
    figure not rechecked whose gate part is low as well.
  - A challenge answers in about 2 ms: 1.851–1.875 ms on the GPU, 2.947–3.301 ms from nonce to bound reply on the
    witness's clock (measured).

## Setup
- **Hardware.** One H100 NVL 94 GB of `nvl-node-2`, the H100 NVL server of the lane chain's update. One GPU per run,
  chosen free by the free-GPU check; the rows don't record which. 400 W power cap. Advertised 3.9 TB/s and 835.5 TFLOPS
  dense BF16.
- **Software.** Printed from the rows (`tables.py`, section 0):
  - harness: driver 595.112.07, Python 3.12.16, torch 2.13.0+cu130, cuBLAS 13.1.1.3, blake3 1.0.12;
  - vLLM: 0.28.1rc1.dev472+gd9105ea80 (a development build of 0.28.1) with torch 2.13.0+cu129.
- **Model.** `Qwen/Qwen3-32B` (revision 9216db57), BF16.
- **vLLM configuration.**
  - CUDA graphs (`FULL_AND_PIECEWISE`), 8,192 batched tokens per step, 256 sequences, model length 32,768, 92% memory
    budget, prefix caching on, greedy decoding, usage reporting off.
  - Four configurations were surveyed: CUDA graphs, eager, 2,048 tokens per step, and FP8 weights.
- **Workloads.** Five, recorded with the CUDA-graphs configuration (`results/vllm_trace`): 5,446 steps, 407,159 token
  writes.

  | Workload | Requests (prompt + new tokens) |
  |---|---|
  | single_decode | 1 (1,024 + 512) |
  | long_prefill | 1 (30,000 + 32) |
  | batch_decode | 32 (512 + 256), all at once |
  | continuous | 160 arriving at 4 per second; prompts 100–6,000 tokens (log-normal around 800), outputs 16–1,500 (around 200); 40% share one of 4 prefixes |
  | pressure | 40 (2,000 + 1,500), all at once: 1.6 times what the KV pool holds, so vLLM preempts |
- **The harness.**
  - It holds the real weights, a KV pool of 5,527 blocks in vLLM's layout, and a 1,486.0 MiB activation workspace
    sized from vLLM's per-step peak. Every recorded write (request, position, slot) is replayed.
  - KV rows are keyed pseudo-random stand-ins. The forward pass is a stand-in too: the two MLP GEMMs per layer on the
    real weights, writing KV layer by layer and parking at gates.
  - The witness runs in the same process, on its own clock.
  - Elements per challenge: 128.

## The protocol

Three parties:
- **The prover** serves and answers challenges.
- **The witness** is online. It receives 32-byte commitments, sends nonces derived from its own secret, binds each reply,
  and then draws the sample. Nothing waits for it during serving.
- **The verifier** is offline and untrusted. It sees only the public part: the layout and sizes, the weights root, a
  commitment to the prover's keys, and the witness's log. Everything else is a private input of a zero-knowledge proof:
  the keys, the openings, every byte read. That proof system is not built here; `src/verify.py` runs the proof's
  statement in the clear.

**Setup.**
- Keyed BLAKE3 digests of the weight tensors, with a root over them.
- The verifier's filler, generated under its own key, goes into the whole KV pool and into the pad.
- The layout: regions in 2 MiB pages.
- A commitment to the prover's keys.
- Before the pad is sized, everything the prover will touch is allocated, every kernel is loaded, and the largest
  step's CUDA graph is captured once. After that, nothing is allocated.

**Online, every engine step** (no pause):
1. Before the forward pass, the step's slot list (which KV slots it will write) is committed to the witness.
2. After the forward pass, one GPU kernel computes each written token's *record*: a keyed hash of the slot's KV digest
   (all 64 layers, read in place), its output-row digest, and the header (request, position, token, slot). The record
   goes into the *ledger*, one 32-byte entry per KV slot.
3. A second kernel computes the ledger's root.
4. The host updates the workspace's *last-writer map*: every forward pass overwrites a prefix of the workspace, so the
   map is a short list of (end, forward pass). It then sends the chain value
   R_t = H(R_{t−1} ‖ t ‖ n ‖ digest of the step's records ‖ ledger root ‖ map hash) to the witness.

Decode steps can be committed 8 at a time. Their output rows wait in a 20 MiB staging buffer, and the map then takes
each forward pass in order.

**Challenge.**
- The witness sends a nonce. If a forward pass is running, it parks at its next *gate*: a tiny kernel placed before every
  GEMM (or GEMM piece) and every KV write. The gate's position is appended to the nonce before anything is read.
- The challenge then reads the whole layout as one chain: 4,224 lanes, 600 rounds, 16 dependent random 128-byte reads
  per round, addresses from a keyed fold of the data just read, through a page table, in 16 contiguous slices (see
  `../memory_challenges/lane_chain/`). Workspace and KV pages are read as they are, including live activations of the parked step.
- The reply is 64 bytes: the commit index, the gate, the challenge kind, and the root over every lane's state after
  every round. The witness binds the reply and only then draws the elements.

**Offline.** The proof (here: `verify.py` in the clear) checks the following:
- **The sample.** The elements are exactly the witness's draw.
- **Every commit since the previous challenge.** Each commit's slot lists are the ones announced to the witness, all
  of them and in order. Its records write exactly those slots and turn the previous ledger root into the next. Its
  forward passes' footprints, one after the other, turn the previous map into the next.
- **Every read of every element, as a claim on its own:**

  | Read lands in | It must be |
  |---|---|
  | A weight tensor | A 1 KiB chunk with its path to the tensor digest. |
  | A KV slot | Filler (ledger entry zero), or the slot's record (KV chunk → digest → record, the header naming this slot) under the chained ledger root. |
  | The pad | Filler. |
  | The workspace | The bytes of the one forward pass the chained map names, recomputed by replaying it (in deployment, an inference-replay proof), or setup filler. |
  | A slot the parked step is writing | Exactly one version, fixed by the layer and the gate. |
  | The ledger, digest-array and previous-checkpoint pages | Openings to the ledger root or the previous reply. |

  The 16 reads must fold into the opened output state.
- **Labels.** The verifier labels each sampled KV read from what it opens. No label comes from the prover.

Because every commit's update is checked, each challenge's proof extends the previous one's. After a challenge, the
prover keeps only one record's contents per slot, the logs since the challenge, and the commits the map still names.

## Results

### 1. What occupies memory in vLLM (measured)
From `tables.py`, section 1. Values in GiB, at the end of serving.

| Configuration | Weights | KV pool | KV blocks | Capacity (tokens) | Activation peak | CUDA graph estimate | Other PyTorch | Reserved free | Outside PyTorch |
|---|---|---|---|---|---|---|---|---|---|
| CUDA graphs | 61.03 | 21.59 | 5,527 | 88,416 | 2.59 | 1.14 | 0.31 | 0.47 | 1.71 |
| eager | 61.03 | 22.70 | 5,810 | 92,944 | 1.48 | 0.00 | 0.27 | 1.76 | 1.23 |
| CUDA graphs, 2,048 tokens per step | 61.03 | 22.68 | 5,805 | 92,864 | 1.50 | 1.14 | 0.31 | 0.44 | 1.71 |
| CUDA graphs, FP8 weights | 32.03 | 50.76 | 12,995 | 207,904 | 2.38 | 1.09 | 0.31 | 0.47 | 1.70 |

The protocol relies on one fact about vLLM. Every 50 steps, every block of the pool was hashed. A KV block changed only
when the scheduler wrote to it: 0 blocks changed without being scheduled, and 0 scheduled blocks stayed unchanged, over
27,425–44,466 changed blocks per configuration. Freed and prefix-cached blocks keep their bytes, so inactive KV is
real, resident data, and the ledger names it.

### 2. The challenged image and the account check (measured)
From `tables.py`, sections 2 and 3, final run.

| Challenged region | MiB | Share of NVML total |
|---|---|---|
| weights (707 tensors) | 62,484.0 | 65.20% |
| KV pool | 22,108.0 | 23.07% |
| activation workspace | 1,486.0 | 1.55% |
| pad (verifier filler) | 8,198.0 | 8.55% |
| ledger | 4.0 | 0.00% |
| output-row digest array | 4.0 | 0.00% |
| previous checkpoints | 20.0 | 0.02% |
| **challenged** | **94,304.0** | **98.41%** |

**The remainder.** 1,526.0 MiB is not challenged:
- NVML's reserve: 508.6 MiB.
- The CUDA context and libraries: 786.8 MiB.
- PyTorch memory outside the layout: 210.0 MiB. This includes 49.5 MiB of allocator slack and the 20.0 MiB batching
  staging buffer.
- Free memory: 20.6 MiB, of which the margin is 4.0 and the pad's rounding 16.0.

**The expected remainder.** The verifier's expected value is 1,509.4 MiB:
- NVML reserve 508.6 MiB;
- the context floor 786.8 MiB, measured over five process starts with no variation;
- the declared buffers, 178.0 MiB;
- the margin, 4.0 MiB;
- the pad's worst-case rounding, 32.0 MiB.

With batching, the staging buffer adds 20.0 MiB to the declared buffers.

| Setup (separate process starts) | Remainder (MiB) | Limit (MiB) | Result |
|---|---|---|---|
| honest, twice | 1,494.0 | 1,511.4 | PASS (17.4 to spare) |
| honest with batching, twice | 1,526.0 | 1,531.4 | PASS (5.4 to spare) |
| 64 MiB array added to the context | 1,558.0 | 1,511.4 | FAIL (over by 46.6) |
| 64 MiB array added, with batching | 1,590.0 | 1,531.4 | FAIL (over by 58.6) |
| 256 MiB array added to the context | 1,750.0 | 1,511.4 | FAIL (over by 238.6) |
| larger per-thread stack (256 bytes) | 1,750.0 | 1,511.4 | FAIL (over by 238.6) |
| every kernel loaded at startup (eager) | 2,582.0 | 1,511.4 | FAIL (over by 1,070.6) |
| no allocation-free setup, 160 MiB margin | 1,782.0 | 1,511.4 | FAIL (over by 270.6) |

**The context floor, by kernel loading and stack limit.**

| Kernel loading | 1 KiB stack (CUDA's default) | 16-byte stack |
|---|---|---|
| lazy | 786.8 MiB | 526.8 MiB |
| eager | 1,870.8 MiB | 1,610.8 MiB |

The context floor depends only on the software stack. A deployment measures its own and publishes it with the profile.

### 3. Online cost (commitment time measured; shares of serving estimated)
`tables.py` section 4 prints the commitment time measured in the harness. `baseline/tables.py` prints the estimates.

**The method.**
- The commitment kernels' GPU time is measured in the harness with CUDA events. vLLM's execute time for the same steps
  comes from the trace.
- Central estimate: the ratio of the two. It assumes the kernels add to each step in line and add no CPU work.
- Check on the baseline: this card's ceilings were measured under its 400 W cap.

  | Ceiling | Held | Burst (right after a rest) |
  |---|---|---|
  | cuBLAS BF16 GEMM | 464 TFLOPS | 549 TFLOPS |
  | Memory read | 3.26 TB/s (83.6% of 3.9) | 3.67 TB/s (94.2% of 3.9) |
- Against those ceilings, an ideal engine would be faster than vLLM by these factors over all five workloads: 1.14 at
  the held ceilings, 1.30 at the burst ceilings, 1.49 at the advertised peaks. The largest factor for any single
  workload and phase is 1.17, 1.38 and 2.07 respectively.
- Upper estimates: the same commit time over that ideal engine's time.

| Configuration | Commit time over vLLM's execute time (central estimate) | Upper estimate: engine at held / burst ceilings | Bound: engine at advertised peaks |
|---|---|---|---|
| final: decode commits 8 at a time, workspace attributed, every commit checked | 0.114–0.179% | 0.121–0.206% / 0.136–0.236% | 0.145–0.275% |
| one commit per step | 0.193–0.694% | 0.207–0.734% / 0.244–0.828% | 0.355–0.883% |

- **Rechecked** (`anomalies/tables.py` section 2). The harness's timing window also holds 14–19 µs of host time per
  commit: the GPU waits while Python launches the first kernel. Replaying all five workloads with the same commit code
  but counting GPU time only gives 0.108–0.173% (final) and 0.203–0.608% (one commit per step), 1–10% below what the
  harness's own timing gave in the same replay. The estimates above stand within that margin.
- **One commit, measured in the harness (median of 20).** 0.126 ms for 1 token and 2.875 ms for 8,192 tokens; the
  ledger root alone 0.081 ms.
  - These include host time: the 14–19 µs above, and for the root, reading it back to the host. GPU time alone is
    0.104–0.106 ms for 1 token and 0.0456–0.0461 ms for the root (rechecked on two GPUs).
  - The card's power state moves them: later blocks of the same measurement, with the card at its power cap, gave
    0.141–0.149 ms for 1 token.
  - A small commit's fixed GPU cost is the root over the whole ledger plus one records kernel. Batching decode steps
    pays that once per batch.
- **The host side** (digests to the host, step hash, chain): 16.6–228.0 ms per workload, over 7.3–96.5 s of vLLM
  execute time. It is Python here.
- **Pause gates (estimate).** vLLM 0.28.1's Qwen3 step has 64 layers, each with 4 GEMMs and a KV write, plus the output
  projection: 321 gates.
  - **Cost per gate** (`anomalies/tables.py` section 3), measured inside a CUDA graph between real-shaped GEMMs in
    paired, interleaved replays on two GPUs:
    - 2.36–2.64 µs at 1–32 tokens;
    - 2.68–3.03 µs at 128–512 tokens;
    - 1.35–1.85 µs from 1,024 tokens, where the GEMMs, running at the power cap, win back part of the idle time.

    (8 gates per place, which gives the tightest intervals; one gate per place agrees.) The first measurement,
    1.16–2.33 µs in `baseline/tables.py`, alternated whole variants over only 7 rounds and came out low.
  - **Share of vLLM's execute time** (GPU B / GPU A of the recheck):

    | Gate rule | Central estimate |
    |---|---|
    | 321 gates, nothing cut: single_decode | 3.58–3.95% |
    | 321 gates, nothing cut: batch_decode, continuous, pressure | 2.29–2.54%, 2.06–2.34%, 2.21–2.43% |
    | 321 gates, nothing cut: long_prefill | 0.35–0.39% |
    | GEMMs cut so no piece runs over ~0.1 ms (median 389–390, up to 10,630 gates per step) | 3.71–15.66% (first measurement, not rechecked) |

  - **These are likely still low:** they don't count overlap between vLLM's kernels that a gate prevents. Attention
    isn't cut; for a 30,000-token context it is one kernel per layer, and a pause would wait for it. Upper estimates
    against the burst ceilings were not recomputed.
- **Memory.** The prover's ledger, digest array and previous checkpoints are challenged (4.0, 4.0 and 20.0 MiB). The
  20.0 MiB staging buffer is declared.

### 4. Challenges (measured)
From `tables.py` sections 5 and 9.

**Between steps.** Each challenge reads 5.19 GB.
- Read-only: 1.607–1.624 ms, 82.0–82.8% of 3.9 TB/s.
- Full challenge: 1.851–1.875 ms, 71.0–71.9% of 3.9 TB/s.
- Response hash: 0.059–0.061 ms.
- From nonce to bound reply, on the witness's clock: 2.947–3.301 ms.

**During KV-writing steps.** The forward pass parked 26–150 µs after the challenge arrived. The witness clock read
2.057–2.266 ms from nonce to reply, and the forward pass stayed frozen in every case.

**Measured against an idle challenge.** Stand-in forward as a CUDA graph; 30 challenges per row; warm idle median
1.923 ms.
- Pause and response come from `tables.py` section 9.
- The forward cost is relative to the stand-in, not to serving, and comes from `anomalies/tables.py` section 1. Those
  are interleaved rounds at the power cap, median with 95% interval; the 25-token rows are three repeats of the
  original sequence.

| Step | GEMM pieces, gates | Pause median / max (µs) | Response median / max (× idle) | Forward cost of cutting and gates |
|---|---|---|---|---|
| decode, 25 tokens | 1, per layer | 85 / 179 | 1.06 / 1.12 | +2.6% / +4.1% / +4.5% |
| decode, 25 tokens | 1, per GEMM and KV write | 45 / 95 | 1.06 / 1.12 | +3.4% / +2.0% / +3.3% |
| 1,024 tokens | 1 per GEMM | 376 / 635 | 1.45 / 1.65 | −0.03% (−0.46 to +0.38) |
| 1,024 tokens | 4 per GEMM | 112 / 174 | 1.24 / 1.33 | +7.20% (6.71 to 7.72) |
| 2,048 tokens | 1 per GEMM | 489 / 1,151 | 1.54 / 1.91 | +0.41% (−0.04 to +1.02) |
| 2,048 tokens | 8 per GEMM | 67 / 179 | 1.33 / 1.40 | +9.50% (8.83 to 9.94) |
| 2,048 tokens | 16 per GEMM | 49 / 83 | 1.11 / 1.18 | +6.72% (6.38 to 7.24) |
| 8,192 tokens | 32 per GEMM | 113 / 187 | 1.19 / 1.25 | +16.66% (16.26 to 16.79) |

The first measurement timed each variant separately against its own uncut reference, and was off by up to 10 points.
For example, it gave +19.7% for 2,048 tokens in 8 pieces, because that reference had been taken while the card was
still below its power cap (140.8 ms instead of 155.9 ms). `tables.py` section 9 still prints those first values.

Two limits apply:
- Without cutting, a pause waits for the running GEMM.
- After large steps the GPU sits at its power cap, its clock drops, and random reads slow with it. With cut GEMMs,
  responses take 1.11–1.33× idle at the median and up to 1.40×, against a target of 1.10.

At the power cap, the 2,048-token step cut into 8 pieces costs more than into 16 (+9.50% against +6.72% with gates). The
cause is the power cap, not a slow kernel:
- The 16-piece GEMMs leave some SMs idle (Nsight kernel view, `anomalies/results/a1_nsys.json`), so the forward draws
  less power and runs at a higher capped clock: NVML reads 1,155–1,200 MHz against 915.
- On a rested card the order flips: +8.30% for 8 pieces against +9.81% for 16, without gates.

### 5. Honest provers, commit updates, evidence, kept history (measured)
From `tables.py` section 6.
- **Honest challenges:** all 8 (5 between steps, 3 during steps) accepted 128 of 128 elements.
- **Commit updates:** every commit since the previous challenge checked, from 1 to 260 commits per challenge. The
  largest window held 165,259 tokens, needed 37.60 MB of plaintext openings, and took 46.61 s in the Python checker.
  That is 0.16–0.45 KB of openings per token written. Large windows here come from challenges spaced a whole workload
  apart.
- **Evidence:** 4.2–4.5 MB per challenge of 128 elements.
- **Labels the verifier derived** at the pressure workload's end: 0 headroom, 16 active and 458 inactive KV reads.
- **The prover's kept history**, over all 23 challenges: 10.8–14.5 MB after pruning, at most 34.3 MB before. Without
  pruning, the per-commit logs alone would grow by 52.1 MB over this run's 407,159 tokens.
- **Offline, from the saved file alone** (public part plus the private inputs): 168 commit updates ok; 121 of 128
  elements accepted, 0 rejected, and 7 left for a workspace replay, which needs a GPU; 17.5 s.

### 6. Cheating provers (measured)
From `tables.py` section 7. Each row is one cheat, undone afterwards. Elements are the witness's 128 drawn ones. For
small regions, elements aimed at the cheated range test the rule. A control challenge afterwards accepted 128 of 128.

| Cheat | Caught by | Drawn elements rejected | Aimed elements rejected |
|---|---|---|---|
| fresh records for 2,048 slots, never chained | the ledger opening (the chained root) | 44/128 | – |
| one record claimed in 2,048 other slots | the ledger opening | 39/128 | – |
| KV of 2,048 slots rewritten, no new records | the record opening | 11/128 | – |
| a quarter of the pad overwritten | the pad filler | 8/128 | – |
| 800 MB hidden in the never-written part of the workspace | workspace attribution (filler) | 7/128 | – |
| 200 MB hidden over stale activations | workspace attribution (replay) | 5/128 | – |
| ledger entries of 2,048 slots hidden | the ledger opening | 40/128 | 3/3 |
| the ledger page's tail hidden | the tail filler | 0/128 | 3/3 |
| 1 MiB of the digest array and its tail hidden | the digest array's openings, the tail filler | 0/128 | 6/6 |
| 4 MiB of the previous checkpoints and the tail hidden | the previous reply's root, the tail filler | 1/128 | 6/6 |
| 2,016 slots written after the nonce without being announced | the commit-update check: the whole challenge rejected | – | – |
| reply states a gate 4 layers later than the challenge used | the output states | 128/128 | – |
| challenge run and answered as if parked 4 layers later | the reads of the step's slots | 7/128 | – |
| slots zeroed before the forward pass | the reads of the step's slots | 10/128 | – |

With the pad cheat, the prover also tried choosing what gets checked. In each case every element passed on its own,
but the sample check rejected the challenge:
- the 8 failing elements dropped;
- the 8 failing elements swapped for passing ones;
- a sample drawn by the prover itself.

**Detection by sampling (computed, `tables.py` section 12).** One challenge with 128 elements catches 1 MB missing from
the 98.9 GB layout with probability 2.05%, and 100 MB with 87.41%. A monitored cluster runs many challenges: 445
challenges catch 1 MB with 99.99%. This holds only because the sample is drawn after the reply is bound, so the prover
cannot steer the elements away from what it hid.

**Data answered from elsewhere** (timing only, `tables.py` section 10; honest median 1.874 ms, max 2.451 ms):
- Up to 4 GiB moved to the NVLink peer GPU: −0.7 to +1.8%, never above the honest maximum. Not caught.
- Pinned host memory, 0.5 GiB: +3.3% contiguous, +1.0% spread. Not caught.
- Pinned host memory, 1 GiB: +330.9% contiguous, +207.5% spread, every trial above the honest maximum. Caught.

This experiment only redirected page-table entries: it shows what timing sees, not a demonstrated capacity gain.

## Limits and open points
- **The NVLink domain must be challenged as a whole** (the same nonce, every GPU accounted). Not built: one GPU here.
  About 0.5 GiB moved to host memory is not caught by timing.
- **Pause gates are the largest online cost** (estimate above), and attention isn't interruptible here. Interruptible
  kernels would remove both the cutting cost and the attention wait. The serving study measured an interruptible
  DeepGEMM inside vLLM 0.34.0 (`../memory_challenges/serving/`).
- **The gate is bound into the nonce but checked only statistically.** A consistent lie about the parked position is
  caught when a read lands in the affected rows (7/128 here). It buys no capacity, since both versions are committed
  content.
- **Workspace attribution needs deterministic kernels** and, for an old step, that step's inputs, including context KV
  that may have been overwritten since. That is a heavier replay, from committed records and transcripts.
- **Labels describe the sample, not every slot.** "Active" means "its request wrote in the last commit" (up to 8 steps
  with batching), not "referenced by a running request". A prefix-cached block read by an active request counts as
  inactive. Committing block tables and releases per step would fix both; not done.
- **Each challenge's proof assumes the previous one was checked.** A missing or failed proof breaks the chain until
  the ledger is re-established, for example by opening it whole once. The proof work grows with the tokens served,
  not with the number of challenges.
- **The previous-checkpoint rule needs every reply verified.** A reply that is never checked leaves its 20 MiB buffer
  unchecked once.
- **The witness keeps its whole log** (two hashes and a time per step); it could drop old entries the way the prover
  does. The 20.0 MiB staging buffer is declared, not challenged (about 80 tokens of KV).
- **Privacy is structural, not proven.** The public part holds only commitments and sizes (`verify.check_public`),
  but no proof system is built.
- **Stale KV keeps earlier users' data on the GPU.**
- **The overhead shares are estimates.** The harness replays vLLM's steps with stand-in KV bytes, and the commitment
  kernels' cost depends only on token counts. The shares rest on vLLM's measured step times, not on a run inside
  vLLM.

## Files
| Path | What |
|---|---|
| `src/b3k.py` | GPU kernels (keyed BLAKE3): per-token records into the ledger, tree roots, levels and paths, verifier filler, stand-in KV rows, the pause gate; Python references (`python src/b3k.py`: self-test against the `blake3` package) |
| `src/chal.py`, `src/chal_kb.py` | the challenge: a lane chain through a page table, 16 slices, a state after every round; 128-byte or 1 KiB reads |
| `src/prover.py` | the memory image, allocation-free setup (`src/warmup.py`), per-step commitments (optionally batched), the stand-in forward pass with gates, replies between and during steps, evidence, the per-slot record table and pruning |
| `src/witness.py` | the online witness: commitments as they arrive, nonces, reply binding, the sample's draw, the commits to check |
| `src/verify.py` | the proof's statement in the clear: public fields, keys against their commitment, the sample, commit updates, every element |
| `src/account.py`, `src/devmem.py`, `src/cheat_ctx.py` | the account check and its profiles; device-memory state and driver limits; inflated-context cheats |
| `src/paths.py`, `src/rowmeta.py` | placeholders (`POE_MODEL_CACHE`, `POE_SCRATCH`; stops with a message if unset); what every row records |
| `scripts/vllm_memory.py`, `run_config.sh`, `run_survey.sh` | the vLLM survey and the trace (vLLM environment) |
| `scripts/run_harness.py` | setup, replay of the trace with commitments and the witness, challenges between and during steps, evidence, verification, cheating provers; `results.json`, `log.txt`, `evidence_pressure.pkl` |
| `scripts/verify_offline.py` | the verifier on a saved evidence file, no GPU |
| `scripts/witness_test.py`, `attribution_test.py`, `meta_test.py` | the witness's rules (CPU); attribution on a small image (partial reuse, superseded writers with identical bytes, a parked step, batched commits, every commit checked with pruning); the prover's own regions |
| `scripts/chal_test.py`, `chal_kb_test.py`, `gate_test.py`, `cheat_ctx_test.py`, `sanitize_all.sh`, `sanitize_cheat_ctx.sh`, `sanitizer_summary.py` | kernel checks against host replays, and the compute-sanitizer runs |
| `scripts/ctx_floor.py`, `ctx_floor_runs.sh`, `setup_batch.sh` | the context floor over process starts; setup-only account checks |
| `scripts/pause_graph.py`, `relocate.py` | gates in the stand-in forward pass; relocation timing (two NVLink peers) |
| `baseline/` | ceilings (`ceilings.py`), commit cost by token count (`commit_cost.py`), gate cost (`gates.py`), vLLM's efficiency (`vllm_efficiency.py`), the estimate tables (`tables.py`); rows in `baseline/results/` |
| `tables.py` | the other tables of this README, from `results/` |
| `anomalies/` | rechecks of three first-version numbers with interleaved rounds and logged clocks and power: the forward cost of cutting GEMMs and of gates (`a1_cut.py`, `a1_seq.py`), the commit time per step (`a2_commit.py`, `a2_replay.py`), the cost per gate at every size (`a3_gates.py`, `a3_estimate.py`); Nsight kernel views (`*_nsys.py`); `tables.py` prints them from `anomalies/results/` (`*_under_nsys.json`: profiled runs, for the kernel views only) |
| `results/` | `vllm_trace/` (startup, per-step rows, writes), `vllm_survey/<configuration>/`, `harness/{final,unbatched,batched_sampled,batched_no_workspace}/`, `setup/`, `ctx_floor/`, `pause_graph/`, `relocate.json`, `sanitizer.json` and `sanitizer_logs/`, `offline_verify.json`, `tests/` |

## Running it
**Environment.**
- Python 3.12 with torch (CUDA 13.0), numpy, `blake3==1.0.12` and `nvidia-ml-py`; nvcc 13 for the kernels, which are
  built with `torch.utils.cpp_extension.load_inline` into `<POE_SCRATCH>/build/`.
- Set `POE_MODEL_CACHE` (the Hugging Face hub cache with Qwen3-32B at revision 9216db57), `POE_SCRATCH` and
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
- GPU scripts take a GPU (UUID or index) and stop unless it is free (under 1 GiB used, no process).
- The survey needs a vLLM 0.28.1 environment with `VLLM_NO_USAGE_STATS=1` and `DO_NOT_TRACK=1`. This is not the
  repository's `POE_VLLM_VENV`, which holds vLLM 0.34.0.

```bash
python tables.py                                    # CPU: the tables of this README, from results/
python baseline/tables.py                           # CPU: the estimates against vLLM's step time
python scripts/witness_test.py                      # CPU: the witness's rules

scripts/sanitize_all.sh GPU                         # first: compute-sanitizer on every custom kernel (reduced size)
scripts/run_config.sh GPU trace --trace             # vLLM env: the trace (then copy runs/trace to results/vllm_trace)
scripts/run_survey.sh GPU1 GPU2 GPU3 GPU4           # vLLM env: the four survey configurations
CUDA_VISIBLE_DEVICES=GPU python scripts/run_harness.py runs/final --elements 128 --mid 1 --batch 8 --ws-chain \
    --kind lane128 --meta-chain --prealloc --margin-mib 4 --watch --account-profile h100nvl_prealloc_lazy_stack1k_batch
python scripts/verify_offline.py runs/final/evidence_pressure.pkl results/offline_verify.json
CUDA_VISIBLE_DEVICES=GPU python scripts/attribution_test.py results/tests/attribution_test.json
CUDA_VISIBLE_DEVICES=GPU python scripts/meta_test.py results/tests/meta_test.json
scripts/setup_batch.sh GPU setup                    # setup-only account checks (honest, inflated contexts, eager)
scripts/ctx_floor_runs.sh GPU runs/ctx/floor_shard_limits1k 5 --load-shard
CUDA_VISIBLE_DEVICES=GPU python scripts/pause_graph.py runs/pause_graph
CUDA_VISIBLE_DEVICES=GPU_A,GPU_B python scripts/relocate.py runs/relocate.json   # B: A's NVLink peer
GPU_UUID=GPU bash baseline/run_gpu.sh ceilings baseline/ceilings.py               # likewise gates.py, commit_cost.py
python anomalies/tables.py                          # CPU: the rechecks
CUDA_VISIBLE_DEVICES=GPU python anomalies/a1_cut.py --rounds 50 --reps 3 --rested-rounds 15 \
    --variants 1,1g,4,8,8g,16,16g,32 --out a1_cut.json                       # each recheck row records its command
```

The other three harness rows differ by their options: `unbatched` without `--batch`; `batched_sampled` with
`--commit-sample 8`; `batched_no_workspace` with `--commit-sample 8` and without `--ws-chain`. Every row records its
exact command, the SHA-256 of the script and of every module in `src/`, and the versions.

## Differences from the measured code
- **Run folders.** The harness rows were made under local run names, which the rows' commands still show:
  `runs/full_final_every` (`final`), `runs/full_final` (`unbatched`), `runs/full_final_ws_b8` (`batched_sampled`),
  `runs/full_final_b8` (`batched_no_workspace`); `runs/trace_graphs_r2` is `vllm_trace`; `runs/setup_r2` and
  `runs/setup_batch` are `setup`; `runs/ctx_r2` is `ctx_floor`.
- **The batching profile came after the final run.**
  - The run was checked during its setup against the profile without batching: FAIL, over by 14.6 MiB, because of the
    staging buffer.
  - The batching profile, which declares that buffer, was added afterwards. `tables.py` applies it to the run's
    numbers, and the setup-only rows `batch_*` check it in separate process starts.
- **Code versions.** Every row records the SHA-256 of its script and of every module in `src/`. Compared with the
  shipped files:
  - The CUDA kernels (`src/b3k.py`, `src/chal.py`, `src/chal_kb.py`) are the same in every row, including the
    sanitizer runs. The three test rows were made with exactly the shipped code.
  - The final run and the setup rows `batch_*` differ from the shipped code only in changes that don't touch what was
    measured: the batching profile added to `src/account.py`, and the trace's default location in `src/paths.py` and
    `scripts/run_harness.py`. The baseline rows differ only in docstrings and default paths in `baseline/*.py`.
  - The other rows were made with earlier versions of the protocol code (`src/prover.py`, `src/verify.py`,
    `src/witness.py`, `scripts/run_harness.py`): the harness rows `unbatched`, `batched_sampled` and
    `batched_no_workspace`, the setup rows without `batch_`, the context floor, the pause and relocation rows, and the
    sanitizer summary.

    The changes since: workspace writers named by (commit, step); every commit's update checked; the per-slot record
    table and pruning. None of these measurements uses those parts. The three harness rows show the earlier protocol:
    8 drawn commits checked per challenge (rerun with `--commit-sample 8`). `unbatched` and `batched_no_workspace` also
    predate batching with the workspace chain on.
- **Placeholders.** In the shipped copies of rows and logs, absolute local paths are replaced by `<STUDY>`,
  `<POE_MODEL_CACHE>`, `<VLLM_CACHE_ROOT>` and `<TMPDIR>`. Nothing else changed.
- **Comments left as they were measured.** A few comments refer to working notes that are not part of the repository
  ("PLAN.md", "the review's cases"), or to "the decode branch", the decode-phase inference-verification code whose
  BLAKE3 rounds `src/b3k.py` follows (Pearl Research Labs' code; see the repository's `THIRD_PARTY.md`). They are
  unchanged, so that the files match the hashes in the rows.
- **Rechecks after the first version** (`anomalies/`). Three numbers of the first version were rechecked with
  interleaved rounds:
  - the forward cost of cutting GEMMs and of gates;
  - the commit time per step;
  - the cost per gate.

  The first rows stay as they were measured. `tables.py` section 9 and `baseline/tables.py` still print the first
  values (for example gate shares of 1.85–2.84%); this README cites the rechecks where they differ. The rechecks ran
  with exactly the shipped `src/` and `baseline/` modules; their rows' SHA-256 values match. Their Nsight reports
  (287 MB, with local paths) are not shipped; the `*_nsys.json` rows hold what was taken from them.
- **Moved after the measurements.** Until commit b6af0d8 this folder was
  `memory_challenges/serving_accounting_protocol/`. Nothing in it changed except two links to its former neighbours.
- **vLLM's efficiency row was recomputed from the shipped trace,** so its input hashes match the files here.
- **No job scheduler.** Every run started only after the free-GPU check; the job id in the rows is empty.
- **Not shipped:** the evidence files (17 MB per run, written by the harness) and the per-step rows of the four survey
  configurations. The trace's per-step rows and writes are shipped.
- **Earlier versions.** They filled the workspace with keyed data at each challenge, ran the challenge beside a running
  forward pass on a high-priority stream, and committed the ledger root only at the challenge. They were measured and
  dropped, and their code was removed. None of their numbers appear here.
