# Pause lab: pausing inference inside a layer (microbenchmarks)

## Question
The live demo (`../live`) parks a forward at a gate kernel after each layer's attention, so a memory challenge waits
for the rest of the running layer. How finely can a layer's kernels be cut or made interruptible, so that a pause
request parks the GPU within about 0.1–0.2 ms on both units, and what does each way cost in forward time?
The long-prefill comparison (§3e) asks which cut keeps the delay well below a millisecond with eager launches
as well as graph replay. All measurements are microbenchmarks. The offline vLLM test uses the uncut model.

Long-prefill tables for [32,768](#32768-tokens-8192-after-24576), [40,952](#40952-tokens-8184-after-32768)
and [40,960](#40960-tokens-8192-after-32768) tokens · [Launch queue](#why-the-launch-queue-matters) ·
[vLLM graph](#whole-prefill-forward-in-vllm-measured-offline) ·
[FA3 estimate](#stopping-fa3-at-tile-boundaries-estimate-only)

## Answer
Measured on one H100 NVL (board b, 400 W cap) with Qwen3-32B's shapes, synthetic FP8 weights and KV, and the kernels
of this vLLM build. The offline graph comparison uses the real model weights. Pause latency is the time from
the request to the parked report, median / p99 / max. Cost is the added forward time, median of paired rounds
[quartiles].

- **Long prefill (§3e).** Stock GEMM pieces, elementwise row pieces and query chunks (`g4+e8+q32`) were
  the cheapest cut with sub-millisecond pauses in every comparison. The longest of 3,072 observed waits
  was 836 µs. At 40,952 tokens eager p99 fell from 34,790 to 761 µs. Eager cost was +2.72% at 32,768
  tokens, +0.44% at 40,952 and +1.67% at 40,960. Graph cost was +1.69%, +0.15% and +1.05% respectively.
  At 40,952 the control that repeats eager uncut measured +0.40%, so the cost there is hard to distinguish
  from timing noise.
- **Stock against custom.** With the same query chunks, the interruptible GEMM cost an extra 1.25, 3.01
  and 2.16 percentage points in eager mode. Its median waits were shorter, but attention still set the
  longest waits. Splitting keys four ways brought eager p99 with stock `g4` down to 316–331 µs at
  +12.79% to +15.86% and changed the output bits.
- **Submission and release.** A long park can block an eager launch and keep a Python thread from
  acquiring the interpreter lock. Which launch blocks matters. An independent native thread released
  every observed park. A full vLLM graph works for the uncut prefill with fresh FA3 metadata each step.
  With the split cap set to 1, capture used 2,342 MiB and the demo’s 48 GiB KV pool fit.
- **Decode** (26 sequences, contexts 12,001–26,001): the demo's gate after attention parks in 444 / 877 / 910 µs.
  Gates after every kernel and attention in 8 groups of sequences with gates between them park in 38 / 103 / 107 µs
  at +0.70% [+0.41, +1.16] (section 4). The result is not bit-identical to the uncut forward: FA3 chooses other
  split counts for smaller batches (section 2). The group count matters through the same heuristic: 4 groups cost
  +28%.
- **Decode on the demo's padded batches** (section 4b; the live cut's own group call, `live/cut.py`): FA3 picks the
  split count of a call from the call's total keys, so a group of 4 requests often takes 136–144 tiles on 132 SMs, a
  second wave of a few tiles. A fixed group count then costs from -17% to +41% by batch (`k4`, `g8`). Capping each
  group's splits so that its call fits one wave (`+cap`, `c`) removes it: groups of 4 requests (`k4c`) cost -17.2% to
  +4.5% over 7 batches of 3–28 requests with 8k–41k contexts and park in p99 264–430 µs (max 445 µs; the longest
  stretch left is o, the MLP and the next qkv); with gates after the four GEMMs as well (`k4c+gemm`), -15.8% to +5.9%
  and p99 85–176 µs (max 189 µs). The negative costs are batches where vLLM's own single call takes two waves.
- **Earlier prefill graph sweeps.** For 8,192 new tokens the demo's gate parks in 14,451 / 29,889 / 29,910 µs
  after a 24,576-token prefix
  and 8,563 / 19,063 / 19,224 µs after 8,192 tokens. With the interruptible GEMM, attention in 32 query chunks and
  the elementwise kernels in 8 row pieces (`i+e8+q32`), gates after every kernel and piece: 127 / 591 / 595 µs at
  +3.55% [+3.12, +3.78] (24,576) and 74 / 312 / 312 µs at +4.40% [+3.77, +4.46] (8,192) (sections 3, 3b). The
  longest stretch left is one wave of attention tiles: a tile of 128 queries runs over the whole context. Cutting
  the keys of each chunk into 4 ranges merged by log-sum-exp (`i+e8+q32kv4`) brings the maximum to 190 µs (24,576;
  67 / 190 / 190 at +15.77% [+15.53, +15.99]) and 264 µs (8,192; 47 / 240 / 264 at +18.99% [+18.87, +19.18])
  (sections 3c, 3d). At the 8,192-token prefix the remaining maximum is in the down GEMM with vLLM's 256×128 tile
  (161 / 313 / 317 µs alone, section 5); the 128×128 tile parks in 93 / 188 / 190 µs.
- **GEMMs.** The interruptible copy of vLLM's CUTLASS FP8 kernel parks 42–53 µs after a request (median; max 66–105
  µs) for qkv, o and gate_up with the 128×128 tile, and 93 / 188 / 190 µs for down (K = 25,600). In a layer it costs
  nothing measurable (`i`: -0.75% and -0.83% against the uncut layer). Cutting the GEMMs along tokens instead costs
  +3.11% and +7.34% (`g8`) or +11.53% and +19.26% (`g16`) at the two prefixes (sections 3, 3b, 5).
- **The first interruptible version took up to 2.3 times as long as vLLM's kernel** (+41% to +126% with the 128×128
  tile, `int0host` in section 5; its own run in section 5c): every cluster read the host's pause word over PCIe at
  every tile. In the measured version one idle warp of CTA 0 polls the host word and copies a request into a device
  word that the deciding producers read.
- **Correctness.** Every option built from bit-identical pieces (GEMM pieces along tokens, query chunks with one FA3
  split, elementwise row pieces, the interruptible GEMM) gives the uncut forward's output bit for bit; key ranges,
  query chunks with FA3's split heuristic, and decode sequence groups do not (max abs diff 0.0015–0.0144 on outputs
  of max 0.06–5). Every paused run, parked inside a GEMM, between pieces or between kernels, resumed to its unpaused
  output bit for bit (sections 2, 2b, 5).

## Recommendation for the live demo
- **Decode:** attention in groups of 4 requests of the padded batch, each group's FA3 splits capped to one wave,
  with gates between groups and after the GEMMs (`k4c+gemm`, section 4b; it replaces the fixed 8 groups of section
  4, whose cost depended on FA3's split choice). The other kernels take at most 12 µs each in decode (section 1), so
  leaving out their gates where Inductor fuses them adds at most that to the latency (an estimate; not measured).
- **Long prefill.** Use stock `g4+e8+q32` (§3e). Put gates between GEMM pieces and between row pieces
  of the elementwise operations. Split queries into chunks with one key range. This preserves the uncut
  output. A gate after each whole kernel still leaves the entire gate-up GEMM in the way. Once it is
  cut, a late query chunk covering nearly all the keys sets the tail. The interruptible GEMM reduces the
  typical wait but costs more here and leaves that attention delay. I would skip the custom GEMM for
  this target. For a substantially tighter tail, `g4+e8+q32kv4` shortens the attention call too, at
  higher cost and with a change in rounding.
- **Release from native code.** A launch blocked behind a parked kernel can hold the Python interpreter
  lock. Keep the release independent of Python even if a full graph covers the usual prefill. Short and
  mixed steps may still need eager execution.
- **Graph capture.** For a dedicated full-chunk worker, use a single FA3 split. With the demo KV pool it
  removed most host submission time with little change to step time. Budget the capture memory and test
  the cut inside the worker before relying on the lab timings. Only the uncut model was tested in vLLM.
- **What integration takes:**
  1. For `g4`, call `cutlass_scaled_mm` on contiguous row groups of the quantized input and its scales.
     Write directly into the corresponding output rows. The QKV, output, gate-up and down projections use
     4, 2, 16 and 8 groups respectively. The optional interruptible version needs a custom op built from
     the CUTLASS headers vLLM vendors (`igemm.cu`), enqueued as launch, gate and resume launch, with a
     1 KiB device buffer per stream for the progress and relay words.
  2. Attention: in `FlashAttentionImpl.forward`, prefill as 32 FA3 calls on query chunks, each with its own scheduler
     metadata from the metadata builder, gates between them; decode as calls on sequence groups, inside the full
     decode CUDA graph (where the demo's gate already runs). Key ranges add `merge_attn_states` per range.
  3. Elementwise kernels: in the engine these are Inductor's fused Triton kernels inside the compiled graph. Cutting
     them by rows needs row loops in Qwen3's norm and MLP code and a gate op that Inductor keeps in order (one that
     takes and returns the tensor). This is the most invasive part. Without it the longest stretches are SiLU and
     quantization (0.74–0.84 ms per layer at 8,192 tokens) and q/k norm with rope (0.31–0.33 ms).
  4. The KV write stays whole (0.10 ms): a gate inside it would leave a layer half written, a state SPEC 6.3 does not
     define.
  5. The demo launches prefill eagerly. Section 3e measures eager submission and waiting on the launch queue
     separately from the cost of a full vLLM prefill graph.

## State while parked
- **At a gate between kernels or pieces:** every kernel before the gate has finished and none after it has started.
  Weights are untouched. The KV write is never cut, so the layers whose KV is written are whole, as SPEC 6.3 counts
  them: a gate before a layer's KV write counts the layer as not written, a gate after it as written. Activation
  buffers hold whatever the finished pieces wrote, for example the first rows of a GEMM's output.
- **Inside a GEMM:** the interruptible launch has exited before its gate parks. Each CTA finished and stored every
  tile before its stop iteration and started none after it. The output buffer holds whole tiles, and which ones
  depends on when the request came. The inputs are untouched. The device words hold each CTA's resume iteration
  (`progress[0..131]`) and the relayed request (`progress[255]`). Only the gate's single warp runs.
- **Resuming:** the resume launch computes exactly the tiles not done; the paused runs were bit-identical to the
  unpaused ones (sections 2, 5).

## Points for the protocol (proposals; SPEC unchanged)
- **Gates inside a layer need no change.** Pieces of GEMMs, attention and elementwise kernels are positions inside a
  layer (< 1000 in SPEC 6.3); the layer count goes up at the KV write. An integration needs a numbering with room for
  every piece: this harness numbers attention pieces from 100 and overlaps other positions past the 100th piece
  (Differences, below).
- **A park inside a GEMM** leaves timing-dependent bytes in the activation workspace and in the progress and relay
  words. The challenge does not read activations today (SPEC 14, open items), so nothing changes now. If the workspace
  is ever challenged, the reply must name the completed tiles (for example a digest of the saved progress words in the
  effective nonce) or the interrupted output must be excluded during such a park. Reason: it is the only state that
  depends on when the request came.
- **The cutting plan is part of the dispatch settings.** Key ranges and decode sequence groups change the output bits,
  so replay needs the plan recorded with the other dispatch settings.
- **Deadlines.** In the original sweeps the park adds about 0.1 ms in decode and 0.2–0.6 ms in prefill (by option) to the
  time from nonce to reply, instead of up to 30 ms with the gate after attention (sections 3, 4). If the witness's
  deadline budgets the park, it can shrink accordingly. The longer contexts in §3e have larger tails.
  Those trials measure the wait to park alone. A full reply also includes the challenge and other overhead.

## How it was measured
- **Kernels as the engine runs them** (`profile_vllm.py`): the real vLLM engine with the live demo's profile (online
  FP8 per-tensor weights, FP8 KV, FA3, chunked prefill of 8,192 tokens, full decode CUDA graphs), synthetic weights,
  4 layers, under the CUDA profiler; per-kernel times of the inner layers (section 1).
- **One layer from the same kernels** (`layer.py`): vLLM's CUTLASS FP8 GEMM, FA3 with vLLM's scheduler metadata,
  vLLM's KV write and its custom ops for the norms, rope, SiLU and quantization; synthetic FP8 weights and KV at
  Qwen3-32B's shapes. Every option is a static plan of pieces with the demo's gate kernel between them.
- **Correctness** (`bench.py check`, `igemm_test.py check`; sections 2, 2b, 5): each option's output against the uncut
  forward from the same inputs, bit for bit; paused runs (a request at a random time, parked 2 ms, released) against
  the same option unpaused.
- **Original cost and pause trials.** In sections 3–3d and 4, `bench.py sweep` times CUDA graphs of 4 layers
  (prefill) or 8 layers (decode) in paired rounds (uncut, option, option, uncut, each option once in a new random
  order) after a 10 s warm-up, two blocks of rounds before and after the pause trials. The board runs at its 400 W cap
  under these loads and its clock drifts by hundreds of MHz (the clock line of each table); the paired rounds cancel a
  drift that is linear over four forwards, and `none2`, a second capture of the uncut forward, shows the noise floor.
  Pause latency: a host thread sets the demo's pause word at a uniformly random time inside the forward and spins
  until a gate reports it parked (time from the request to the report, on the host clock, as the demo's listener
  sees it).
- **Interruptible GEMM** (`igemm.cu`, `pause_latch.cuh`, `igemm.py`; section 5): copies of CUTLASS 4.2.1's sm90
  pingpong and cooperative FP8 kernels (the CUTLASS vLLM vendors) with vLLM's two prefill tile configurations and its
  scaled epilogue, patched to stop at a tile boundary on request (`igemm_cutlass.diff`).
- **Long prefill** (§3e). The lab’s uncut control always launches the layer gate after attention. The label
  `none` means that no pause is requested, so that single gate runs unarmed. The paired cost therefore compares
  each cut with the lab’s version of the demo’s gate placement. In the new runs, the input and residual are reset outside
  the timed region before every forward. CUDA events include gaps between launches. Host time ends when the
  launcher finishes enqueuing the work. The eager path makes the same operator calls as graph capture.
- **New checks.** Fill new KV slots and the attention destination with NaNs before each check, leaving the prefix
  intact. Check raw bytes, including signed zeros. Check graphs against eager and compare GEMM plans with the same
  attention partition. Key ranges change the order of the reduction. Their differences at attention can grow
  through subsequent FP8 quantization and the MLP. A CPU check also compares both paths with direct causal
  attention on selected rows, including the final short chunk.
- **Pauses and traces.** The new runs shuffle plans within each pause round. A native thread requests a pause
  at a random time based on the median forward in the first timing block, leaving a small margin at either end.
  It records the first parked report and releases the gate using only a host store. The clocks include any host
  scheduling delay. Requests after the last gate can miss, especially for the original layer gate. Only observed
  parks enter the pause percentiles. Separate CUPTI traces match launch calls to GPU
  operations by correlation ID. The trace excludes the initial empty stream and resets. A late host call leaves
  the device waiting. A gap with the next call already submitted need not be a CPU wait. The profiler can itself
  slow submission. These traces are separate from the paired cost and pause trials.
- **Scope.** The layer benchmark builds FA3 scheduler metadata outside the forward and times a static plan. It
  excludes per-step construction of cut metadata, the challenge and the rest of the serving process. The offline
  vLLM comparison includes the worker’s actual metadata update for an uncut model. None of the cuts were installed
  in vLLM.

The tables below are printed by `python pause_lab/tables.py` from the rows in `results/pause_lab`.

## 1. One layer's kernels as the vLLM engine runs them (measured; µs per layer)

Real engine and kernels with the live demo's profile, synthetic weights, 4 layers; the median over the inner layers (1 to 2) and the profiled forwards of each shape. SM clock during the measurement 1425 MHz [p5 1215, p95 1592], power 136 W.

| Kernel | prefill, 8,192 tokens after 0 | prefill, 8,192 tokens after 8,192 | prefill, 8,192 tokens after 16,384 | prefill, 8,184 tokens after 24,576 | decode, 26 sequences |
|---|---:|---:|---:|---:|---:|
| norm, quantization (input) | 186.6 | 201.9 | 198.7 | 187.9 | 6.6 |
| qkv | 1,154.9 | 1,156.3 | 1,151.7 | 1,149.1 | 22.7 |
| q/k norm, rope, q quantization | 323.2 | 331.6 | 331.6 | 310.2 | 4.7 |
| KV write | 101.2 | 104.2 | 103.2 | 95.5 | 4.5 |
| attention | 2,310.0 | 6,718.1 | 10,900.3 | 13,616.2 | 522.1 |
| attention combine | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 |
| attention output quantization | 152.7 | 162.0 | 164.3 | 146.6 | 3.5 |
| o | 536.3 | 548.9 | 552.6 | 589.1 | 18.8 |
| norm, quantization (post-attention) | 162.9 | 171.4 | 173.7 | 164.1 | 5.6 |
| gate_up | 5,803.8 | 5,712.4 | 5,749.0 | 5,669.1 | 97.3 |
| SiLU, quantization | 789.0 | 834.1 | 843.0 | 743.0 | 12.1 |
| down | 1,693.4 | 1,705.6 | 1,722.1 | 2,004.8 | 50.0 |
| other | 1.2 | 1.3 | 1.3 | 1.2 | 0.0 |
| **layer, first kernel to last (with gaps)** | **13,237.9** | **17,671.2** | **21,914.4** | **24,699.5** | **755.6** |
| gate to gate with the demo's gates (end of attention to end of the next layer's attention) | 13,444.3 | 17,800.9 | 22,079.1 | 25,124.7 | 757.1 |
| layers in the median | 2 | 2 | 2 | 2 | 12 |

Kernels: GEMMs are vLLM's CUTLASS FP8 kernel (`cutlass_3x_gemm_sm90_fp8`, ScaledEpilogue), attention FA3 (`FlashAttnFwdSm90`, FP8 query and KV, `VarlenDynamicPersistentTileScheduler`); the elementwise kernels are Inductor's Triton kernels. Configurations (grid):
- prefill, 8,192 tokens after 0: qkv 128x128x128 pingpong grid [132, 1, 1]; o 256x128x128 cooperative grid [132, 1, 1]; gate_up 128x128x128 pingpong grid [132, 1, 1]; down 256x128x128 cooperative grid [132, 1, 1]; attention 128x192 grid [132, 1, 1]
- prefill, 8,192 tokens after 8,192: qkv 128x128x128 pingpong grid [132, 1, 1]; o 256x128x128 cooperative grid [132, 1, 1]; gate_up 128x128x128 pingpong grid [132, 1, 1]; down 256x128x128 cooperative grid [132, 1, 1]; attention 128x192 grid [132, 1, 1]
- prefill, 8,192 tokens after 16,384: qkv 128x128x128 pingpong grid [132, 1, 1]; o 256x128x128 cooperative grid [132, 1, 1]; gate_up 128x128x128 pingpong grid [132, 1, 1]; down 256x128x128 cooperative grid [132, 1, 1]; attention 128x192 grid [132, 1, 1]
- prefill, 8,184 tokens after 24,576: qkv 128x128x128 pingpong grid [132, 1, 1]; o 128x128x128 pingpong grid [2, 66, 1]; gate_up 128x128x128 pingpong grid [132, 1, 1]; down 128x128x128 pingpong grid [2, 66, 1]; attention 128x192 grid [132, 1, 1]
- decode, 26 sequences: qkv 64x64x256 non-persistent grid [160, 1, 1]; o 64x64x256 non-persistent grid [80, 1, 1]; gate_up 64x64x256 non-persistent grid [800, 1, 1]; down 64x64x256 non-persistent grid [80, 1, 1]; attention 64x96 grid [132, 1, 1]

Row: job local-20261216-144857-2172194, NVIDIA H100 NVL (power cap 400 W, max SM clock 1785 MHz), driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80; `pause_lab/profile_vllm.py results/pause_lab/profile_vllm.json`; files changed during the run: none

## 2. Pieces against the uncut forward (measured, same inputs)

First layer's attention output; after two layers the hidden output and the new tokens' KV of both layers. Identical = bit for bit.

Paused runs: the same two layers with a pause request at a random time, parked 2 ms, released; their hidden output, residual and KV against the option's own unpaused run (gate ids where they parked, -1: the forward ended first).

| Shape | Option | Attention output identical | max abs diff (max abs value) | After 2 layers: hidden identical | KV identical | Paused runs identical (gate ids) |
|---|---|---|---|---|---|---|
| prefill-24576 | layer | True | 0 (0.0625) | True | True | 3 / 3 (-1, -1, -1) |
| prefill-24576 | kernel | True | 0 (0.0625) | True | True | 3 / 3 (1000, 1000, 2205) |
| prefill-24576 | g4 | True | 0 (0.0625) | True | True | 3 / 3 (2000, 1000, 2601) |
| prefill-24576 | g8 | True | 0 (0.0625) | True | True | 3 / 3 (-1, 1403, 2411) |
| prefill-24576 | g16 | True | 0 (0.0625) | True | True | 3 / 3 (1000, 1014, 2430) |
| prefill-24576 | e8 | True | 0 (0.0625) | True | True | 3 / 3 (1204, 2000, 1000) |
| prefill-24576 | i | True | 0 (0.0625) | True | True | 3 / 3 (2000, 1601, 1000) |
| prefill-24576 | i0 | True | 0 (0.0625) | True | True | 3 / 3 (2000, -1, 2000) |
| prefill-24576 | q8 | True | 0 (0.0625) | True | True | 3 / 3 (2107, -1, 1101) |
| prefill-24576 | q16 | True | 0 (0.0625) | True | True | 3 / 3 (2107, -1, 1107) |
| prefill-24576 | q32 | True | 0 (0.0625) | True | True | 3 / 3 (1127, 2110, 2128) |
| prefill-24576 | q64 | True | 0 (0.0625) | True | True | 3 / 3 (2127, 2121, 1121) |
| prefill-24576 | qh32 | True | 0 (0.0625) | True | True | 3 / 3 (2128, 1204, 1113) |
| prefill-24576 | qh64 | False | 0.001785 (0.0625) | False | False | 3 / 3 (-1, 2151, 2103) |
| prefill-24576 | q8kv8 | False | 0.001945 (0.0625) | False | False | 3 / 3 (2157, 2111, 1145) |
| prefill-24576 | q16kv8 | False | 0.001945 (0.0625) | False | False | 3 / 3 (2206, 2206, 2204) |
| prefill-24576 | q8kv16 | False | 0.001984 (0.0625) | False | False | 3 / 3 (2174, -1, -1) |
| prefill-24576 | splits4 | True | 0 (0.0625) | True | True | - |
| prefill-24576 | splits8 | True | 0 (0.0625) | True | True | - |
| prefill-24576 | g8+e8+q32 | True | 0 (0.0625) | True | True | 3 / 3 (2609, 1608, 1411) |
| prefill-24576 | g8+e8+q64 | True | 0 (0.0625) | True | True | 3 / 3 (2119, 2154, 1146) |
| prefill-24576 | g8+e8+q16kv8 | False | 0.001945 (0.0625) | False | False | 3 / 3 (2219, 2170, 1192) |
| prefill-24576 | g16+e8+q16kv8 | False | 0.001945 (0.0625) | False | False | 3 / 3 (2213, 2213, -1) |
| prefill-24576 | i+e8+q32 | True | 0 (0.0625) | True | True | 3 / 3 (1111, 2601, 2601) |
| prefill-24576 | i0+e8+q32 | True | 0 (0.0625) | True | True | 3 / 3 (2115, 1126, 2266) |
| prefill-24576 | i0+e8+q16kv8 | False | 0.001945 (0.0625) | False | False | 3 / 3 (1301, 2105, 2401) |
| prefill-0 | layer | True | 0 (5) | True | True | 3 / 3 (-1, -1, -1) |
| prefill-0 | kernel | True | 0 (5) | True | True | 3 / 3 (1204, 1000, 2206) |
| prefill-0 | g4 | True | 0 (5) | True | True | 3 / 3 (2203, 1000, -1) |
| prefill-0 | g8 | True | 0 (5) | True | True | 3 / 3 (-1, 1205, 2607) |
| prefill-0 | g16 | True | 0 (5) | True | True | 3 / 3 (1417, 2000, 2622) |
| prefill-0 | e8 | True | 0 (5) | True | True | 3 / 3 (1206, 2000, 1202) |
| prefill-0 | i | True | 0 (5) | True | True | 3 / 3 (2401, 1011, 1401) |
| prefill-0 | i0 | True | 0 (5) | True | True | 3 / 3 (2401, -1, 2000) |
| prefill-0 | q8 | True | 0 (5) | True | True | 3 / 3 (2204, -1, 1103) |
| prefill-0 | q16 | True | 0 (5) | True | True | 3 / 3 (2202, -1, 1202) |
| prefill-0 | q32 | True | 0 (5) | True | True | 3 / 3 (1204, 2202, 2204) |
| prefill-0 | q64 | True | 0 (5) | True | True | 3 / 3 (2204, 2204, 1203) |
| prefill-0 | qh32 | True | 0 (5) | True | True | 3 / 3 (2204, 1206, 1202) |
| prefill-0 | qh64 | False | 0.01443 (5) | False | False | 3 / 3 (-1, 2204, 2155) |
| prefill-0 | q8kv8 | True | 0 (5) | True | True | 3 / 3 (2204, 1002, 1202) |
| prefill-0 | q16kv8 | True | 0 (5) | True | True | 3 / 3 (2202, 2204, 2204) |
| prefill-0 | q8kv16 | True | 0 (5) | True | True | 3 / 3 (2104, 2206, 2206) |
| prefill-0 | splits4 | True | 0 (5) | True | True | - |
| prefill-0 | splits8 | True | 0 (5) | True | True | - |
| prefill-0 | g8+e8+q32 | True | 0 (5) | True | True | 3 / 3 (-1, 2301, 1016) |
| prefill-0 | g8+e8+q64 | True | 0 (5) | True | True | 3 / 3 (2418, 2606, 1606) |
| prefill-0 | g8+e8+q16kv8 | True | 0 (5) | True | True | 3 / 3 (2404, 2112, 1303) |
| prefill-0 | g16+e8+q16kv8 | True | 0 (5) | True | True | 3 / 3 (2000, 2114, -1) |
| prefill-0 | i+e8+q32 | True | 0 (5) | True | True | 3 / 3 (1265, -1, -1) |
| prefill-0 | i0+e8+q32 | True | 0 (5) | True | True | 3 / 3 (2401, 1401, 2601) |
| prefill-0 | i0+e8+q16kv8 | True | 0 (5) | True | True | 3 / 3 (1401, 1601, 2401) |
| decode-None | layer | True | 0 (0.0645) | True | True | 3 / 3 (-1, -1, -1) |
| decode-None | kernel | True | 0 (0.0645) | True | True | 3 / 3 (2000, 1204, -1) |
| decode-None | seq2 | False | 0.001526 (0.0645) | False | False | 3 / 3 (-1, 1204, -1) |
| decode-None | seq4 | False | 0.00177 (0.0645) | False | False | 3 / 3 (-1, 2103, -1) |
| decode-None | seq8 | False | 0.002197 (0.0645) | False | False | 3 / 3 (2000, -1, -1) |
| decode-None | seq4+n2 | False | 0.00177 (0.0645) | False | False | 3 / 3 (2203, -1, 2101) |
| decode-None | seq8+n2 | False | 0.002197 (0.0645) | False | False | 3 / 3 (-1, -1, -1) |

Row: job local-20261216-150534-2177346, NVIDIA H100 NVL (power cap 400 W, max SM clock 1785 MHz), driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80; `pause_lab/bench.py check results/pause_lab/check.json`; files changed during the run: none

## 2b. Key-range options added after the sweeps of sections 3 and 3b (measured, same inputs)

First layer's attention output; after two layers the hidden output and the new tokens' KV of both layers. Identical = bit for bit.

Paused runs: the same two layers with a pause request at a random time, parked 2 ms, released; their hidden output, residual and KV against the option's own unpaused run (gate ids where they parked, -1: the forward ended first).

| Shape | Option | Attention output identical | max abs diff (max abs value) | After 2 layers: hidden identical | KV identical | Paused runs identical (gate ids) |
|---|---|---|---|---|---|---|
| prefill-24576 | i+e8+q32kv2 | False | 0.001892 (0.0625) | False | False | 3 / 3 (2401, 2601, 2401) |
| prefill-24576 | i+e8+q32kv3 | False | 0.001984 (0.0625) | False | False | 3 / 3 (1401, 1168, -1) |
| prefill-24576 | i+e8+q32kv4 | False | 0.001953 (0.0625) | False | False | 3 / 3 (2207, 1184, -1) |
| prefill-24576 | g8+e8+q32kv4 | False | 0.001953 (0.0625) | False | False | 3 / 3 (-1, 2107, -1) |
| prefill-0 | i+e8+q32kv2 | True | 0 (5) | True | True | 3 / 3 (-1, -1, -1) |
| prefill-0 | i+e8+q32kv3 | True | 0 (5) | True | True | 3 / 3 (1601, 1401, -1) |
| prefill-0 | i+e8+q32kv4 | True | 0 (5) | True | True | 3 / 3 (2401, 1000, -1) |
| prefill-0 | g8+e8+q32kv4 | True | 0 (5) | True | True | 3 / 3 (-1, 1076, -1) |

Row: job local-20261216-152909-2191286, NVIDIA H100 NVL (power cap 400 W, max SM clock 1785 MHz), driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80; `pause_lab/bench.py check results/pause_lab/check_kv.json --configs i+e8+q32kv2,i+e8+q32kv3,i+e8+q32kv4,g8+e8+q32kv4`; files changed during the run: none

## 3. Prefill: cutting options, cost and pause latency (measured, 24,576-token prefix)

8,192 new tokens after 24,576; forwards of 4 layers as CUDA graphs, timed in 10 paired rounds (uncut, option, option, uncut) after a 10 s warm-up; added time = the round's ratio - 1, median [quartiles] (range); none2 is a second capture of the uncut forward (the noise floor). Pause requests at uniformly random times, 60 per configuration. SM clock during the measurement 1245 MHz [p5 1155, p95 1560], power 380 W.

| Configuration | GEMM pieces | Attention | Gates | Layer (ms) | Added time, median [quartiles] (range) | Pause median / p99 / max (µs) | n |
|---|---|---|---|---:|---|---|---:|
| none | - | q 1 | none | 29.863 | baseline | - | - |
| layer | - | q 1 | layer | 29.969 | -0.16% [-0.31, +0.06] (-0.9, +0.2) | 14,451 / 29,889 / 29,910 | 57 |
| kernel | - | q 1 | kernel | 29.985 | +0.25% [-0.22, +0.67] (-1.1, +1.0) | 3,545 / 17,224 / 17,765 | 60 |
| g4 | qkv 4, o 2, gu 16, down 8 | q 1 | piece | 29.348 | -1.45% [-1.85, -1.19] (-2.4, -0.8) | 2,283 / 17,492 / 17,631 | 60 |
| g8 | qkv 8, o 4, gu 32, down 16 | q 1 | piece | 30.776 | +3.11% [+3.02, +3.67] (+2.3, +4.0) | 7,389 / 17,581 / 17,910 | 60 |
| g16 | qkv 16, o 8, gu 64, down 32 | q 1 | piece | 33.327 | +11.53% [+11.07, +11.66] (+10.5, +12.1) | 1,673 / 17,717 / 17,745 | 60 |
| e8 | ew 8 | q 1 | piece | 30.170 | +0.83% [+0.51, +1.07] (+0.3, +1.5) | 2,874 / 14,603 / 14,974 | 60 |
| i | qkv i, o i, gu i, down i | q 1 | piece | 29.708 | -0.75% [-1.22, -0.52] (-1.9, -0.4) | 1,543 / 17,462 / 17,800 | 60 |
| i0 | qkv i0, o i0, gu i0, down i0 | q 1 | piece | 30.080 | +0.58% [+0.24, +0.92] (+0.0, +1.2) | 2,312 / 16,368 / 17,214 | 60 |
| q8 | - | q 8 | piece | 30.403 | +1.59% [+1.24, +1.81] (+0.6, +2.3) | 1,458 / 5,174 / 5,599 | 60 |
| q16 | - | q 16 | piece | 30.511 | +2.08% [+1.86, +2.62] (+1.7, +3.0) | 627 / 4,712 / 5,480 | 60 |
| q32 | - | q 32 | piece | 30.711 | +2.80% [+2.61, +3.16] (+1.7, +3.9) | 379 / 3,884 / 4,520 | 60 |
| q64 | - | q 64 | piece | 44.713 | +51.87% [+50.85, +52.81] (+49.4, +53.6) | 279 / 5,476 / 5,947 | 60 |
| qh32 | - | qh 32 | piece | 30.693 | +2.61% [+2.46, +2.93] (+2.0, +3.2) | 404 / 4,764 / 5,365 | 60 |
| qh64 | - | qh 64 | piece | 33.771 | +12.92% [+12.74, +13.55] (+12.6, +13.9) | 263 / 4,964 / 5,161 | 60 |
| q8kv8 | - | qkv 8 8 | piece | 35.039 | +17.63% [+17.18, +18.22] (+16.7, +18.7) | 251 / 4,168 / 5,162 | 60 |
| q16kv8 | - | qkv 16 8 | piece | 35.694 | +19.87% [+19.64, +20.34] (+19.2, +20.7) | 141 / 5,158 / 5,426 | 60 |
| q8kv16 | - | qkv 8 16 | piece | 38.536 | +28.72% [+28.16, +29.44] (+26.8, +30.3) | 160 / 4,740 / 4,954 | 60 |
| splits4 | - | splits 4 | none | 31.567 | +5.81% [+5.43, +6.52] (+5.0, +7.2) | - | - |
| splits8 | - | splits 8 | none | 31.621 | +5.73% [+5.48, +5.99] (+5.4, +6.7) | - | - |
| g8+e8+q32 | qkv 8, o 4, gu 32, down 16, ew 8 | q 32 | piece | 31.695 | +6.75% [+5.95, +7.38] (+4.7, +8.3) | 168 / 632 / 637 | 60 |
| g8+e8+q64 | qkv 8, o 4, gu 32, down 16, ew 8 | q 64 | piece | 44.247 | +51.14% [+50.69, +52.10] (+49.3, +53.5) | 234 / 529 / 535 | 59 |
| g8+e8+q16kv8 | qkv 8, o 4, gu 32, down 16, ew 8 | qkv 16 8 | piece | 36.187 | +21.50% [+21.24, +22.39] (+21.0, +23.2) | 102 / 208 / 240 | 60 |
| g16+e8+q16kv8 | qkv 16, o 8, gu 64, down 32, ew 8 | qkv 16 8 | piece | 38.448 | +29.62% [+28.84, +30.17] (+27.7, +31.7) | 88 / 292 / 313 | 60 |
| i+e8+q32 | qkv i, o i, gu i, down i, ew 8 | q 32 | piece | 30.786 | +3.55% [+3.12, +3.78] (+2.3, +4.1) | 127 / 591 / 595 | 60 |
| i0+e8+q32 | qkv i0, o i0, gu i0, down i0, ew 8 | q 32 | piece | 31.082 | +4.04% [+3.85, +4.71] (+3.5, +4.9) | 130 / 618 / 629 | 60 |
| i0+e8+q16kv8 | qkv i0, o i0, gu i0, down i0, ew 8 | qkv 16 8 | piece | 36.051 | +21.14% [+20.60, +21.74] (+20.4, +23.1) | 68 / 212 / 237 | 60 |
| none2 | - | q 1 | none | 30.041 | +0.13% [-0.14, +0.45] (-0.5, +0.7) | - | - |

Row: job local-20261216-151255-2180729, NVIDIA H100 NVL (power cap 400 W, max SM clock 1785 MHz), driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80; `pause_lab/bench.py sweep results/pause_lab/sweep_prefill_24576.json --unit prefill --prefix 24576`; files changed during the run: none

## 3b. Prefill: cutting options, cost and pause latency (measured, 8,192-token prefix)

8,192 new tokens after 8,192; forwards of 4 layers as CUDA graphs, timed in 10 paired rounds (uncut, option, option, uncut) after a 10 s warm-up; added time = the round's ratio - 1, median [quartiles] (range); none2 is a second capture of the uncut forward (the noise floor). Pause requests at uniformly random times, 60 per configuration. SM clock during the measurement 1215 MHz [p5 1110, p95 1395], power 380 W.

| Configuration | GEMM pieces | Attention | Gates | Layer (ms) | Added time, median [quartiles] (range) | Pause median / p99 / max (µs) | n |
|---|---|---|---|---:|---|---|---:|
| none | - | q 1 | none | 19.844 | baseline | - | - |
| layer | - | q 1 | layer | 20.228 | +0.68% [-0.15, +2.79] (-1.3, +5.5) | 8,563 / 19,063 / 19,224 | 55 |
| kernel | - | q 1 | kernel | 19.954 | -0.01% [-0.34, +0.30] (-0.5, +1.0) | 2,186 / 7,372 / 7,996 | 60 |
| g4 | qkv 4, o 2, gu 16, down 8 | q 1 | piece | 19.788 | -0.84% [-1.47, -0.52] (-1.9, +0.2) | 250 / 7,819 / 7,873 | 60 |
| g8 | qkv 8, o 4, gu 32, down 16 | q 1 | piece | 21.372 | +7.34% [+6.02, +8.53] (+4.9, +9.8) | 591 / 6,364 / 6,548 | 60 |
| g16 | qkv 16, o 8, gu 64, down 32 | q 1 | piece | 23.930 | +19.26% [+18.61, +19.55] (+13.8, +20.8) | 101 / 6,930 / 7,666 | 60 |
| e8 | ew 8 | q 1 | piece | 20.195 | +1.91% [+1.36, +2.12] (+0.6, +2.5) | 1,548 / 6,023 / 6,198 | 60 |
| i | qkv i, o i, gu i, down i | q 1 | piece | 19.818 | -0.83% [-1.73, -0.60] (-3.9, -0.4) | 181 / 8,005 / 8,013 | 60 |
| i0 | qkv i0, o i0, gu i0, down i0 | q 1 | piece | 19.982 | +0.77% [+0.55, +1.11] (+0.1, +1.3) | 440 / 7,905 / 7,992 | 60 |
| q8 | - | q 8 | piece | 20.127 | +1.74% [+1.13, +2.17] (+0.1, +2.6) | 527 / 4,742 / 4,855 | 60 |
| q16 | - | q 16 | piece | 20.255 | +2.37% [+1.97, +2.64] (+1.6, +3.8) | 1,037 / 5,318 / 5,350 | 60 |
| q32 | - | q 32 | piece | 20.349 | +2.65% [+2.49, +3.17] (+1.4, +3.7) | 224 / 5,019 / 5,248 | 60 |
| q64 | - | q 64 | piece | 27.750 | +41.10% [+38.98, +41.62] (+36.3, +43.1) | 156 / 5,138 / 5,316 | 60 |
| qh32 | - | qh 32 | piece | 20.415 | +3.28% [+2.95, +3.78] (+2.1, +4.9) | 368 / 5,061 / 5,374 | 60 |
| qh64 | - | qh 64 | piece | 22.800 | +15.38% [+14.09, +15.92] (+12.8, +16.5) | 158 / 4,496 / 4,616 | 60 |
| q8kv8 | - | qkv 8 8 | piece | 24.197 | +20.49% [+19.60, +21.72] (+18.9, +22.6) | 154 / 4,905 / 5,150 | 60 |
| q16kv8 | - | qkv 16 8 | piece | 25.005 | +26.17% [+25.41, +26.87] (+22.4, +28.0) | 87 / 4,651 / 4,953 | 60 |
| q8kv16 | - | qkv 8 16 | piece | 26.543 | +32.80% [+32.06, +32.88] (+30.2, +33.6) | 100 / 5,198 / 5,499 | 60 |
| splits4 | - | splits 4 | none | 20.515 | +3.71% [+3.29, +4.10] (+2.2, +4.4) | - | - |
| splits8 | - | splits 8 | none | 20.682 | +3.43% [+2.54, +4.03] (+1.9, +4.8) | - | - |
| g8+e8+q32 | qkv 8, o 4, gu 32, down 16, ew 8 | q 32 | piece | 22.095 | +10.77% [+10.16, +11.16] (+8.7, +13.4) | 90 / 276 / 288 | 60 |
| g8+e8+q64 | qkv 8, o 4, gu 32, down 16, ew 8 | q 64 | piece | 28.404 | +45.01% [+44.06, +46.03] (+41.7, +46.7) | 95 / 297 / 325 | 60 |
| g8+e8+q16kv8 | qkv 8, o 4, gu 32, down 16, ew 8 | qkv 16 8 | piece | 25.995 | +32.23% [+31.65, +32.73] (+30.3, +33.3) | 65 / 278 / 286 | 60 |
| g16+e8+q16kv8 | qkv 16, o 8, gu 64, down 32, ew 8 | qkv 16 8 | piece | 28.272 | +43.75% [+41.99, +43.99] (+39.8, +44.6) | 61 / 116 / 116 | 60 |
| i+e8+q32 | qkv i, o i, gu i, down i, ew 8 | q 32 | piece | 20.659 | +4.40% [+3.77, +4.46] (+3.0, +4.8) | 74 / 312 / 312 | 60 |
| i0+e8+q32 | qkv i0, o i0, gu i0, down i0, ew 8 | q 32 | piece | 21.126 | +4.95% [+4.36, +6.44] (+3.2, +8.1) | 53 / 254 / 276 | 60 |
| i0+e8+q16kv8 | qkv i0, o i0, gu i0, down i0, ew 8 | qkv 16 8 | piece | 25.441 | +29.82% [+28.81, +30.28] (+27.8, +30.5) | 45 / 154 / 173 | 60 |
| none2 | - | q 1 | none | 19.990 | -0.02% [-0.37, +0.52] (-0.9, +2.5) | - | - |

Row: job local-20261216-152008-2183403, NVIDIA H100 NVL (power cap 400 W, max SM clock 1785 MHz), driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80; `pause_lab/bench.py sweep results/pause_lab/sweep_prefill_8192.json --unit prefill --prefix 8192`; files changed during the run: none

## 3c. Prefill: one wave of query tiles over 2-4 key ranges (measured, 24,576-token prefix, a separate run)

8,192 new tokens after 24,576; forwards of 4 layers as CUDA graphs, timed in 10 paired rounds (uncut, option, option, uncut) after a 10 s warm-up; added time = the round's ratio - 1, median [quartiles] (range); none2 is a second capture of the uncut forward (the noise floor). Pause requests at uniformly random times, 60 per configuration. SM clock during the measurement 1305 MHz [p5 1185, p95 1410], power 373 W.

| Configuration | GEMM pieces | Attention | Gates | Layer (ms) | Added time, median [quartiles] (range) | Pause median / p99 / max (µs) | n |
|---|---|---|---|---:|---|---|---:|
| none | - | q 1 | none | 29.729 | baseline | - | - |
| i+e8+q32 | qkv i, o i, gu i, down i, ew 8 | q 32 | piece | 30.676 | +3.41% [+3.20, +3.69] (+3.1, +4.5) | 135 / 605 / 626 | 60 |
| i+e8+q32kv2 | qkv i, o i, gu i, down i, ew 8 | qkv 32 2 | piece | 32.960 | +11.40% [+10.82, +11.71] (+10.6, +12.2) | 77 / 495 / 547 | 60 |
| i+e8+q32kv3 | qkv i, o i, gu i, down i, ew 8 | qkv 32 3 | piece | 33.517 | +13.36% [+13.13, +13.65] (+12.3, +14.6) | 72 / 282 / 288 | 60 |
| i+e8+q32kv4 | qkv i, o i, gu i, down i, ew 8 | qkv 32 4 | piece | 34.395 | +15.77% [+15.53, +15.99] (+14.7, +16.5) | 67 / 190 / 190 | 60 |
| g8+e8+q32kv4 | qkv 8, o 4, gu 32, down 16, ew 8 | qkv 32 4 | piece | 34.933 | +17.45% [+17.23, +18.49] (+17.1, +18.6) | 88 / 206 / 208 | 60 |
| none2 | - | q 1 | none | 29.900 | -0.25% [-0.52, +0.28] (-0.8, +1.1) | - | - |

Row: job local-20261216-153042-2192124, NVIDIA H100 NVL (power cap 400 W, max SM clock 1785 MHz), driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80; `pause_lab/bench.py sweep results/pause_lab/sweep_prefill_24576_kv.json --unit prefill --prefix 24576 --configs i+e8+q32,i+e8+q32kv2,i+e8+q32kv3,i+e8+q32kv4,g8+e8+q32kv4`; files changed during the run: none

## 3d. Prefill: one wave of query tiles over 2-4 key ranges (measured, 8,192-token prefix, a separate run)

8,192 new tokens after 8,192; forwards of 4 layers as CUDA graphs, timed in 10 paired rounds (uncut, option, option, uncut) after a 10 s warm-up; added time = the round's ratio - 1, median [quartiles] (range); none2 is a second capture of the uncut forward (the noise floor). Pause requests at uniformly random times, 60 per configuration. SM clock during the measurement 1245 MHz [p5 1110, p95 1380], power 380 W.

| Configuration | GEMM pieces | Attention | Gates | Layer (ms) | Added time, median [quartiles] (range) | Pause median / p99 / max (µs) | n |
|---|---|---|---|---:|---|---|---:|
| none | - | q 1 | none | 19.891 | baseline | - | - |
| i+e8+q32 | qkv i, o i, gu i, down i, ew 8 | q 32 | piece | 20.731 | +4.40% [+3.73, +4.84] (+3.0, +5.7) | 70 / 303 / 303 | 60 |
| i+e8+q32kv2 | qkv i, o i, gu i, down i, ew 8 | qkv 32 2 | piece | 22.197 | +11.21% [+10.26, +12.33] (+9.3, +13.6) | 58 / 257 / 258 | 60 |
| i+e8+q32kv3 | qkv i, o i, gu i, down i, ew 8 | qkv 32 3 | piece | 23.001 | +15.99% [+15.30, +16.63] (+14.2, +17.8) | 45 / 218 / 237 | 60 |
| i+e8+q32kv4 | qkv i, o i, gu i, down i, ew 8 | qkv 32 4 | piece | 23.617 | +18.99% [+18.87, +19.18] (+18.6, +19.4) | 47 / 240 / 264 | 60 |
| g8+e8+q32kv4 | qkv 8, o 4, gu 32, down 16, ew 8 | qkv 32 4 | piece | 24.764 | +25.31% [+23.89, +25.77] (+21.1, +26.6) | 62 / 181 / 192 | 60 |
| none2 | - | q 1 | none | 20.051 | -0.07% [-0.59, +0.19] (-1.1, +0.9) | - | - |

Row: job local-20261216-153342-2194451, NVIDIA H100 NVL (power cap 400 W, max SM clock 1785 MHz), driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80; `pause_lab/bench.py sweep results/pause_lab/sweep_prefill_8192_kv.json --unit prefill --prefix 8192 --configs i+e8+q32,i+e8+q32kv2,i+e8+q32kv3,i+e8+q32kv4,g8+e8+q32kv4`; files changed during the run: none

## 3e. Long prefill, stock cuts against the interruptible GEMM

Measured on board b. New sweeps use 4 layers per forward, 10 s warm-up and 24 paired rounds split around 512 requests per plan. A native thread holds the gate for 2 ms after the report. Δ% is added time against the same mode uncut, median [quartiles]. Pause is request to parked report, median / p99 / observed max. Counts exclude requests that arrived after the last gate. `none2` repeats the uncut control.

Stock row pieces for QKV / output / gate-up / down are 4 / 2 / 16 / 8 for `g4` and 8 / 4 / 32 / 16 for `g8`. `i` interrupts the GEMM on request. `e8` divides elementwise work into 8 pieces. `q32` divides queries into 32 chunks. `kv2` keeps the prefix as a single range and `kv4` divides it into three. The last range in each case covers the new keys with a causal mask. `kernel+q32` adds gates between exposed kernels and query chunks, leaving GEMMs whole. `g4+e8` and `i+e8` are controls with whole attention. Their measured waits include the entire remaining attention call when a request arrives during it.

### 32,768 tokens (8,192 after 24,576)

Graph `layer`, `g8+e8+q32`, `i+e8+q32` come from §3. The graph key-range cells for `i` and `g8+e8+q32kv4` come from §3c. These used 10 rounds, 60 requests and immediate release. Only the missing cells and new cost controls were timed here.

| Plan | Graph Δ% | Graph pause, µs (n) | Eager Δ% | Eager pause, µs (n) |
|---|---:|---:|---:|---:|
| `layer` | -0.16 [-0.31, +0.06] | 14,451 / 29,889 / 29,910 (57) | +0.14 [-0.09, +0.42] | 12,700 / 29,383 / 30,104 (468) |
| `kernel+q32` | +2.61 [+2.09, +2.96] | 373 / 5,051 / 5,587 (512) | +3.26 [+2.87, +3.67] | 356 / 5,161 / 5,574 (511) |
| `g4+e8+q32` | +1.69 [+1.50, +1.92] | 221 / 615 / 671 (512) | +2.72 [+2.30, +3.12] | 234 / 599 / 631 (512) |
| `g8+e8+q32` | +6.75 [+5.95, +7.38] | 168 / 632 / 637 (60) | +7.57 [+7.39, +7.97] | 147 / 611 / 646 (512) |
| `i+e8+q32` | +3.55 [+3.12, +3.78] | 127 / 591 / 595 (60) | +3.97 [+3.65, +4.32] | 145 / 616 / 676 (512) |
| `g4+e8+q32kv2` | +9.10 [+8.83, +9.27] | 160 / 526 / 556 (512) | +10.56 [+10.14, +10.69] | 170 / 531 / 558 (512) |
| `g8+e8+q32kv2` | +13.57 [+13.25, +14.07] | 128 / 525 / 560 (512) | +15.18 [+14.90, +15.41] | 133 / 528 / 585 (512) |
| `i+e8+q32kv2` | +11.40 [+10.82, +11.71] | 77 / 495 / 547 (60) | +12.05 [+11.87, +12.55] | 110 / 545 / 560 (512) |
| `g4+e8+q32kv4` | +13.32 [+13.02, +13.45] | 99 / 312 / 408 (512) | +15.86 [+15.65, +16.08] | 99 / 316 / 389 (512) |
| `g8+e8+q32kv4` | +17.45 [+17.23, +18.49] | 88 / 206 / 208 (60) | +20.90 [+20.38, +21.38] | 90 / 198 / 206 (512) |
| `i+e8+q32kv4` | +15.77 [+15.53, +15.99] | 67 / 190 / 190 (60) | +18.95 [+18.41, +19.40] | 69 / 250 / 288 (512) |
| `g4+e8` | -1.02 [-1.50, -0.73] | 3,826 / 17,053 / 17,464 (512) | -0.47 [-0.77, -0.24] | 4,069 / 17,099 / 17,558 (512) |
| `i+e8` | +0.40 [+0.02, +0.60] | 3,465 / 17,676 / 18,518 (512) | +0.61 [+0.50, +1.02] | 2,276 / 17,164 / 17,494 (512) |
| `none2` | +0.01 [-0.15, +0.15] | – | -0.06 [-0.26, +0.11] | – |

Time in ms. GPU columns are median per layer. CPU time is median [quartiles] to enqueue the first eager layer on an empty stream, then the median per layer through the last launch. After release counts eager trials in which enqueue returned after gate release, out of observed parks. This includes time submitting the rest of the forward. The final columns come from separate eager traces. They count calls that **started** after the preceding GPU operation ended and the longest such delay.

| Plan | GPU graph | GPU eager | CPU first | CPU all / layers | After release | Ops / layer | Late / matched | Max late, µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 29.980 | 30.027 | 0.56 [0.55, 0.58] | 0.29 | – | 15 | 0 / 295 | 0.00 |
| `kernel+q32` | 30.854 | 31.114 | 1.93 [1.92, 1.94] | 1.62 | 7 / 511 | 120 | 0 / 2,395 | 0.00 |
| `g4+e8+q32` | 30.471 | 30.834 | 2.80 [2.79, 2.82] | 2.48 | 24 / 512 | 254 | 6 / 5,075 | 13.88 |
| `g8+e8+q32` | 31.695 | 32.285 | 3.20 [3.19, 3.22] | 6.48 | 89 / 512 | 314 | 5 / 6,275 | 19.88 |
| `i+e8+q32` | 30.786 | 31.261 | 2.48 [2.46, 2.50] | 2.16 | 20 / 512 | 210 | 6 / 4,195 | 22.58 |
| `g4+e8+q32kv2` | 32.522 | 32.965 | 4.52 [4.50, 4.54] | 10.49 | 144 / 512 | 382 | 5 / 7,635 | 10.18 |
| `g8+e8+q32kv2` | 33.848 | 34.406 | 4.93 [4.90, 4.96] | 14.59 | 230 / 512 | 442 | 5 / 8,835 | 5.89 |
| `i+e8+q32kv2` | 32.960 | 33.674 | 4.20 [4.18, 4.24] | 7.88 | 127 / 512 | 338 | 5 / 6,755 | 13.73 |
| `g4+e8+q32kv4` | 33.786 | 34.543 | 7.98 [7.93, 8.06] | 20.09 | 300 / 512 | 638 | 5 / 12,755 | 15.11 |
| `g8+e8+q32kv4` | 34.933 | 36.007 | 8.37 [8.30, 8.45] | 22.06 | 313 / 512 | 698 | 8 / 13,955 | 525.90 |
| `i+e8+q32kv4` | 34.395 | 35.555 | 7.67 [7.60, 7.72] | 19.67 | 259 / 512 | 594 | 5 / 11,875 | 13.22 |
| `g4+e8` | 29.664 | 29.884 | 1.47 [1.46, 1.48] | 1.19 | 0 / 512 | 161 | 5 / 3,215 | 6.73 |
| `i+e8` | 30.072 | 30.263 | 1.16 [1.15, 1.17] | 0.88 | 0 / 512 | 117 | 4 / 2,335 | 6.29 |

5 traces per plan of 4 layers. 0 unmatched transitions. At 7 transitions the previous GPU operation ended during the next CUDA API call (largest gap 6.95 µs). The longest gap between consecutive operations, including device scheduling, was 536.68 µs.

### 40,952 tokens (8,184 after 32,768)

| Plan | Graph Δ% | Graph pause, µs (n) | Eager Δ% | Eager pause, µs (n) |
|---|---:|---:|---:|---:|
| `layer` | -0.03 [-0.52, +0.41] | 15,497 / 34,402 / 35,172 (473) | -0.25 [-0.58, +0.13] | 15,341 / 34,790 / 36,406 (473) |
| `kernel+q32` | +2.06 [+1.81, +2.63] | 446 / 5,036 / 5,405 (512) | +2.78 [+2.39, +3.49] | 427 / 4,885 / 5,606 (512) |
| `g4+e8+q32` | +0.15 [-0.21, +0.38] | 285 / 758 / 811 (512) | +0.44 [-0.02, +0.92] | 272 / 761 / 836 (512) |
| `g8+e8+q32` | +3.88 [+3.42, +4.41] | 176 / 763 / 807 (511) | +4.66 [+3.98, +5.28] | 186 / 752 / 788 (512) |
| `i+e8+q32` | +2.75 [+2.22, +3.38] | 175 / 762 / 865 (512) | +3.45 [+2.91, +4.14] | 208 / 793 / 831 (512) |
| `g4+e8+q32kv2` | +7.78 [+7.45, +8.17] | 210 / 708 / 742 (511) | +9.06 [+8.47, +9.73] | 214 / 708 / 734 (512) |
| `g8+e8+q32kv2` | +12.21 [+10.35, +13.15] | 145 / 699 / 713 (512) | +13.07 [+11.35, +13.65] | 149 / 683 / 718 (512) |
| `i+e8+q32kv2` | +11.31 [+10.31, +13.20] | 140 / 727 / 779 (512) | +11.81 [+11.00, +13.67] | 154 / 715 / 730 (512) |
| `g4+e8+q32kv4` | +11.32 [+10.59, +12.06] | 110 / 328 / 367 (512) | +12.79 [+11.38, +13.84] | 116 / 330 / 422 (512) |
| `g8+e8+q32kv4` | +13.93 [+13.06, +15.75] | 107 / 242 / 260 (511) | +14.41 [+13.59, +16.85] | 113 / 253 / 272 (512) |
| `i+e8+q32kv4` | +13.10 [+12.08, +14.55] | 83 / 252 / 268 (512) | +15.40 [+14.31, +16.47] | 86 / 258 / 272 (511) |
| `g4+e8` | -2.38 [-2.97, -2.10] | 6,686 / 21,845 / 22,917 (511) | -2.28 [-2.67, -1.62] | 6,663 / 22,461 / 22,825 (511) |
| `i+e8` | -0.12 [-0.46, +0.31] | 4,312 / 22,666 / 24,018 (512) | +0.32 [-0.05, +1.01] | 4,689 / 22,406 / 23,821 (512) |
| `none2` | -0.07 [-0.55, +0.54] | – | +0.40 [-0.35, +0.74] | – |

Time in ms. GPU columns are median per layer. CPU time is median [quartiles] to enqueue the first eager layer on an empty stream, then the median per layer through the last launch. After release counts eager trials in which enqueue returned after gate release, out of observed parks. This includes time submitting the rest of the forward. The final columns come from separate eager traces. They count calls that **started** after the preceding GPU operation ended and the longest such delay.

| Plan | GPU graph | GPU eager | CPU first | CPU all / layers | After release | Ops / layer | Late / matched | Max late, µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 35.454 | 35.476 | 0.58 [0.57, 0.60] | 0.30 | – | 15 | 0 / 295 | 0.00 |
| `kernel+q32` | 36.354 | 36.485 | 1.93 [1.91, 1.95] | 1.61 | 2 / 512 | 120 | 0 / 2,395 | 0.00 |
| `g4+e8+q32` | 35.463 | 35.617 | 2.81 [2.79, 2.84] | 2.48 | 16 / 512 | 254 | 7 / 5,075 | 27.32 |
| `g8+e8+q32` | 36.857 | 37.086 | 3.21 [3.19, 3.23] | 7.72 | 93 / 512 | 314 | 5 / 6,275 | 28.00 |
| `i+e8+q32` | 36.377 | 36.717 | 2.49 [2.47, 2.52] | 2.15 | 12 / 512 | 210 | 5 / 4,195 | 12.52 |
| `g4+e8+q32kv2` | 38.159 | 38.520 | 4.48 [4.45, 4.53] | 12.32 | 146 / 512 | 382 | 4 / 7,635 | 12.16 |
| `g8+e8+q32kv2` | 39.548 | 39.849 | 4.88 [4.86, 4.95] | 17.36 | 236 / 512 | 442 | 5 / 8,835 | 10.21 |
| `i+e8+q32kv2` | 39.610 | 39.826 | 4.16 [4.13, 4.20] | 9.33 | 129 / 512 | 338 | 5 / 6,755 | 15.46 |
| `g4+e8+q32kv4` | 39.295 | 39.664 | 7.94 [7.85, 8.01] | 23.25 | 299 / 512 | 638 | 6 / 12,755 | 14.49 |
| `g8+e8+q32kv4` | 40.401 | 40.693 | 8.31 [8.24, 8.36] | 25.36 | 315 / 512 | 698 | 6 / 13,955 | 1247.95 |
| `i+e8+q32kv4` | 40.058 | 40.640 | 7.59 [7.53, 7.65] | 22.56 | 261 / 511 | 594 | 6 / 11,875 | 15.01 |
| `g4+e8` | 34.542 | 34.663 | 1.50 [1.49, 1.53] | 1.20 | 0 / 511 | 161 | 4 / 3,215 | 14.92 |
| `i+e8` | 35.493 | 35.653 | 1.18 [1.17, 1.20] | 0.88 | 0 / 512 | 117 | 5 / 2,335 | 8.55 |

5 traces per plan of 4 layers. 0 unmatched transitions. At 7 transitions the previous GPU operation ended during the next CUDA API call (largest gap 8.26 µs). The longest gap between consecutive operations, including device scheduling, was 1259.85 µs.

### 40,960 tokens (8,192 after 32,768)

| Plan | Graph Δ% | Graph pause, µs (n) | Eager Δ% | Eager pause, µs (n) |
|---|---:|---:|---:|---:|
| `layer` | -0.06 [-0.36, +0.32] | 15,470 / 34,048 / 36,375 (476) | +0.12 [-0.41, +0.43] | 15,225 / 34,189 / 35,909 (473) |
| `kernel+q32` | +3.02 [+2.67, +3.39] | 383 / 5,143 / 5,355 (512) | +3.28 [+2.88, +3.70] | 474 / 5,110 / 5,571 (512) |
| `g4+e8+q32` | +1.05 [+0.85, +1.25] | 286 / 750 / 830 (512) | +1.67 [+1.18, +1.95] | 274 / 757 / 785 (512) |
| `g8+e8+q32` | +4.97 [+4.45, +5.40] | 187 / 753 / 811 (512) | +5.81 [+5.24, +6.26] | 181 / 765 / 795 (512) |
| `i+e8+q32` | +2.74 [+2.46, +2.98] | 208 / 781 / 821 (512) | +3.83 [+3.58, +3.92] | 204 / 764 / 799 (512) |
| `g4+e8+q32kv2` | +9.10 [+8.65, +9.44] | 229 / 695 / 734 (512) | +10.25 [+9.63, +10.98] | 216 / 685 / 723 (512) |
| `g8+e8+q32kv2` | +13.26 [+12.25, +13.85] | 150 / 696 / 745 (512) | +13.83 [+12.29, +15.21] | 147 / 711 / 733 (512) |
| `i+e8+q32kv2` | +11.58 [+10.71, +13.21] | 171 / 716 / 747 (510) | +13.09 [+12.11, +14.84] | 180 / 721 / 752 (512) |
| `g4+e8+q32kv4` | +11.87 [+11.31, +12.91] | 116 / 321 / 379 (512) | +14.39 [+12.63, +15.61] | 124 / 331 / 408 (512) |
| `g8+e8+q32kv4` | +16.62 [+15.55, +17.10] | 102 / 247 / 252 (511) | +16.21 [+15.66, +18.30] | 105 / 249 / 259 (512) |
| `i+e8+q32kv4` | +14.56 [+13.02, +15.80] | 83 / 255 / 271 (511) | +15.81 [+14.60, +17.31] | 86 / 262 / 270 (512) |
| `g4+e8` | -1.37 [-1.52, -1.16] | 6,384 / 21,883 / 22,275 (512) | -0.85 [-1.07, -0.46] | 6,315 / 21,769 / 22,366 (512) |
| `i+e8` | +0.18 [-0.15, +0.47] | 4,641 / 22,385 / 23,553 (512) | +0.90 [+0.36, +1.20] | 4,418 / 22,282 / 23,632 (512) |
| `none2` | -0.10 [-0.44, +0.17] | – | -0.17 [-0.47, +0.18] | – |

Time in ms. GPU columns are median per layer. CPU time is median [quartiles] to enqueue the first eager layer on an empty stream, then the median per layer through the last launch. After release counts eager trials in which enqueue returned after gate release, out of observed parks. This includes time submitting the rest of the forward. The final columns come from separate eager traces. They count calls that **started** after the preceding GPU operation ended and the longest such delay.

| Plan | GPU graph | GPU eager | CPU first | CPU all / layers | After release | Ops / layer | Late / matched | Max late, µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 35.004 | 35.056 | 0.56 [0.55, 0.57] | 0.29 | – | 15 | 0 / 295 | 0.00 |
| `kernel+q32` | 36.067 | 36.214 | 1.91 [1.90, 1.92] | 1.60 | 2 / 512 | 120 | 0 / 2,395 | 0.00 |
| `g4+e8+q32` | 35.373 | 35.641 | 2.78 [2.77, 2.80] | 2.47 | 17 / 512 | 254 | 6 / 5,075 | 19.79 |
| `g8+e8+q32` | 36.729 | 37.045 | 3.19 [3.18, 3.24] | 7.70 | 93 / 512 | 314 | 5 / 6,275 | 13.25 |
| `i+e8+q32` | 36.042 | 36.404 | 2.47 [2.45, 2.49] | 2.15 | 14 / 512 | 210 | 5 / 4,195 | 12.38 |
| `g4+e8+q32kv2` | 38.116 | 38.472 | 4.48 [4.46, 4.51] | 12.34 | 144 / 512 | 382 | 6 / 7,635 | 24.13 |
| `g8+e8+q32kv2` | 39.609 | 39.684 | 4.88 [4.86, 4.91] | 17.29 | 236 / 512 | 442 | 5 / 8,835 | 8.88 |
| `i+e8+q32kv2` | 39.275 | 39.662 | 4.16 [4.13, 4.19] | 9.31 | 126 / 512 | 338 | 6 / 6,755 | 15.86 |
| `g4+e8+q32kv4` | 39.097 | 39.760 | 7.91 [7.87, 7.95] | 23.30 | 301 / 512 | 638 | 5 / 12,755 | 15.49 |
| `g8+e8+q32kv4` | 40.467 | 40.940 | 8.30 [8.27, 8.35] | 25.52 | 313 / 512 | 698 | 8 / 13,955 | 1065.58 |
| `i+e8+q32kv4` | 39.963 | 40.335 | 7.59 [7.54, 7.66] | 22.51 | 262 / 512 | 594 | 5 / 11,875 | 13.61 |
| `g4+e8` | 34.543 | 34.730 | 1.47 [1.46, 1.48] | 1.20 | 0 / 512 | 161 | 5 / 3,215 | 7.86 |
| `i+e8` | 35.128 | 35.361 | 1.16 [1.15, 1.18] | 0.88 | 0 / 512 | 117 | 5 / 2,335 | 11.33 |

5 traces per plan of 4 layers. 0 unmatched transitions. At 4 transitions the previous GPU operation ended during the next CUDA API call (largest gap 7.39 µs). The longest gap between consecutive operations, including device scheduling, was 1076.11 µs.

### Earlier cutting options at 40,952 tokens

10 paired rounds and 60 requests per gated plan. At 8,184 rows `i` uses the same tile as `i0`. The heuristic `qh64` already changed the output in §2 and is excluded.

| Plan | Graph Δ% | Graph pause, µs (n) | Eager Δ% | Eager pause, µs (n) |
|---|---:|---:|---:|---:|
| `kernel` | +0.19 [-0.18, +0.52] | 3,333 / 23,099 / 23,748 (60) | +0.25 [-0.37, +0.71] | 3,726 / 23,096 / 23,201 (60) |
| `g4` | -3.73 [-3.95, -3.39] | 4,232 / 21,206 / 21,489 (60) | -3.11 [-3.33, -2.85] | 4,092 / 21,801 / 22,400 (60) |
| `g8` | +0.92 [+0.53, +1.06] | 6,909 / 20,921 / 21,137 (60) | +1.40 [+0.78, +1.72] | 6,684 / 21,604 / 21,711 (60) |
| `g16` | +8.52 [+8.13, +9.06] | 2,704 / 22,837 / 23,159 (60) | +8.24 [+7.94, +8.72] | 1,991 / 22,438 / 23,305 (60) |
| `e8` | +1.04 [+0.24, +1.36] | 5,363 / 20,936 / 21,381 (60) | +1.54 [+1.03, +1.82] | 5,243 / 21,720 / 22,513 (60) |
| `i` | -0.90 [-1.10, -0.55] | 3,767 / 22,667 / 22,679 (60) | -0.57 [-0.87, -0.27] | 4,525 / 22,273 / 22,971 (60) |
| `q8` | +1.61 [+0.94, +1.83] | 1,678 / 4,932 / 4,984 (60) | +1.62 [+1.06, +1.91] | 1,552 / 4,205 / 4,232 (60) |
| `q16` | +1.53 [+1.17, +2.39] | 811 / 4,546 / 4,979 (60) | +1.97 [+1.54, +2.72] | 1,044 / 5,065 / 5,426 (60) |
| `q32` | +2.56 [+2.07, +3.03] | 516 / 4,810 / 5,023 (60) | +2.89 [+2.68, +3.58] | 532 / 3,849 / 4,347 (60) |
| `q64` | +52.99 [+52.59, +53.80] | 334 / 5,150 / 5,493 (60) | +52.84 [+51.75, +53.98] | 388 / 4,754 / 4,881 (60) |
| `qh32` | +2.66 [+2.27, +3.34] | 466 / 3,385 / 4,136 (60) | +2.43 [+1.51, +3.23] | 430 / 3,813 / 5,063 (60) |
| `q8kv8` | +15.66 [+15.30, +16.96] | 292 / 3,718 / 5,612 (60) | +16.04 [+14.84, +16.72] | 236 / 5,405 / 5,659 (60) |
| `q16kv8` | +17.56 [+15.50, +18.18] | 161 / 3,973 / 4,061 (59) | +18.62 [+17.99, +19.30] | 149 / 4,862 / 5,150 (60) |
| `q8kv16` | +25.08 [+24.62, +25.30] | 163 / 4,988 / 5,291 (60) | +26.51 [+26.37, +26.92] | 201 / 4,978 / 5,397 (60) |
| `splits4` | +6.65 [+6.32, +6.83] | 17,620 / 35,539 / 35,744 (55) | +7.11 [+6.44, +7.43] | 17,235 / 37,226 / 37,588 (54) |
| `splits8` | +6.80 [+6.54, +7.19] | 18,175 / 37,589 / 38,462 (60) | +6.68 [+6.41, +7.15] | 18,314 / 37,414 / 38,514 (60) |
| `g8+e8+q64` | +51.32 [+50.53, +52.07] | 183 / 627 / 642 (60) | +52.53 [+50.91, +53.35] | 196 / 627 / 642 (60) |
| `g8+e8+q16kv8` | +17.58 [+16.58, +18.20] | 94 / 237 / 243 (60) | +18.87 [+18.66, +18.99] | 106 / 208 / 215 (60) |
| `g16+e8+q16kv8` | +24.22 [+23.75, +24.91] | 98 / 261 / 323 (60) | +26.81 [+26.23, +27.27] | 83 / 229 / 233 (60) |
| `i0+e8+q16kv8` | +17.72 [+16.23, +18.26] | 103 / 243 / 256 (60) | +19.08 [+18.91, +19.18] | 76 / 222 / 227 (59) |
| `i+e8+q32kv3` | +12.95 [+11.85, +15.16] | 85 / 370 / 390 (58) | +15.05 [+13.62, +16.19] | 116 / 389 / 400 (60) |
| `none2` | +0.24 [-0.24, +0.38] | – | +0.33 [-0.14, +0.58] | – |

### Why a gate after each kernel is insufficient

For `kernel+q32`, attribute each observed wait of at least 1 ms to the operation before the reporting gate. Counts include time for the host to notice the report. The final column repeats the threshold check for the stock `g4+e8+q32` plan.

| Context | Mode | At least 1 ms / parks | QKV | Output | Gate-up | Down | Other | Longest after | `g4` at least 1 ms / parks |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| 32,768 | graph | 92 / 512 | 1 | 0 | 75 | 16 | 0 | gate-up | 0 / 512 |
| 32,768 | eager | 95 / 511 | 3 | 0 | 79 | 13 | 0 | gate-up | 0 / 512 |
| 40,952 | graph | 76 / 512 | 1 | 0 | 57 | 18 | 0 | gate-up | 0 / 512 |
| 40,952 | eager | 74 / 512 | 2 | 0 | 57 | 15 | 0 | gate-up | 0 / 512 |
| 40,960 | graph | 74 / 512 | 0 | 0 | 61 | 13 | 0 | gate-up | 0 / 512 |
| 40,960 | eager | 81 / 512 | 2 | 0 | 63 | 16 | 0 | gate-up | 0 / 512 |

Across these shapes and modes, 0 of 3,072 observed `g4+e8+q32` parks took at least 1 ms. These trials sample different workloads and do not establish a deadline.

### Did the cost ranking change during the run?

Difference in median added time, in percentage points, for `i+e8+q32` minus the same plan with stock pieces. A negative value favors `i`. The timing blocks bracket the pause trials. The last column gives the pooled difference and a descriptive 95% bootstrap interval from 10,000 resamples of rounds within each block. Plans in one job share the resampled rounds. Separate jobs use independent samples, so that interval misses any systematic drift between jobs.

| Context | Mode | Stock | Same job | Before | After | Pooled [interval] |
|---:|---|---|---|---:|---:|---:|
| 32,768 | graph | `g4` | no | +1.58 | +1.88 | +1.86 [+1.38, +2.16] |
| 32,768 | graph | `g8` | yes | -4.10 | -3.13 | -3.20 [-4.02, -2.29] |
| 32,768 | eager | `g4` | yes | +1.21 | +1.32 | +1.25 [+0.83, +1.82] |
| 32,768 | eager | `g8` | yes | -3.48 | -3.70 | -3.60 [-3.97, -3.29] |
| 40,952 | graph | `g4` | yes | +2.67 | +2.40 | +2.59 [+2.13, +3.14] |
| 40,952 | graph | `g8` | yes | -1.03 | -1.51 | -1.14 [-1.68, -0.68] |
| 40,952 | eager | `g4` | yes | +3.32 | +2.81 | +3.01 [+2.45, +3.74] |
| 40,952 | eager | `g8` | yes | -1.08 | -1.35 | -1.21 [-1.73, -0.33] |
| 40,960 | graph | `g4` | yes | +1.77 | +1.62 | +1.69 [+1.38, +1.94] |
| 40,960 | graph | `g8` | yes | -1.76 | -2.65 | -2.24 [-2.70, -1.89] |
| 40,960 | eager | `g4` | yes | +2.04 | +2.50 | +2.16 [+1.83, +2.48] |
| 40,960 | eager | `g8` | yes | -2.29 | -1.82 | -1.98 [-2.46, -1.69] |

### Did eager submission leave the GPU waiting?

The original traces used the same plan order at each context. The shuffled check changed the order. The by-round check kept the original order and restarted profiling between rounds. Each row counts late calls over matched transitions. The percentage is the sum of those delays divided by the sum of the GPU spans. The last columns locate the longest late call by forward number and the UTC start of that forward. All times include profiling overhead.

| Context | Trace | Late / matched | % of span | Max late, µs | Max GPU gap, µs | Plan | Forward | UTC start |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 32,768 | original | 59 / 85,595 | 0.0116% | 525.90 | 536.68 | `g8+e8+q32kv4` | 37 / 65 | 2026-12-16T19:44:31.939+00:00 |
| 40,952 | original | 58 / 85,595 | 0.0185% | 1,247.95 | 1,259.85 | `g8+e8+q32kv4` | 37 / 65 | 2026-12-16T19:44:00.033+00:00 |
| 40,960 | original | 61 / 85,595 | 0.0176% | 1,065.58 | 1,076.11 | `g8+e8+q32kv4` | 37 / 65 | 2026-12-16T19:45:05.783+00:00 |
| 40,960 | shuffled | 23 / 85,595 | 0.0015% | 22.18 | 41.86 | `i+e8` | 5 / 65 | 2026-12-16T19:47:15.592+00:00 |
| 40,960 | by round | 23 / 85,595 | 0.0017% | 13.79 | 19.39 | `g4+e8+q32` | 14 / 65 | 2026-12-16T20:29:46.082+00:00 |

**Retracted.** Job local-20261216-194731-2431556 (`long_trace_blocks.json`) saved all traces after the last profiler stopped. 52 of 65 forwards had zero GPU duration. That job is excluded throughout. The corrected script saves each round immediately and rejects empty spans and zero-duration attention kernels.

### Correctness of the long-prefill runs

Against eager uncut, the first layer’s attention and the hidden, residual and new KV bytes after two layers. Key-range columns give the largest absolute difference across those plans. The final columns count actual parks followed by a byte match against the same plan unpaused, out of all requests. A late request may miss the last gate.

| Context | Set | No key ranges, exact | Key plans | Attention Δ (ref max) | Hidden Δ (ref max) | Graph | Eager |
|---:|---|---:|---:|---:|---:|---:|---:|
| 32,768 | grid | 7 / 7 | 6 | 0.0019531 (0.0625) | 1.969 (24.5) | 78 / 78 | 77 / 78 |
| 40,952 | grid | 7 / 7 | 6 | 0.0018311 (0.05225) | 2.023 (24.75) | 78 / 78 | 78 / 78 |
| 40,960 | grid | 7 / 7 | 6 | 0.0018311 (0.05225) | 2.023 (24.75) | 78 / 78 | 77 / 78 |
| 40,952 | controls | 14 / 14 | 7 | 0.0018311 (0.05225) | 1.891 (24.75) | 63 / 63 | 63 / 63 |

Key-range maximum differences as fractions of the uncut peak across the grids were 3.03%–3.50% for attention and 7.32%–8.18% for hidden. The earlier §2b run at a nonempty prefix gave 3.03%–3.17% and 7.53%–8.23%. Its largest absolute attention difference was 0.0019836.
At the same prefix both absolute maxima matched the earlier measurements for 3 of 3 shared key-range plans.

Every graph replay matched its eager plan. Changing only the GEMM plan preserved all bytes at a fixed attention partition. All 594 requests matched the unpaused output, including 592 actual parks. Every plan tested with requests parked in each mode.

Independent spot check on the first layer, using the uncut FP8 inputs. The CPU restores logical key order and computes causal attention in FP64 for the first and last query, both sides of the first and last chunk boundaries and one head per KV group. RMS errors are relative to the sampled reference RMS. The key column gives the range over all key plans. Maxima are absolute errors.

| Context | Set | Rows × heads | Uncut RMS error | Keys RMS error | Max uncut / keys |
|---:|---|---:|---:|---:|---:|
| 32,768 | grid | 6 × 8 | 2.55% | 2.50%–2.54% | 0.00105 / 0.0011507 |
| 40,952 | grid | 6 × 8 | 2.47% | 2.49%–2.49% | 0.0010499 / 0.0010499 |
| 40,960 | grid | 6 × 8 | 2.48% | 2.47%–2.47% | 0.0010499 / 0.0010499 |
| 40,952 | controls | 6 × 8 | 2.47% | 2.47%–2.51% | 0.0010499 / 0.00096889 |

### Stopping FA3 at tile boundaries (estimate only)

The measured cost controls keep attention whole and cut only the GEMMs and elementwise work. They estimate the always-paid layer cost **if** checking the stop word and dispatching a no-op resume have negligible cost. FA3 share is its measured fraction of the uncut eager GPU span. The time of the longest query chunk in each profiled layer estimates a full tile’s drain time. The last column reports median / max of these layer maxima across the single-range query cuts.

| Context | Graph Δ% g4+e8 | Graph Δ% i+e8 | Eager Δ% g4+e8 | Eager Δ% i+e8 | FA3 share | Wave, µs |
|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | -1.02 [-1.50, -0.73] | +0.40 [+0.02, +0.60] | -0.47 [-0.77, -0.24] | +0.61 [+0.50, +1.02] | 59.9% | 654 / 701 |
| 40,952 | -2.38 [-2.97, -2.10] | -0.12 [-0.46, +0.31] | -2.28 [-2.67, -1.62] | +0.32 [-0.05, +1.01] | 65.3% | 811 / 889 |
| 40,960 | -1.37 [-1.52, -1.16] | +0.18 [-0.15, +0.47] | -0.85 [-1.07, -0.46] | +0.90 [+0.36, +1.20] | 65.7% | 812 / 872 |

Check against measured `q32` parks with one key range. The gate immediately following each FA3 launch identifies requests during attention, up to the time taken by the gate itself. The other requests give a check on how much the remaining kernels could delay a park. The estimated worst wait takes the larger of the slowest profiled wave above and the largest observed wait outside attention for each plan. It assumes one outstanding tile per worker and negligible stop overhead. Values are graph / eager in µs. These are sample maxima and estimates, with no worst-case guarantee.

| Context | `g4` attention | `g4` other | `g4` estimate | `i` attention | `i` other | `i` estimate |
|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 671 / 631 | 405 / 411 | 701 / 701 | 595 / 676 | 226 / 271 | 701 / 701 |
| 40,952 | 811 / 836 | 392 / 408 | 889 / 889 | 865 / 831 | 155 / 147 | 889 / 889 |
| 40,960 | 830 / 785 | 364 / 392 | 872 / 872 | 821 / 799 | 270 / 287 | 872 / 872 |

Estimated room for a stop check on eager launches. Saving is the difference of the two measured median layer costs with and without query cuts. Dividing by the uncut FA3 fraction estimates how much extra time FA3, the gate and the empty resume could take together before losing that saving, relative to whole FA3. This assumes unchanged time outside attention.

| Context | Saved points, `g4` | Allowance, `g4` | Saved points, `i` | Allowance, `i` |
|---:|---:|---:|---:|---:|
| 32,768 | 3.19 | 5.3% | 3.36 | 5.6% |
| 40,952 | 2.72 | 4.2% | 3.14 | 4.8% |
| 40,960 | 2.52 | 3.8% | 2.93 | 4.5% |

### Long-prefill jobs

NVIDIA H100 NVL, board b, 400 W limit, driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80. The clock and power are medians.

| Context | Measurement | Job | SM MHz | W |
|---:|---|---|---:|---:|
| 32,768 | check | local-20261216-194049-2429351 | – | – |
| 32,768 | graph | local-20261216-203010-2452213 | 1290 | 380 |
| 32,768 | eager | local-20261216-203939-2456968 | 1305 | 377 |
| 32,768 | trace | local-20261216-194411-2430657 | 1305 | 377 |
| 40,952 | check | local-20261216-194026-2429114 | – | – |
| 40,952 | graph | local-20261216-194819-2431752 | 1305 | 375 |
| 40,952 | eager | local-20261216-200842-2441690 | 1305 | 375 |
| 40,952 | trace | local-20261216-194336-2430564 | 1320 | 374 |
| 40,960 | check | local-20261216-194110-2429572 | – | – |
| 40,960 | graph | local-20261216-205734-2465341 | 1305 | 376 |
| 40,960 | eager | local-20261216-211749-2473992 | 1305 | 375 |
| 40,960 | trace | local-20261216-194442-2430734 | 1305 | 375 |
| 40,952 | check controls | local-20261216-194134-2429802 | – | – |
| 40,952 | graph controls | local-20261216-213825-2484483 | 1275 | 372 |
| 40,952 | eager controls | local-20261216-214420-2486723 | 1275 | 371 |
| 40,960 | trace shuffled | local-20261216-194656-2431364 | 1305 | 374 |
| 40,960 | trace by round | local-20261216-202925-2451862 | 1320 | 371 |

We saw 0 forwards longer than 500 ms in the new sweeps and valid traces. This includes sweep warm-up and pause trials. All timings in those runs were retained.

Reduced prefill checks under compute-sanitizer. The initial job failed on FA3 output shape validation when a rounded boundary exceeded the reduced query count. Completed checks include the uncut reference.

| Check | Job | Tool | Errors | Exit | Queries | Plans checked |
|---|---|---|---:|---:|---:|---:|
| short tail initial | local-20261216-182615-2399859 | memcheck | 0 | 1 | – | – |
| short tail corrected | local-20261216-182640-2399963 | memcheck | 0 | 0 | 1016 | 5 |
| final grid reduced | local-20261216-193945-2428883 | memcheck | 0 | 0 | 1016 | 14 |

### Launches behind a parked QKV gate (measured)

7 randomized rounds. First prefill, 8,192 tokens after 0. Mixed runs 64 lab layers with 8 weight sets cycled, gates after each GEMM and attention. Of 1,152 host calls, 1,149 follow the first gate. The other cases run QKV, its gate and the indicated number of extra gates. Each graph submits the same work in one replay. All 182 trials matched their unpaused output byte for byte.

Host time through the last launch, ms, median [quartiles]. The last column omits both observers.

| Work | No park | 2 ms | 20 ms | 100 ms | 100 ms alone |
|---|---:|---:|---:|---:|---:|
| Mixed, eager | 154.828 [154.323, 155.198] | 175.630 [169.932, 180.749] | 176.789 [175.789, 178.729] | 254.732 [253.641, 256.054] | 254.612 [253.735, 255.064] |
| Mixed, graph | 0.042 [0.038, 0.042] | 0.046 [0.045, 0.049] | 0.050 [0.046, 0.099] | 0.047 [0.040, 0.098] | – |
| 256 gates, eager | 1.369 [1.327, 1.402] | 1.415 [1.365, 1.416] | 1.436 [1.361, 1.453] | 1.396 [1.325, 1.479] | – |
| 1,100 gates, eager | 5.595 [5.495, 5.606] | 5.623 [5.497, 5.686] | 21.748 [21.724, 21.773] | 101.800 [101.770, 101.876] | 101.747 [101.733, 101.805] |
| 1,100 gates, graph | 0.040 [0.039, 0.042] | 0.049 [0.035, 0.058] | 0.047 [0.044, 0.092] | 0.049 [0.040, 0.103] | – |
| 4,096 gates, eager | 20.504 [20.407, 20.528] | 20.634 [20.567, 20.746] | 36.989 [36.978, 37.124] | 117.070 [117.056, 117.128] | – |

Per trial, take the launch call that overlapped the park longest. Time inside the park is median [quartiles]. Wall and thread CPU times cover that entire call, including any wait after release. Zero if no overlap. Returned counts all calls finished by release. Other values are medians.

| Work | Hold, ms | Returned | Launch overlap, µs | Wall / CPU, µs | Final sync overlap, µs |
|---|---:|---:|---:|---:|---:|
| Mixed, eager | 2 | 207 | 75 [67, 80] | 75 / 73 | 0 |
| Mixed, eager | 20 | 970 | 5,328 [5,069, 5,419] | 5,343 / 5,344 | 0 |
| Mixed, eager | 100 | 970 | 85,503 [85,231, 85,626] | 85,545 / 85,548 | 0 |
| Mixed, graph | 2 | 1 | 0 [0, 0] | 0 / 0 | 2,000 |
| Mixed, graph | 20 | 1 | 0 [0, 0] | 0 / 0 | 20,000 |
| Mixed, graph | 100 | 1 | 0 [0, 0] | 0 / 0 | 100,000 |
| 256 gates, eager | 2 | 258 | 4 [4, 5] | 4 / 5 | 1,900 |
| 256 gates, eager | 20 | 258 | 4 [4, 5] | 4 / 5 | 19,884 |
| 256 gates, eager | 100 | 258 | 4 [4, 5] | 4 / 5 | 99,851 |
| 1,100 gates, eager | 2 | 641 | 10 [10, 16] | 10 / 11 | 0 |
| 1,100 gates, eager | 20 | 1,023 | 16,127 [16,115, 16,157] | 16,214 / 16,163 | 0 |
| 1,100 gates, eager | 100 | 1,023 | 96,106 [96,100, 96,141] | 96,251 / 96,155 | 0 |
| 1,100 gates, graph | 2 | 1 | 0 [0, 0] | 0 / 0 | 2,000 |
| 1,100 gates, graph | 20 | 1 | 0 [0, 0] | 0 / 0 | 20,000 |
| 1,100 gates, graph | 100 | 1 | 0 [0, 0] | 0 / 0 | 100,000 |
| 4,096 gates, eager | 2 | 644 | 10 [10, 10] | 10 / 11 | 0 |
| 4,096 gates, eager | 20 | 1,023 | 16,093 [16,074, 16,130] | 16,184 / 16,130 | 0 |
| 4,096 gates, eager | 100 | 1,023 | 96,124 [96,109, 96,136] | 96,251 / 96,191 | 0 |

Eager calls with the longest overlap in each 100 ms stress trial, with both observers. Call number includes the initial work and gate. A launch that was still running at release can keep waiting as the queue drains. Times are median / maximum.

| Work | Call number [quartiles] | Operation (count) | Overlap, ms | Whole call, ms |
|---|---:|---|---:|---:|
| Mixed, eager | 971 [971, 971] | `cutlass_scaled_mm` (7) | 85.503 / 85.770 | 85.545 / 85.814 |
| 256 gates, eager | 238 [228, 246] | `gate` (7) | 0.004 / 0.005 | 0.004 / 0.005 |
| 1,100 gates, eager | 1,024 [1,024, 1,024] | `gate` (7) | 96.106 / 96.156 | 96.251 / 96.290 |
| 4,096 gates, eager | 1,024 [1,024, 1,024] | `gate` (7) | 96.124 / 96.149 | 96.251 / 96.311 |

Two warmed threads observe each park. One requests the Python lock (switch interval 5,000 µs). The other copies 4,096 pinned bytes to the GPU on an independent stream and synchronizes it without Python. Each sleeps 100 µs between probes. Times are median / max of the slowest call per trial, including calls that returned after release. Completions count trials with progress during the park.

| Work | Hold, ms | GIL, µs | H2D, µs | Side sync, µs | GIL / copy completions |
|---|---:|---:|---:|---:|---:|
| Mixed, eager | 2 | 73.1 / 131.0 | 8.3 / 11.1 | 10.3 / 33.0 | 7 / 7 |
| Mixed, eager | 20 | 119.9 / 159.9 | 11.5 / 15.3 | 26.7 / 39.0 | 7 / 7 |
| Mixed, eager | 100 | 101.8 / 117.7 | 10.5 / 20.6 | 28.2 / 30.9 | 7 / 7 |
| Mixed, graph | 2 | 0.6 / 0.8 | 7.7 / 8.3 | 7.5 / 9.0 | 7 / 7 |
| Mixed, graph | 20 | 0.7 / 0.9 | 7.5 / 17.5 | 8.5 / 17.5 | 7 / 7 |
| Mixed, graph | 100 | 0.6 / 0.8 | 7.4 / 20.0 | 13.8 / 16.0 | 7 / 7 |
| 256 gates, eager | 2 | 117.0 / 142.4 | 6.6 / 9.2 | 9.5 / 25.3 | 7 / 7 |
| 256 gates, eager | 20 | 142.2 / 163.1 | 8.8 / 13.1 | 7.7 / 9.5 | 7 / 7 |
| 256 gates, eager | 100 | 162.0 / 211.9 | 7.9 / 44.4 | 7.6 / 18.1 | 7 / 7 |
| 1,100 gates, eager | 2 | 4,310.9 / 4,422.4 | 9.1 / 10.2 | 8.1 / 16.2 | 0 / 7 |
| 1,100 gates, eager | 20 | 20,081.5 / 20,512.5 | 8.8 / 32.7 | 8.9 / 14.9 | 0 / 7 |
| 1,100 gates, eager | 100 | 100,102.2 / 100,615.2 | 9.1 / 18.0 | 11.0 / 16.0 | 0 / 7 |
| 1,100 gates, graph | 2 | 0.5 / 0.8 | 7.2 / 8.2 | 9.2 / 17.6 | 7 / 7 |
| 1,100 gates, graph | 20 | 0.5 / 0.9 | 7.6 / 13.5 | 8.8 / 9.8 | 7 / 7 |
| 1,100 gates, graph | 100 | 0.6 / 2.3 | 7.5 / 13.6 | 7.9 / 9.4 | 7 / 7 |
| 4,096 gates, eager | 2 | 5,122.2 / 5,143.1 | 8.5 / 10.8 | 8.2 / 10.2 | 0 / 7 |
| 4,096 gates, eager | 20 | 20,081.6 / 30,250.6 | 9.2 / 15.6 | 9.5 / 14.3 | 0 / 7 |
| 4,096 gates, eager | 100 | 100,101.1 / 110,304.9 | 16.6 / 34.4 | 9.3 / 15.1 | 0 / 7 |

Trials over their condition’s median by more than 500 ms — 0.

Row local-20261216-194202-2430006 on board b, NVIDIA H100 NVL, 400 W limit, driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80. Command `pause_lab/queue_probe.py results/pause_lab/queue_probe.json`.

### Which launch keeps the Python lock?

The same 64-layer eager workload, repeating the gate at the end of the first layer to shift the launch order. Math and first parked gate unchanged. 7 randomized rounds, all 70 trials byte-identical. During the 100 ms hold, take the host call that overlapped the park longest. Overlap is median [quartiles]. CPU is median thread time during that call. GIL is median / max of the slowest lock acquisition per trial. Side stream is the largest observed copy or sync call.

| Extra gates | Call | Operation (count) | Overlap, ms | CPU, ms | GIL, ms | Side stream, µs |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 971 | `cutlass_scaled_mm` (7) | 86.07 [85.82, 86.12] | 86.14 | 0.100 / 0.125 | 29.3 |
| 1 | 971 | `dynamic_per_token_scaled_fp8_quant` (7) | 85.90 [85.79, 86.02] | 85.96 | 0.104 / 0.140 | 36.3 |
| 2 | 971 | `silu_and_mul` (7) | 85.84 [85.79, 85.85] | 85.90 | 0.098 / 0.164 | 29.6 |
| 3 | 971 | `gate` (7) | 85.81 [85.71, 86.03] | 85.87 | 85.897 / 86.175 | 41.0 |
| 4 | 971 | `cutlass_scaled_mm` (7) | 85.99 [85.76, 86.09] | 85.99 | 0.116 / 0.140 | 30.3 |

With the 2 ms hold, the longest overlap across 35 trials was 80.1 µs. The longest wait for Python was 148.5 µs.

Trials over their condition’s median by more than 500 ms — 0.

Row local-20261216-194526-2430934 on board b, NVIDIA H100 NVL, 400 W limit, driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80. Command `pause_lab/queue_probe.py results/pause_lab/queue_probe_offsets.json --offsets`.

### Whole prefill forward in vLLM (measured offline)

Qwen/Qwen3-32B, 64 layers, real FP8-quantized weights, FP8 KV, FA3, maximum context 40,960. One synthetic request, 8,192 new tokens, padded to 256 requests in FULL mode. Capture sizes [8192]. The V1 worker prepares inputs and FA3 scheduler metadata on each step and computes logits after the model. The graph covers the model forward, including attention and KV writes.

Each correctness check compared 83,886,080 hidden bytes, 303,872 logits bytes and 1,073,741,824 bytes of new KV with eager.

Wall time through stream synchronization, median [quartiles]. Added time is the ratio of sums minus one within each round (eager, graph, graph, eager).

| Split cap / KV GiB | Context | Rounds | Eager step, ms | Graph step, ms | Added time, % |
|---:|---:|---:|---:|---:|---:|
| 32 / 8 | 32,768 | 10 | 1921.3 [1918.1, 1923.4] | 2020.8 [2019.6, 2023.5] | +5.25 [+5.04, +5.39] |
| 32 / 8 | 40,960 | 10 | 2231.2 [2229.9, 2236.1] | 2366.5 [2363.7, 2369.1] | +5.98 [+5.93, +6.02] |
| 1 / 8 | 32,768 | 10 | 1920.5 [1919.7, 1921.5] | 1918.0 [1916.3, 1918.6] | -0.11 [-0.28, -0.04] |
| 1 / 8 | 40,960 | 10 | 2232.9 [2231.4, 2234.2] | 2229.8 [2228.6, 2231.9] | -0.14 [-0.17, -0.07] |
| 1 / 48 | 32,768 | 10 | 1919.6 [1917.5, 1920.8] | 1917.9 [1915.5, 1919.2] | -0.14 [-0.18, -0.08] |
| 1 / 48 | 40,960 | 10 | 2232.7 [2231.5, 2234.2] | 2228.6 [2226.7, 2229.7] | -0.16 [-0.24, -0.14] |

Model forward alone. GPU time uses CUDA events, host time ends as soon as the model returns.

| Split cap / KV GiB | Context | Eager GPU, ms | Graph GPU, ms | Eager enqueue, ms | Graph enqueue, ms |
|---:|---:|---:|---:|---:|---:|
| 32 / 8 | 32,768 | 1919.3 [1916.1, 1921.1] | 2018.8 [2017.7, 2021.6] | 15.787 [15.752, 16.185] | 0.045 [0.045, 0.059] |
| 32 / 8 | 40,960 | 2229.3 [2227.9, 2234.1] | 2364.6 [2361.5, 2367.1] | 15.839 [15.764, 16.578] | 0.056 [0.045, 0.077] |
| 1 / 8 | 32,768 | 1918.5 [1917.9, 1919.5] | 1915.9 [1914.2, 1916.6] | 16.054 [15.943, 16.760] | 0.039 [0.037, 0.062] |
| 1 / 8 | 40,960 | 2231.0 [2229.5, 2232.2] | 2227.8 [2226.5, 2229.6] | 15.999 [15.946, 17.336] | 0.040 [0.037, 0.060] |
| 1 / 48 | 32,768 | 1917.6 [1915.4, 1918.7] | 1916.0 [1913.6, 1917.0] | 16.753 [15.597, 17.049] | 0.043 [0.038, 0.073] |
| 1 / 48 | 40,960 | 2230.8 [2229.5, 2232.2] | 2226.7 [2224.7, 2227.7] | 15.599 [15.521, 16.248] | 0.039 [0.038, 0.060] |

Device memory in MiB. Capture delta uses free device memory before and after capture with unused allocator segments released. The private pool is part of that delta. Extra peak is additional PyTorch reserve during one isolated step with the graph already resident.

| Split cap / KV GiB | Capture delta | Private pool | Eager extra peak | Graph extra peak | Free after capture |
|---:|---:|---:|---:|---:|---:|
| 32 / 8 | 16,990.0 | 16,922.0 | 2,272.0 | 0.0 | 36,394.6 |
| 1 / 8 | 2,342.0 | 2,274.0 | 2,272.0 | 0.0 | 51,042.6 |
| 1 / 48 | 2,342.0 | 2,274.0 | 2,152.0 | 0.0 | 9,962.6 |

Estimated free CUDA memory from the smaller-pool runs, extrapolated to the demo's 48 GiB KV pool. Subtract the extra KV from the smaller of free memory at the end and free memory at the start less the peak increase in PyTorch reserve. This assumes unchanged workspace, no other graphs or accounting buffers and no extra driver allocations at peak.

| Graph split cap | Capture including warmup, MiB | Graph step, MiB |
|---:|---:|---:|
| 32 | -4,565.4 | -4,565.4 |
| 1 | 10,082.6 | 10,082.6 |

Split cap 32, 8 GiB KV. 40 timed replays of the same graph, 80 scheduler metadata refreshes across 80 timed steps. Across 2 separate comparisons with eager, differing bytes in hidden rows / logits / new KV were 0 / 0 / 0. SM clock during the measurement 1290 MHz [p5 1200, p95 1365], power 372 W.

Steps exceeding their context and mode median by over 500 ms — 0.

Row local-20261216-192555-2425101 on board b, NVIDIA H100 NVL, 400 W limit, driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80. Command `pause_lab/prefill_graph.py results/pause_lab/prefill_graph_32.json --splits 32`.

Split cap 1, 8 GiB KV. 40 timed replays of the same graph, 80 scheduler metadata refreshes across 80 timed steps. Across 2 separate comparisons with eager, differing bytes in hidden rows / logits / new KV were 0 / 0 / 0. SM clock during the measurement 1275 MHz [p5 1170, p95 1320], power 373 W.

Steps exceeding their context and mode median by over 500 ms — 0.

Row local-20261216-193043-2426665 on board b, NVIDIA H100 NVL, 400 W limit, driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80. Command `pause_lab/prefill_graph.py results/pause_lab/prefill_graph_1.json --splits 1`.

Split cap 1, 48 GiB KV. 40 timed replays of the same graph, 80 scheduler metadata refreshes across 80 timed steps. Across 2 separate comparisons with eager, differing bytes in hidden rows / logits / new KV were 0 / 0 / 0. SM clock during the measurement 1275 MHz [p5 1170, p95 1320], power 373 W.

Steps exceeding their context and mode median by over 500 ms — 0.

Row local-20261216-193547-2428013 on board b, NVIDIA H100 NVL, 400 W limit, driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80. Command `pause_lab/prefill_graph.py results/pause_lab/prefill_graph_1_demo.json --splits 1 --demo-kv`.

### Eager timing and profiling

The controls show why both cuts matter. At 40,952 tokens, the eager `g4` plan alone reduced forward
time by 3.11%, but with attention whole it still had a p99 wait of 21,801 µs. With query chunks and
gates after each kernel, keeping GEMMs whole left a p99 of 4,885 µs. Combining stock GEMM pieces,
elementwise pieces and query chunks gave 761 µs. All three are separate measurements against the
same uncut plan.

The CPU could get ahead of the GPU. At 40,952 tokens, for example, the first eager layer took 0.58 ms
to enqueue uncut and 2.81 ms with `g4+e8+q32`. The latter took 35.617 ms per layer on the GPU. The
host time through the last launch can include waiting for space in the queue. The more finely cut
`g4+e8+q32kv4` took 7.94 ms to enqueue the first layer and 23.25 ms per layer across the forward.
During pause trials the launcher returned after release in 299 / 512 of those forwards, compared with
16 / 512 for `g4+e8+q32`. Only the separate queue test measured time in individual launch calls.

Some eager calls arrived late. Each original trace had its longest delay at the same point, forward
37 of 65, in `g8+e8+q32kv4`. At 40,960 tokens the maximum fell from 1,065.58 µs to 22.18 µs with a
different order and to 13.79 µs with the original order and profiling restarted each round. The long
delay is sensitive to profiling conditions. There is no evidence here of regular starvation in the
uncut forward. CUDA events in the unprofiled cost runs include any gaps that occurred there.

### Why the launch queue matters

The mixed eager test matches the shape of the first prefill in the reported hang. It also uses the
same gate placement, with the first park after QKV. The Python entry points, weights and exact list
of kernels differ from the live forward. Each measurement uses a host thread that can release the
gate without Python or any CUDA call. It can therefore finish even if the Python launcher is stuck.

At a 2 ms hold the mixed launcher kept submitting work. Holding for 100 ms as a stress test showed
what can happen if the reply thread is delayed. In the repeated-gate test with 1,100 gates after the
park, launch 1,024 spent a median 96.106 ms inside that hold. The Python observer could not acquire
the interpreter lock before release. In the mixed test, changing only the number of earlier gates
moved the long wait from one operator to another at the same host call number. When that call was
another gate, the observer waited a median 85.897 ms for Python. With the GEMM or elementwise calls
the observer kept running. The side stream always made progress in the original trials.

This is consistent with the queue filling and the launcher spinning while holding the interpreter
lock in some calls. A Python-only release could then wait on the launcher, while the launcher waits
on the parked GPU. We did not reproduce a permanent hang and cannot identify which call blocked in
the historical run. These call numbers depend on the workload and runtime. Use a native release path
for eager runs. The graph submitted all the work in one call and waited at stream synchronization,
where the Python observer still ran.

### Applying the graph result

The default cap of 32 used 16,990 MiB for capture with an 8 GiB KV pool and added 5.25% and 5.98% to
step time. The estimated shortfall with 48 GiB KV was 4,565.4 MiB, so we skipped that combination.
At cap 1 the full pool fit with 9,962.6 MiB free after capture. The measured step changes were −0.14%
and −0.16%. At 40,960 tokens the host finished submitting the model in 0.039 ms with replay and
15.599 ms with eager launches. Most of the eager work already overlapped GPU execution.

For this build use `compilation_config` with `cudagraph_mode="FULL"` and
`cudagraph_capture_sizes=[8192]` to capture a fixed prefill shape. Let the V1 worker build and store fresh
FA3 scheduler metadata before each replay. The offline test passes synthetic schedules directly to that
worker, fills the prefix through eager model calls and replays the same graph with different positions,
token IDs, lengths and KV slots. The graph contains the entire model forward. Input preparation, metadata
updates, logits and synchronization are part of the step measurement, outside the graph. The test stops
before sampling and excludes the scheduler, connector, pause protocol and serving overhead.

The comparison uses the same compiled model in both modes. The eager control forces graph dispatch off
and restores FA3’s normal unpadded split heuristic. The capture measurement includes the graph-private
allocator pool. Do not add that pool a second time to the reported capture delta. A KV-only extrapolation
does not reserve space for other capture sizes, activation buffers for a cut, or the live challenge.

For a worker dedicated to full-size prefill, set `flash_attn_max_num_splits_for_cuda_graph=1` in
`attention_config`. That limit applies to every capture size. Keep it local to this prefill use case,
since a shared worker also needs appropriate graph sizes and split counts for short or mixed batches.
With just the full size captured, shorter requests can be padded to that size. The study did not run
a cut model in vLLM.

### What a tile stop would take

**Estimate only.** With stock `g4+e8` and negligible stop overhead, estimated eager cost is −0.47% at
32,768 tokens, −2.28% at 40,952 and −0.85% at 40,960. The negative values are the measured changes
with whole attention before charging for the stop check. Estimated longest waits are 701, 889 and 872 µs.
At 40,960 the stop check, gate and empty resume together could cost about 3.8% of FA3 time before
using up the saving over query chunks.
A source build could reduce the cost of ordinary steps. The time to drain a tile would still set the tail.

A stop request would have to reach each worker before it claims another tile. If each
worker has at most one tile outstanding, the slowest outstanding tile should take roughly a full query wave
to drain. Also allow time for polling, the last stores and the gate. The estimate can be low if the scheduler
prefetches more work or if a producer disappears before relaying the request. A wave measured as a separate
launch can also overstate the drain time inside a persistent kernel. The observed maxima are sample maxima.

The installed vLLM ships compiled FA3. Build a matching vLLM FlashAttention extension from source, starting
with this FP8 paged, causal prefill path. First reproduce the unmodified binary’s outputs and timing. Put
the stop decision at the persistent scheduler’s work assignment, with a single host-to-device relay as in
the GEMM. All participating producers and consumers must agree to finish issued work and stop together.
Preserve the scheduler counter, any claimed but unfinished tile IDs and the output state needed for the
next launch. Never reset the counter on resume or issue a saved tile twice. The gate can park after the
interrupted kernel has drained. A fixed resume launch should exit immediately if the first launch finished.

Use graph-stable progress buffers, refresh the normal FA3 schedule once for each step, and test reduced
shapes under memcheck before timing. Check whole and resumed outputs against stock with requests at the
start, middle and last tiles, including short tails. The key/value write stays whole. This is a proposal
only. No FA3 source build or serving change was made.

## 4. Decode: cutting options, cost and pause latency (measured)

26 sequences, contexts 12,001-26,001; forwards of 8 layers as CUDA graphs, timed in 30 paired rounds (uncut, option, option, uncut) after a 10 s warm-up; added time = the round's ratio - 1, median [quartiles] (range); none2 is a second capture of the uncut forward (the noise floor). Pause requests at uniformly random times, 300 per configuration. SM clock during the measurement 1575 MHz [p5 1440, p95 1785], power 394 W.

| Configuration | GEMM pieces | Attention | Gates | Layer (ms) | Added time, median [quartiles] (range) | Pause median / p99 / max (µs) | n |
|---|---|---|---|---:|---|---|---:|
| none | - | seq 1 | none | 0.861 | baseline | - | - |
| layer | - | seq 1 | layer | 0.857 | +0.12% [-0.51, +0.29] (-2.5, +1.9) | 444 / 877 / 910 | 298 |
| kernel | - | seq 1 | kernel | 0.886 | +3.05% [+2.91, +3.50] (+1.0, +4.1) | 180 / 596 / 605 | 300 |
| seq2 | - | seq 2 | piece | 0.889 | +3.26% [+3.01, +3.70] (+1.3, +4.5) | 96 / 347 / 352 | 300 |
| seq4 | - | seq 4 | piece | 1.104 | +28.08% [+27.75, +28.66] (+26.3, +31.7) | 83 / 224 / 227 | 280 |
| seq8 | - | seq 8 | piece | 0.877 | +0.70% [+0.41, +1.16] (-0.7, +2.6) | 38 / 103 / 107 | 300 |
| seq4+n2 | gu 2 | seq 4 | piece | 1.103 | +28.09% [+27.97, +28.50] (+25.2, +29.7) | 65 / 224 / 298 | 283 |
| seq8+n2 | gu 2, down 2 | seq 8 | piece | 0.888 | +3.35% [+2.86, +3.78] (+0.6, +5.4) | 30 / 85 / 91 | 300 |
| none2 | - | seq 1 | none | 0.861 | -0.17% [-0.33, +0.06] (-1.1, +1.0) | - | - |

Row: job local-20261216-152543-2188222, NVIDIA H100 NVL (power cap 400 W, max SM clock 1785 MHz), driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80; `pause_lab/bench.py sweep results/pause_lab/sweep_decode.json --unit decode --trials 300 --rounds 15`; files changed during the run: none

## 4b. Decode: the live demo's cut on padded batches (measured)

Printed by `python live/cut_tables.py` from `results/pause_lab/{check,sweep}_decode_cut_*.json` and
`sanitizer_decode_cut.json`. Batches are padded to vLLM's CUDA-graph size (padding requests have no query and no
context) and every group call is the one `live/cut.py` makes: the whole padded batch with the query offsets clamped to
the group and zero contexts outside it, the batch's longest context as the key bound, the group's own scheduler
metadata, `num_splits` 32 in the call. Contexts are evenly spaced in a fixed random order: `d` 8,192–24,576 (d28:
8,192–19,000, the demo's pool), `l` 32,768–40,960 (Qwen3-32B's native positions; l28 holds 2.6 times the demo's
pool). Forwards of 8 layers as CUDA graphs, 2 blocks of 10 paired rounds (uncut, option, option, uncut) around 200
pause trials per option. Options: `layer`, the demo's gate after attention; `gemm`, also gates after qkv, o, gate_up
and down; `k4`/`k8`, groups of 4/8 requests of the padded batch; `g8`/`g4`, 8/4 groups of equal size; `t8`/`t4`,
8/4 groups balanced by context tokens; `c`, FA3's splits capped per group call to one wave of 132 SMs (`cut.split_cap`;
at least 2, the smallest cap that keeps FA3's metadata layout).

| Batch | Requests (padded) | Contexts | Context tokens | Uncut layer, ms | Rounds | Pause trials | Job |
|---|---:|---|---:|---:|---:|---:|---|
| d28 | 28 (32) | 8,193-19,001 | 380,703 | 0.712 | 20 | 200 | local-20261216-160407-2217825 |
| d20 | 20 (24) | 8,193-24,577 | 327,691 | 0.681 | 20 | 200 | local-20261216-160524-2218537 |
| d12 | 12 (16) | 8,193-24,577 | 196,615 | 0.475 | 20 | 200 | local-20261216-160602-2218828 |
| d6 | 6 (8) | 8,193-24,577 | 98,308 | 0.354 | 20 | 200 | local-20261216-160634-2219051 |
| d3 | 3 (4) | 8,193-24,577 | 49,155 | 0.262 | 20 | 200 | local-20261216-160702-2219294 |
| l10 | 10 (16) | 32,769-40,960 | 368,641 | 0.725 | 20 | 200 | local-20261216-160447-2218210 |
| l28 | 28 (32) | 32,769-40,960 | 1,032,193 | 1.438 | 20 | 200 | local-20261216-160728-2219578 |

Added time per layer, median of paired rounds [quartiles]; then pause latency median / p99 / max, µs (a request at a
random time to the parked report).

| Option | d28 | d20 | d12 | d6 | d3 | l10 | l28 |
|---|---|---|---|---|---|---|---|
| none2 | +0.0% [-0.1%, +0.1%] | +0.1% [-0.0%, +0.2%] | +0.2% [+0.1%, +0.3%] | +0.1% [-0.0%, +0.2%] | +0.0% [-0.1%, +0.2%] | +0.1% [-0.0%, +0.3%] | +0.1% [-0.0%, +0.3%] |
| layer | -0.0% [-0.2%, +0.1%]<br>339 / 695 / 735 | +0.0% [-0.1%, +0.1%]<br>319 / 674 / 679 | +0.1% [-0.0%, +0.3%]<br>224 / 468 / 475 | +0.1% [+0.0%, +0.3%]<br>160 / 349 / 355 | +0.2% [+0.0%, +0.3%]<br>114 / 258 / 260 | +0.1% [-0.1%, +0.5%]<br>325 / 695 / 696 | +0.0% [-0.3%, +0.2%]<br>786 / 1450 / 1458 |
| gemm | +1.4% [+1.2%, +1.6%]<br>113 / 472 / 487 | +1.6% [+1.3%, +1.6%]<br>90 / 421 / 427 | +2.0% [+1.9%, +2.1%]<br>59 / 271 / 281 | +2.7% [+2.6%, +2.8%]<br>39 / 149 / 158 | +3.7% [+3.6%, +3.8%]<br>33 / 87 / 87 | +1.6% [+1.3%, +1.9%]<br>152 / 494 / 502 | +0.7% [+0.4%, +0.8%]<br>435 / 1181 / 1201 |
| k4 | +22.7% [+22.5%, +23.2%]<br>59 / 310 / 312 | +27.1% [+26.8%, +27.2%]<br>79 / 353 / 355 | +14.3% [+14.2%, +14.6%]<br>69 / 318 / 324 | +2.7% [+2.6%, +2.9%]<br>124 / 318 / 319 | +0.1% [-0.0%, +0.2%]<br>130 / 264 / 269 | -17.1% [-17.2%, -16.9%]<br>105 / 362 / 375 | +40.7% [+40.0%, +41.3%]<br>121 / 456 / 468 |
| k4c | +4.5% [+4.2%, +4.7%]<br>54 / 312 / 325 | +4.1% [+3.7%, +4.2%]<br>67 / 329 / 338 | -3.2% [-3.3%, -3.0%]<br>75 / 296 / 299 | -7.0% [-7.1%, -6.8%]<br>112 / 278 / 285 | +0.1% [-0.0%, +0.2%]<br>143 / 264 / 268 | -17.2% [-17.3%, -17.0%]<br>109 / 352 / 371 | +2.7% [+1.9%, +3.0%]<br>106 / 430 / 445 |
| k8c | +7.5% [+7.0%, +7.8%]<br>80 / 389 / 395 | +4.7% [+4.5%, +4.8%]<br>104 / 418 / 428 | -4.5% [-4.7%, -4.4%]<br>105 / 376 / 383 | -6.6% [-6.7%, -6.5%]<br>151 / 331 / 338 | +0.1% [-0.0%, +0.2%]<br>122 / 263 / 266 | -18.1% [-18.2%, -18.0%]<br>234 / 530 / 548 | -2.3% [-2.6%, -2.1%]<br>170 / 559 / 589 |
| g8 | +22.9% [+22.6%, +23.3%]<br>57 / 309 / 311 | -1.0% [-1.0%, -0.9%]<br>44 / 327 / 331 | +2.0% [+1.9%, +2.1%]<br>38 / 242 / 245 | +13.4% [+13.2%, +13.5%]<br>35 / 236 / 237 | +15.4% [+15.3%, +15.5%]<br>78 / 242 / 243 | -11.7% [-12.0%, -11.4%]<br>62 / 289 / 301 | +41.3% [+40.7%, +41.8%]<br>132 / 432 / 458 |
| g8c | +4.6% [+4.2%, +4.8%]<br>56 / 296 / 324 | -0.9% [-1.0%, -0.9%]<br>50 / 321 / 329 | +2.1% [+2.0%, +2.2%]<br>37 / 243 / 248 | +13.3% [+13.1%, +13.4%]<br>42 / 235 / 236 | +15.4% [+15.3%, +15.5%]<br>88 / 240 / 241 | -11.7% [-11.9%, -11.5%]<br>67 / 290 / 306 | +2.1% [+1.8%, +2.7%]<br>111 / 424 / 431 |
| g4c | +7.6% [+7.3%, +8.0%]<br>108 / 391 / 415 | +5.3% [+5.1%, +5.5%]<br>106 / 375 / 379 | -3.2% [-3.3%, -3.1%]<br>67 / 302 / 305 | -3.1% [-3.3%, -3.0%]<br>92 / 245 / 248 | +15.3% [+15.2%, +15.4%]<br>100 / 232 / 244 | -17.1% [-17.2%, -17.0%]<br>111 / 366 / 376 | -2.3% [-2.7%, -2.1%]<br>155 / 578 / 586 |
| t8c | +2.9% [+2.6%, +3.2%]<br>43 / 298 / 304 | +0.5% [+0.4%, +0.6%]<br>44 / 322 / 327 | +6.1% [+6.0%, +6.2%]<br>29 / 241 / 244 | +13.2% [+13.2%, +13.4%]<br>38 / 234 / 237 | +15.3% [+15.2%, +15.5%]<br>82 / 236 / 244 | -7.7% [-8.0%, -7.2%]<br>49 / 292 / 296 | +3.4% [+3.1%, +4.2%]<br>91 / 384 / 396 |
| t4c | +14.4% [+14.0%, +14.6%]<br>95 / 371 / 376 | +1.9% [+1.6%, +2.1%]<br>93 / 370 / 386 | -6.8% [-6.9%, -6.7%]<br>61 / 268 / 271 | -0.9% [-0.9%, -0.8%]<br>58 / 244 / 248 | +15.3% [+15.3%, +15.4%]<br>85 / 241 / 244 | -14.7% [-14.9%, -14.5%]<br>79 / 337 / 345 | +7.9% [+7.7%, +8.3%]<br>179 / 537 / 547 |
| k4c+gemm | +5.9% [+5.6%, +6.2%]<br>32 / 100 / 106 | +5.6% [+5.5%, +5.7%]<br>46 / 114 / 117 | -1.2% [-1.2%, -1.1%]<br>40 / 100 / 106 | -4.3% [-4.4%, -4.2%]<br>29 / 94 / 96 | +3.7% [+3.6%, +3.7%]<br>29 / 85 / 86 | -15.8% [-15.8%, -15.6%]<br>53 / 167 / 169 | +2.6% [+2.3%, +3.6%]<br>70 / 176 / 189 |
| g8c+gemm | +6.2% [+6.0%, +6.3%]<br>34 / 106 / 111 | +0.5% [+0.4%, +0.6%]<br>30 / 106 / 114 | +4.2% [+4.1%, +4.3%]<br>26 / 83 / 88 | +15.8% [+15.8%, +16.0%]<br>20 / 87 / 89 | +18.9% [+18.8%, +19.0%]<br>24 / 82 / 86 | -10.5% [-10.5%, -9.8%]<br>40 / 93 / 128 | +3.1% [+2.4%, +3.6%]<br>79 / 175 / 183 |
| t8c+gemm | +4.0% [+3.8%, +4.3%]<br>37 / 104 / 107 | +2.0% [+1.8%, +2.1%]<br>31 / 97 / 108 | +8.1% [+8.0%, +8.2%]<br>25 / 80 / 84 | +15.7% [+15.6%, +15.9%]<br>20 / 76 / 87 | +19.0% [+18.8%, +19.0%]<br>22 / 82 / 83 | -6.3% [-6.7%, -5.6%]<br>34 / 87 / 96 | +4.3% [+3.9%, +5.1%]<br>73 / 167 / 173 |

Board: board b, NVIDIA H100 NVL, power cap 400 W; per sweep median SM clock 1365-1785 MHz, median power 380-395 W; torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80. Each sweep: d28 job local-20261216-160407-2217825, d20 job local-20261216-160524-2218537, d12 job local-20261216-160602-2218828, d6 job local-20261216-160634-2219051, d3 job local-20261216-160702-2219294, l10 job local-20261216-160447-2218210, l28 job local-20261216-160728-2219578.

Check d28 (job local-20261216-160353-2217591): identical to the uncut forward: none, layer, gemm. Cut options: attention output max difference 0.0022 (largest value 0.0894); paused runs identical to the same option unpaused: 39 of 39 (10 parked inside the forward, the others after its end).

Check l10 (job local-20261216-160400-2217754): identical to the uncut forward: none, layer, gemm. Cut options: attention output max difference 0.0014 (largest value 0.0376); paused runs identical to the same option unpaused: 39 of 39 (9 parked inside the forward, the others after its end).

compute-sanitizer at reduced size (contexts / 16), before the full-size runs:

| Run | Job | Tool | Errors | Exit | Failed checks |
|---|---|---|---:|---:|---:|
| decode cut check_small d28 (32 padded) | local-20261216-160332-2217172 | memcheck | 0 | 0 | 0 |
| decode cut check_small d3 (4 padded) | local-20261216-160343-2217459 | memcheck | 0 | 0 | 0 |

Reading it: without the cap, the cost of a fixed grouping follows FA3's tile count per call, not the group count
(`k4` costs +27% at d20 and +0.1% at d3; `g8` costs -1% at d20 and +41% at l28). With the cap it stays within
-17% to +5% for groups of 4 requests (`k4c`), whose call count follows the batch; fixed counts of 8 groups (`g8c`,
`t8c`) pay +13% to +19% on small batches, where most of their calls hold one request or none. The worst park
follows the longest group, not the batch: `k4c+gemm` parks in at most 117 µs at contexts up to 24,576 and in at
most 189 µs at 32,768–40,960, where the uncut layer's gate takes up to 1,458 µs (l28).

## 5. Interruptible CUTLASS FP8 GEMM at 8,192 tokens (measured)

Per GEMM: time relative to vLLM's kernel, 15 paired rounds (vLLM, variant, variant, vLLM; 10 GEMMs per CUDA graph) after a 10 s warm-up; median [quartiles]. SM clock during the measurement 645 MHz [p5 510, p95 1095], power 399 W. plain0/plain1: CUTLASS's kernel built here, 128x128 pingpong / 256x128 cooperative; int0/int1: the interruptible copy, launch + gate + resume launch, no pause, latch sleep 128 ns, the request relayed by CTA 0 (variants without it below); gated: vLLM's kernel and a gate.

| GEMM (N, K) | vllm | gated | plain0 | plain1 | int0 | int1 |
|---|---|---|---|---|---|---|
| qkv (10240, 5120) | 1.222 ms | -0.7% [-1.5, +4.5] | -0.3% [-3.0, +2.3] | +12.0% [-1.5, +19.0] | +11.9% [+4.4, +15.7] | +19.7% [+16.6, +23.5] |
| o (5120, 8192) | 0.901 ms | +0.6% [-1.5, +3.2] | -3.2% [-7.5, -0.3] | -0.8% [-2.4, -0.4] | +3.4% [+0.6, +6.3] | +3.4% [+3.3, +5.0] |
| gu (51200, 5120) | 7.285 ms | +1.4% [+0.4, +4.1] | +1.0% [-0.6, +2.4] | -11.3% [-12.3, -10.1] | +1.3% [-1.0, +1.7] | -11.5% [-13.6, -9.6] |
| down (5120, 25600) | 2.970 ms | -0.4% [-2.0, +0.4] | +2.2% [+0.1, +3.1] | -0.2% [-1.2, +1.4] | +3.7% [+2.2, +5.0] | -0.5% [-1.3, +0.7] |

Ablation: without the relay, every cluster reads the host request word at every tile (host: the first version's design); the same with the request word in device memory (dev: no read over PCIe):

| GEMM (N, K) | vllm | int0host | int1host | int0dev | int1dev |
|---|---|---|---|---|---|
| qkv (10240, 5120) | 1.222 ms | +125.9% [+118.5, +138.3] | +58.1% [+54.6, +69.4] | +9.4% [+5.3, +11.4] | +17.6% [-0.6, +21.5] |
| o (5120, 8192) | 0.901 ms | +100.6% [+95.1, +102.8] | +48.9% [+45.3, +51.9] | +2.8% [+1.0, +3.5] | +4.2% [+2.9, +5.6] |
| gu (51200, 5120) | 7.285 ms | +90.1% [+86.8, +92.3] | +13.3% [+10.7, +14.4] | -0.4% [-1.6, +1.1] | -9.8% [-10.7, -9.6] |
| down (5120, 25600) | 2.970 ms | +41.4% [+41.1, +43.3] | +20.0% [+18.7, +21.5] | +2.2% [+1.3, +5.2] | -0.2% [-1.7, +2.6] |

Pause latency, request to parked, requests at random times while GEMMs of one shape run back to back (µs):

| GEMM | Kernel | median | p99 | max | n |
|---|---|---:|---:|---:|---:|
| qkv | gated | 775.2 | 1,510.2 | 1,699.0 | 200 |
| qkv | int0 | 42.1 | 55.0 | 66.4 | 200 |
| qkv | int1 | 46.2 | 75.5 | 128.2 | 173 |
| o | gated | 438.7 | 950.5 | 972.1 | 200 |
| o | int1 | 72.9 | 109.5 | 110.9 | 200 |
| o | int0 | 47.3 | 73.6 | 77.4 | 200 |
| gu | gated | 3,739.1 | 7,380.7 | 7,420.7 | 200 |
| gu | int0 | 53.3 | 73.0 | 104.6 | 200 |
| gu | int1 | 51.4 | 82.4 | 83.4 | 199 |
| down | gated | 1,413.4 | 2,950.7 | 3,007.1 | 200 |
| down | int1 | 160.8 | 312.9 | 316.8 | 200 |
| down | int0 | 93.0 | 187.6 | 190.3 | 200 |

Row: job local-20261216-150848-2178138, NVIDIA H100 NVL (power cap 400 W, max SM clock 1785 MHz), driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80; `pause_lab/igemm_test.py bench results/pause_lab/igemm_bench.json`; files changed during the run: none

Correctness (igemm_check.json, M = 8,192): outputs against vLLM's kernel and with pauses

Paused runs: a request before the launch (the first run) or at a random time in the first 4 ms; parked: the gate after the interruptible launch parked; stopped inside: at least one CTA stopped before its last tile, the resume launch finished the rest.

| GEMM | Config | Plain = vLLM | Interruptible, no pause = plain | Paused runs = plain | Parked | Stopped inside |
|---|---|---|---|---|---|---|
| qkv | cfg0 | True | True | 12 / 12 | 4 | 4 |
| qkv | cfg1 | True | True | 12 / 12 | 2 | 2 |
| o | cfg0 | True | True | 12 / 12 | 4 | 4 |
| o | cfg1 | True | True | 12 / 12 | 2 | 1 |
| gu | cfg0 | True | True | 12 / 12 | 12 | 12 |
| gu | cfg1 | True | True | 12 / 12 | 12 | 12 |
| down | cfg0 | True | True | 12 / 12 | 6 | 5 |
| down | cfg1 | True | True | 12 / 12 | 7 | 6 |

Row: job local-20261216-150717-2177698, NVIDIA H100 NVL (power cap 400 W, max SM clock 1785 MHz), driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80; `pause_lab/igemm_test.py check results/pause_lab/igemm_check.json`; files changed during the run: none

## 5b. DeepGEMM (block-FP8, the kernel the serving study's r5 patch makes interruptible) against vLLM's CUTLASS FP8 kernel (measured)

15 paired rounds, 10 GEMMs per CUDA graph; synthetic block-scaled weights. SM clock during the measurement 720 MHz [p5 465, p95 855], power 397 W.

| GEMM | vLLM CUTLASS (ms) | DeepGEMM (ms) | DeepGEMM / CUTLASS, median [quartiles] |
|---|---:|---:|---|
| qkv | 1.175 | 1.409 | 1.204 [1.131, 1.261] |
| o | 0.884 | 0.912 | 1.026 [1.021, 1.036] |
| gu | 7.284 | 5.928 | 0.824 [0.819, 0.833] |
| down | 2.781 | 2.939 | 1.049 [1.037, 1.072] |

Row: job local-20261216-152629-2188968, NVIDIA H100 NVL (power cap 400 W, max SM clock 1785 MHz), driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80; `pause_lab/igemm_test.py dg results/pause_lab/deepgemm.json`; files changed during the run: none

## 5c. The first version, without the relay (measured; superseded by section 5)

Per GEMM: time relative to vLLM's kernel, 15 paired rounds (vLLM, variant, variant, vLLM; 10 GEMMs per CUDA graph) after a 10 s warm-up; median [quartiles]. SM clock during the measurement 855 MHz [p5 525, p95 1770], power 395 W. plain0/plain1: CUTLASS's kernel built here, 128x128 pingpong / 256x128 cooperative; int0/int1: the interruptible copy, launch + gate + resume launch, no pause, latch sleep 128 ns, no relay: every cluster reads the host request word at every tile; gated: vLLM's kernel and a gate.

| GEMM (N, K) | vllm | gated | plain0 | plain1 | int0 | int1 |
|---|---|---|---|---|---|---|
| qkv (10240, 5120) | 1.175 ms | +0.3% [-1.6, +2.3] | -1.1% [-3.6, +1.7] | +3.6% [-3.7, +9.9] | +132.3% [+124.6, +137.6] | +59.7% [+52.1, +63.2] |
| o (5120, 8192) | 0.842 ms | +0.6% [-0.6, +1.1] | -1.9% [-3.1, +4.9] | -1.5% [-2.5, -0.2] | +96.0% [+89.4, +104.2] | +46.7% [+40.6, +48.6] |
| gu (51200, 5120) | 7.013 ms | +2.0% [+0.2, +4.9] | +1.1% [-0.9, +3.6] | -8.6% [-11.6, -6.9] | +91.6% [+86.3, +95.3] | +16.3% [+12.9, +17.2] |
| down (5120, 25600) | 2.958 ms | -1.1% [-1.5, +0.2] | +1.7% [-0.8, +2.6] | +0.4% [-0.8, +1.3] | +44.4% [+42.5, +46.9] | +21.4% [+19.1, +22.5] |

Ablation, all without the relay: with a tight-spin latch (spin); with the request word in device memory (dev: no read over PCIe):

| GEMM (N, K) | vllm | int0spin | int1spin | int0dev | int1dev |
|---|---|---|---|---|---|
| qkv (10240, 5120) | 1.175 ms | +129.4% [+127.0, +135.0] | +59.6% [+50.4, +62.9] | +7.4% [+1.8, +9.4] | +2.9% [-7.2, +16.9] |
| o (5120, 8192) | 0.842 ms | +101.5% [+94.8, +103.8] | +47.9% [+47.1, +50.4] | +1.7% [-1.0, +3.1] | +2.2% [+1.5, +3.6] |
| gu (51200, 5120) | 7.013 ms | +92.7% [+89.3, +94.6] | +14.9% [+12.3, +17.8] | +1.0% [+0.3, +2.2] | -9.8% [-10.3, -8.2] |
| down (5120, 25600) | 2.958 ms | +44.3% [+42.5, +49.4] | +21.1% [+19.7, +22.3] | +3.4% [+2.0, +4.6] | +1.0% [+0.2, +3.4] |

Pause latency, request to parked, requests at random times while GEMMs of one shape run back to back (µs):

| GEMM | Kernel | median | p99 | max | n |
|---|---|---:|---:|---:|---:|
| qkv | gated | 737.0 | 1,509.9 | 1,547.9 | 200 |
| qkv | int0 | 64.9 | 78.5 | 91.3 | 185 |
| qkv | int1 | 73.7 | 99.0 | 102.0 | 167 |
| o | gated | 436.4 | 975.1 | 1,013.6 | 200 |
| o | int1 | 97.4 | 131.7 | 142.3 | 165 |
| o | int0 | 66.3 | 90.6 | 94.0 | 172 |
| gu | gated | 4,241.2 | 7,528.8 | 7,657.1 | 200 |
| gu | int0 | 69.0 | 80.3 | 120.2 | 200 |
| gu | int1 | 76.6 | 102.4 | 105.9 | 189 |
| down | gated | 1,432.5 | 2,950.0 | 3,027.8 | 199 |
| down | int1 | 230.4 | 331.6 | 336.4 | 200 |
| down | int0 | 146.9 | 198.3 | 205.3 | 196 |

Row: job local-20261216-145238-2173683, NVIDIA H100 NVL (power cap 400 W, max SM clock 1785 MHz), driver 595.112.07, torch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80; `pause_lab/igemm_test.py bench results/pause_lab/igemm_bench.json`; files changed during the run: none

## 6. compute-sanitizer (reduced sizes)

| Run | Tool | Errors | Exit |
|---|---|---|---|
| igemm_check_small, v0 (static __shared__ latch) | memcheck | 147 | 6 |
| igemm_check_small, v1 (latch in SharedStorage) | memcheck | 0 | 0 |
| layer check_small, v1 | memcheck | 0 | 0 |
| igemm_check_small, v2 (sleep in the latch) | memcheck | 0 | 0 |
| layer check_small, v2 (with paused runs) | memcheck | 0 | 0 |
| igemm_check_small, v3 (relay, as measured) | memcheck | 0 | 0 |
| layer check_small, v3 (as measured) | memcheck | 0 | 0 |

## Running it
From `accounting_protocol/`, use the environment in `live/README.md`, one job at a time through `live/job.sh`.
Use a fresh output directory for reruns. The following commands show the original paths for reference.
Run each new or changed kernel under `compute-sanitizer` at reduced size first.
```bash
live/job.sh "$GPU" compute-sanitizer --tool memcheck python pause_lab/igemm_test.py check "$POE_SCRATCH/ig.json" --small
live/job.sh "$GPU" compute-sanitizer --tool memcheck python pause_lab/bench.py check "$POE_SCRATCH/c.json" --small --pauses 2
live/job.sh "$GPU" python pause_lab/profile_vllm.py results/pause_lab/profile_vllm.json
live/job.sh "$GPU" python pause_lab/bench.py check results/pause_lab/check.json
live/job.sh "$GPU" python pause_lab/igemm_test.py check results/pause_lab/igemm_check.json
live/job.sh "$GPU" python pause_lab/igemm_test.py bench results/pause_lab/igemm_bench.json
live/job.sh "$GPU" python pause_lab/bench.py sweep results/pause_lab/sweep_prefill_24576.json --unit prefill --prefix 24576
live/job.sh "$GPU" python pause_lab/bench.py sweep results/pause_lab/sweep_prefill_8192.json --unit prefill --prefix 8192
live/job.sh "$GPU" python pause_lab/bench.py sweep results/pause_lab/sweep_decode.json --unit decode --trials 300 --rounds 15
live/job.sh "$GPU" python pause_lab/igemm_test.py dg results/pause_lab/deepgemm.json
live/job.sh "$GPU" compute-sanitizer --tool memcheck python pause_lab/bench.py check "$POE_SCRATCH/cd.json" --small --batch d28 --pauses 2
live/job.sh "$GPU" compute-sanitizer --tool memcheck python pause_lab/bench.py check "$POE_SCRATCH/cd3.json" --small --batch d3 --pauses 2
for b in d28 l10; do live/job.sh "$GPU" python pause_lab/bench.py check results/pause_lab/check_decode_cut_$b.json --batch $b; done
for b in d28 l10 d20 d12 d6 d3 l28; do
  live/job.sh "$GPU" python pause_lab/bench.py sweep results/pause_lab/sweep_decode_cut_$b.json --unit decode --batch $b --trials 200 --rounds 10
done
C=i+e8+q32,i+e8+q32kv2,i+e8+q32kv3,i+e8+q32kv4,g8+e8+q32kv4
live/job.sh "$GPU" python pause_lab/bench.py check results/pause_lab/check_kv.json --configs ${C#i+e8+q32,}
live/job.sh "$GPU" python pause_lab/bench.py sweep results/pause_lab/sweep_prefill_24576_kv.json --unit prefill --prefix 24576 --configs $C
live/job.sh "$GPU" python pause_lab/bench.py sweep results/pause_lab/sweep_prefill_8192_kv.json --unit prefill --prefix 8192 --configs $C
python pause_lab/sanitizer_row.py results/pause_lab/sanitizer.json NAME=LOG ...      # CPU, from the memcheck logs
python pause_lab/tables.py                                                          # CPU: the tables of this README
```

For the long-prefill comparison, use a fresh directory and copy the inputs to the combined table from the saved runs.
The checks exercise both launch modes. At the shorter prefix the graph command selects only missing plans.
The stored sanitizer summary includes the failed and corrected preliminary checks. The command below reruns
the final reduced check.
Run the commands sequentially on a quiet node. Stop on any GPU fault or hang.

```bash
set -e
R=$(mktemp -d "$POE_SCRATCH/long-prefill-XXXXXX")
cp results/pause_lab/{sweep_prefill_24576,sweep_prefill_24576_kv,check_kv}.json "$R/"
CUDA_VISIBLE_DEVICES="" python pause_lab/test_prefill.py
live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 63 python pause_lab/bench.py \
    check "$R/long_check_small.json" --launch both --small --prefix 512 --tokens 8184 --pauses 1
for shape in 24576:8192 32768:8184 32768:8192; do
    p=${shape%:*}
    m=${shape#*:}
    n=$((p + m))
    live/job.sh "$GPU" python pause_lab/bench.py check "$R/long_check_$n.json" \
        --launch both --prefix "$p" --tokens "$m" --pauses 6
    live/job.sh "$GPU" python pause_lab/prefill_trace.py "$R/long_trace_$n.json" --prefix "$p" --tokens "$m"
    for mode in graph eager; do
        live/job.sh "$GPU" python pause_lab/bench.py sweep "$R/long_${mode}_$n.json" \
            --launch "$mode" --prefix "$p" --tokens "$m" --rounds 12 --trials 512
    done
done
live/job.sh "$GPU" python pause_lab/bench.py check "$R/long_check_controls.json" \
    --launch both --prefix 32768 --tokens 8184 --configs controls
for mode in graph eager; do
    live/job.sh "$GPU" python pause_lab/bench.py sweep "$R/long_${mode}_controls.json" \
        --launch "$mode" --prefix 32768 --tokens 8184 --configs controls
done
live/job.sh "$GPU" python pause_lab/queue_probe.py "$R/queue_probe.json"
live/job.sh "$GPU" python pause_lab/queue_probe.py "$R/queue_probe_offsets.json" --offsets
live/job.sh "$GPU" python pause_lab/prefill_trace.py "$R/long_trace_order.json" --prefix 32768 --tokens 8192 --seed 227
live/job.sh "$GPU" python pause_lab/prefill_trace.py "$R/long_trace_blocks_fixed.json" --prefix 32768 --tokens 8192 --trace-per-round
for s in 32 1; do
    live/job.sh "$GPU" python pause_lab/prefill_graph.py "$R/prefill_graph_$s.json" --splits "$s"
done
live/job.sh "$GPU" python pause_lab/prefill_graph.py "$R/prefill_graph_1_demo.json" --splits 1 --demo-kv
python pause_lab/tables.py "$R"
```

## Files
| File | What |
|---|---|
| `profile_vllm.py` | the kernels of one layer as the vLLM engine runs them (demo profile, synthetic weights, 4 layers), under the CUDA profiler |
| `layer.py` | one Qwen3-32B layer from this vLLM build's kernels, with the demo's gate kernel and the cutting options: GEMM pieces along tokens (along N in decode), attention by query chunks, key ranges or sequence groups, FA3 split-KV, elementwise kernels by rows, the interruptible GEMM |
| `bench.py` | `check`: every option against the uncut forward, and paused runs; `sweep`: cost in paired rounds and pause latency at random request times; `--batch`: the live decode cut's options on a padded decode batch (section 4b, tables by `live/cut_tables.py`) |
| `igemm.cu`, `pause_latch.cuh`, `igemm.py`, `igemm_cutlass.diff` | the interruptible GEMM: copies of CUTLASS 4.2.1's sm90 FP8 pingpong and cooperative kernels (the CUTLASS vLLM vendors) with vLLM's two prefill tile configurations and its scaled epilogue, patched to stop at a tile boundary on request and resume; `igemm.py` writes the patched headers from the installed CUTLASS at build time; the diff is the patch |
| `igemm_test.py` | the interruptible GEMM: `check` (against vLLM's kernel, with pauses), `bench` (cost, pause latency), `dg` (DeepGEMM block-FP8 at the same shapes) |
| `rows.py`, `tables.py`, `sanitizer_row.py` | row metadata (job id, board label, scratch path as `<POE_SCRATCH>`) and paired-round timing; the tables of this README from `results/pause_lab`; the sanitizer summary row |
| `prefill_runs.py`, `pause_host.py`, `park.cpp` | `bench.py --launch` checks and sweeps, including a host-only pause and release thread independent of Python and CUDA |
| `prefill_trace.py`, `prefill_tables.py` | separate eager launch traces, paired cost and pause tables, tile-stop estimate |
| `queue_probe.py`, `queue_probe_tables.py` | native release while Python queues more work, with observers for the Python lock and a side stream |
| `prefill_graph.py`, `prefill_graph_tables.py` | offline V1 whole-forward graph capture, dispatch, correctness, time and memory |
| `test_prefill.py` | CPU tests for the short last piece, reuse of saved rows, byte and attention comparisons, native release, queue timing, graph dispatch and trace joining |

## Differences from the measured code
- **Launch traces.** The original per-context traces used the script at `dd45bcf`. The shuffled run used
  `3714b04`, which also records individual large gaps. The first attempt to restart profiling between
  rounds exported every trace at the end and lost the earlier durations. Its row is **retracted** in
  §3e. The corrected script saves each trace as soon as the profiler stops and validates durations.
  All paired cost and park trials ran separately with profiling off.
- **Queue test.** The first run used `9e27139`. The follow-up added `--offsets` and kept the same native
  release, interpreter lock and side-stream copy probes.
- **Offline vLLM.** The smaller-pool graph runs used the version at `e3aca3d`. The later `--demo-kv`
  option retains the demo's full KV pool. For that check the graph's new KV slots start as FP8 NaNs
  and the eager slots as zeros. The earlier checks started both at zero. The timed steps are unchanged.
- **Reduced checks.** The short tail initially failed an FA3 argument check before the affected launch.
  The first passing subset predates the full grid selection, the build cache fix, the independent CPU reference,
  the checks for missed stores and the thread CPU clock. Its row records those earlier hashes. The layer and GPU
  kernels are the same in both successful reduced checks. The new long-prefill study had no GPU faults or hangs.
- **Short last step.** The earlier prefill sweeps used 8,192 new tokens. The shorter step in §1 had 8,184.
  §3e distinguishes those shapes at the long prefix. The lab now matches the short step’s pingpong tile for
  o and down, keeps the final log-sum-exp buffer contiguous and clamps rounded row boundaries at the end of the
  query. The FA3 key bound and rope cache already followed the batch length. No GPU kernel source changed.
  The build now skips rewriting identical CUTLASS inputs on every invocation.
- **Gates.** `kernel+q32` includes the gates between rope and quantization and between SiLU and quantization.
  Earlier `q32` treated each pair as one step. Neither plan splits internal FA3 bookkeeping. The original graph
  cells in §3e retain the earlier request loop and input handling. Use the paired percentages for comparisons
  across jobs, since clock drift affects absolute times.
- **Rows and script versions.** `bench.py` gained the key-range configurations (`i+e8+q32kv2` to `g8+e8+q32kv4`) and
  the check's `--configs` after the runs of sections 2, 3, 3b and 4. Those rows record the earlier `bench.py` hash;
  the code of the configurations they ran is unchanged. The first run of the subset check failed at its last step
  (the kernel list looked up a configuration the subset left out) and wrote no row; fixed and rerun. `tables.py`
  changed after every run (it reads rows only).
- **Decode cut (section 4b).** `layer.py` and `bench.py` gained padded batches, the live cut's group call, the
  `seqk`/`seqg`/`tok` plans and the gate mode `gemm` after the rows of sections 1–4. The attention output buffer is
  now zeroed once at allocation (padding rows are never written); the code of the earlier configurations is otherwise
  unchanged. The lab's gate ids for groups and GEMMs are its own (100 + k, 200 + k), not the live demo's
  (`live/cut.py`, `live/gemm_gates.py`). A first set of decode-cut sweeps with contexts in sorted order and without
  the split cap was superseded and not kept.
- **Gate numbering.** Attention pieces get positions 100 + k after the KV write. Past 100 pieces (`q16kv8`, `q8kv16`,
  `q32kv4`) they overlap the positions of the gates after the elementwise kernels (201–206). Only the gate ids these
  options report are affected; the timing and the paused runs are not.
- **Kernels.** The layer harness runs vLLM's CUDA custom ops for the norms, rope, SiLU and quantization; the engine
  runs Inductor's Triton kernels for the same work (section 1). The original sweeps used 8,192 new tokens at every prefix; at the
  24,576-token prefix the engine scheduled 8,184, where vLLM picks the 128×128 pingpong tile for o and down
  (section 1).
- **The interruptible GEMM** is built with the host's nvcc (CUDA 13.4) against torch's CUDA 12.9 runtime; vLLM's own
  kernel comes from its wheel. CUTLASS's unmodified kernel built the same way gives vLLM's output bit for bit
  (section 5, plain0/plain1).
- **Earlier versions and runs.** The first interruptible version had its latch words in a static `__shared__` array,
  which moved CUTLASS's dynamic shared memory off the alignment its TMA buffers need: a GPU fault under memcheck
  (section 6, v0). `igemm_bench_v1.json` (section 5c) is the version without the relay; it was written as
  `igemm_bench.json` and renamed when the relay version's run took that name. A first full run of all scripts was
  discarded without committing its rows: its layer check copied outputs on the default stream while the next forward
  ran on a non-blocking stream (spurious mismatches), and its timing ran every option once per round without pairing
  (spreads of tens of percent at the power cap).
- **Not built.** Section 3e estimates an interruptible FA3 and describes the source work it would need.
  The serving study's interruptible DeepGEMM patch r5 was written for DeepGEMM 2.8.1 while vLLM vendors
  2.6.1. It yields SMs to a challenge beside the GEMM. This study needs the forward to park.
  Section 5b times DeepGEMM's block-FP8 kernel against vLLM's CUTLASS kernel at the same shapes.
