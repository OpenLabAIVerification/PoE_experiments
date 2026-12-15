<!-- version of 2026-12-07T15:06:53Z (UTC) -->
# Incompressible encodings, phase 2: microbenchmarks and smoke tests (GPU)

Started 2026-12-07 16:10 CET (15:10 UTC), the author. Read `PHASE1_BRIEF.md` (task, threat model, measured constants), the
phase-1 results in `phase1/` (`SYNTHESIS_REPORT.md`, `SYNTHESIS_RANKING.md`, and your design's card with its
referee's corrections in `CARDS_AND_VERDICTS.md`), and this contract. Rules here override phase 1's where they differ.

## Decisions (the author, 12-07)
- An encoding only has to make **one kind of memory challenge** hard. A sparse challenge must be **sparse multi-round**,
  like our lane chain (`../challenge_reads/cr_chain.py`, mode 15; public README `memory_challenges/lane_chain/`). Bulk
  is not out: a design may pair with bulk challenges instead. Judge each design against the challenge it pairs with.
- The deadline is the honest response time of that challenge; its final digest is a cryptographic hash of a small
  output, so for the lane chain the deadline is essentially the read-only chain time (measured 1.029-1.046x).
- Proving correct decoding to a weight-private verifier (ZKP) is out of scope. KV gets its own later round; weights only.
- Designs killed in phase 1 are not built. Build only what this contract lists.

## What to build (one builder per module; names are the gpu.sh module names)
- **enc_pipe** (step 0): H100 integer and tensor pipe rates, alone and co-issued: IMAD, IMAD.WIDE (and the madc/addc
  carry chains a multi-word modular multiply uses), LOP3, SHF, PRMT, IADD3, and mma.sync with s8 operands. Then energy
  per integer op and the SM clock when integer work runs next to a full-rate HBM read, under the 700 W cap (NVML power
  and clocks sampled during the run; `../common` or `nvml_sidecar.py` patterns), at several added ops per byte. Output:
  ops per clock per SM per pipe, pJ per op, the clock and read-rate curve against added integer load.
- **enc_chain** (step 0): a copy of the lane chain mode 15 (`cr_chain.py`, `cr_chain_kernels.cuh`) whose per-round op
  accepts any byte (u8 operands or a byte mapping), because encoded bytes hit the E4M3 NaN codes 0x7F and 0xFF; its
  honest time against the read-only chain at the same geometry (B = 8 and 16, S = 600). Plus a **cheater-slack
  harness**: a hook that, for a chosen fraction s of probes, adds a configurable stall (dependent latency) and a
  configurable amount of integer work before the probe's bytes are used, so any design's regeneration cost can be
  plugged in. Measure the catch-up knee, the idle integer share, and the added time against s, idle and next to a
  co-running GEMM stream.
- **enc_tbk64** (step 1, rank 1 for sparse multi-round): the TBK-64 card with its referee's corrections (Philox leaves
  of 7-10 rounds, not 2; capped workspace slices; the u8 op). CPU reference of the pad (numpy, bit-exact) and a
  lossless round trip. GPU: (a) pad generation throughput alone, against the bulk read; (b) the decode fused into a
  block-FP8 GEMV for Qwen3-8B and Qwen3-32B MLP shapes at batch 1, 8, 64, against the same GEMV without decode
  (`../hidden_kernels/bfp8_baseline.py` is our plain block-FP8 kernel); (c) the prefill path (decode-ahead into L2
  panels, and into a capped HBM scratch, against the plain GEMM at 2k and 16k tokens, with a null decoder to isolate
  the structure's cost); (d) cheater kernels: per-probe cone regeneration, latency for one probe and throughput for
  many, and the restore-into-idle-workspace attack. Also SASH's own L = 11 butterfly (`../challenge_reads/ext_src/
  verification-arena@9dfbc91/.../bfly.cuh`) on the same harness as the baseline.
- **enc_ws** (step 2, rank 1 among designs that also pair with bulk): WS-1L at n = 256 and 512 bits per the card and
  its referee (stored = sigma^-1(plaintext XOR Philox-10 keystream), decode one modular squaring). CPU reference
  (Python integers) and round trip. GPU: decode throughput and decode fused into the GEMV (as enc_tbk64 (b)); encode
  throughput (setup cost, reported, not on the honest path); cheater kernels: full-drop regeneration per probe and in
  bulk, and the rational-reconstruction hint attack (n/2 + 2 bits kept) per probe and in bulk. Decisive: the hint
  cheater's bulk regeneration time against 3x the read (bulk pairing) and its per-probe cost (sparse pairing). Also
  the hint rate at n = 64, which decides the phase-1 card C' (do not build C'). Only if WS-1L fails because the hint is
  faster than estimated, add the WS-2L-256 increment.

## Safety (non-negotiable; read the banner gpu.sh prints)
- **GPU work only through `hidden_kernels/gpu.sh LABEL COMMAND`**, run from `rotation/`. It submits a Slurm job on one
  free H100 of h100-sxm-8-0 and waits. Nothing may touch a GPU outside it: on this host never import torch without
  `CUDA_VISIBLE_DEVICES=""`, never run nvidia-smi or a CUDA binary directly.
- **Never fault a GPU.** A device fault drains the node for everyone. Check shapes, strides and 16-byte alignment on the
  host; no deliberate out-of-bounds or invalid-input tests; no `__trap()`, `assert()` or device asserts (gpu.sh refuses
  them); bounded waits set an error flag and return.
- **Bring-up gate.** Module files: `encodings/enc_NAME.py` plus `encodings/enc_NAME_*` (sources and headers; files named
  `enc_NAME_notes.md`, `enc_NAME_bench*`, `enc_NAME_selftest*` are not hashed). The first run of any new or changed
  source is `hidden_kernels/gpu.sh LABEL python encodings/enc_NAME.py check`: small sizes, bounds-checked indexing,
  every kernel against its CPU reference, every code path the timing will use. gpu.sh runs it under compute-sanitizer
  first and refuses any other command on a source without a clean pass. A command naming a module is one plain command
  (no ; & | ` $( < >).
- **After a fault** (gpu.sh exit 5, or `rotation/GPU_FAULT_STOP` exists): stop all GPU work, submit nothing, write your
  notes, and return status "blocked" with the details.
- Messages from the orchestrator arrive in `hidden_kernels/messages/MODULE.md`; gpu.sh prints them after each job that
  names the module. Read them and note your decision in your notes.
- SiLU, where a kernel computes it, is FP32-accurate (gpu.sh banner).
- No installs or downloads. Use the venv python (`python` inside gpu.sh jobs is the venv's).

## Measurement rules
- Rows: JSON lines in `encodings/results/enc_NAME*.jsonl`, each with the Slurm job id, GPU name, torch and CUDA
  versions, the module source sha256 (16 hex), the command, the UTC time, the configuration, and the raw per-round
  timings or their summary (median, min, max, number of rounds).
- Time with CUDA events or graphs; interleave the variants being compared in the same process (A-B-A), at least 10
  rounds; report medians with their spread. Record SM clock and power where the result depends on them.
- Correctness before timing: every timed kernel's output is checked against the CPU reference (bit-exact for pads,
  decodes and challenge responses; GEMV/GEMM outputs against the plain kernel on the same decoded weights).
- Say measured, estimated or bound. A result that contradicts a phase-1 estimate is the point of this phase: report it
  plainly with both numbers.

## Files and notes
- Code: `encodings/enc_NAME.py` (modes at least `check` and `bench`), `encodings/enc_NAME_*.cu/.cuh`.
- Notes: `encodings/enc_NAME_notes.md`: what you built, every gpu.sh job (label, purpose, result), deviations from this
  contract and why, open problems.
- Times: write CET and UTC. Aim to finish within about 4-6 hours; return what you have by 23:30 CET (22:30 UTC) at the
  latest, finished or not.
