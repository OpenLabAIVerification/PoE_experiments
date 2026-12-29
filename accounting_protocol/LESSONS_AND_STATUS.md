# Accounting Protocol v3 — Standing Decisions, Lessons & Status

Concise checkpoint of project-owner decisions, verified single-GPU overhead measurements, ruled-out experiments, and open research tracks. Read this before proposing protocol changes or launching new overhead experiments.

---

## 1. Standing Rules & Owner Decisions

> **NEVER add, weaken, or change protocol or project requirements without asking the project owner first.** Do not invent extra constraints (for example, batch invariance) and do not silently relax hard requirements (for example, interruptibility or challenge response latency).

1. **Determinism — batch invariance is NOT a requirement:** Each forward pass already logs and commits its actual batch geometry / written rows (`rows_w`) and outputs together in `M_t`, so the verifier replays under the logged batch conditions. Only **reproducibility within fixed conditions** is required. Exact bit-identity with stock vLLM is **not** required; if modifying a kernel for interruptibility changes outputs deterministically, that is acceptable.
2. **Interruptibility and fast challenge response are hard requirements:** Meeting fast pause/response latency may require low-level custom kernel engineering and specialized optimization; that engineering cost is accepted when needed.
3. **Research priority — transferable protocol-overhead lessons over regular-inference tuning:** Understanding *incremental protocol overhead* and extracting design laws that transfer to future software/hardware stacks is more valuable than squeezing extra throughput out of this specific vLLM/H100 checkout.
4. **Fair-baseline accounting:** Always measure incremental protocol overhead as `(T_1 - T_0) / T_0` on matched hardware, crediting ordinary inference (`T_0`) with every reusable inference or transport improvement. Compare like-for-like kernels (e.g. a custom kernel with a fused pause check vs. the *same* custom kernel without the check — never vs. stock vLLM).
5. **Witness is a separate networked device (not the prover host's CPU):** In real deployment, the witness runs on a separate device sending challenges over the network. Local single-host Unix-socket quirks and Python witness GC are test-harness concerns, not production requirements. No specialized witness hardware or GPU-direct transport is required by the protocol.
6. **Measured overheads are upper bounds, not lower bounds:** Single-GPU figures below show what this implementation achieves; they do not establish an unavoidable protocol floor.

---

## 2. Archive & Source-of-Truth Pointers

- **Reference code on `main` (`b699062`):** [SPEC.md](SPEC.md), [CRYPTO_AND_WIRE.md](CRYPTO_AND_WIRE.md), [README.md](README.md), and the lean v3 implementation (`live/`, `kernels/`, `verifier/`, `witness/`, per-unit HBM remainder caps covering `97.47%` prefill / `97.74%` decode physical HBM).
- **Full overhead study archive — branch `archive/v3-overhead-study-2026-12-26` (`f9f7315`):** Kept off `main` so `main` stays lean. Contains:
  - `accounting_protocol/results/evidence_collection/` — 12 topic reports (`README.md`, `ORDER.md`, `TIMINGS.md`, `ROOM.md`, `BOUNDARIES.md`, `CLOCK.md`, `CYCLE.md`, `PREFILL.md`, `PROCESSOR.md`, `REPLIES.md`, `CHECKS.md`, `METHOD.md`), `validate.py`, `booklet.py`, all JSON row files (`records/`), and sanitized engine variant patches (`programs/engines/{manifest.json,ondevice.patch,onreset.patch,preview.patch,while.patch}`).
  - `accounting_protocol/results/serving_time/` — 14 earlier study reports (`FLOOR.md`, `COUNTING.md`, `DETAILS.md`, `GAPS.md`, `COMMITMENTS.md`, `OVERLAP.md`, `TRANSFER.md`, etc.).
- **Validation coverage on `f9f7315` (`validate.py`):** 816 timed workers (784 main + 32 OpenMP CPU runs), 556 live evidence workers checked (`archive_match`, CPU reconstruction, `public_log_ok`), 165,310 recorded replies, 10 producer-linked handoffs (368 response roots, 5,888 sampled intervals, 1,464 closed producer obligations), 34/34 targeted prefill bank controls (`ControlPass`, 82 roots, 1,312 intervals), 23 targeted decode bank controls, and fresh staged rebuilds with tamper-rejection checks.

---

## 3. Verified Headline Overhead (`archive/v3-overhead-study-2026-12-26`)

Workload: Qwen3-32B FP8 on single 400 W H100 NVL per worker, 32 requests (`33,854` decode tokens / `425,984` imported KV tokens; `235,122` prefill new rows / `294,912` imported KV rows), 2 Hz local witness unless noted, paired medians [min, max] against matched ordinary controls receiving all shared inference/receiver optimizations.

| Study & configuration (2 Hz unless noted) | Boards | Extra serving time | Extra GPU energy | Extra prover cores | Local witness p99 / max | Source row file |
|---|---:|---:|---:|---:|---:|---|
| Decode, spinning waits (early CPU publish) | 6 | +4.09% [3.81, 4.33] (+6.99% @ 16 Hz) | +3.48% [3.43, 3.58] | ~+1.81 (1.98 total) | 2.056 / 2.141 ms | `device_ladder.json` |
| Decode, sleeping socket + blocking input event | 6 | +4.79% [4.24, 5.21] (+7.81% @ 16 Hz) | +4.14% [3.82, 4.27] | +0.093 [0.085, 0.098] (+7.20 CPU-s) | 2.079 / 2.121 ms (0 > 2.5 ms) | `device_final.json` |
| Decode, sleeping + `GOMP_SPINCOUNT=0` | 4 | +4.96% [4.48, 5.07] (vs 4.82% default) | +4.04% [4.01, 4.22] | +0.072 [0.072, 0.074] (-20.6% CPU-s) | 2.063 / 2.094 ms | `task_decode.json` |
| Decode, earlier → revised direct comparison (spinning) | 6 | 8.47% → 4.05% warm (9.92% → 5.54% w/ serial save) | — | 2.055 → 1.977 total | 2.035 / 2.096 ms | `cycle_decode.json` |
| Prefill, earlier → revised direct comparison (spinning) | 6 | 9.56% → 5.28% warm (10.36% → 6.13% w/ serial save) | — | 2.177 → 1.724 total | 2.053 / 2.468 ms | `cycle_prefill.json` |
| Prefill, sleeping receiver + early layer-0 reply | 6 | +5.09% [4.90, 5.43] (+8.68% @ 16 Hz) | +3.74% [3.43, 3.96] | 0.736 total (-0.992 vs spinning) | 2.113 / 2.282 ms | `balanced_prefill.json` |
| Prefill, matched two-event CPU control | 4 | +4.39% [4.32, 4.98] (+5.06% vs faster ordinary) | +3.27% [2.84, 3.88] | +0.263 [0.256, 0.264] (+9.25 CPU-s) | 2.093 / 2.144 ms | `limited_prefill.json` |
| Prefill, matched two-event + `GOMP_SPINCOUNT=0` | 4 | +4.80% [4.58, 5.36] (vs 4.28% default) | +3.57% [3.00, 4.13] | +0.125 [0.116, 0.125] (-49.2% CPU-s) | 2.104 / 2.257 ms | `task_prefill.json` |

### Where the measured overhead goes

- **Pause support (`47.4%` spinning / `39.9%` sleeping decode; `45.1%` prefill):** `+1.31 s` decode (essentially 100% GPU-active) and `+0.72 s` prefill. In mirrored decode tests (`BOUNDARIES.md`), empty one-warp launches across `1,192,760` boundaries reproduced **`66.8%` (`0.777 s`)** of the `1.164 s` real-check cost — launch count and graph/overlap disruption dominate over check-body instructions.
- **Commitments, resets, and evidence gaps at 0 Hz (`42.6%` spinning / `50.4%` sleeping decode; `45.6%` prefill):** `+1.17 s` spinning / `+1.63 s` sleeping decode, `+0.73 s` prefill. Eliminating all additional GPU inactivity while holding active time fixed still leaves **`2.68% [2.40, 2.97]`** spinning (`2.40%` sleeping) decode overhead (`ROOM.md`). In traced runs (`serving_time/DETAILS.md`), the four GPU evidence kernels totaled `791 ms` decode / `524 ms` prefill:
  - KV slot resets: `345.8 ms` (`5,754` launches) decode / `393.4 ms` (`5,305` launches) prefill — largest single non-pause kernel cost.
  - KV digests & records: `225.1 ms` (`2,754` launches) decode / `107.3 ms` (`1,024` launches) prefill.
  - GPU ledger Merkle reduction: `164.6 ms` (`37,202` launches) decode / `11.9 ms` (`2,185` launches) prefill — worst measured-to-counted-arithmetic ratio on decode (`5.7×`).
  - Hidden-state digests: `54.7 ms` (`1,958` launches) decode / `10.9 ms` (`115` launches) prefill.
- **2 Hz challenge execution (`~10%` decode, `9.4%` prefill):** `+0.28–0.31 s` decode (`~2.0 ms/reply`), `+0.15 s` prefill. Measured GPU challenge interval (`~1.70 ms`) is already close to the `1.32 ms` (`0.264%`) peak-bandwidth model for `5.190 GB` random reads (`serving_time/FLOOR.md`).
- **Memory, persistence & startup:** Non-filler HBM growth is `+38.03 MiB` decode / `+98.00 MiB` prefill (`+35.33 / +34.28 MiB` peak tensor allocation). Serial witness open/close + local archive writes add `+1.007 s` decode / `+0.271 s` prefill outside serving (header caching halves decode serialization `0.803 → 0.402 s`, `CYCLE.md`). Fresh-process decode setup adds `+7.44 s` / `+593.7 MiB` ready PSS for pause support (mostly `6.44 s` earlier first-touch CUDA init offset by `-5.47 s` inside engine open, plus `+5.15 s` vLLM init/`torch.compile`) and `+2.34 s` / `+54.2 MiB` for live accounting.
- **Replay note (`CHECKS.md`):** The default cache-free verifier rejected a real 2,048-row producer handoff when regenerating imports in narrower chunks (`1,024 + 32` vs. producer's `2,048`); matching the producer width passed all 10 joint handoffs. This reflects kernel-selection differences across batch widths and confirms that cache-free replay should match the producer's logged batch geometry (not require batch-invariant kernels).

---

## 4. Transferable Lessons Learned

1. **Decouple commitment publication from framework/Python unpacking:** Previewing next-step slots and publishing `M_t`/`R_t` from pinned buffers before Python unpacks the sampled result saved `1.605 s` (`4/4` boards; `0.953 s` from pinned publication alone, `TIMINGS.md`). Across all `1,809` ordinary decode transitions, CPU commitment hashing itself took only `53.9 ms [47.0, 54.7]`.
2. **Synchronization, launch count, and scheduling — not PCIe or witness bandwidth — dominate overhead:** All `10,077` explicit host/device publication copies total only `82.16 MiB` (`0.154%` of imported KV, `PROCESSOR.md`); witness socket traffic is `4.04 KiB/s` at 2 Hz. The real costs are `1.19M` standalone pause launches, `37.2k` decode ledger launches, `5.3k–5.8k` reset launches, and host-GPU handoff gaps.
3. **Wait policies trade CPU cores for small latency/time penalties:** Switching both receiver socket and accounting input waits from busy-spin to sleep freed `1.718 [1.710, 1.746]` decode cores (down to `+0.093` incremental cores) for `+0.54% [0.25, 1.20]` serving time (`+76 µs` prover-send mean latency). Setting `GOMP_SPINCOUNT=0` cut remaining extra prover CPU by `49.2%` on prefill (`0.270 → 0.125` cores) and `20.6%` on decode (`0.093 → 0.072` cores).
4. **Interlocking pre-write host windows removes prefill tail waits at ~0% cost:** Allowing responses during host preparation before the first weight/KV write eliminated all 20 gate-804 waits `> 500 µs` (`1,374 → 69 µs` max) and all 17 replies `> 2.5 ms` in `window_prefill.json` (`<0.05%` time delta). Porting to another engine requires identifying and guarding its earliest state write.
5. **Re-evaluate baselines whenever you optimize:** Crediting shared V1/receiver improvements only to the evidence worker would have understated matched decode overhead (`2.52%` vs. true `4.19%` in `device_plain.json`).

---

## 5. Negative / Low-ROI Experiments Already Ruled Out

Do not repeat these under the same assumptions:

- **GPU `M_t`/`R_t` commitment kernel under a host-mediated witness** (`device_packets.json`, `ondevice.patch`): Slower by `+106 ms [29, 251]` @ 2 Hz (`0/4` boards) and `+175 ms` @ 0 Hz because the host still waits for the packet and mediates witness I/O. *(Re-opens only if a prover design sends commitments directly from GPU to the network without host-CPU mediation.)*
- **Native C99 batch launcher for 64-slot gated resets** (`TIMINGS.md`, `onreset.patch`): Cut host submission `93.7 → 23.5 ms`, but `+2.8 ms [-11.2, 30.7]` wall because `~386 ms` of GPU reset work already masked host submission.
- **CUDA-graphing routine GPU ledger submissions** (`serving_time/GAPS.md`): Modest/inconsistent (`+129 ms` @ 2 Hz, only `4/6` faster @ 0 and 16 Hz); early submission beat it more cleanly.
- **Deferring CPU publish to model entry** (`TIMINGS.md`): `+17 ms [-97, 80]` net wall time despite `-25.8 ms` transition gap — not worth the extra state and guards.
- **Already-exhausted minor knobs on this stack:** Widening reset/pull chunks (`64`/`32`), custom single-sleep timers (under `schedutil`+`C2`, see §6.4), prefill `ledger_ready` overlap (`11.9 ms` total), and host-CPU rewrites of GPU-bound reset/transfer intervals.
- **Ruled out by isolated H100 NVL microbenchmarks (Tracks A–D):**
  - **Hardware preemption, high-priority streams, and Hopper Green Contexts for challenge execution:** Multi-context preemption (`p99 = 2,248 µs`) and high-priority streams (`p99 = 2,418 µs`) do not preempt saturated kernels; Green Contexts fail on three axes — `100%` torn 1-KiB KV chunks under concurrent writes (violating `SPEC §5.2`), `2.6–2.88×` HBM contention blowup (`10.6–38.9 ms` on 32–8 SMs), and permanent compute carveout tax (`+2.50%` even for 2 SMs, `+7.48%` for 8 SMs).
  - **Hopper PDL (`cudaGridDependencySynchronize`) on standalone pause gates:** Strictly slower (`+18%` to `+50%`).
  - **Caching 256 per-site prefill conditional WHILE graphs:** Permanently consumes `+42.0 MiB` of opaque driver HBM remainder for only `0.6–10.1 ms` (`0.032%`) saved; `> 95%` of the `+239–247 ms` cost (`+8.1 µs/call`) is GPU-side `finish_pass` + conditional-node dispatch invariant to caching.
  - **Striped/cluster/prologue tricks below Hopper's `~700 ns` multi-CTA epilogue floor:** 16-stripe padded reduction (`+208–365 ns` worse), `4×1` cluster elect-one (`+6.6 µs` cliff), CTA-0 prologue latch (`+1.1–2.7 µs`), and prologue WHILE (`+9.5 µs`) all lost to single-word `atom.relaxed.gpu + __noinline__`; unlatched prologue broadcast tore `20/20` partial executions.
  - **Fusing `IMPORT` `kv_dig` into chunked `pull.cu` or CPU-hashing imports:** Fused `pull+kv_dig` lost by `-13%` (`13.19` vs `11.67 ms` at `ni=4096`) because per-chunk `~15.5 µs` hashing tails starved PCIe across `128` gate-bounded chunks; 16-core AVX-512 CPU hashing peaked at `30.6 GB/s` and lost by `-66%` (`19.39 ms`) under DDR5/PCIe contention.
  - **Coalescing `bf512` HBM writes or overlapping resets with prefill:** Coalescing boosts standalone writes `1,372 → 3,599 GB/s` yet saves `0.0 ms` under `bf512` INT32 compute; overlapping resets with compute-bound power-capped prefill FP8 GEMMs loses `-68%` to `-297%` (Green Contexts) or breaks even (`+1.3%`, SW priority).
  - **Optional GPU-direct NIC commit delivery under `K = 1` step-synced inference:** Idealized IBGDA breaks even (`-3.4 µs/step`) and `io_uring` loses; only flips useful under multi-step GPU-resident (`K ≥ 4`) engines with verified GPU-direct NIC hardware.
  - **Independent per-rank pause or naive simultaneous broadcast on TP $\ge 2$:** Independent pause scales challenge overhead linearly (`P×`, `22.7%` at TP=8 @ 16 Hz) and doubles reply latency to `3.42 ms` (`> 2.5 ms`) on overlapping challenges; naive simultaneous broadcast triggered `7.5%–15.0%` real NCCL deadlocks on TP=2 NV12.

---

## 6. Transferable Architectural Design Laws (Isolated H100 NVL Microbenchmarks)

Measured on isolated 400 W H100 NVL GPUs (132 SMs, CUDA 12.9/13.4, Driver `595.112.07`, dual AMD EPYC 9654 `schedutil` `1.50–3.70 GHz`, AVX-512, 32 MiB/CCD L3; all new CUDA kernels verified bit-exact and `compute-sanitizer` `memcheck`/`racecheck` clean; interleaved rounds):

### 6.1 CPU vs. GPU Data-Plane Placement (Clean-Slate Audit)
- **Large-HBM data reductions stay strictly GPU at all `B ≥ 1`:** `lane128_v3` (`1.54 ms`, `3.38 TB/s`), `bf512`, `hid_dig` (coalesced `25.8 µs` at `B≤512`), `response_root`, and **adaptive `kv_dig`** (`4-warp/slot` Hopper dynamic-smem cuts `B≤256` GPU time **`2.78×`** from `67.5 → 24.3 µs`, beating CPU even at `B=1`; switch to `1-warp/slot` at `B≥512`). Keep chunked interruptible PCIe ingress pure (`pull.cu` beats `cudaMemcpy2DAsync` `1.48×` on fragmented `BS=16` blocks) and run standalone GPU `kv_dig` once from HBM3 (`+4.2%`).
- **Sparse trees, sequential chains, and small host-originating metadata stay strictly CPU (1–4 cores within 1 CCD):** Split outer 104-B `rec` (`10.3 µs` at `B=32`, `23.3 µs` 4t at `B=2048`), zero-malloc AVX-512 `M_t` (`rows_root` `nw=2048`: `360 → 52 µs`, beating GPU `67 µs`), batched `prefix_extend` (`153 → 4.3 µs` at `B=32`), and **persistent incremental CPU `Λ_t`** onto CPU.
  - **Cold-L3 & future-scale check (`393K → 1M → 2M` slots, `24 → 128 MiB` tree):** Out-of-order MLP prevents a DRAM cliff — even 100% L3-evicted cold 4t CPU (`27.6–50.4 µs` for `K=1..32`, `129.6 µs` `blocked_2048` at `2M` slots) beats GPU full-rebuild (`235 µs`) everywhere. Against GPU incremental (`1-CTA`/`coop`), cold CPU still wins for decode `K≤64`, while GPU incremental edges out cold CPU by `15–56 µs` at large `K≥256/2048` at the cost of `64–128 MiB` of unchallenged HBM remainder.
  - **Combined payoff:** Cuts staging to **1 tiny `4B·n` H2D (`slot_u32`) + 1 `32B·n` D2H (`kvd_h`)**, removes `K_rec` from GPU, eliminates `Sync #2`, frees **`~33 MiB`** unchallenged HBM (`64–128 MiB` at `1M–2M` slots), and drops decode `kv_dig + rec + M_t + Λ_t` from `~256 → ~80 µs/step` (and `rec`/`rows_root`/`imps_root`/`Λ_t` can overlap `lm_head`/`sample_tokens`, leaving `< 10 µs` after sampling).
- **Zero-host-bounce GPU control loops:** Never poll GPU interrupt-retry status with per-layer `stream.synchronize()` (`PrefillStop` 64 syncs/step costs `+1.00 ms/step`). Use `cudaGraphCondTypeWhile` on low-call-count loops (`Vocabulary`, `PrefillStop`, `bf512` reset), **not** on `29,440` per-GEMM prefill calls where its `+8.1 µs/call` GPU dispatch costs `+239–247 ms`.

### 6.2 Interruptibility & Epilogue-Fusion Design Law
- **Cooperative software pause gates are mandatory** so `lane_v3` gets all SMs and `100%` HBM bandwidth on a formally drained `SPEC §5.2` snapshot.
- **Direct-vs-Hint stop-budget crossover (`W* ≈ 120–150 µs`):** Guarded device-hint avoids the `~900–1,050 ns` PCIe read on the unchallenged path but carries a fixed `Δ_rsp ≈ 35–53 µs` SM-acquisition delay for `rsp3_wait`. For tight budgets (`p99 ≤ ~110 µs`), direct mapped-host at coarser spacing (`~96 µs`: `p99 = 109.7 µs`, `+2.35%` fused) beats standalone hint at `~48 µs` (`+3.73%`). Above `p99 ≥ 150–200 µs`, **fused device-hint dominates** (`~192 µs` → `p99 = 238 µs` at `+0.70%`; `~479 µs` → `p99 = 562 µs` at `+0.35%`), backed by periodic direct checks.
- **Epilogue-fusion hierarchy:** (1) **1-CTA zero-atomic epilogues** eliminate `94.8%` of empty launch cost (`1,038 → 208 ns`); (2) **Eager prefill kernels** cut check cost `60%–71%` (`3,652 → 1,039 ns`); (3) **CUDA-graph `4–264`-CTA kernels** cut empty launch cost `58%–72%` (`~700–790 ns` hardware floor) using `atom.relaxed.gpu` on unchallenged activation kernels (~90% of boundaries), `atom.acq_rel.gpu` only on KV-mutating kernels, `__noinline__` cold park path, and `__constant__`/single-pointer pause args (zero hot-loop register perturbation). Do **not** fuse single-word atomics into short `≥ 2,048`-CTA grids (`+1,649` vs `+1,141 ns` standalone); for closed-source vendor GEMMs, fuse into the adjacent custom elementwise kernel.

### 6.3 KV Reset Architecture (3-Level Hierarchy)
- **Level 1 — Allocator/system reuse (biggest lever):** Because `SPEC §4.2` permits slot reuse without wire expiry (`placement_v3.py` already cancels pending resets on reuse), switching from FIFO free-block queues + eager `AGES={"prefill": 0, "decode": 256}` to **LIFO (MRU) free-block reuse** + lazy retention-driven resets eliminates most steady-state `bf512` resets altogether.
- **Level 2 — Dual-pipe `S3_lf_W66` kernel (when resets run):** Direct SM 9.0 pipe probes prove `LOP3`/`SHF`/`IADD3` share Hopper's **64-op/SM/clk** INT32 ALU pipe (half of `COUNTING.md`'s 128-op/SM/clk assumption), setting a `~187 GB/s` (`258 ms` decode / `238 ms` prefill) floor. Offloading `112 IADD3` to Hopper's disjoint 64-op/SM/clk `IMAD` pipe (`mad.lo.u32` uniform `1u`, 40 regs, 0 spills) speeds up compute `1.163×`, and a single Conditional-WHILE lock-free pipelined wave-commit kernel (`S3_lf_W66`) cuts serial reset time `1.29×` (`371.7 → 288.2 ms` decode, `342.9 → 265.3 ms` prefill; host submit `338.8 → 0.28 ms`) at `p99 = 66.2 µs` pause latency.
- **Level 3 — Decode-only aux-stream overlap:** On HBM-bound decode, lazy aux scrubbing (`1,024–2,048` slots/step) hides `56.7%–57.0%` with zero-static-tax SW Hi/Lo `cap16`/`cap32` (`60.3%` with reset-step-only `16/116` Green Contexts; `88%–90%` during decode GQA attention), cutting exposed decode resets from `371.7 → ~115–125 ms` (requiring dual-stream `(l, r_done)` pause tracking, already permitted by `SPEC §5.2`).

### 6.4 Control Plane, Separate Networked Witness & Multi-GPU TP Scaling
- **Root cause & fix for the `+433 ms` sleeping-CUDA-event tax:** The `+493–504 µs/step` blocking gap decomposes into `+102.5 µs` CUDA IRQ+futex (20%), `~+330 µs` Linux `schedutil` `3.70 → 1.50 GHz` collapse + `1 ms` ramp lag (66%), and `~+63 µs` `C2` (`1,600 µs` residency) exit + cold cache (14%), partially offset on 400 W GPUs by power-cap recovery. Fix at provisioning via `performance` governor + `C1`-only on serving cores, or in user space (zero root) via **C2-avoiding chunked sleep-then-poll** (`0.8–1.0 ms < T_C2` micro-naps until `T_EMA - 0.5 ms`, then `cudaEventQuery` = **`0%` slowdown at `0.049` cores**; or `cudaEventBlockingSync` + `1.5 ms` C1 keepalive = **`0.007` cores** removing `79%` of the tax). The same C2/`1.50 GHz` collapse explains `REPLIES.md`'s `+15–20 µs` sleeping-responder processing tax.
- **Separate networked witness:** Synthesizing `challenges/network_rtt/` (2-host 100 GbE `43.6 µs` sparse / `56.7 µs` max; `+6.0 µs` under `54/47 GB/s` PCIe KV offload) with V3 binary-wire benchmarks (`4.05 KiB/s` `S`+`C` stream) confirms ordinary Ethernet/IP fits `< 2.5 ms` easily: `~1.80–2.10 ms` p99 spinning (use 2× backup listeners to eliminate `> 1 ms` kworker spikes) or `~1.95–2.25 ms` p99 sleeping (`SO_BUSY_POLL=50` + blocking `recv()` at `0.006` cores beats `poll`/`epoll` by `7–30 µs`).
- **Multi-GPU TP $\ge 2$ pause coordination (`safe_epoch_hbm`):** Fast path writes `exited_d[0] = seq` to local HBM (`0.00 ms` extra overhead vs single-GPU `indep`; beats synchronous `nvlink_vote` by `-0.59 ms/step`). On group challenge, coordinator computes dynamic `safe_gate = max(max_r(exited_r)+1, max_r(parked_r))` (in production, mirrored by pre-launched `rsp3_wait` to avoid host CUDA locks), yielding `0/120` deadlocks, `120/120` same-gate convergence, `p99 = 118–131 µs` park on TP=2 NV12 (projected `< 200 µs` through TP=8), and `O(1)` challenge tax in TP degree `P` (`~0.38%` @ 2 Hz, `~3.0%` @ 16 Hz; simultaneous per-GPU nonces are also strictly harder for a cheater to pool HBM across GPUs).

---

## 7. Open Design Questions *(Informational Only — No Requirements Changed)*

1. **Future-profile filler ALU-vs-HBM scaling:** Because future GPUs scale HBM/Tensor FLOPS faster than scalar INT32 `LOP3`/`SHF`, `bf512`'s `~187 GB/s` ceiling (`4.7%` of H100 HBM) grows as a share of serving time whenever cold resets occur (even with LIFO reuse minimizing steady-state resets). If a future profile re-evaluates filler cost, the controlling knob is `BF_L` / filler ALU density.
2. **Multi-GPU TP commitment structure:** Extending `SPEC §1` to TP=4/8 works cleanly with synchronized group challenges under `safe_epoch_hbm`; the open protocol-design choice is per-rank vs. aggregated `kv_dig`/`Λ_t` commitments across sharded KV heads.
3. **Target stop-wait latency (`D_1`/`D_2` budget):** Widening decode pause spacing from `~50 µs` to `~150–200 µs` with fused epilogues cuts pause overhead `3×–4×` while keeping `p99` stop wait `~210–240 µs` (`~2.0–2.1 ms` total 100 GbE reply). Future stacks should pin the desired `p99` stop budget before selecting check density and direct-vs-hint mode.
