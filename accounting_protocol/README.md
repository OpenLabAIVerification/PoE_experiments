# Serving Accounting Protocol (v3)

Standalone implementation of Serving Accounting Protocol **v3** for single-GPU Qwen3-32B FP8 serving with online timed memory challenges, interruptible inference, and offline history-free paused-image and selective-replay verification.

- **Protocol specification:** [SPEC.md](SPEC.md)
- **Cryptographic instantiation & wire format:** [CRYPTO_AND_WIRE.md](CRYPTO_AND_WIRE.md)

## Architecture

| Module | Purpose |
|---|---|
| `core/` | BLAKE3 + level-by-level odd-carry Merkle tree (`merkle_cpu.c` + `crypto_v3.py`), `u64` private `req_id` allocation, inclusive `prefix_ref` (`pos + 1`), canonical unkeyed `kv_dig`, typed 104-byte keyed KV records `rec`, multi-step `import_prod_refs_fast`, and standalone CUDA kernels (`bf512_v3.cu`, `lane_v3.cu`, `merkle_v3.cu`). |
| `kernels/` | Interruptible coverage schedule (`cut_v3`, `igemm_v3`, `repeat_gemm_v3`, `prefill_stop_v3`, `vocab_gate_v3`), mid-forward pause gates (`gate_v3`, `gates_v3`), GPU ingress pull (`ingress_pull_v3`), and decode entry (`decode_entry_v3`). |
| `witness/` | Out-of-process stateless witness (`witness_v3.py`): control-channel readiness barrier (`genesis` → `Y` → `G`), skip-while-busy Poisson schedule (no backlog queue), non-starvable absolute `open_deadline`, ordered `E` end-of-observation drain, $O(1)$-RAM streaming log seal over `[start_ns, end_ns]` with bounded cyclic-GC suspension during observation/drain, and external `witness.receipt`. |
| `live/` | Live Qwen3-32B FP8 vLLM serving integration (`serve_v3.py`, `online_v3.py`, `image_v3.py`, `publication_v3.py`, `responder_v3.py`, `placement_v3.py`, `evidence_v3.py`, `transfer_v3.py`, `workload_v3.py`), standalone prepared KV bank builder (`prepare_bank_v3.py`), and one-step shape-preserving subset replay (`recompute_v3.py`). |
| `verifier/` | Offline public log verifier (`log_v3.py`), Check 1 memory-binding verifier (`check1_v3.py`), Check 2 standalone `LOCAL_FWD` / `IMPORT` / output verifier (`check2_v3.py`), abstract history-free auditor (`audit_v3.py`), and live Qwen3-32B FP8 paused-image reconstruction & selective-replay auditor (`live_audit_v3.py`) using `secrets.SystemRandom()` by default (`audit_seed=None`). |
| `tests/` | Unit & adversarial audit tests (`test_core_and_audit.py`), GPU publication & transposed weight-tail tests (`test_publication_v3.py`), live responder/witness & `commit_gate` / `pp_first` regressions (`test_responder_live.py`), prover trace-consistency self-test (`test_trace_consistency.py`), live Qwen3-32B paused-image & selective-replay audit suite (`test_live_audit_v3.py`), matched control comparison (`sync_control_v3.py`), and sanitized benchmark aggregator (`benchmark_table_v3.py`). |
| `results/` | Sanitized measurement exports: quiet-host 4-way controls & split-prompt handoffs ([fullbank_controls.json](results/fullbank_controls.json)), 30-minute 4 Hz endurance soak ([soak_4hz.json](results/soak_4hz.json)), and live paused-image / selective-replay verification ([live_audit.json](results/live_audit.json)). |

## Implementation Notes (Qwen3-32B FP8 / H100 NVL)

- **Physical storage-order weight tails:** Parameter tensors (`34,318,625,792` B total parameters, including column-major FP8 `mlp.down_proj.weight` tensors) are sliced via flat stride-1 storage views (`as_strided((numel,), (1,))`) into `16,330` whole 2-MiB challenged weight pages (`W`: `34,246,492,160` B / `31.89 GiB`) and an unaligned tail remainder (`72,133,632` B / `68.8 MiB`) whose digest (`weight_tails_digest`) is stored in `profile.json`, bound into `setup.profile_hash`, and excluded from timed memory challenges `W`.
- **Compatible worker key scope:** Producer and consumer workers sharing a model commitment share `(W, K_w)`, authenticated `weight_tails_digest`, and `kv_encoding_tag`, while maintaining strictly independent per-unit `K_rec` and `K_resp` (enforced across both `IMPORT` and feedback-only cross-session links).
- **Private `u64` `req_id` & handoff modes:** Request IDs are secretly allocated unsigned 64-bit integers. Generated-token handoffs inherit the producer's `req_id` and link cross-session `prev_gen_feedback`; prompt continuations allocate a fresh `req_id` without inheriting generated-token history.
- **Earlier `commit_gate` (non-blocking `l = L`):** `commit_gate(step.t)` is enqueued at the end of `stage_gpu()` (after forward, `lm_head` / `VOCAB_GATE`, and chunked `kv_records`, before token sampling, CPU `M_t`, and `<0.2 ms` `led` Merkle hashing). Challenges arriving after `commit_gate` passes answer immediately at `(T = t-1, l = L)` against the stable pending image while holding `commit(t)` until the reply is serialized.
- **Checkpoint stride profiles (`C | S`, `S = 150`):**
  - Default `C = 1`: interval-testable `ck` buffer (`10,137,600` B / `9.67 MiB`).
  - Named whole-lane profile `C = 150`: whole-lane `ck` buffer (`67,584` B / `66.0 KiB`).
- **Runtime & tail-latency engineering:**
  1. **Whole-worker preferred NUMA placement (`--numa-bind preferred`):** `serve_v3.py` applies `numactl --preferred=<gpu_node>` before importing `torch`/`vllm` (respecting any existing explicit policy), preventing Linux `task_numa_work` scans of the ~60 GiB pinned host KV bank on responder and main threads while still permitting remote fallback instead of OOM.
  2. **Decode batch warmup (`--warm-requests 25`):** Decode warms through deployed concurrency (`25` requests, `~2.4–2.6 s` outside the serving timer) before opening the witness window, avoiding first-visit `cudaGraphLaunch` stalls on larger decode batches.
  3. **Prefill first-pass block-0 polling (`pp_first` `"linear"`):** `repeat_gemm_v3.py` polls the pause flag on CTA 0 across all 132 blocks, avoiding early-arrival Cluster-65 starvation without reducing active block count.
  4. **Streaming witness seal & per-step timing:** `witness_v3.py` stream-seals the canonical receipt directly from `witness_v3.log` ($O(1)$ witness RAM) with bounded cyclic-GC suspension/restore across observation and drain; `workload_v3.py` records per-step wall timings (`step_ms`, `step_ms_max`, `step_ms_top5`) in all modes.
- **Scope & provenance boundaries:**
  - `verifier/live_audit_v3.py` is the full offline plaintext verifier (ZKP stand-in): it authenticates weights, physical weight tails, layout, public GPU filler, and witness logs/receipts, reconstructs the paused 87.97 GiB GPU image at `(T, l, r_done, i_done)`, verifies exact 4,224-lane `response_root` + canonical `verify_check1_interval` proofs, clears KV completely, and executes true single-request selective Qwen3-32B FP8 replay (`keep = {q}`) + greedy `lm_head` checks + real producer `IMPORT` closure. `tests/test_trace_consistency.py` is a lighter prover-side trace self-test over persisted artifacts.
  - Prepared-bank controls (`--bank`) synthesize placeholder producer source references; real cross-worker producer closure is exercised by fresh-process split-handoff runs (`--split-handoff --export` → `--producer`).
  - Passing `--filler-seed <64-hex>` records `filler_seed_supplied: true` (authority-supplied seed per specification); omitting it generates a local CSPRNG seed (`filler_seed_supplied: false`).
  - The matched 4-way controls below isolate async scheduling, the interruptible coverage schedule, and full online accounting (`bare`, `sync`, `schedule`, `live`).

## Benchmark & Verification Results (Qwen3-32B FP8, NVIDIA H100 NVL `400.00 W`, Driver `595.112.07`)

### 1. Quiet-Host Repeated Interleaved Full-Bank 4-Way Controls (`32` requests, 3 counterbalanced repeats)

All 24 full-bank runs and 3 split-handoff runs ran sequentially on a single quiet H100 NVL (`400 W`, GPU 0, `memory_policy=prefer:0`) with identical runtime `source_sha256` (`bcd81235d53b9844...`), counterbalanced across repeat orders `(bare, sync, schedule, live)`, `(live, schedule, sync, bare)`, and `(sync, live, bare, schedule)`. Sanitized per-run and aggregate data (including per-step timing and idle/non-idle reply splits) live in [results/fullbank_controls.json](results/fullbank_controls.json).

Memory layout for all `live` runs (`C = 1`, `rate = 2.0 Hz`, `--check`): **87.97 GiB** challenged (`94.0%` of GPU VRAM: `31.89 GiB` challenged weights + `48.00 GiB` KV + `8.07 GiB` pad), `72,133,632` B (`68.8 MiB`) unchallenged weight tails, `5,750.0 MiB` remainder (`<= 5,760.0 MiB` profile limit). Engine open (`~34–35 s`), warmup (`2.43–2.63 s` decode / `4.91–5.20 s` prefill), and live setup (`~2.1 s`) are outside the serving timer and recorded separately in `summary_v3.json`.

#### Decode (`32` staggered requests, `512–1,536` generated tok/req, `33,854` forward tok, `425,984` imported KV tok; `bare`: 1,960 steps, others: 1,958 steps)

| Mode | Async | Coverage | Accounting | Elapsed med [min–max] (s) | Throughput med (tok/s) | vs `bare` | vs `sync` | vs `schedule` | Match `bare` | Match `schedule` | Repeat deterministic |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bare` | on | off | off | 70.358 [70.345–71.051] | 481.2 | — | -1.68% | -5.49% | 32/32 | 0/32 | yes |
| `sync` | off | off | off | 71.560 [71.504–72.568] | 473.1 | +1.71% | — | -3.88% | 30/32 | 0/32 | yes |
| `schedule` | off | on | off | 74.448 [74.394–75.297] | 454.7 | +5.81% | +4.04% | — | 0/32 | 32/32 | yes |
| `live` | off | on | on (`2 Hz`) | **77.307 [77.121–77.719]** | **437.9** | **+9.88%** | **+8.03%** | **+3.84%** | 0/32 | **32/32** | **yes** |

*Decode live replies (`468` replies across 3 repeats, `public_log_ok=True`, `367,627` reset rows/run, `10` live post-`commit_gate` `l = L` hits):*
- Pooled all (`468`): p50 / p95 / p99 / max **`1.946 / 2.016 / 2.068 / 2.291 ms`** (`0 > 3 ms`, `0 > 15 ms`, `0 > 50 ms`).
- Non-idle (`445`): p50 / p99 / max **`1.948 / 2.071 / 2.291 ms`** (`0 > 3 ms`). Idle (`23`): max **`1.991 ms`** (`0 > 3 ms`).
- Run-median GPU challenge p50 **`1.72 ms`**. Repeat 2 experienced one isolated `528.9 ms` `max_after_ms` hiccup on step 854 (`step_max = 576.5 ms`; repeats 1 and 3 had `max_after_ms = 17.2 / 60.0 ms`, `step_max = 140.8 / 142.2 ms`); all controls had `step_max <= 149.2 ms`.

*Sequence identity isolation:* `schedule` vs `live` is **32/32** bit-exact across all 3 repeats (100% repeat-deterministic). On long 1,500-token decode, even `bare` vs `sync` differs on 2/32 sequences due to async batching; the 32/32 shift between `sync` and `schedule` isolates enabling the coverage schedule as a whole (attention grouping plus projection/vocabulary kernels), with zero divergence from online accounting or pausing.

#### Prefill (`32` requests, `235,122` forward tok, `294,912` imported KV tok; `bare`: 30 steps, others: 29 steps)

| Mode | Async | Coverage | Accounting | Elapsed med [min–max] (s) | Throughput med (tok/s) | vs `bare` | vs `sync` | vs `schedule` | Match `bare` | Match `schedule` | Repeat deterministic |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bare` | on | off | off | 37.684 [37.636–37.686] | 6,239.4 | — | -0.62% | +6.55% | 32/32 | 32/32 | yes |
| `sync` | off | off | off | 37.920 [37.748–38.089] | 6,200.5 | +0.63% | — | +7.22% | 32/32 | 32/32 | yes |
| `schedule` | off | on | off | 35.368 [35.313–35.543] | 6,647.9 | -6.15% | -6.73% | — | 32/32 | 32/32 | yes |
| `live` | off | on | on (`2 Hz`) | **36.317 [36.176–36.356]** | **6,474.2** | **-3.63%** | **-4.23%** | **+2.68%** | **32/32** | **32/32** | **yes** |

*Prefill live replies (`196` replies across 3 repeats, `public_log_ok=True`, `190,434` reset rows/run, `2` live post-`commit_gate` `l = L` hits):*
- Pooled all (`196`): p50 / p95 / p99 / max **`2.033 / 2.178 / 2.294 / 2.408 ms`** (`0 > 3 ms`, `0 > 15 ms`, `0 > 50 ms`).
- Non-idle (`195`): p50 / p99 / max **`2.035 / 2.294 / 2.408 ms`** (`0 > 3 ms`). Idle (`1`): **`1.883 ms`**.
- Run-median GPU challenge p50 **`1.83 ms`**. All 3 live repeats had `max_after_ms = 24.2–24.7 ms` and `step_max = 1,857–1,866 ms`; all 3 `sync` repeats had `step_max = 2,011–2,026 ms`.

### 2. 30-Minute 4 Hz Endurance Soak (`C = 1`, `--check`)

Both 30-minute runs (`source_sha256: bcd81235d53b9844`, Decode on GPU 0 `prefer:0` + Prefill on GPU 4 `prefer:1`, exported in [results/soak_4hz.json](results/soak_4hz.json)) used an external start/finish barrier so neither process initialized or exited inside the other's serving window. Counts and maxima are reported descriptively (`3 ms` is a diagnostic cutoff, not a protocol deadline; policy bands are `D_1 = 15 ms`, `D_2 = 50 ms`, `hard_close = 500 ms`).

| Workload (`4.0 Hz`, ~32.5 min) | Throughput (tok/s) | Replies (non-idle / idle) | p50 (ms) | p95 (ms) | p99 (ms) | p99.9 (ms) | Max (ms) | > 3 ms | > 10 ms | > 15 ms | Max GPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Decode (`960` reqs, `38,143` steps, `986,739` fwd tok) | 497.9 | **7,954** (7,590 / 364) | **1.969** | **2.044** | **2.097** | **2.282** | **2.728** | **0** | **0** | **0** | 1.843 |
| Prefill (`1,580` reqs, `1,504` steps, `12,318,788` fwd tok) | **6,332.5** | **7,557** (7,450 / 107) | **1.976** | **2.148** | **2.275** | **2.518** | **3.854** | **1** | **0** | **0** | 2.351 |

- Both runs passed `public_log_ok=True` with `0` replies `> 10 ms` and `0` replies `> 15 ms` across **15,511** challenges (`153` decode / `47` prefill post-`commit_gate` `l = L` hits). Idle reply maxima were `2.027 ms` (decode, 364 idle) and `2.226 ms` (prefill, 107 idle).
- The single reply above 3 ms (`prefill #2584`, `3.854 ms`, `gpu = 1.787 ms`, `prep = 1.900 ms`) landed at layer-0 QKV (`gate 804`), where pre-submission host delay precedes QKV launch.

### 3. Fresh-Process Two-Worker Split-Prompt Handoff (`rate = 4.0 Hz`, `--check`, `prefer:0`)

| Worker | Stride `C` | Steps | Fwd tok | Imported tok | Elapsed (s) | Replies (non-idle / idle) | Reply p50 / max (ms) | GPU chal p50 (ms) | `public_log_ok` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Producer `prefill` (`--export`) | 1 | 3 | 24,576 | 0 | 3.05 | 9 (8 / 1) | 2.15 / 2.23 | 1.92 | True |
| Consumer `decode` (`C=1`) | 1 | 36 | 169 | 20,480 | 0.77 | 6 (6 / 0) | 1.94 / 2.05 | 1.71 | True |
| Consumer `decode` (`C=150`) | 150 | 36 | 169 | 20,480 | 0.76 | 3 (3 / 0) | 1.88 / 1.92 | 1.66 | True |

Verified by both `tests/test_trace_consistency.py --check-filler-gpu --run-tamper-tests` and the full offline GPU verifier below:
- Multi-step split prompt (`14,336` tokens spanning producer steps `[1, 2, 3]`) exported and imported with non-identity slot mapping (`20,480/20,480` slots differ from token position; `20,464/20,480` consumer physical slots differ from producer physical slots), distinct producer/consumer local indices, and a high-bit `u64` private `req_id` (`>= 2^63`).
- Both generated-token handoffs (`4` cross-session feedbacks) and prompt continuation (`1` fresh-`req_id` continuation) verified against both sealed witness logs and external receipts.

### 4. Offline Live Paused-Image & Selective-Replay Verification (`verifier/live_audit_v3.py`)

Measured on a fresh verifier H100 NVL over all 5 saved runs above ([results/live_audit.json](results/live_audit.json)). Every run supplies pinned external receipts, applies the same `TimingPolicy` (`D_1 = 15 ms`, `D_2 = 50 ms`, `hard_close = 500 ms`, `max_slightly_late = 0`, `max_very_late = 0`) and strict single-socket checks to both workers, authenticates every committed step's `StepMetaOpening` (`M_u` and `S_u`) before building the output sampling population, reconstructs the 87.97 GiB paused GPU image for Check 1 (asserting exact 4,224-lane GPU `response_root` + canonical `verify_check1_interval` proofs), clears KV completely, and executes true single-request selective Qwen3-32B FP8 replay (`keep = {q}`) with non-circular `prefix_tokens` binding + GPU `kv_dig`/producer `prefix_ref` checks on cached imports + greedy `lm_head` checks.

Real two-worker handoffs run in strict mode (`allow_unverified_bank_imports=False`, `min_challenges=1` for these short functional handoffs; production `min_challenges` thresholds belong to deployment policy) and are kept strictly separate from prepared-bank controls (`allow_unverified_bank_imports=True`, separate `ControlPass` verdict that never emits `Accept`, with skipped bank imports counted explicitly). Deliberate challenge selections and boundary probes are recorded separately from random draws in [results/live_audit.json](results/live_audit.json).

#### Real Two-Worker Handoffs (`verdict: Accept`, `0` skipped imports, `9/9` real `IMPORT` obligations closed)

| Audited Run | Stride `C` | Replay Mode (`kv` files read) | Audited Challenges `(cid: T, l, r_done, i_done)` | Check 1 `response_root` & Intervals | Check 2 Selective Replays (live / inert rows) | `lm_head` | Obligations (open / closed) | Check 2 Time (s) |
|---|---:|---|---|---|---|---:|---|---:|
| `handoff-decode-c1` | 1 | `recompute_imports` (`0`) | `1: (0, 0, 0, 10720)`, `2: (3, 39, 0, 2048)`, `6: (23, 64, 0, 0)` | **Exact match**, 48/48 (`8.0 / 6.5 / 7.0 s`) | 7 (`115 / 367`; `23,040` recomputed slots) | 5/5 | 5 opened | 17.06 |
| `handoff-decode-c1` *(standalone Check 2)* | 1 | `cached_authenticated_producer` (`2`) | `1: (0, 0, 0, 10720)` *(req 0 only in Check 1)* | **Exact match**, 4/4 (`5.9 s`) | 1 (`10 / 1`; req 1 untouched by Check 1, `1,024` cached slots authenticated) | — | 0 opened | 2.86 |
| `handoff-decode-c150` | 150 | `cached_authenticated_producer` (`5`) | `1: (13, 19, 0, 0)`, `2: (20, 5, 0, 0)` | **Exact match**, 2/2 full 150-rd lanes (`8.0 / 9.5 s`) | 7 (`141 / 429`; `23,040` cached slots authenticated) | 5/5 | 4 opened | 21.84 |
| `handoff-prefill` | 1 | no imports (`0`) | `1: (0, 31, 0, 0)`, `5: (2, -1, 0, 0)` | **Exact match**, 32/32 (`5.6 / 4.2 s`) | 14 (`79,360 / 76,288`) | 5/5 | **9/9 closed** | 25.31 |

#### Prepared-Bank Full-Bank Controls (`verdict: ControlPass`, separate from `Accept`)

| Audited Control | Stride `C` | Audited Challenges `(cid: T, l, r_done, i_done)` | Check 1 `response_root` & Intervals | Check 2 Selective Replays (live / inert rows) | `lm_head` | Skipped Bank Imports (coupled / residency) | Check 2 Time (s) |
|---|---:|---|---|---|---|---|---:|
| `decode-r1-live` | 1 | `1: (18, 62, 0, 16384)`, `49: (406, 64, 0, 0)`, `94: (913, 0, 0, 5600)` | **Exact match**, 48/48 (`59.2 / 82.1 / 116.4 s`) | 9 (`4,261 / 107,266`; `167,936` cached slots authenticated) | 5/5 | `23 / 19` | 432.66 |
| `prefill-r1-live` | 1 | `1: (1, 35, 0, 28672)`, `33: (14, 64, 5677, 20480)` | **Exact match**, 32/32 (`20.7 / 30.5 s`) | 7 (`42,040 / 56,264`; `61,440` cached slots authenticated) | 5/5 | `0 / 0` | 46.57 |

- **Partial-import boundary verification (both sides of `i_done`):**
  - `handoff-decode-c1` `cid=1` (`10,720 / 14,336`): verified paused GPU bytes and residency on ordinal `10,719` (slot `6,255` from `Λ_1`, `import_verified(pstep=2, pslot=7743)`) and ordinal `10,720` (slot `6,224`, deterministic `F_kv` filler across all 64 layers).
  - `decode-r1-live` `cid=94` (`5,600 / 16,384`): verified paused GPU bytes on ordinal `5,599` (slot `37,743` from `Λ_914`) and ordinal `5,600` (slot `37,744`, retaining `Λ_913` from step 22, request 21).
- **Policy & stage-asserted negative tests (all passed):**
  - Policy verdicts: `min_challenges=100` on 6 challenges → `Insufficient evidence`; absent producer with `allow_pending=True` → `Pending`.
  - 9 stage-asserted rejections: missing external receipt (`external witness receipt required`), true 1-byte flip at a single challenged KV coordinate (`reconstructed paused-image GPU response_root mismatch`), forged `hid_dig` consistently committed into `M_1`/`Λ_1` (`recomputed hid_dig mismatch`), forged emitted token consistently committed into `M_1` (`lm_head greedy token mismatch`), reused producer `K_rec` with re-sealed witness log (`linked workers K_rec must be distinct`), tampered physical `weight_tails_digest` with updated `profile_hash` and re-sealed log (`independent verifier physical weight_tails_digest mismatch`), strict missing-producer `IMPORT` draw (`missing authenticated producer session`), omitted output in unsampled step 35 (`all-step M_35 authentication failed`), and 1-byte corrupted cached `.kv` during standalone Check 2 with zero Check 1 (`cached import slot kv_dig mismatch`).

## Protocol Overhead: Theoretical Minimum vs. Example Demo

Every conforming online worker pays five distinct classes of work. Separating first-principles resource demand from what the example vLLM/H100 NVL demo currently spends clarifies which costs are intrinsic to the protocol and which come from framework integration.

### 1. Theoretical Minimum Work & Resource Demand (First Principles)

The table below estimates minimum hardware demand on a single 400 W H100 NVL (`3.9 TB/s` peak HBM3, `64-op/SM/clk` INT32 ALU + `64-op/SM/clk` IMAD) for the 32-request workload (`33,854` decode / `235,122` prefill written rows; `425,984` decode / `294,912` prefill imported rows; `2 Hz` challenge rate). This counts serial demand for the mandatory operations under ideal utilization; it is a resource floor for the protocol's required work, not a proof that a full serving engine cannot overlap parts of it or must match it.

| Protocol component | Scaling & bottleneck | Minimum work / resource | Serial floor at `2 Hz` |
|---|---|---|---|
| **Timed memory challenges (`lane128_v3`)** | Linear in challenge rate `r`; HBM3 bandwidth bound | `5.190 GB` random HBM reads/challenge (`4,224 × 150 × 8 KiB`); `~4 KiB/s` witness wire traffic | **`~0.26%`** peak-BW (`1.32 ms`/reply); **`~0.34%`** at `3.38 TB/s` measured (`1.54–1.70 ms`) |
| **Online commitments (`hid_dig`, `kv_dig`, `rec`, `Λ_t`, `M_t`, `R_t`)** | Linear in written/imported rows; tiny at steady state | `128 KiB` KV + `10 KiB` hidden hashed/slot; `36 B/row` PCIe metadata; 104-B `rec` + `O(K log N_slots)` incremental CPU `Λ_t` (`< 0.1 ms/step`, AVX-512) | **`~0.03%`** decode / **`~0.08%`** prefill |
| **Deterministic KV resets (`bf512`)** | Linear in *uncancelled* cold resets; Hopper INT32/IMAD ALU bound (`~187 GB/s` dual-pipe ceiling) | `128 KiB`/reset slot; under `SPEC.md §4.2`, new writes before the grace deadline (`--age`) cancel pending resets | **`< 0.1%`** with reuse cancellation; **`~0.4–0.7%`** for `~340–370K` eager resets (`~240–260 ms`) |
| **Interruptibility (pause support)** | Stop-latency budget `W` vs. dispatch/scheduling | Pause-flag check every `<= W` (`p99 <= 150–250 µs` for `< 2.5 ms` total reply) + clean drain (`SPEC.md §5.2`) | **`~0.35–0.70%`** with fused epilogue checks (`200–500 µs` spacing); higher with standalone launches or sync scheduling |
| **GPU memory footprint** | Fixed protocol metadata + runtime floor | `~12–13 MiB` GPU protocol state (`~10 MiB` checkpoints + `~2.5 MiB` digest staging; **`0 B` GPU ledger** when incremental `Λ_t` lives on CPU) | `~0.013%` of HBM (`~2.3–2.5%` unchallenged remainder is CUDA/PyTorch/weight-tail floor) |

Taken together, the mandatory cryptographic and challenge work itself is **`~0.30–0.35%`** at `2 Hz` without cold resets (or **`~0.7–1.1%`** including `~0.35–0.70%` fused pause checks; **`~1.1–1.8%`** when full eager `bf512` resets also execute). Cryptographic hashing, PCIe staging, and witness network bandwidth are small compared with challenge reads, pause dispatch, scheduling, and uncancelled resets.

### 2. Example Demo Overhead (Qwen3-32B FP8, 400 W H100 NVL)

Because specialized kernels in this repo run faster than stock vLLM on prefill (and differently on decode), incremental protocol overhead must be read against explicit reference baselines — keeping `async_scheduling` state and study boundaries separate:

- **Interruptibility alone on the current synchronous code (`serve_v3.py`, `schedule --coverage`, 0 Hz, 2 reversed-order board pairs):**
  - *Decode:* **`+2.48% [+2.35, +2.61]`** (`+1.74 s`) vs. plain synchronous V1 (`+1.84% [+1.33, +2.36]` after granting 4-request FA3 grouping, which itself slowed synchronous V1 by `+0.62% [+0.24, +1.01]`), and **`+4.02% [+3.69, +4.36]`** (`+2.78 s`) vs. default asynchronous vLLM (which includes `+1.51% [+1.31, +1.70]` for switching from the default async runner to synchronous V1).
  - *Prefill:* **`+5.66% [+5.64, +5.69]`** (`+1.81 s`) vs. synchronous kernel-matched prefill (`31.98 s`, same fast CUTLASS tiles, FA3 geometry, and unsplit fused ops without pause checks or per-layer stream syncs), and **`-3.54% [-3.75, -3.32]`** vs. unmodified default asynchronous vLLM (`34.99 s`), because the specialized prefill kernels run `9.46%` faster than plain synchronous vLLM (`35.32 s`).
- **Accounting, resets, and `2 Hz` challenges on top of interruptibility:** Sequential `2 Hz` runs on the current code add roughly **`~+2.0%` decode** and **`~+2.1%` prefill** over `schedule --coverage`, with **`0 B` GPU ledger** (`K_rec` strictly off GPU) and `~0.01` idle responder CPU cores (`poll(5 ms)`).
- **What is recoverable with async scheduling and graph-based retry (separate 6-board paired studies, `2 Hz`):**
  - *Decode (async V1 bridge + early pinned publication + trimmed decode gates + `IMAD` + CPU/GPU split):* **`+3.43% [+3.12, +3.82]`** vs. matched asynchronous ordinary decode (`async_scheduling = True`, which itself runs `1.50%` faster than unmodified stock vLLM), using `+0.15` extra prover CPU cores (`+6.10%` at `16 Hz` with `poll(5 ms)`).
  - *Prefill (conditional-graph attention retry + `--submission-window 2` + `IMAD` + CPU/GPU split):* **`+5.09% [+4.79, +5.33]`** at default `--age 0` (`338,868` reset rows) and **`+3.89% [+3.69, +4.07]`** at `--age 16` (`42,560` reset rows, `-87.4%` resets, trading `+2.58 GiB` mean inactive KV retained inside the existing 48 GiB KV pool) — both measured against a synchronous `ordinary` prefill control (`async_scheduling = False`). A separate 6-board paired check on that exact `ordinary` prefill control measured `async_scheduling = False` vs. `True` at **`+1.02% [+0.96, +1.43]` (`+0.320 s`, identical outputs)**, so against an async-scheduled matched prefill control those prefill totals sit roughly `~+1.0 pp` higher (`~+6.1%` at `--age 0`, `~+4.9%` at `--age 16`; historical 6-board saving of conditional-graph retry + `--submission-window 2` was `1.118 s [0.781, 1.298]` at `2 Hz`).

### 3. Why the Demo Exceeds the `~1%` Floor

Almost none of the gap between the `~1%` theoretical budget and the `~3.4–6%` demo overhead comes from BLAKE3 throughput, PCIe transfers, or witness networking. It is dominated by three engineering overheads:

1. **Standalone pause-gate launches** instead of fused kernel epilogues (`~1.2–1.9%`).
2. **Synchronous scheduling and per-layer host syncs** in `serve_v3.py` (`+1.51%` decode runner/sync cost; `+1.02%` prefill sync scheduling plus per-layer `stream.synchronize()` in `prefill_stop_v3.py`).
3. **Eager `bf512` KV resets** when `--age 0` or finite request bursts prevent incoming writes from cancelling pending resets (`~0.5–1.2%`).

## Differences from the measured code

The [original soak export](results/soak_4hz.json) counted idle replies as non-idle. Use the
[corrected distributions](results/soak_4hz_split.json) for the split. The pooled measurements
are unchanged. To regenerate the split from the two original witness logs, run
`python -m accounting_protocol.tests.benchmark_table_v3 "$SOAK_DIR" --soak-split`.

The [archived audit](results/live_audit.json) predates the change that makes both verifiers
check each sampled output against the forward pass for its recorded input. The original
audit did not record its job ID, GPU, software versions or source hash. New reports
include these details.

The shipped serving tables ([fullbank_controls.json](results/fullbank_controls.json),
[soak_4hz.json](results/soak_4hz.json)) were measured under the earlier shared `5,760 MiB`
remainder cap (`94.0%` of H100 NVL HBM) and before the current online publication and
scheduling optimizations. Current code uses per-unit remainder caps (`2,432 MiB` prefill /
`2,176 MiB` decode, `97.47%` / `97.74%` of physical HBM and `97.99%` / `98.26%` of
CUDA-visible HBM), splits online publication across GPU (`hid_dig` + adaptive `kv_dig`) and
host CPU (AVX-512 `rec`, `M_t`, and persistent incremental `Λ_t` with `0 B` GPU ledger and
`K_rec` off GPU), offloads `bf512_v3` additions to Hopper `IMAD`, sleeps with `poll(5 ms)`
in the responder, skips idle mapped reads and captured decode GEMM gates `{801, 802, 803}`,
reuses/slices 4-row decode FA3 groups, and adds `--no-step-memory-poll` and `--live-connector`.
The live auditor recognizes both the legacy `h100nvl_fp8_v3_48g` profile and the per-unit
profiles so archived runs remain auditable.

## Reproduction Commands

```bash
export POE_SCRATCH="${POE_SCRATCH:-$PWD/.scratch}"
export FA3_SOURCE="${FA3_SOURCE:?path to vllm-flash-attn}"
export HF_HOME="${HF_HOME:?path to HuggingFace cache}" HF_HUB_OFFLINE=1
export BANK="${BANK:-$POE_SCRATCH/bank_v3}"
export OUT="${OUT:-$POE_SCRATCH/v3-run}"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TORCH_CUDA_ARCH_LIST=9.0 OMP_NUM_THREADS=4

# 1. Unit tests & compute-sanitizer (memcheck + racecheck)
python -m accounting_protocol.tests.test_merkle_cpu_v3
python -m accounting_protocol.tests.test_planning_v3
python -m accounting_protocol.tests.test_core_and_audit
python -m accounting_protocol.tests.test_publication_v3
python -m accounting_protocol.tests.test_decode_groups_v3
python -m accounting_protocol.tests.test_responder_live
compute-sanitizer --tool memcheck --error-exitcode 42 python -m accounting_protocol.tests.test_publication_v3
POE_MEMCHECK_FAST=1 compute-sanitizer --tool memcheck --error-exitcode 42 python -c \
  "from accounting_protocol.tests import test_responder_live as tr; tr._test_commit_gate_boundaries(1); tr._test_commit_gate_boundaries(10); tr._test_pp_first_linear_early_responder()"
compute-sanitizer --tool racecheck --error-exitcode 42 python -m accounting_protocol.tests.test_publication_v3

# 2. Build a fresh 32-prompt Qwen3-32B FP8 KV bank (if not already prepared)
python -m accounting_protocol.live.prepare_bank_v3 "$BANK" --count 32

# 3. Fresh-process two-worker split-prompt handoff (C=1 & C=150) + trace & live offline verification
#    (Optional: pass --filler-seed <64-hex> to supply an external authority filler seed.)
python accounting_protocol/live/serve_v3.py "$OUT/handoff-prefill" \
  --mode live --unit prefill --split-handoff --coverage --export --check --rate 4.0 --stride 1 --age 0
for C in 1 150; do
  python accounting_protocol/live/serve_v3.py "$OUT/handoff-decode-c${C}" \
    --mode live --unit decode --split-handoff --producer "$OUT/handoff-prefill" \
    --coverage --check --decode-tokens 32 --rate 4.0 --stride "$C"
  python -m accounting_protocol.tests.test_trace_consistency "$OUT/handoff-decode-c${C}" \
    --producer "$OUT/handoff-prefill" --check-filler-gpu --run-tamper-tests
done

# 4. Quiet single-GPU 3-repeat counterbalanced full-bank 4-way controls
for UNIT in decode prefill; do
  for SPEC in "1:bare sync schedule live" "2:live schedule sync bare" "3:sync live bare schedule"; do
    REP="${SPEC%%:*}"
    for MODE in ${SPEC#*:}; do
      EXTRA=""
      [ "$MODE" = "schedule" ] && EXTRA="--coverage"
      [ "$MODE" = "live" ] && EXTRA="--coverage --rate 2.0 --stride 1 --check $([ "$REP" != "1" ] && echo --no-persist-steps)"
      python accounting_protocol/live/serve_v3.py "$OUT/${UNIT}-r${REP}-${MODE}" \
        --bank "$BANK" --mode "$MODE" --unit "$UNIT" --requests 32 --save-tokens $EXTRA
    done
  done
  python -m accounting_protocol.tests.test_trace_consistency "$OUT/${UNIT}-r1-live" --check-filler-gpu
done
python -m accounting_protocol.tests.benchmark_table_v3 "$OUT" --export-json "$OUT/fullbank_controls.json"

# 5. Full offline paused-image & selective-replay verification (handoffs + full-bank + tamper suite)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m accounting_protocol.tests.test_live_audit_v3 "$OUT" --bank "$BANK"

# Or audit any single saved two-worker handoff directly (pinned receipts + zero-cache --recompute-imports;
# pass --live-connector with expandable_segments unset so vLLM compiles with the serving KV connector):
python -m accounting_protocol.verifier.live_audit_v3 \
  "$OUT/handoff-decode-c1" --producer "$OUT/handoff-prefill" --recompute-imports --live-connector \
  --receipt "$(xxd -p -c 64 "$OUT/handoff-decode-c1/witness.receipt")" \
  --producer-receipt "$(xxd -p -c 64 "$OUT/handoff-prefill/witness.receipt")"
```
