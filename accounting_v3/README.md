# Serving Accounting Protocol v3 (Standalone)

Standalone implementation of Serving Accounting Protocol **v3** (M0–M3, Round 08 unified merge) with **zero runtime or test imports from V2 (`accounting_protocol/`)**.

- **Protocol specification:** [SPEC.md](SPEC.md)
- **Cryptographic instantiation & wire format:** [CRYPTO_AND_WIRE.md](CRYPTO_AND_WIRE.md)

## Architecture

| Module | Purpose |
|---|---|
| `core/` | BLAKE3 + level-by-level odd-carry Merkle tree (`merkle_cpu.c` + `crypto_v3.py`), `u64` private `req_id` allocation, inclusive `prefix_ref` (`pos + 1`), canonical unkeyed `kv_dig`, typed 104-byte keyed KV records `rec`, multi-step `import_prod_refs_fast`. |
| `kernels/` | Standalone CUDA kernels: `bf512_v3` deterministic filler, `lane_v3` (`lane128_v3` aligned 8×1-KiB Goldilocks Toeplitz + PHT/Davies-Meyer challenge with configurable checkpoint stride `C | S`), `merkle_v3` (`hid_digests_v3`, `kv_records_v3`, `merkle_levels_v3`), `gate_v3`, `ingress_pull_v3`, `decode_entry_v3`, and interruptible coverage schedule (`cut_v3`, `igemm_v3`, `prefill_stop_v3`, `vocab_gate_v3`). |
| `witness/` | Out-of-process stateless witness (`witness_v3.py`): control-channel readiness barrier (`genesis` → `Y` → `G`), skip-while-busy Poisson schedule (no backlog queue), non-starvable absolute `open_deadline`, ordered `E` end-of-observation drain, sealed log over `[start_ns, end_ns]`, external `witness.receipt`. |
| `live/` | Live Qwen3-32B FP8 vLLM serving integration (`serve_v3.py`, `online_v3.py`, `image_v3.py`, `publication_v3.py`, `responder_v3.py`, `placement_v3.py`, `evidence_v3.py`, `transfer_v3.py`, `workload_v3.py`). |
| `verifier/` | Offline public log verifier (`log_v3.py`), Check 1 memory-binding verifier (`check1_v3.py`), Check 2 standalone `LOCAL_FWD` / `IMPORT` / output verifier (`check2_v3.py`), and unified history-free auditor (`audit_v3.py`) with fresh post-seal CSPRNG sampling. |
| `tests/` | Unit & adversarial audit tests (`test_core_and_audit.py`), GPU publication & transposed weight-tail tests (`test_publication_v3.py`), live responder/witness tests (`test_responder_live.py`), M3 prover trace-consistency self-test (`test_trace_consistency.py`), and matched control comparison (`sync_control_v3.py`). |

## Round 08 Implementation Notes (Qwen3-32B FP8 / H100 NVL)

- **Physical storage-order weight tails:** Parameter tensors (including column-major FP8 `mlp.down_proj.weight` tensors) are sliced via flat stride-1 storage views (`as_strided((numel,), (1,))`) into whole 2-MiB challenged weight pages (`W`: `34,318,625,792` B / `31.96 GiB`) and an unaligned tail remainder (`72,133,632` B / `68.8 MiB`) committed separately via `weight_tails_digest` in `setup.json` and excluded from timed memory challenges `W`.
- **Compatible worker key scope:** Producer and consumer workers sharing a model commitment share `(W, K_w)`, `weight_tails_digest`, and `kv_encoding_tag`, while maintaining strictly independent per-unit `K_rec` and `K_resp` (asserted unequal on load and verification).
- **Private `u64` `req_id` & handoff modes:** Request IDs are secretly allocated unsigned 64-bit integers. Generated-token handoffs inherit the producer's `req_id` and link cross-session `prev_gen_feedback`; prompt continuations allocate a fresh `req_id` without inheriting generated-token history.
- **Earlier `commit_gate` (non-blocking `l = L`):** `commit_gate(step.t)` is enqueued at the end of `stage_gpu()` (after forward, `lm_head` / `VOCAB_GATE`, and chunked `kv_records`, before token sampling, CPU `M_t`, and `<0.2 ms` `led` Merkle hashing). Challenges arriving after `commit_gate` passes answer immediately at `(T = t-1, l = L)` against the stable pending image without blocking commit publication.
- **Checkpoint stride profiles (`C | S`, `S = 150`):**
  - Default `C = 1`: interval-testable `ck` buffer (`10.14 MiB`).
  - Named whole-lane profile `C = 150`: whole-lane `ck` buffer (`67.6 KiB`).
- **Scope boundary:** Live paused-image reconstruction and neural inference replay remain **M4**. `tests/test_trace_consistency.py` is an M3 prover self-test over persisted artifacts (not an offline verifier).

## Benchmark Results (Qwen3-32B FP8, H100 NVL 93.58 GiB)

### 4-Way Matched Controls (`/data/naci/tmp/live-ap/inputs`, 12 requests, `--quick`)

Memory layout for all `live` runs (`C = 1`, `rate = 2.0 Hz`, `--check`): **87.97 GiB** challenged (`94.0%` of GPU VRAM: `31.96 GiB` weights + `48.00 GiB` KV + `8.07 GiB` pad), `72,133,632` B (`68.8 MiB`) unchallenged weight tails, `5,750.0 MiB` remainder (`<= 5,760.0 MiB` profile limit).

#### Decode (201 steps, 1,713 forward tokens, 12 staggered requests)

| Mode | Async | Coverage | Accounting | Elapsed (s) | Throughput (tok/s) | vs `bare` | vs `schedule` | TTFT p50 (ms) | Gap p50 (ms) | Match vs `bare` | Match vs `schedule` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bare` | on | off | off | 5.041 | 339.8 | — | -6.1% | 112.1 | 25.84 | 12/12 | 0/12 |
| `sync` | off | off | off | 5.216 | 328.4 | +3.5% | -2.8% | 60.2 | 26.84 | 12/12 | 0/12 |
| `schedule` | off | on | off | 5.366 | 319.2 | +6.5% | — | 60.7 | 27.45 | 0/12 | 12/12 |
| `live` | off | on | on (`2 Hz`) | 5.669 | 302.2 | +12.5% | **+5.6%** | 67.3 | 28.58 | 0/12 | **12/12** |

*Decode live challenges (13 replies, `public_log_ok=True`):* reply p50 **1.93 ms**, p95 **2.03 ms**, max **2.04 ms**; GPU challenge kernel p50 **1.70 ms** (~3.05 TB/s effective HBM read).

*Sequence identity isolation:* `bare` vs `sync` is `12/12` identical; `schedule` vs `live` is `12/12` identical. The `0/12` greedy decode divergence relative to `bare` occurs strictly between `sync` and `schedule` (FP8/bf16 reduction order of the interruptible coverage GEMM/vocab kernels, identical to V2), with zero divergence from V3 accounting or pausing.

#### Prefill (11 steps, 83,037 forward tokens, 12 requests)

| Mode | Async | Coverage | Accounting | Elapsed (s) | Throughput (tok/s) | vs `bare` | vs `schedule` | TTFT p50 (ms) | Match vs `bare` | Match vs `schedule` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bare` | on | off | off | 13.026 | 6,374.8 | — | +6.0% | 6,734.6 | 12/12 | 12/12 |
| `sync` | off | off | off | 13.088 | 6,344.3 | +0.5% | +6.5% | 6,769.6 | 12/12 | 12/12 |
| `schedule` | off | on | off | 12.293 | 6,755.0 | -5.6% | — | 6,384.9 | 12/12 | 12/12 |
| `live` | off | on | on (`2 Hz`) | 12.522 | 6,631.1 | **-3.9%** | **+1.9%** | 6,516.7 | **12/12** | **12/12** |

*Prefill live challenges (29 replies, `public_log_ok=True`, `38,999` reset rows):* reply p50 **2.01 ms**, p95 **2.12 ms**, max **2.61 ms**; GPU challenge kernel p50 **1.80 ms**.

### Fresh-Process Two-Worker Split-Prompt Handoff (`rate = 4.0 Hz`, `--check`)

| Worker | Stride `C` | Steps | Fwd tok | Imported tok | Elapsed (s) | Challenges | Reply p50 / max (ms) | GPU chal p50 (ms) | `public_log_ok` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Producer `prefill` (`--export`) | 1 | 3 | 24,576 | 0 | 3.02 | 14 | 2.08 / 2.25 | 1.90 | True |
| Consumer `decode` (`C=1`) | 1 | 36 | 169 | 20,480 | 0.75 | 1 | 1.94 / 1.94 | 1.73 | True |
| Consumer `decode` (`C=150`) | 150 | 36 | 169 | 20,480 | 0.76 | 1 | 2.03 / 2.03 | 1.74 | True |

Verified by `tests/test_trace_consistency.py --check-filler-gpu --run-tamper-tests`:
- Multi-step split prompt (`14,336` tokens spanning producer steps `[1, 2, 3]`) exported and imported with 100% non-identity physical slots (`20,480 / 20,480`), distinct producer/consumer local indices, and high-bit `u64` `req_id` (`0xf70e903594aeba5b >= 2^63`).
- Both generated-token handoffs (`4` cross-session feedbacks) and prompt continuation (`1` fresh-`req_id` continuation) verified against both sealed witness logs and receipts.
- Public filler (`F_kv`, `F_pad`, `F`) recomputed on GPU from authority seeds for both workers; independent `K_rec`/`K_resp` confirmed; all saved-artifact tamper tests rejected.

## Reproduction Commands

```bash
export PATH="/data/naci/envs/vllm/bin:/usr/local/cuda/bin:$PATH"
export POE_SCRATCH=/data/naci/poe_scratch/v3-gemini
export FA3_SOURCE=/data/naci/verity_work/cp/vllm-flash-attn
export HF_HOME=/data/naci/hf HF_HUB_OFFLINE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TORCH_CUDA_ARCH_LIST=9.0 OMP_NUM_THREADS=4

# 1. Unit tests & compute-sanitizer (memcheck + racecheck)
python -m accounting_v3.tests.test_core_and_audit
python -m accounting_v3.tests.test_publication_v3
python -m accounting_v3.tests.test_responder_live
compute-sanitizer --tool memcheck --error-exitcode 42 python -m accounting_v3.tests.test_publication_v3
compute-sanitizer --tool memcheck --error-exitcode 42 python -m accounting_v3.tests.test_responder_live
compute-sanitizer --tool racecheck --error-exitcode 42 python -m accounting_v3.tests.test_publication_v3

# 2. Fresh-process two-worker split-prompt handoff + GPU filler & tamper verification
python accounting_v3/live/serve_v3.py "$OUT/prefill" \
  --mode live --unit prefill --split-handoff --coverage --export --check --rate 4.0 --stride 1 --age 0
python accounting_v3/live/serve_v3.py "$OUT/decode-c1" \
  --mode live --unit decode --split-handoff --producer "$OUT/prefill" --coverage --check --decode-tokens 32 --rate 4.0 --stride 1
python -m accounting_v3.tests.test_trace_consistency "$OUT/decode-c1" \
  --producer "$OUT/prefill" --check-filler-gpu --run-tamper-tests

# 3. Matched 4-way controls on /data/naci/tmp/live-ap/inputs
for MODE in bare sync schedule live; do
  EXTRA=$([ "$MODE" = "schedule" ] && echo "--coverage" || ([ "$MODE" = "live" ] && echo "--coverage --rate 2.0 --check" || echo ""))
  python accounting_v3/live/serve_v3.py "$OUT/decode-$MODE" \
    --bank /data/naci/tmp/live-ap/inputs --mode "$MODE" --unit decode --requests 12 --quick --save-tokens $EXTRA
done
python -m accounting_v3.tests.sync_control_v3 \
  "bare=$OUT/decode-bare" "sync=$OUT/decode-sync" "schedule=$OUT/decode-schedule" "live=$OUT/decode-live"
```
