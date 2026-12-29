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
- **Already-exhausted minor knobs on this stack:** Widening reset/pull chunks (`64`/`32`), custom sleep-then-spin timers, prefill `ledger_ready` overlap (`11.9 ms` total), and host-CPU rewrites of GPU-bound reset/transfer intervals.

---

## 6. Open High-ROI Research Tracks (Transferable Design Laws)

Future multi-agent investigations should target generalizable placement and architectural laws for a next-generation stack rather than tuning this vLLM checkout:

1. **Track A — Protocol Data-Plane Placement Law (CPU vs. GPU vs. Fused Epilogue):** Benchmark across batch sizes `B = 1 … 2048` to establish exact crossover rules for: (i) L3-resident CPU Merkle ledger `Λ_t` (replacing `37,202` GPU decode launches when record digests already land on CPU), (ii) hidden-state digests & KV records (in-epilogue fusion vs. standalone GPU vs. CPU), and (iii) async CPU pipelining of incoming producer references (`+238.5 ms` decode import transition gap in `TIMINGS.md`).
2. **Track B — Interruptibility Design Law:** Map the empirical stop-latency vs. overhead Pareto frontier across check spacings (`50 → 500 µs`, extending `serving_time/FLOOR.md`), measure one representative fused-epilogue pause check against a strict like-for-like unfused baseline, and evaluate hardware preemption / Hopper Green Contexts vs. cooperative software gates.
3. **Track C — KV Reset Architecture:** Profile why `bf512_v3.cu` (`346–393 ms` across `5.3k–5.8k` chunks) runs well below HBM peak, compare a single self-interrupting reset kernel against 64-slot chunking, and test auxiliary-stream / lazy scrubbing overlap.
4. **Track D — Control Plane & Production Scaling:** (i) Diagnose the `+433 ms` sleeping-CUDA-event tax (`+700 ms` GPU inactivity, `PROCESSOR.md`: interrupt wakeup vs. CPU frequency governor), (ii) evaluate prover-to-witness network transport overhead for a separate networked witness (and optionally compare host-mediated vs. GPU-direct network delivery to see whether GPU `M_t`/`R_t` flips useful), and (iii) design multi-GPU tensor-parallel pause coordination around collectives.
