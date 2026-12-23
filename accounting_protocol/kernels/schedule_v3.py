"""Accounting Protocol v3 — Qwen3-32B FP8 engine constants, local gate schedule, and gate->(l,r_done,i_done) collapse."""
from __future__ import annotations

from typing import Tuple

from accounting_protocol.core import crypto_v3 as c3

# Qwen3-32B FP8 single-GPU serving geometry
LAYERS = 64
SLOT = 2048
BS = 16
HIDDEN = 5120
BLOCKS = 24576
N_SLOTS = BLOCKS * BS  # 393,216 slots = 48 GiB KV pool
CONTEXT = 32768
BATCH = 256
STEP = 8192
INGRESS_CHUNK = 256

# Local GPU pause gate IDs (private to the prover; collapsed to V3 wire progress (l, r_done, i_done) before replying!)
RESET_BASE = 1 << 16
RESET_CHUNK = 64
RESET_IDS = range(RESET_BASE + 1, RESET_BASE + 1 + N_SLOTS // RESET_CHUNK)
INGRESS_GATES = 803
PULL_ROWS = 32
PULL_BASE = 1 << 17
PULL_IDS = range(PULL_BASE + INGRESS_GATES + 1, PULL_BASE + N_SLOTS // PULL_ROWS + 1)
VOCAB_GATE = LAYERS * 1000 + 805
COMMIT_PARK_GATE = -1

PLAN = dict(
    grouping="requests", size=4, split_cap="one wave", gate_after_attention=800,
    gemm_gates=True, prefill="one_wave_combined", gemm="cooperative_step",
    reset_chunk=RESET_CHUNK, reset_base=RESET_BASE, version=1,
)
REPEAT_PLAN = dict(PLAN, version=2, gemm="repeat")
ENTRY_PLAN = dict(PLAN, version=2, decode_entry=True)
COVERAGE = {
    role: dict(
        parent, version=3, ingress="pull", ingress_chunk=PULL_ROWS,
        prefill="one_wave_eager_retry", fused="split_qk_and_rows",
        vocabulary="tma_mask", vocabulary_gate=VOCAB_GATE,
        commitment="staged", record_chunk=528, late_dispatch=True,
    )
    for role, parent in (("prefill", REPEAT_PLAN), ("decode", ENTRY_PLAN))
}


def enabled(plan) -> bool:
    return bool(plan and plan.get("prefill"))


def validate_plan(plan, unit=None):
    for role, expected in ((None, PLAN), ("prefill", REPEAT_PLAN), ("decode", ENTRY_PLAN), *COVERAGE.items()):
        if role and unit and role != unit:
            continue
        if plan == expected and all(type(plan[k]) is type(v) for k, v in expected.items()):
            return plan
    raise ValueError("unknown V3 combined schedule for " + (unit or "this worker"))


def pull_gate(k: int) -> int:
    if 1 <= k <= INGRESS_GATES:
        return k
    if PULL_BASE + k in PULL_IDS:
        return PULL_BASE + k
    raise ValueError("unrepresentable incoming KV group")


def ingress_width(n: int, chunk: int) -> int:
    if chunk == PULL_ROWS:
        return chunk
    if chunk == INGRESS_CHUNK:
        return max(chunk, -(-n // (INGRESS_GATES * BS)) * BS)
    raise ValueError(f"unsupported ingress chunk {chunk}")


def gate_to_progress(
    gate_id: int | None,
    n_reset: int,
    n_import: int,
    ingress_chunk: int = PULL_ROWS,
    L: int = LAYERS,
) -> Tuple[int, int, int]:
    """Collapse a local GPU pause gate ID to V3 wire progress (l, r_done, i_done) (SPEC §5.2).

    Matches the C++ responder's exact mapping bit-for-bit:
      - Idle (gate_id is None): (-1, 0, 0)
      - Commit gate (gate_id == -1) or VOCAB_GATE: (L, n_reset, n_import)
      - Reset gate (RESET_BASE + k): (0, min(k * RESET_CHUNK, n_reset), 0)
      - Import gate (1..INGRESS_GATES or PULL_BASE + k): (0, n_reset, min(k * width, n_import))
      - Forward layer/GEMM/attention gate (804 or 1000*layer + pos): (gate_id // 1000, n_reset, n_import)
    """
    if gate_id is None:
        return c3.IDLE_LAYER_SENTINEL, 0, 0
    if gate_id == COMMIT_PARK_GATE or gate_id == VOCAB_GATE:
        return L, n_reset, n_import
    if gate_id in RESET_IDS:
        k = gate_id - RESET_BASE
        return 0, min(k * RESET_CHUNK, n_reset), 0
    if gate_id in PULL_IDS:
        k = gate_id - PULL_BASE
        w = ingress_width(n_import, ingress_chunk) if n_import > 0 else ingress_chunk
        return 0, n_reset, min(k * w, n_import)
    if 1 <= gate_id <= INGRESS_GATES:
        w = ingress_width(n_import, ingress_chunk) if n_import > 0 else ingress_chunk
        return 0, n_reset, min(gate_id * w, n_import)
    # Forward gates: 804 (before layer 0 KV) or 1000*l + pos (l in 1..L)
    l = gate_id // 1000
    if not (0 <= l <= L):
        raise ValueError(f"invalid forward gate_id={gate_id}")
    return l, n_reset, n_import
