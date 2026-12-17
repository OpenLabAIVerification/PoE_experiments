"""Recorded schedules shared by serving and replay. All use the same witness and response format."""
import hashlib
import json
from pathlib import Path

import engine
import remainder

# Use separate ids above the 64 model layers for resets, even for the full
# 48 GiB pool. The first 803 transfer gates precede the QKV projection.
RESET_BASE, RESET_CHUNK = 1 << 16, 64
RESET_IDS = range(RESET_BASE+1, RESET_BASE+1 + engine.BLOCKS*engine.BS//RESET_CHUNK)
INGRESS_GATES = 803
PLAN = dict(grouping="requests", size=4, split_cap="one wave", gate_after_attention=800, gemm_gates=True,
            prefill="one_wave_combined", gemm="cooperative_step", responder="p2_256", reset_chunk=RESET_CHUNK,
            reset_base=RESET_BASE, version=1)
REPEAT_PLAN = dict(PLAN, version=2, gemm="repeat")
ENTRY_PLAN = dict(PLAN, version=2, decode_entry=True)
PULL_ROWS = 32
VOCAB_GATE = engine.LAYERS*1000 + 805
# Retain the original early ids. Larger transfers use a separate range to
# keep each group small even when a whole pool is admitted in one step.
PULL_BASE = 1 << 17
PULL_IDS = range(PULL_BASE+INGRESS_GATES+1, PULL_BASE+engine.BLOCKS*engine.BS//PULL_ROWS+1)
COVERAGE = {role: dict(parent, version=3, ingress="pull", ingress_chunk=PULL_ROWS, prefill="one_wave_eager_retry",
                       fused="split_qk_and_rows", vocabulary="tma_mask", vocabulary_gate=VOCAB_GATE,
                       commitment="staged", record_chunk=528, late_dispatch=True)
            for role, parent in (("prefill", REPEAT_PLAN), ("decode", ENTRY_PLAN))}
HERE = Path(__file__).resolve().parent


def enabled(plan):
    return bool(plan and plan.get("prefill"))


def validate(plan, unit=None):
    """Match the full record, including JSON types. Reject cross-role variants before dispatch."""
    for role, expected in ((None, PLAN), ("prefill", REPEAT_PLAN), ("decode", ENTRY_PLAN), *COVERAGE.items()):
        if role and unit and role != unit:
            continue
        if plan == expected and all(type(plan[k]) is type(v) for k, v in expected.items()):
            return plan
    raise ValueError("unknown combined schedule for " + (unit or "this worker"))


def layers_written(gate):
    if gate == -1:
        return engine.LAYERS
    return 0 if gate in RESET_IDS or gate in PULL_IDS else gate // 1000


def pull_gate(k):
    if 1 <= k <= INGRESS_GATES:
        return k
    if PULL_BASE+k in PULL_IDS:
        return PULL_BASE+k
    raise ValueError("unrepresentable incoming KV group")


def check_ingress(plan, chunk):
    if type(chunk) is not int or chunk != plan.get("ingress_chunk", engine.INGRESS_CHUNK):
        raise ValueError("incoming KV width differs from recorded plan")


def ingress_width(n, chunk):
    if type(chunk) is not int or chunk not in (engine.INGRESS_CHUNK, PULL_ROWS):
        raise ValueError("the combined plan requires its recorded incoming KV chunk size")
    if chunk == PULL_ROWS:
        return chunk
    return max(chunk, -(-n // (INGRESS_GATES * engine.BS)) * engine.BS)


def before_layer(gate, resets, incoming, chunk):
    """How many resets and received rows are visible at this gate in the announced step."""
    if (gate in (-1, 804) or (1000 <= gate < engine.LAYERS*1000+804 and 1 <= gate%1000 <= 804)
            or (gate == VOCAB_GATE and chunk == PULL_ROWS)):
        return resets, incoming
    if gate in RESET_IDS:
        index = gate - RESET_BASE
        if (index - 1) * RESET_CHUNK < resets:
            return min(index * RESET_CHUNK, resets), 0
    if gate in PULL_IDS and chunk == PULL_ROWS:
        gate -= PULL_BASE
    elif not 1 <= gate <= INGRESS_GATES:
        raise ValueError("impossible combined gate")
    width = ingress_width(incoming, chunk)
    if (gate - 1) * width < incoming:
        return resets, min(gate * width, incoming)
    raise ValueError("impossible combined gate")


def label(gate):
    if gate is None or gate == -2:
        return "between steps"
    if gate == -1:
        return "commit"
    if gate == VOCAB_GATE:
        return "vocabulary"
    if gate in RESET_IDS:
        return "reset"
    if 0 < gate < 804 or gate in PULL_IDS:
        return "incoming KV"
    pos = gate % 1000
    if pos == 804:
        return "QKV"
    if pos in (801, 802, 803):
        return {801: "output", 802: "gate-up", 803: "down"}[pos]
    if pos == 800:
        return "after attention"
    if 1 <= pos < 800:
        return "inside attention"
    raise ValueError("unknown gate")


def sources(plan=PLAN):
    base = HERE.parent
    files = [base / "side_by_side/chain.cu", base / "reset_lab/filler.py",
             base / "fast_start/tile_step.cuh", base / "fast_start/tile_ext.py",
             base / "pause_lab/igemm.py", base / "pause_lab/igemm.cu", base / "pause_lab/pause_latch.cuh"]
    if plan.get("gemm") == "repeat":
        import repeat_gemm
        files += repeat_gemm.sources()
    if plan.get("decode_entry"):
        files.append(HERE / "decode_entry.py")
    if plan.get("commitment") == "staged":
        import ingress
        import prefill_fused
        import publication
        import vocabulary
        files += ingress.SOURCES + publication.SOURCES + prefill_fused.SOURCES + vocabulary.SOURCES
        files += [HERE / "fa3_replay.py", HERE / "dispatch.py"]
    files += [base / "fa3_stop" / n for n in ("build.py", "one_wave.py", "schedule.py", "launch.cu",
                                             "stop.cuh", "op.py")]
    return list(dict.fromkeys(files))


def calibration(unit, path, plan=PLAN):
    """A trusted, separate fixed-budget run supplies the profile, never a prover-supplied limit."""
    row = json.loads(Path(path).read_text())
    validate(row["decode_attention_cut"], unit)
    validate(plan, unit)
    if (row["mode"] != "live" or row["unit"] != unit or row["quick"] or row["account"] != "fixed"
            or row["filler"] != "bf512" or row["decode_attention_cut"] != plan
            or row["profile"] != engine.PROFILE or not row["protocol"]["setup_memory"]["ok"]
            or row["meta"]["files_changed_during_run"]):
        raise ValueError("not a completed fixed-budget reference for this schedule")
    p = remainder.derive([row])
    # Keep one extra 64 MiB block of room for replay temporaries and shape variation.
    p.update(unit=unit, filler="bf512", margin=2*remainder.MARGIN, allowance=remainder.ALLOWANCE)
    # Keep historical v1 profile names byte-identical. Bind new profiles to the exact schedule.
    record = p if plan == PLAN else dict(profile=p, plan=plan)
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    name = "h100nvl_fp8_combined_" + unit + "_" + digest
    remainder.PROFILES[name] = p
    return name
