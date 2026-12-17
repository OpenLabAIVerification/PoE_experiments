"""One recorded schedule for serving and replay. No changes to the witness or response format."""
import hashlib
import json
from pathlib import Path

import engine
import remainder

# Use separate ids above the 64 model layers for resets, even for the full
# 48 GiB pool. Transfer gates are below the first QKV projection at 804.
RESET_BASE, RESET_CHUNK = 1 << 16, 64
RESET_IDS = range(RESET_BASE+1, RESET_BASE+1 + engine.BLOCKS*engine.BS//RESET_CHUNK)
INGRESS_GATES = 803
PLAN = dict(grouping="requests", size=4, split_cap="one wave", gate_after_attention=800, gemm_gates=True,
            prefill="one_wave_combined", gemm="cooperative_step", responder="p2_256", reset_chunk=RESET_CHUNK,
            reset_base=RESET_BASE, version=1)
HERE = Path(__file__).resolve().parent


def enabled(plan):
    return bool(plan and plan.get("prefill"))


def layers_written(gate):
    if gate == -1:
        return engine.LAYERS
    return 0 if gate in RESET_IDS else gate // 1000


def ingress_width(n, chunk):
    if chunk != engine.INGRESS_CHUNK:
        raise ValueError("the combined plan requires its recorded incoming KV chunk size")
    return max(chunk, -(-n // (INGRESS_GATES * engine.BS)) * engine.BS)


def before_layer(gate, resets, incoming, chunk):
    """How many resets and received rows are visible at this gate in the announced step."""
    if gate == -1 or 1000 <= gate < RESET_BASE or gate == 804:
        return resets, incoming
    if gate in RESET_IDS:
        index = gate - RESET_BASE
        if (index - 1) * RESET_CHUNK < resets:
            return min(index * RESET_CHUNK, resets), 0
    if 1 <= gate <= INGRESS_GATES:
        width = ingress_width(incoming, chunk)
        if (gate - 1) * width < incoming:
            return resets, min(gate * width, incoming)
    raise ValueError("impossible combined gate")


def label(gate):
    if gate is None or gate == -2:
        return "between steps"
    if gate == -1:
        return "commit"
    if gate in RESET_IDS:
        return "reset"
    if 0 < gate < 804:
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


def sources():
    base = HERE.parent
    files = [base / "side_by_side/chain.cu", base / "reset_lab/filler.py",
             base / "fast_start/tile_step.cuh", base / "fast_start/tile_ext.py",
             base / "pause_lab/igemm.py", base / "pause_lab/igemm.cu", base / "pause_lab/pause_latch.cuh"]
    return files + [base / "fa3_stop" / n for n in ("build.py", "one_wave.py", "schedule.py", "launch.cu",
                                                   "stop.cuh", "op.py")]


def calibration(unit, path):
    """A trusted, separate fixed-budget run supplies the profile, never a prover-supplied limit."""
    row = json.loads(Path(path).read_text())
    if (row["mode"] != "live" or row["unit"] != unit or row["quick"] or row["account"] != "fixed"
            or row["filler"] != "bf512" or row["decode_attention_cut"] != PLAN
            or row["profile"] != engine.PROFILE or not row["protocol"]["setup_memory"]["ok"]
            or row["meta"]["files_changed_during_run"]):
        raise ValueError("not a completed fixed-budget reference for this schedule")
    p = remainder.derive([row])
    # Keep one extra 64 MiB block of room for replay temporaries and shape variation.
    p.update(unit=unit, filler="bf512", margin=2*remainder.MARGIN, allowance=remainder.ALLOWANCE)
    digest = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
    name = "h100nvl_fp8_combined_" + unit + "_" + digest
    remainder.PROFILES[name] = p
    return name
