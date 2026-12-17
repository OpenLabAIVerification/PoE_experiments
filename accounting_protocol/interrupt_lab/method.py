"""Common CPU-only validation and paired statistics for the interruption microbenchmarks."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROWS = Path(os.environ.get("POE_INTERRUPT_ROWS", BASE / "results" / "interrupt_lab"))


def read(name, *, allow_changed=()):
    """Check that the published measurements come from the expected code and hardware."""
    path = ROWS / (name + ".json")
    row = json.loads(path.read_bytes())
    m = row["meta"]
    if m.get("files_changed_during_run"):
        raise ValueError(f"{name} measurement sources changed during run")
    if (m["board"], m["gpu"], m["power_cap_w"]) != ("board c", "NVIDIA H100 NVL", 400):
        raise ValueError(f"{name} hardware mismatch")
    for field in ("job_id","command","script_sha256","driver","torch","cuda_runtime"):
        if not m.get(field):
            raise ValueError(f"{name} missing {field}")
    changed = []
    for key, digest in m["script_sha256"].items():
        src = BASE / key
        if not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            changed.append(key)
    if set(changed) != set(allow_changed):
        raise ValueError(f"{name} different source files: {changed}")
    return row


def paired(a, b):
    """Percent change for matched nonempty samples. Negative is faster."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if (a.shape != b.shape or a.ndim != 1 or not a.size or
            not (np.isfinite(a*b) & (a > 0) & (b > 0)).all()):
        raise ValueError("invalid input to paired time comparison")
    return 100 * (b/a - 1)


def spread(values, digits=2):
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    return f"{med:.{digits}f} [{q1:.{digits}f}, {q3:.{digits}f}]"


def tail(values, digits=1):
    if not len(values):
        return "—"
    return " / ".join(f"{q:.{digits}f}" for q in np.percentile(values, [50, 99, 100]))
