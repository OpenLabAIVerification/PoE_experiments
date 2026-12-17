"""Common CPU-only validation and paired statistics for the interruption microbenchmarks."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROWS = Path(os.environ.get("POE_INTERRUPT_ROWS", BASE / "results" / "interrupt_lab"))

# The ingress and commitment studies imported these live modules at 1d7e658.
# Only the explicitly named historical rows in those reducers use these pins.
LIVE_V1 = {
    "live/combined.py": "051dcd6e39a4572f54185caaac3c167a22c0d920446c9cbc6a729f1aedcab707",
    "live/image.py": "f73bdb66b4950352ccf59dc619944d62520e542f9b06522385e1d0d654198c7e",
    "live/online.py": "7e0e20f18fa1bee9d585a99f616d34e504c61132c502d92cafa668985a5e4fc6",
    "live/responder.py": "5435a3fc13fb6c9f9c3a745896a4c79fecf7591f8a6a50b4720774f3abd31543",
    "live/transfer.py": "911b08c06607289821431c80570beb903589318fad2a5c6f3a0bc4907ff8e95a",
}


def read(name, *, allow_changed=(), live_v1=()):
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
    # A fresh rerun outside the shipped directory may use the same file names.
    # Require the current sources for these runs, including the live modules.
    if not path.resolve().is_relative_to((BASE / "results/interrupt_lab").resolve()):
        live_v1 = ()
    for key in live_v1:
        if m["script_sha256"].get(key) != LIVE_V1[key]:
            raise ValueError(f"{name} unexpected historical source: {key}")
    for key, digest in m["script_sha256"].items():
        if key in live_v1:
            continue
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
