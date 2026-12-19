"""Metadata for CPU-only simulation rows. Never open a GPU device."""
from datetime import datetime, timezone
import json
from pathlib import Path

import rowmeta
import torch

BASE = Path(__file__).resolve().parents[1]


def start(script, command, files):
    if not __debug__ or torch.cuda.is_initialized():
        raise RuntimeError("CPU only, with assertions enabled")
    rel = Path(script).resolve().relative_to(BASE)
    return dict(date_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                command=f"{rel} {command}", script_sha256=rowmeta.hashes(script, files),
                job_id="none (no scheduler)", gpu=None, **rowmeta.versions())


def save(out, meta, script, files, **data):
    if torch.cuda.is_initialized():
        raise RuntimeError("unexpected CUDA initialization")
    row = rowmeta.recheck(meta, script, files)
    if row["files_changed_during_run"]:
        raise RuntimeError("inputs changed during CPU analysis")
    with out.open("x") as f:
        json.dump(dict(meta=row, **data), f, indent=2, allow_nan=False)
        f.write("\n")
