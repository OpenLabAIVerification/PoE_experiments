"""Build-cache and scratch paths for standalone accounting_protocol (zero V2 imports)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def scratch_root() -> Path:
    env = os.environ.get("POE_SCRATCH")
    if env:
        p = Path(env) / "accounting_protocol"
    else:
        p = ROOT / ".build"
    p.mkdir(parents=True, exist_ok=True)
    return p


def build_dir(name: str = "kernels") -> Path:
    p = scratch_root() / "build" / name
    p.mkdir(parents=True, exist_ok=True)
    return p
