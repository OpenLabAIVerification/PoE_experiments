"""Standalone UVA pause gate launcher and content-addressed nvcc builder (zero V2 imports)."""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import torch

from accounting_protocol.core import lane_v3 as l3
from accounting_protocol.core import paths as p3

HERE = Path(__file__).resolve().parent
NATIVE_FLAGS = ("-O3", "-arch=sm_90", "-lineinfo", "-std=c++17", "--shared", "-Xcompiler=-fPIC")


@cache
def gate_lib() -> ct.CDLL:
    lib = l3._compile_cu(HERE / "gate_v3.cu", "gate_v3")
    lib.launch_gate_v3.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_void_p]
    lib.launch_gate_v3.restype = ct.c_int
    lib.launch_commit_gate_v3.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_void_p]
    lib.launch_commit_gate_v3.restype = ct.c_int
    return lib


def gate(ctl_ptr: int, gid: int, *, armed_ptr: int = 0) -> None:
    rc = gate_lib().launch_gate_v3(int(ctl_ptr), int(gid) & 0xFFFFFFFF, armed_ptr, l3._stream())
    if rc:
        raise RuntimeError(f"launch_gate_v3 failed ({rc})")


def commit_gate(ctl_ptr: int, step: int) -> None:
    rc = gate_lib().launch_commit_gate_v3(int(ctl_ptr), int(step) & 0xFFFFFFFF, l3._stream())
    if rc:
        raise RuntimeError(f"launch_commit_gate_v3 failed ({rc})")


def build_native(name: str, source: str) -> ct.CDLL:
    """Compile standalone SM90 CUDA shared library into accounting_protocol build scratch."""
    version = subprocess.check_output(["nvcc", "--version"])
    digest = hashlib.sha256(version + repr(NATIVE_FLAGS).encode() + source.encode()).hexdigest()
    folder = p3.build_dir(name)
    output = folder / f"{digest}.so"
    if not output.exists():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            src = Path(temp) / "op.cu"
            src.write_text(source)
            so = src.with_suffix(".so")
            subprocess.run(["nvcc", *NATIVE_FLAGS, str(src), "-o", str(so)], check=True)
            os.replace(so, output)
    return ct.CDLL(str(output))
