"""Content-addressed standalone CUDA extensions for the single SM90 worker."""
import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import paths

FLAGS = ("-O3", "-arch=sm_90", "-lineinfo", "-std=c++17", "--shared", "-Xcompiler=-fPIC")


def build(name, source):
    version = subprocess.check_output(["nvcc", "--version"])
    digest = hashlib.sha256(version + repr(FLAGS).encode() + source.encode()).hexdigest()
    folder = Path(paths.build_dir(name))
    output = folder / (digest + ".so")
    if not output.exists():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            src = Path(temp) / "op.cu"
            src.write_text(source)
            so = src.with_suffix(".so")
            subprocess.run(["nvcc", *FLAGS, str(src), "-o", str(so)], check=True)
            os.replace(so, output)
    return ctypes.CDLL(str(output))
