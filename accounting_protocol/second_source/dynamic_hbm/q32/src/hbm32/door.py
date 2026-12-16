"""C ABI for pausing a forward while the witness chooses the challenge."""

import ctypes as c
import functools
import hashlib
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import torch

from .engine import BUILD, HERE, PROJECT, RECIPES, Image, P, U, checked
from .layer_clock import BEGIN, CUT, LABELS, SPACING, token


@functools.cache
def build():
    """Use the locally cached portable implementation of the BLAKE3 C API."""
    root = PROJECT / "cache/q32/cargo/registry/src"
    if os.getenv("BLAKE3_C_DIR"):
        base = Path(os.environ["BLAKE3_C_DIR"])
    else:
        matches = list(root.glob("*/blake3-1.8.7/c"))
        if len(matches) != 1:
            raise RuntimeError("set BLAKE3_C_DIR to the blake3-1.8.7/c source directory")
        base = matches[0]
    source = HERE / "layer_gate.cu"
    cc, nvcc = shutil.which("cc"), shutil.which("nvcc")
    c_flags = [
        "-O3",
        "-fPIC",
        "-DBLAKE3_NO_AVX512",
        "-DBLAKE3_NO_AVX2",
        "-DBLAKE3_NO_SSE41",
        "-DBLAKE3_NO_SSE2",
        "-std=c11",
    ]
    cuda_flags = [
        "-O3",
        "-std=c++17",
        "-shared",
        "-arch=sm_90",
        "-Xcompiler=-fPIC,-pthread",
        "-I",
        str(base),
    ]
    files = [base / f"blake3{s}.c" for s in ("", "_dispatch", "_portable")]
    key = hashlib.sha256(repr([cc, nvcc, c_flags, cuda_flags]).encode())
    for compiler in (cc, nvcc):
        key.update(subprocess.check_output([compiler, "--version"]))
    for p in (source, *files, base / "blake3.h", base / "blake3_impl.h"):
        key.update(p.read_bytes())
    BUILD.mkdir(parents=True, exist_ok=True)
    lib = BUILD / f"layer_gate-{key.hexdigest()[:20]}.so"
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=BUILD) as d:
            objs = []
            for p in files:
                obj = Path(d) / p.with_suffix(".o").name
                subprocess.run([cc, *c_flags, "-c", p, "-o", obj], check=True)
                objs.append(obj)
            out = Path(d) / "layer.so"
            subprocess.run([nvcc, *cuda_flags, source, *objs, "-o", out], check=True)
            out.replace(lib)
    api = c.CDLL(str(lib))
    for name, result, args in (
        ("gate_create", c.c_char_p, [P, P, c.c_size_t, P, P, P, P]),
        ("gate_point", c.c_char_p, [P, U, P]),
        ("gate_requested", U, [P]),
        ("gate_done", None, [P, U]),
        ("gate_pump", c.c_char_p, [P, c.c_int]),
        ("gate_keys", None, [P] * 6),
        ("gate_close", None, [P]),
    ):
        f = getattr(api, name)
        f.argtypes, f.restype = args, result
    return api


class Gate:
    """Hold references to the original engine, PC-visible flags and witness connection."""

    def __init__(self, engine):
        api = self.api = build()
        self.engine = engine
        self.ctx = P()
        self.error = self.thread = self.child = self.sock = None
        self.stream = engine.stream.cuda_stream
        engine.check_layout()
        targets = (Image * len(LABELS))()
        headers = []
        for j, name in enumerate(LABELS):
            recipe = RECIPES[name]
            if recipe.records > engine.max_records:
                raise ValueError("insufficient scratch")
            a = targets[j] = Image.from_buffer_copy(engine.image)
            a.queue = engine.queue.data_ptr() if recipe.slices > 1 else None
            a.lanes, a.steps, a.slices = recipe.lanes, recipe.steps, recipe.slices
            a.stride = recipe.stride
            a.trace = None
            targets[j] = a
            headers.append(recipe.header(engine.nbytes))
        if any(len(h) != 28 for h in headers):
            raise ValueError("invalid header")
        err = api.gate_create(
            c.byref(self.ctx),
            targets,
            c.sizeof(Image),
            b"".join(headers),
            engine.blind,
            c.cast(engine.launch, P),
            c.cast(engine.finish, P),
        )
        if err:
            self.close()
            checked(err)

    def start(self, path):
        a, b = socket.socketpair(type=socket.SOCK_SEQPACKET)
        self.sock = a
        with b:
            self.child = subprocess.Popen(
                [sys.executable, "-m", "hbm32.layer_clock", str(b.fileno()), str(path)],
                pass_fds=(b.fileno(),),
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
        a.settimeout(30)
        if a.recv(4) != b"O":
            raise ValueError("no witness")
        a.settimeout(None)

        def pump():
            self.error = self.api.gate_pump(self.ctx, a.fileno())

        self.thread = threading.Thread(target=pump, name="layer-response", daemon=True)
        self.thread.start()

    def layer(self, i, k):
        if k % SPACING:
            raise ValueError("off-grid gate")
        checked(self.api.gate_point(self.ctx, token(i, k), self.stream))

    def publish(self, i, root, boundary, last=False):
        self._send(CUT.pack(b"F" if last else (b"C" if i else b"I"), i, root, boundary))
        if last:
            self.api.gate_done(self.ctx, i)

    def announce(self, i, digest):
        self._send(BEGIN.pack(b"B", i, digest))

    def _send(self, msg):
        if self.sock.send(msg) != len(msg):
            raise ValueError("short packet")

    def finish(self):
        self.thread.join(timeout=15)
        if self.thread.is_alive():
            raise TimeoutError("witness did not close the run")
        checked(self.error)
        if self.child.wait(timeout=15):
            raise RuntimeError("unclosed witness")
        self.engine.check_layout()

    def close(self):
        if self.sock and self.thread and self.thread.is_alive():
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.thread.join(timeout=10)
            if self.thread.is_alive():
                raise RuntimeError("responder still using gate resources")
        if self.sock:
            self.sock.close()
        if self.child:
            self.child.wait(timeout=10)
        if self.ctx:
            torch.cuda.synchronize()
            self.api.gate_close(self.ctx)
            self.ctx = P()
