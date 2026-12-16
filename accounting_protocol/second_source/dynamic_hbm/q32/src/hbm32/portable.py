"""BLAKE3 key derivation for standalone witness inspection without the Python wheel."""

import ctypes
import functools
import hashlib
import os
import shutil
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

WRAPPER = b"""
#include "blake3.h"

void derive32(const char *domain, const void *input, size_t size, uint8_t *result) {
    blake3_hasher h;
    blake3_hasher_init_derive_key(&h, domain);
    blake3_hasher_update(&h, input, size);
    blake3_hasher_finalize(&h, result, 32);
}
"""


@functools.cache
def library():
    cc = shutil.which("cc")
    if not cc or not os.getenv("BLAKE3_C_DIR"):
        raise ImportError("install the blake3 Python package or use the bundled C source and cc")
    c = Path(os.environ["BLAKE3_C_DIR"])
    files = [c / name for name in ("blake3.c", "blake3_portable.c", "blake3_dispatch.c")]
    key = hashlib.sha256(WRAPPER)
    for path in [*files, c / "blake3.h", c / "blake3_impl.h"]:
        key.update(path.read_bytes())
    build = Path(__file__).resolve().parents[3] / "build"
    build.mkdir(exist_ok=True)
    lib = build / f"portable-{key.hexdigest()[:20]}.so"
    if not lib.exists():
        with TemporaryDirectory(dir=build) as temp:
            path = Path(temp)
            source = path / "derive.c"
            source.write_bytes(WRAPPER)
            out = path / "lib.so"
            flags = [f"-DBLAKE3_NO_{arch}" for arch in ("AVX512", "AVX2", "SSE41", "SSE2")]
            subprocess.run(
                [
                    cc,
                    "-std=c11",
                    "-shared",
                    "-fPIC",
                    "-O2",
                    *flags,
                    "-I",
                    c,
                    source,
                    *files,
                    "-o",
                    out,
                ],
                check=True,
            )
            out.replace(lib)
    run = ctypes.CDLL(str(lib)).derive32
    run.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    run.restype = None
    return run


def derive(domain, *fields):
    if "\x00" in domain:
        raise ValueError("invalid domain")
    data = b"".join(struct.pack("<Q", len(x)) + x for x in fields)
    result = ctypes.create_string_buffer(32)
    library()(("kvproof v1 " + domain).encode("ascii"), data, len(data), result)
    return result.raw
