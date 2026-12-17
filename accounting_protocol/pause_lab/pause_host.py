"""Native pause requests and timed releases independent of the Python launcher's GIL."""
import ctypes as C
from functools import cache
import os
from pathlib import Path
import subprocess
import tempfile


@cache
def _lib():
    scratch = Path(os.environ["POE_SCRATCH"]) / "lab-prefill-pause"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        dst = Path(tmp) / "park.so"
        subprocess.run(["c++", "-std=c++17", "-pthread", "-O2", "-fPIC", "-shared",
                        str(Path(__file__).with_name("park.cpp")), "-o", str(dst)], check=True)
        lib = C.CDLL(str(dst))
    lib.arm.argtypes = [C.c_void_p, C.c_int64, C.c_int64, C.POINTER(C.c_int64)]
    lib.arm.restype = C.c_void_p
    lib.finish.argtypes = [C.c_void_p, C.POINTER(C.c_int64)]
    lib.finish.restype = None
    return lib


class Park:
    """One outstanding request. Start just before launching, finish after the stream sync."""
    def __init__(self, words):
        if not (words.flags.c_contiguous and words.flags.writeable and words.dtype == "int32" and words.size >= 2):
            raise ValueError("need writable contiguous int32 control words")
        self.lib = _lib()
        self.words = words
        self.trial = None

    def start(self, delay_us=0, hold_us=2000):
        if self.trial or min(delay_us, hold_us) < 0 or self.words[0] or self.words[1]:
            raise RuntimeError("invalid or outstanding pause")
        start = C.c_int64()
        self.trial = self.lib.arm(self.words.ctypes.data, round(delay_us * 1000), round(hold_us * 1000),
                                  C.byref(start))
        return start.value

    def finish(self):
        if not self.trial:
            raise RuntimeError("no pause outstanding")
        result = (C.c_int64 * 5)()
        self.lib.finish(self.trial, result)
        self.trial = None
        return dict(zip(("gate_id", "request_ns", "parked_ns", "release_ns", "cpu_ns"), result, strict=True))
