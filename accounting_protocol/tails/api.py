"""Diagnostic decode worker. Observe slow runtime and driver API calls during batch growth."""
import ctypes
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

import decode
import rowmeta

HERE = Path(__file__).resolve().parent


def main():
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import online
    expanded = "--expand" in sys.argv
    if expanded:
        sys.argv.remove("--expand")
    lib = Path(os.environ["POE_SCRATCH"]) / ("ramp-" + os.environ["POE_JOB_ID"] + ".so")
    nvidia = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    cupti = nvidia / "cuda_cupti"
    subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-pthread", "-o", str(lib),
                    "-I"+str(cupti / "include"), "-I"+str(nvidia / "cuda_runtime/include"),
                    "-I"+os.environ["CUDA_HOME"]+"/include", str(HERE / "api.cpp"),
                    str(cupti / "lib/libcupti.so.12")], check=True)
    api = ctypes.CDLL(str(lib))
    class Ramp(online.Online):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            rc = api.observe_apis()
            if rc:
                raise RuntimeError(f"CUPTI subscribe {rc}")
        def finish(self):
            super().finish()
            if self.t == 32:
                api.end_ramp()
        def report(self):
            rc = api.finish_apis(os.fsencode(self.out / "api.txt"))
            if rc:
                raise RuntimeError(f"CUPTI report {rc}")
            return super().report()
    online.Online = Ramp
    files, meta = rowmeta.src_files, rowmeta.meta
    rowmeta.src_files = lambda: files() + [__file__, HERE / "api.cpp"]
    def metadata(*a, **kw):
        m = meta(*a, **kw)
        command = "tails/api.py --expand " if expanded else "tails/api.py "
        m["command"] = m["command"].replace("tails/probe.py ", command, 1)
        m["cupti"] = version("nvidia-cuda-cupti-cu12")
        return m
    rowmeta.meta = metadata
    if expanded:
        import expand
        expand.main()
    else:
        decode.main()


if __name__ == "__main__":
    main()
