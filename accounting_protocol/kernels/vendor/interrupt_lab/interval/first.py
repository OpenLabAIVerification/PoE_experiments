"""Private SM90 ping-pong first pass, 40 K tiles and variable grant intervals.

Retain the original two-tile initial permission and whole-tile cursor ABI.
The eight-tile case reuses the measured module and source digest exactly.
"""
import functools
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
INITIAL = HERE.parent / "initial"
sys.path.insert(0,str(INITIAL))
import fixed_ext
from fixed_ext import change, igemm, tile_ext


PERIODS = (2,4,8)


def sources(variant,period):
    if period not in PERIODS or variant not in ("mma3","late"):
        raise ValueError((variant,period))
    files = fixed_ext.sources("mma3")
    if period==8 and variant=="mma3":
        return files
    files["ahead.cu"] = change(files["ahead.cu"], "config == 0 && period == 8",
                               f"config == 0 && period == {period}")
    src = files["pause_pingpong.hpp"]
    src = change(src, "int mask = 8 - 1;", f"constexpr int mask = {period} - 1;")
    src = change(src, "boundary + 8;", f"boundary + {period};")
    for bits in ("-1","~1"):
        src = change(src, f"(pause_it - 2) & (8 - 1) & {bits}",
                     f"(pause_it - 2) & ({period} - 1) & {bits}")
    files["pause_pingpong.hpp"] = src
    if variant=="late":
        # Separate optional build. Its file is not a dependency of mma3.
        from late import specialize
        files = specialize(files,period)
    tag = variant + str(period)
    return {k:v.replace("FixedPingpongmma3","IntervalPingpong"+tag)
               .replace("fixed_lab_mma3","interval_lab_"+tag)
               .replace("fixed_step_mma3","interval_step_"+tag) for k,v in files.items()}


@functools.cache
def ext(variant,period):
    if period==8 and variant=="mma3":
        return fixed_ext.ext("mma3")
    from torch.utils.cpp_extension import load
    srcs = sources(variant,period)
    name = f"interval_{variant}_{period}_" + tile_ext.digest(srcs)[:14]
    root = __import__("accounting_protocol.core.paths", fromlist=["scratch_root"]).scratch_root() / "lab-interval" / name
    for filename, body in srcs.items():
        path = root / filename
        path.parent.mkdir(exist_ok=True,parents=True)
        if not path.exists() or path.read_text()!=body:
            path.write_text(body)
    with patch.dict(os.environ,TORCH_CUDA_ARCH_LIST="9.0a"):
        return load(name=name,sources=[str(root/"ahead.cu")],build_directory=str(root),
                    extra_include_paths=[str(root),igemm.cutlass_include()],
                    extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-std=c++17",
                                       "--expt-relaxed-constexpr","-DNDEBUG","-lineinfo"])


if __name__=="__main__":
    print(ext(sys.argv[1],int(sys.argv[2])).__name__,flush=True)
