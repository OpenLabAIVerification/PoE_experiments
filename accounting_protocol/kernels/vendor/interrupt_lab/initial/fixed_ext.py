"""Private first-pass builds for 40 K tiles and grants of eight whole output tiles."""
import functools
import os
from pathlib import Path
import sys
from unittest.mock import patch

import ahead_ext
from ahead_ext import tile_ext, change, igemm


# Consumer iterations after the one or two prologue MMAs.
# Try modest unrolling that evenly divides each steady-state loop.
# Name -> (MMA groups outstanding, unroll consumer, unroll producer).
CONFIGS = {"fixed": (1,1,1), "mma3": (1,3,1), "both": (1,3,4), "deep": (2,2,4)}
PERIOD = 8


def sources(variant):
    outstanding, consumer, producer = CONFIGS[variant]
    files = ahead_ext.sources()
    cu = files["ahead.cu"]
    cu = change(cu, "config == 0 && (period == 2 || period == 4 || period == 8 || period == 16)",
                "config == 0 && period == 8")
    files["ahead.cu"] = change(cu, "a.size(1) >= 1024", "a.size(1) == 5120")
    src = files["pause_pingpong.hpp"]
    src = change(src, "const int pause_start = ahead_lab::latch_start(params.pause, pause_cta);",
                 "constexpr int pause_start = 0;")
    src = change(src, "auto k_tile_count = size<3>(gA_mkl);", "constexpr int k_tile_count = 40;")
    assert src.count("params.pause.period")==4
    src = src.replace("params.pause.period","8")
    # Both consumers visit the first pair of each authorized interval.
    # Since a stop always falls on an even tile, they can use the same
    # pair index and avoid tracking separate even and odd counters.
    src = change(src, "int pause_it = pause_start + (warp_group_role == WarpGroupRole::Consumer1 ? 1 : 0);",
                 "int pause_it = 0;")
    files["pause_pingpong.hpp"] = src

    base = tile_ext.COLLECTIVE
    header = (Path(igemm.cutlass_include())/base).read_text()
    header = change(header, "static constexpr int K_PIPE_MMAS = 1;",
                    f"static constexpr int K_PIPE_MMAS = {outstanding};")
    header = change(header, "CUTLASS_PRAGMA_NO_UNROLL\n      for ( ; k_tile_count > 0;",
                    f"#pragma unroll {producer}\n      for ( ; k_tile_count > 0;")
    files[base] = change(header, "CUTLASS_PRAGMA_NO_UNROLL\n    for ( ; k_tile_count > 0;",
                         f"#pragma unroll {consumer}\n    for ( ; k_tile_count > 0;")
    # The generated kernels have distinct names even when they share
    # argument types and are all loaded together in one interpreter.
    return {k:v.replace("AheadPingpong","FixedPingpong"+variant)
               .replace("ahead_lab","fixed_lab_"+variant)
               .replace("tile_step::","fixed_step_"+variant+"::")
               .replace("namespace tile_step","namespace fixed_step_"+variant) for k,v in files.items()}


@functools.cache
def ext(variant):
    from torch.utils.cpp_extension import load
    srcs = sources(variant)
    name = "fixed_" + variant + "_" + tile_ext.digest(srcs)[:14]
    root = __import__("accounting_protocol.core.paths", fromlist=["scratch_root"]).scratch_root() / "lab-first-fixed" / name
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
    for key in sys.argv[1:] or CONFIGS:
        print(ext(key).__name__,flush=True)
