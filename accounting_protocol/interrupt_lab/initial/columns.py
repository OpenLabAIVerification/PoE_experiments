"""Private CUTLASS launcher for output-column pieces. The input A and epilogue stay unchanged."""
import functools
from hashlib import sha256
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1] / "pause_lab"
sys.path.insert(0,str(LAB))
import igemm


def source():
    """Use the unpatched kernels in igemm.cu with D's actual leading dimension."""
    src = (LAB / "igemm.cu").read_text()
    src = src[src.index("#include"):src.index("// config: 0 pingpong")]
    src = src[:src.index('#include "pause_latch.cuh"')] + src[src.index("using namespace cute;"):]
    src = src[:src.index("  using Patched =")] + "  using Kernel = Plain;\n" + src[src.index("  using Device ="):]
    for old,new in ((", bool Interruptible>", ">"),
                    (", pause_lab::PauseArgs pause)", ")"),
                    ("    if constexpr (Interruptible) args.pause = pause;",""),
                    ("packed<StrideD>(N, int64_t(M) * N)", "packed<StrideD>(out.stride(0), int64_t(M) * out.stride(0))")):
        if src.count(old)!=1:
            raise ValueError(f"source mismatch {old!r}")
        src = src.replace(old,new)
    return src + (HERE / "columns.cu").read_text()


@functools.cache
def ext():
    from torch.utils.cpp_extension import load
    body = source()
    tag = "columns_" + sha256(body.encode()).hexdigest()[:14]
    root = Path(os.environ["POE_SCRATCH"]) / "lab-columns" / tag
    root.mkdir(exist_ok=True,parents=True)
    file = root / "columns.cu"
    if not file.exists() or file.read_text()!=body:
        file.write_text(body)
    with patch.dict(os.environ,TORCH_CUDA_ARCH_LIST="9.0a"):
        return load(name=tag,sources=[str(file)],build_directory=str(root),
                    extra_include_paths=[igemm.cutlass_include()],
                    extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-std=c++17",
                                       "--expt-relaxed-constexpr","-DNDEBUG","-lineinfo"])
