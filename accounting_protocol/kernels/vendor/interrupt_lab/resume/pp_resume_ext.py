"""Generate an interruptible PP continuation from the measured ahead first pass.

Every stopping point has an even number of completed output tiles, so
the first consumer can always restart on the next even tile. Schedule
from the cumulative cursor. Local grants restart from the initial pair.
"""
import functools
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
INITIAL = BASE/"interrupt_lab/initial"
sys.path.insert(0,str(INITIAL))
import ahead_ext
from ahead_ext import tile_ext, change


def sources():
    files = ahead_ext.sources()
    files["ahead.cu"] = change(files["ahead.cu"], "  p.mode = 1;", "  p.mode = 2;")
    # finish_pass cleared the relay and selected the least advanced active
    # CTA. Do not have a late CTA 0 clear a request while resuming.
    latch = files["pause_latch.cuh"]
    latch = change(latch, "  if (cta == 0 && p.relay != nullptr && p.mode != 0) "
                   "*reinterpret_cast<int volatile*>(p.relay) = 0;", "")
    latch = change(latch, "cta != 0 || lane != 0", "lane != 0 || cta != p.progress[253]")
    files["pause_latch.cuh"] = latch

    pp = files["pause_pingpong.hpp"]
    pp = change(pp, "resume = pause_it;", "resume = pause_start + pause_it;")
    pp = change(pp, "int pause_it = pause_start;", "int pause_it = 0;")
    pp = change(pp, "int pause_it = pause_start + (warp_group_role", "int pause_it = (warp_group_role")
    # Test-only fixed cuts on passes 1 to 4, then let the loop finish. The
    # relay remains active on every pass independent of this diagnostic.
    pp = change(pp, "boundary >= params.pause.force_after", "boundary >= params.pause.force_after && "
                "params.pause.progress[254] < 4")
    files["pause_pingpong.hpp"] = pp
    return {name: body.replace("AheadPingpong","ResumeAheadPingpong")
                      .replace("AheadCooperative","ResumeAheadCooperative")
                      .replace("ahead_lab","resume_ahead_lab")
                      .replace("tile_step::","resume_ahead_step::")
                      .replace("namespace tile_step","namespace resume_ahead_step")
            for name, body in files.items()}


@functools.cache
def ext():
    from torch.utils.cpp_extension import load
    src = sources()
    name = "resume_pp_" + tile_ext.digest(src)[:14]
    root = __import__("accounting_protocol.core.paths", fromlist=["scratch_root"]).scratch_root() / "lab-resume" / name
    root.mkdir(exist_ok=True,parents=True)
    for filename, body in src.items():
        path = root / filename
        if not path.exists() or path.read_text()!=body:
            path.write_text(body)
    with patch.dict(os.environ,TORCH_CUDA_ARCH_LIST="9.0a"):
        return load(name=name,sources=[str(root/"ahead.cu")],build_directory=str(root),
                    extra_include_paths=[str(root),tile_ext.igemm.cutlass_include()],
                    extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-std=c++17",
                                       "--expt-relaxed-constexpr","-DNDEBUG","-lineinfo"])


if __name__=="__main__":
    print(ext().__name__)
