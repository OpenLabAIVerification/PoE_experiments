"""Generate an interruptible cooperative GEMM resume in a private build directory.

Counters stay in units of *complete* output tiles for the scheduler. Pipeline
indices and grants start over at zero on every pass, including the epilogue
producer. Only the scheduler and the saved cursor use the cumulative prefix.
"""
import functools
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE / "fast_start"))
import tile_ext
from tile_ext import change


def sources():
    files = tile_ext.sources()
    # Co-operative tiles only. CUTLASS still instantiates its two schedule
    # types in the launcher, but the wrapper below explicitly rejects PP.
    cu = files["tile.cu"]
    cu = change(cu, "config == 0 || config == 1", "config == 1")
    cu = change(cu, "  p.mode = 1;", "  p.mode = 2;")
    files["tile.cu"] = cu
    # Gate chooses a pending relay CTA with the smallest saved cursor and
    # clears the relay, stream-ordered before the next pass. CTA 0 can have
    # finished earlier than another CTA. Do not have it reset a live relay.
    latch = files["pause_latch.cuh"]
    latch = change(latch, "  if (cta == 0 && p.relay != nullptr && p.mode != 0) "
                   "*reinterpret_cast<int volatile*>(p.relay) = 0;", "")
    latch = change(latch, "cta != 0 || lane != 0", "lane != 0 || cta != p.progress[253]")
    files["pause_latch.cuh"] = latch

    co = files["pause_cooperative.hpp"]
    co = change(co, "resume = mainloop_pipe_producer_state.count() / work_k_tile_count;",
                "resume = pause_start + mainloop_pipe_producer_state.count() / work_k_tile_count;")
    co = change(co, "int pause_it = pause_start;", "int pause_it = 0;")
    files["pause_cooperative.hpp"] = co
    # Test-only cuts apply to the first four passes. This permits replaying
    # a deterministic series of interrupted launches inside one graph. The
    # live request word is read independently on every pass, with no limit.
    files["tile_step.cuh"] = change(files["tile_step.cuh"], "step >= p.force_after",
                                    "step >= p.force_after && p.progress[254] < 4")
    return {name: body.replace("StepCooperative", "ResumeCooperative")
                      .replace("StepPingpong", "ResumePingpong")
                      .replace("step_lab", "resume_lab")
                      .replace("tile_step::", "resume_step::")
                      .replace("namespace tile_step", "namespace resume_step")
            for name, body in files.items()}


@functools.cache
def ext():
    from torch.utils.cpp_extension import load
    src = sources()
    name = "resume_" + tile_ext.digest(src)[:12]
    root = __import__("accounting_protocol.core.paths", fromlist=["scratch_root"]).scratch_root() / "lab-resume" / name
    for filename, body in src.items():
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text() != body:
            path.write_text(body)
    with patch.dict(os.environ, TORCH_CUDA_ARCH_LIST="9.0a"):
        return load(name=name, sources=[str(root / "tile.cu")], build_directory=str(root),
                    extra_include_paths=[str(root), tile_ext.igemm.cutlass_include()],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++17",
                                       "--expt-relaxed-constexpr", "-DNDEBUG", "-lineinfo"])


if __name__ == "__main__":
    print(tile_ext.digest(sources()), flush=True)
    print(ext().__name__)
