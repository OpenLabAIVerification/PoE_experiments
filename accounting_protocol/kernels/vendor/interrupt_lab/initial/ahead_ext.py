"""Private SM90 ping-pong first pass with one cluster grant ahead of the consumers."""
import functools
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
FAST = HERE.parents[1] / "fast_start"
sys.path.insert(0,str(FAST))
import tile_ext
from tile_ext import LAB, change, igemm


# A grant covers complete tiles. The first pair is always permitted. At
# iteration 0, P, 2P ... rank zero decides whether to add P further tiles.
# Publish before loading either tile in this pair. A stop at i+2 is final.
# P is a power of two >= 2. At P=2, check permission for this pair before
# deciding on the next one. This matters when an earlier grant was denied.
PRODUCER = """        int pause_it = 0;
        int resume = pause_lab::kDone;
        int mask = params.pause.period - 1;
""" + igemm.PROD + """          if (((pause_it - 2) & mask) == 0 &&
              !tile_step::allowed(pause_s, pause_it)) {
            resume = pause_it;
            break;
          }
          if ((pause_it & mask) == 0 && block_rank_in_cluster == 0 && lane_idx == 0) {
            int boundary = pause_it + 2;
            bool stop = *reinterpret_cast<int const volatile*>(params.pause.relay) != 0 ||
                        (params.pause.force_after >= 0 && boundary >= params.pause.force_after);
            int token = stop ? ~boundary : boundary + params.pause.period;
            tile_step::publish(pause_s, 1, token);
            tile_step::publish(pause_s, 0, token);
          }
          ++pause_it;
"""


def kernel(src):
    src = change(src, igemm.START_NEW, igemm.START_NEW + """
    static_assert(pause_cs == 2 && !IsSchedDynamicPersistent && !IsMainloopAuxiliaryLoadNeeded);
#ifdef CUTLASS_ENABLE_GDC_FOR_SM90
#error All threads must participate in the final cluster barrier
#endif
""")
    src = change(src, igemm.PROD_NEW, PRODUCER)
    src = change(src, igemm.TAIL_NEW, """        if (lane_idx == 0) tile_step::finish(
          params.pause, pause_s, pause_cta, resume, int(mainloop_pipe_producer_state.count()));
""" + igemm.TAIL)
    # The two consumers own even and odd tiles. Each checks permission for
    # its first tile in a group. The epilogue producer visits both.
    for old,bits in ((igemm.CONS_PP_NEW, "~1"),(igemm.EPI_PP_NEW, "-1")):
        new = old.replace("pause_lab::latch_wait(params.pause, pause_it, pause_s)",
                          f"((pause_it - 2) & (params.pause.period - 1) & {bits}) == 0 && "
                          "!tile_step::allowed(pause_s, pause_it)")
        src = change(src, old, new)
    end = "    } // Consumer Warp Groups End\n"
    return change(src, end, end + "    cute::cluster_sync();  // Both CTAs done with remote grants.\n")


def launcher():
    src = tile_ext.launcher((LAB/"igemm.cu").read_text())
    src = change(src, "int64_t force_after)", "int64_t force_after, int64_t period)")
    src = change(src, "  p.mode = 1;", """  TORCH_CHECK(config == 0 && (period == 2 || period == 4 || period == 8 || period == 16));
  TORCH_CHECK(a.size(0) % 256 == 0 && a.size(1) >= 1024);
  p.period = int(period);
  p.mode = 1;""")
    return change(src, "    Gemm<T256, C21, CO, ECO, true>::run(out, a, b, sa, sb, p);", "    TORCH_CHECK(false);")


def sources():
    generated = igemm.patched_sources()
    generated["pause_pingpong.hpp"] = kernel(generated["pause_pingpong.hpp"])
    latch = change((LAB/"pause_latch.cuh").read_text(), "  int mode = 0;",
                   "  int force_after = -1;\n  int period = 0;\n  int mode = 0;")
    generated["pause_latch.cuh"] = change(latch, "  s[2] = 0;", "  s[2] = 0;\n  s[3] = 2;")
    generated["tile_step.cuh"] = (FAST/"tile_step.cuh").read_text()
    generated["ahead.cu"] = launcher()
    return {k: v.replace("PausePingpong","AheadPingpong").replace("PauseCooperative","AheadCooperative")
                .replace("pause_lab::","ahead_lab::").replace("namespace pause_lab","namespace ahead_lab")
            for k,v in generated.items()}


@functools.cache
def ext():
    from torch.utils.cpp_extension import load
    srcs = sources()
    name = "ahead_" + tile_ext.digest(srcs)[:14]
    root = __import__("accounting_protocol.core.paths", fromlist=["scratch_root"]).scratch_root() / "lab-first-ahead" / name
    root.mkdir(exist_ok=True,parents=True)
    for filename, body in srcs.items():
        path = root / filename
        if not path.exists() or path.read_text()!=body:
            path.write_text(body)
    with patch.dict(os.environ,TORCH_CUDA_ARCH_LIST="9.0a"):
        return load(name=name,sources=[str(root/"ahead.cu")],build_directory=str(root),
                    extra_include_paths=[str(root),igemm.cutlass_include()],
                    extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-std=c++17",
                                       "--expt-relaxed-constexpr","-DNDEBUG","-lineinfo"])


if __name__ == "__main__":
    print(ext().__name__)
