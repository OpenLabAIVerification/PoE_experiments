"""Generate and build a private variant of pause_lab's two SM90 FP8 kernels.

The installed headers and the tile-boundary kernel stay intact. All changes below
apply to checked anchors in copies under the scratch directory. Resume uses the
original, separately compiled mode 3 in pause_lab/igemm.py.
"""
import functools
import hashlib
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "pause_lab"
sys.path[:0] = [str(LAB), str(HERE.parent / "src")]
import igemm  # noqa: E402

COLLECTIVE = "cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp"


def change(src, old, new):
    if src.count(old) != 1:
        raise RuntimeError(f"expected a unique CUTLASS anchor {old[:80]!r}")
    return src.replace(old, new)


def mainloop(src):
    # The producer's elected TMA lane decides at each 128-wide K step,
    # *before* acquiring its pipeline slot. Broadcast the number actually issued.
    src = change(src, "CUTLASS_DEVICE void\n  load(", "CUTLASS_DEVICE int\n  load(")
    src = change(src, """      TensorStorage& shared_tensors) {
    int lane_predicate = cute::elect_one_sync();""", """      TensorStorage& shared_tensors,
      pause_lab::PauseArgs const& pause, int* pause_s) {
    int target = k_tile_count;
    int lane_predicate = cute::elect_one_sync();
    int issuer = __ffs(__ballot_sync(0xffffffffu, lane_predicate)) - 1;""")
    src = change(src, "        pipeline.producer_acquire(smem_pipe_write);",
                 """        if (!tile_step::decide(pause, pause_s, block_rank_in_cluster, smem_pipe_write.count())) break;
        pipeline.producer_acquire(smem_pipe_write);""")
    src = change(src, """        ++smem_pipe_write;
      }
    }
  }""", """        ++smem_pipe_write;
      }
    }
    return __shfl_sync(0xffffffffu, target - k_tile_count, issuer);
  }""")

    # The outer consumer loop checks the single prologue step, then every
    # subsequent step is checked here, before waiting for a pipeline slot.
    src = change(src, "CUTLASS_DEVICE void\n  mma(", "CUTLASS_DEVICE int\n  mma(")
    src = change(src, """      Params const& mainloop_params) {
    static_assert(is_rmem""", """      Params const& mainloop_params, int* pause_s) {
    static_assert(K_PIPE_MMAS == 1);
    int target = k_tile_count;
    static_assert(is_rmem""")
    loop = """    for ( ; k_tile_count > 0; --k_tile_count)
    {
"""
    src = change(src, loop, loop + "      if (!tile_step::allowed(pause_s, smem_pipe_read.count())) break;\n")
    return change(src, """    warpgroup_fence_operand(accum);
  }

  /// Perform a Consumer Epilogue""", """    warpgroup_fence_operand(accum);
    return target - k_tile_count;
  }

  /// Perform a Consumer Epilogue""")


def kernel(src, pingpong):
    count = "k_tile_count" if pingpong else "work_k_tile_count"
    src = change(src, igemm.START_NEW, igemm.START_NEW + """
    static_assert(pause_cs == 2 && !IsSchedDynamicPersistent && !IsMainloopAuxiliaryLoadNeeded);
#ifdef CUTLASS_ENABLE_GDC_FOR_SM90
#error All threads must participate in the final cluster barrier
#endif
""")
    src = change(src, igemm.PROD_NEW, "        int resume = pause_lab::kDone;\n" + igemm.PROD)
    src = change(src, "          collective_mainloop.load(", "          int issued = collective_mainloop.load(")
    src = change(src, f"""            shared_storage.tensors.mainloop
          );
          // Update starting pipeline state for the next tile
          mainloop_pipe_producer_state.advance({count});""",
                 """            shared_storage.tensors.mainloop, params.pause, pause_s
          );
          mainloop_pipe_producer_state.advance(issued);""")
    # Keep the initial load-order arrival even for zero steps. The epilogue
    # producer, if needed, services only tiles granted all their steps.
    arrive = """            load_order_barrier.arrive();
            do_load_order_arrive = false;
          }"""
    src = change(src, arrive, arrive + f"""
          if (issued < {count}) {{
            resume = mainloop_pipe_producer_state.count() / {count};
            break;
          }}""")
    src = change(src, igemm.TAIL_NEW, """        if (lane_idx == 0) tile_step::finish(
          params.pause, pause_s, pause_cta, resume, mainloop_pipe_producer_state.count());
""" + igemm.TAIL)
    epi = igemm.EPI_PP_NEW if pingpong else igemm.EPI_CO_NEW
    src = change(src, epi, epi.replace("pause_lab::latch_wait(params.pause, pause_it, pause_s)",
                                       "!tile_step::allowed(pause_s, (pause_it + 1) * int(size<3>(gA_mkl)) - 1)"))

    # Pingpong's next consumer checks its own first step before waiting for
    # the previous consumer's order barrier. No group can enter a later tile
    # after a partial grant. Cooperative groups both consume the same prefix.
    old, new = ((igemm.CONS_PP, igemm.CONS_PP_NEW) if pingpong else (igemm.CONS_CO, igemm.CONS_CO_NEW))
    loop = "      while (work_tile_info.is_valid()) {\n"
    src = change(src, new, old.replace(loop, loop + """        if (!tile_step::allowed(
            pause_s, mainloop_pipe_consumer_state.count())) break;
"""))
    indent = " " * (8 if pingpong else 10)
    src = change(src, "        collective_mainloop.mma(", "        int used = collective_mainloop.mma(")
    src = change(src, f"shared_storage.tensors.mainloop,\n{indent}  params.mainloop\n",
                 f"shared_storage.tensors.mainloop,\n{indent}  params.mainloop, pause_s\n")
    # Drain every issued GMMA and release its slots, then skip the partial
    # accumulator's epilogue. CUTLASS still drains any older stores.
    tail = f"""collective_mainloop.mma_tail(
{indent}  mainloop_pipeline,
{indent}  mainloop_pipe_consumer_state,
{indent}  {count}
{indent});"""
    src = change(src, tail, tail.replace(count, "used") + f"\n{indent}if (used < {count}) break;")
    end = "    } // Consumer Warp Groups End\n"
    return change(src, end, end + "    cute::cluster_sync();  // No CTA exits while its partner can still access it.\n")


def launcher(src):
    src = change(src, '#include "cutlass/cutlass.h"', '#include "tile_step.cuh"\n#include "cutlass/cutlass.h"')
    src = change(src, "int64_t mode, int64_t flag_ptr, torch::Tensor progress, int64_t sleep_ns, bool relay",
                 "int64_t flag_ptr, torch::Tensor progress, int64_t force_after")
    src = change(src, "progress.numel() >= 256", "progress.numel() >= 512 && progress.is_contiguous()")
    src = change(src, "  p.mode = static_cast<int>(mode);", """  TORCH_CHECK(flag_ptr && (config == 0 || config == 1));
  TORCH_CHECK(out.is_cuda() && a.device() == out.device() && b.device() == out.device() &&
              sa.device() == out.device() && sb.device() == out.device() && progress.device() == out.device());
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2 && a.size(1) == b.size(0) &&
              out.size(0) == a.size(0) && out.size(1) == b.size(1) && sa.is_contiguous());
  TORCH_CHECK(a.size(1) > 0 && a.size(1) % 128 == 0 && b.size(1) % 128 == 0);
  p.mode = 1;
  p.force_after = static_cast<int>(force_after);""")
    src = change(src, "  p.sleep_ns = static_cast<int>(sleep_ns);\n", "")
    src = change(src, "relay ? progress.data_ptr<int>() + 255 : nullptr", "progress.data_ptr<int>() + 255")
    for args in ("T128, C21, PP, EPP", "T256, C21, CO, ECO"):
        src = change(src, f"""    if (mode == 0) Gemm<{args}, false>::run(out, a, b, sa, sb, p);
    else Gemm<""", "    Gemm<")
    return src


def sources():
    generated = {
        COLLECTIVE: mainloop((Path(igemm.cutlass_include()) / COLLECTIVE).read_text()),
        "tile.cu": launcher((LAB / "igemm.cu").read_text()),
        "tile_step.cuh": (HERE / "tile_step.cuh").read_text(),
        "pause_latch.cuh": change(change((LAB / "pause_latch.cuh").read_text(),
                                        "  int mode = 0;", "  int force_after = -1;\n  int mode = 0;"),
                                  "  s[2] = 0;", "  s[2] = 0;\n  s[3] = 0;"),
    }
    for name, src in igemm.patched_sources().items():
        generated[name] = kernel(src, name == "pause_pingpong.hpp")
    # Keep the wrapper and kernel types distinct from the original module.
    return {k: v.replace("PausePingpong", "StepPingpong").replace("PauseCooperative", "StepCooperative")
                .replace("pause_lab::", "step_lab::").replace("namespace pause_lab", "namespace step_lab")
            for k, v in generated.items()}


def digest(srcs):
    return hashlib.sha256("".join(k + "\0" + srcs[k] for k in sorted(srcs)).encode()).hexdigest()


@functools.cache
def ext():
    from torch.utils.cpp_extension import load
    srcs = sources()
    name = "tile_" + digest(srcs)[:12]
    root = __import__("accounting_protocol.core.paths", fromlist=["scratch_root"]).scratch_root() / "lab-fast-start" / "tile" / name
    for filename, body in srcs.items():
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text() != body:
            path.write_text(body)
    with patch.dict(os.environ, TORCH_CUDA_ARCH_LIST="9.0a"):
        return load(name=name, sources=[str(root / "tile.cu")], build_directory=str(root),
                    extra_include_paths=[str(root), igemm.cutlass_include()],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++17",
                                       "--expt-relaxed-constexpr", "-DNDEBUG", "-lineinfo"])


if __name__ == "__main__":
    print(digest(sources()))
    print(ext().__name__)
