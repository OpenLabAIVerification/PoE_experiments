"""Build and call the interruptible FP8 GEMM (pause_lab/igemm.cu).

The patched kernels are copies of CUTLASS 4.2.1's sm90 pingpong and cooperative GEMM kernels, as installed with this
vLLM build (vllm/third_party/deep_gemm/include/cutlass), written to the build directory with the changes below
(each marked PAUSE). Nothing in the installed environment is modified.

    igemm.gemm(out, a, w_t, sa, sb, config, mode, flag_ptr, progress, sleep_ns, relay=True)
        config 0: 128x128 pingpong (vLLM's choice for qkv and gate_up at 8,192 tokens); 1: 256x128 cooperative (o, down)
        mode 0: CUTLASS's kernel; 1: interruptible; 2: resume, interruptible; 3: resume, no stop
        progress: int32[256] on the device: [0, 132) the CTAs' resume points, [255] the relay word
        relay=False: every deciding producer reads the request word itself (the first version; for measurement)
"""
import hashlib
import os
from pathlib import Path

import torch

from accounting_protocol.core import paths

HERE = os.path.dirname(os.path.abspath(__file__))


def cutlass_include():
    import vllm
    return os.path.join(os.path.dirname(vllm.__file__), "third_party", "deep_gemm", "include")


START = '''    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);
'''
START_NEW = START + '''    // PAUSE: the CTA's start iteration and stop latch (in SharedStorage: a static __shared__ variable would move
    // the dynamic shared memory off the alignment its TMA buffers need)
    int* pause_s = shared_storage.pause_s;
    constexpr int pause_cs = cute::size(ClusterShape{});
    const int pause_cta = pause_lab::cta_linear();
    const int pause_start = pause_lab::latch_start(params.pause, pause_cta);
    if (threadIdx.x == 0) pause_lab::latch_init(pause_s, pause_start, params.pause, pause_cta);
'''
SCHED = '''    TileScheduler scheduler{params.scheduler};
    if constexpr (IsSchedDynamicPersistent) {
      scheduler.set_data_ptr(shared_storage.scheduler.data());
    }
'''
SCHED_NEW = SCHED + '''    if (pause_start > 0) scheduler.advance_to_next_work(uint32_t(pause_start));   // PAUSE: resume
'''
STORE = '''    alignas(16) TileSchedulerStorage scheduler;
'''
STORE_NEW = STORE + '''    alignas(16) int pause_s[4];   // PAUSE: [0] decided up to, [1] stop before, [2] producer done
'''
PROD = '''        bool do_load_order_arrive = true;
        bool requires_clc_query = true;
        while (work_tile_info.is_valid()) {
'''
PROD_NEW = '''        bool do_load_order_arrive = true;
        bool requires_clc_query = true;
        int pause_it = pause_start;   // PAUSE
        while (work_tile_info.is_valid()) {
          if (pause_lab::latch_decide<pause_cs>(params.pause, pause_it, pause_s, lane_idx, block_rank_in_cluster)) {
            break;   // PAUSE: stop before this tile
          }
          ++pause_it;
'''
TAIL = '''        // Make sure all Consumer Warp Groups have been waited upon
        collective_mainloop.load_tail(mainloop_pipeline, mainloop_pipe_producer_state);
'''
TAIL_NEW = '''        if (lane_idx == 0) pause_lab::latch_save(params.pause, pause_s, pause_cta);   // PAUSE
''' + TAIL
CONS_PP = '''      while (work_tile_info.is_valid()) {
        // Compute m_coord, n_coord, l_coord with the post-tiled m-shape and n-shape
        auto m_coord = idx2crd(work_tile_info.M_idx, shape<2>(gA_mkl));
        auto n_coord = idx2crd(work_tile_info.N_idx, shape<2>(gB_nkl));
        auto l_coord = idx2crd(work_tile_info.L_idx, shape<4>(gB_nkl));
        auto blk_coord = make_coord(m_coord, n_coord, _, l_coord);

        // Allocate the accumulators'''
CONS_PP_NEW = '''      int pause_it = pause_start + (warp_group_role == WarpGroupRole::Consumer1 ? 1 : 0);   // PAUSE
      while (work_tile_info.is_valid()) {
        if (pause_lab::latch_wait(params.pause, pause_it, pause_s)) break;   // PAUSE
        pause_it += NumMmaWarpGroups;
''' + CONS_PP.split("\n", 1)[1]
CONS_CO = '''      bool do_store_tail = false;
      while (work_tile_info.is_valid()) {
'''
CONS_CO_NEW = '''      bool do_store_tail = false;
      int pause_it = pause_start;   // PAUSE
      while (work_tile_info.is_valid()) {
        if (pause_lab::latch_wait(params.pause, pause_it, pause_s)) break;   // PAUSE
        ++pause_it;
'''
EPI_PP = '''        bool do_load_order_wait = true;
        while (work_tile_info.is_valid()) {
'''
EPI_PP_NEW = '''        bool do_load_order_wait = true;
        int pause_it = pause_start;   // PAUSE
        while (work_tile_info.is_valid()) {
          if (pause_lab::latch_wait(params.pause, pause_it, pause_s)) break;   // PAUSE
          ++pause_it;
'''
EPI_CO = '''        CollectiveEpilogue collective_epilogue(params.epilogue, shared_storage.tensors.epilogue);

        while (work_tile_info.is_valid()) {
'''
EPI_CO_NEW = '''        CollectiveEpilogue collective_epilogue(params.epilogue, shared_storage.tensors.epilogue);

        int pause_it = pause_start;   // PAUSE
        while (work_tile_info.is_valid()) {
          if (pause_lab::latch_wait(params.pause, pause_it, pause_s)) break;   // PAUSE
          ++pause_it;
'''

RELAY = "      } // Scheduler Producer Warp End" + "  \n"   # (CUTLASS has two trailing spaces on this line)
RELAY_NEW = """        if constexpr (!IsSchedDynamicPersistent) {   // PAUSE: the idle scheduler warp relays the host request word
          pause_lab::relay_poll(params.pause, pause_s, pause_cta, lane_idx);
        }
""" + RELAY


def _class(sched, tparam):
    old = f'''class GemmUniversal<
  ProblemShape_,
  CollectiveMainloop_,
  CollectiveEpilogue_,
  {tparam},
  cute::enable_if_t<cute::is_base_of_v<KernelTmaWarpSpecialized{sched}, typename CollectiveMainloop_::DispatchPolicy::Schedule>>>
{{'''
    return old, f"class Pause{sched}   // PAUSE: a copy of CUTLASS's {sched.lower()} GemmUniversal under its own name\n{{"


PATCHES = {
    "pingpong": ("sm90_gemm_tma_warpspecialized_pingpong.hpp", [
        _class("Pingpong", "TileScheduler_"),
        ("    TileSchedulerArguments scheduler{};\n  };",
         "    TileSchedulerArguments scheduler{};\n    pause_lab::PauseArgs pause{};   // PAUSE\n  };"),
        ("    TileSchedulerParams scheduler{};\n  };",
         "    TileSchedulerParams scheduler{};\n    pause_lab::PauseArgs pause{};   // PAUSE\n  };"),
        ("NumEpilogueSubTiles\n      )\n    };", "NumEpilogueSubTiles\n      ),\n      args.pause   // PAUSE\n    };"),
        (STORE, STORE_NEW), (START, START_NEW), (SCHED, SCHED_NEW), (PROD, PROD_NEW), (TAIL, TAIL_NEW),
        (CONS_PP, CONS_PP_NEW),
        (EPI_PP, EPI_PP_NEW), (RELAY, RELAY_NEW),
    ]),
    "cooperative": ("sm90_gemm_tma_warpspecialized_cooperative.hpp", [
        _class("Cooperative", "TileSchedulerTag_"),
        ("    TileSchedulerArguments scheduler{};\n  };",
         "    TileSchedulerArguments scheduler{};\n    pause_lab::PauseArgs pause{};   // PAUSE\n  };"),
        ("    void* workspace{nullptr};\n  };", "    void* workspace{nullptr};\n    pause_lab::PauseArgs pause{};   // PAUSE\n  };"),
        ("      scheduler,\n      workspace\n    };", "      scheduler,\n      workspace,\n      args.pause   // PAUSE\n    };"),
        (STORE, STORE_NEW), (START, START_NEW), (SCHED, SCHED_NEW), (PROD, PROD_NEW), (TAIL, TAIL_NEW),
        (CONS_CO, CONS_CO_NEW),
        (EPI_CO, EPI_CO_NEW), (RELAY, RELAY_NEW),
    ]),
}


def patched_sources():
    """{name: text} of the two patched headers; every anchor must occur exactly once."""
    root = os.path.join(cutlass_include(), "cutlass", "gemm", "kernel")
    out = {}
    for name, (fname, patches) in PATCHES.items():
        text = open(os.path.join(root, fname)).read()
        for old, new in patches:
            n = text.count(old)
            if n != 1:
                raise RuntimeError(f"{fname}: anchor found {n} times: {old[:80]!r}")
            text = text.replace(old, new)
        text = text.replace('#include "cutlass/cutlass.h"', '#include "cutlass/cutlass.h"\n#include "pause_latch.cuh"', 1)
        out[f"pause_{name}.hpp"] = text
    return out


_ext = None


def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load
        srcs = patched_sources()
        own = [open(os.path.join(HERE, f)).read() for f in ("igemm.cu", "pause_latch.cuh")]
        tag = hashlib.sha256("".join(own + [srcs[k] for k in sorted(srcs)]).encode()).hexdigest()[:10]
        bdir = str(paths.build_dir(f"igemm_{tag}"))
        # Rewriting identical generated headers forces ninja to rebuild CUTLASS on every job.
        for k, v in {**srcs, "igemm.cu": own[0], "pause_latch.cuh": own[1]}.items():
            path = Path(bdir, k)
            if not path.exists() or path.read_text() != v:
                path.write_text(v)
        arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"            # wgmma needs sm_90a; only for this build
        try:
            _ext = _load(load, tag, bdir)
        finally:
            if arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = arch
    return _ext


def _load(load, tag, bdir):
    return load(name=f"igemm_{tag}", sources=[os.path.join(bdir, "igemm.cu")],
                extra_include_paths=[bdir, cutlass_include()],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++17",
                                   "--expt-relaxed-constexpr", "-DNDEBUG", "-lineinfo"],
                build_directory=bdir, verbose=False)


SLEEP_NS = 128      # the latch's sleep between reads of a decision word (pause_latch.cuh); 0: tight spin


def gemm(out, a, w_t, sa, sb, config, mode=0, flag_ptr=0, progress=None, sleep_ns=SLEEP_NS, relay=True):
    ext().igemm(out, a, w_t, sa, sb, config, mode, flag_ptr, progress, sleep_ns, relay)


if __name__ == "__main__":       # CPU: write the patched headers and print their diff against the installed ones
    import difflib
    import sys
    root = os.path.join(cutlass_include(), "cutlass", "gemm", "kernel")
    for k, v in patched_sources().items():
        orig = open(os.path.join(root, PATCHES[k[6:-4]][0])).read()
        sys.stdout.writelines(difflib.unified_diff(orig.splitlines(True), v.splitlines(True),
                                                   f"a/cutlass/gemm/kernel/{PATCHES[k[6:-4]][0]}", f"b/{k}"))
