"""Generate and build one pinned FA3 specialization outside the source trees."""
import hashlib
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REV = "506341a143fcabd4bb79052a7605ada727d6b3f5"
CUTLASS = "62750a2b75c802660e4894434dc55e839f322277"
LAUNCH = "flash_fwd_launch_template.h"
KERNEL = "flash_fwd_kernel_sm90.h"
MAIN = "mainloop_fwd_sm90_tma_gmma_ws.hpp"
FLAGS = ["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a",
         "--expt-relaxed-constexpr", "--expt-extended-lambda", "--use_fast_math",
         "-DNDEBUG", "-lineinfo", "-Xptxas=-v", "-DFLASHATTENTION_DISABLE_CLUSTER"]


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"expected exactly one occurrence of {old!r}")
    return src.replace(old, new)


def edited_launch(src):
    # Only the single dispatch above the runtime type / head switches.
    src = src[:src.index("template<int Arch, typename T, int kHeadDim")]
    src = once(src, '#include "static_switch.h"', "")
    src = once(src, "template <int Arch,", "template <int Policy, int Arch,")
    src = once(src, "cudaStream_t stream) {", "cudaStream_t stream, fa3stop::Args stop) {")
    src = once(src, "!UsePersistentScheduler, SchedulerSingleTile", "Policy == 0, SchedulerSingleTile")
    src = once(src, "FlashAttnFwdSm90<CollectiveMainloop, CollectiveEpilogue, Scheduler>",
               "FlashAttnFwdSm90<CollectiveMainloop, CollectiveEpilogue, Scheduler, Policy>")
    first = src.index("    if (Varlen && !params.skip_scheduler_metadata_computation)")
    src = src[:first] + src[src.index("    int device;", first):]
    return once(src, "    dim3 block_dims =", """    static_assert(kBlockM == 128 && kBlockN == 192 && kBlockH == 8);
    static_assert(MmaPV_is_RS && IntraWGOverlap && PagedKVNonTMA && Is_causal && !Is_local);
    static_assert(!Split && Varlen && PackGQA && FP8_TransposeV && ClusterM == 1);
    kernel_params.stop = stop;
    dim3 block_dims =""")


def edited_kernel(src):
    src = once(src, "class TileScheduler_>", "class TileScheduler_, int Policy>")
    src = once(src, "        TileSchedulerParams scheduler{};",
               "        TileSchedulerParams scheduler{};\n        fa3stop::Args stop{};")
    src = once(src, "    struct SharedStorage {", """    struct SharedStorage {
        static constexpr bool interruptible = Policy > 0;
        static constexpr int fixed_mask = Policy == 1 ? 0 : Policy == 4 ? 3 : -1;""")
    src = once(src, "        } pipelines;", """        } pipelines;
        int token;
        int mask;""")
    # Resume reads immutable per-tile state from the pass before the park.
    # With one sequence, no splits and at most 128 tiles the persistent
    # grid's first assignments cover the entire call. Its next assignments
    # start at gridDim.x. Use the first otherwise idle block as the relay.
    src = once(src, "        int const lane_predicate =", """        static_assert(NumProducerThreads == 128 && NumMmaThreads == 256);
        static_assert(!Use_TMA_O && Transpose_V && !Use_TMA_KV && !LargeHeadDimV);
        if constexpr (Policy == -2) {
            if (blockIdx.x >= 8 * params.stop.blocks_m || params.stop.work[blockIdx.x] >= 0) return;
        }
        if constexpr (Policy > 0) {
            int const active = 8 * params.stop.blocks_m;
            if (blockIdx.x >= active) {
                if (blockIdx.x == active && !threadIdx.x) fa3stop::relay(params.stop);
                return;
            }
            if (!threadIdx.x) {
                shared_storage.mask = params.stop.mask;
                fa3stop::publish(shared_storage.token, Policy == 1 ? INT_MAX : params.stop.mask + 1);
            }
        }

        int const lane_predicate =""")
    src = once(src, "shared_storage, scheduler_prefetch, seqlen_info, block_coord, work_idx);",
               """shared_storage, scheduler_prefetch, seqlen_info, block_coord, work_idx, params.stop);
                if constexpr (Policy > 0) {
                    if (!threadIdx.x) {
                        int n = int(smem_pipe_write.count());
                        params.stop.work[blockIdx.x] = fa3stop::read_token(shared_storage.token) < 0 ? ~n : n;
                        atomicAdd(params.stop.work + fa3stop::DONE, 1);
                    }
                }""")
    # All consumers must release O on a stopped tile. Returning false from
    # mma would instead call store_zero, overwriting both outputs.
    return once(src, "                if (tile_valid) {", """                if (Policy > 0 && fa3stop::read_token(shared_storage.token) < 0) {
                    shared_storage.pipelines.barrier_O.arrive();
                } else if (tile_valid) {""")


def edited_mainloop(src):
    src = once(src, "         int &work_idx\n         ) {",
               "         int &work_idx, fa3stop::Args const& stop\n         ) {")
    # Leave the prologue, final Vt transpose, final PV, pipeline releases
    # and producer tails intact. Step t grants K[t] and V[t] as a pair.
    needle = "            PipelineState smem_pipe_write_v = smem_pipe_write; // copy the state"
    src = once(src, needle, """            if constexpr (SharedStorage::interruptible) {
                if constexpr (SharedStorage::fixed_mask == 0) {
                    if (!fa3stop::producer_key(stop, shared_storage.token, smem_pipe_write.count() + 1, n_block)) break;
                } else if (!fa3stop::producer(stop, shared_storage.token, smem_pipe_write.count() + 1,
                                              SharedStorage::fixed_mask < 0 ? stop.mask : SharedStorage::fixed_mask)) break;
            }
""" + needle)
    for spaces, arg in ((20, "mask_fn, cute::true_type"), (16, "no_mask_fn, cute::false_type")):
        indent = " " * spaces
        step = indent + "fwd_step(n_block, " + arg + "{} /*check_inf*/);"
        src = once(src, step, indent + "if constexpr (SharedStorage::interruptible) {\n"
                   + indent + "    if constexpr (SharedStorage::fixed_mask == 0) {\n"
                   + indent + "        if (!fa3stop::key_granted(shared_storage.token, n_block)) break;\n"
                   + indent + "    } else if (!fa3stop::consumer(shared_storage.token, smem_pipe_read.count() + 1,"
                   + " SharedStorage::fixed_mask < 0 ? shared_storage.mask : SharedStorage::fixed_mask)) break;\n" + indent + "}\n" + step)
    return src


def tree():
    path = Path(os.environ["FA3_SOURCE"]).resolve()
    for folder, version in ((path, REV), (path / "csrc/cutlass", CUTLASS)):
        def git(*args):
            return subprocess.check_output(["git", "-C", str(folder), *args], text=True).strip()
        if git("rev-parse", "HEAD") != version or git("status", "--porcelain", "--untracked-files=normal"):
            raise RuntimeError(f"need a clean FA3 checkout with submodules at {REV}")
    return path


def sources(path):
    files = {f: (HERE / f).read_text() for f in ("launch.cu", "stop.cuh")}
    for name, edit in ((LAUNCH, edited_launch), (KERNEL, edited_kernel), (MAIN, edited_mainloop)):
        files[name] = edit((path / "hopper" / name).read_text())
    return files


def info(files, flags=FLAGS):
    return dict(source=REV, cutlass=CUTLASS, flags=flags,
                compiler=subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1],
                generated_sha256={k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()})


def build():
    path = tree()
    return module(path, sources(path), verbose=__name__ == "__main__")


def module(path, files, flags=FLAGS, verbose=False):
    from torch.utils.cpp_extension import load
    details = info(files, flags)
    name = "fa3_stop_" + hashlib.sha256(repr(details).encode()).hexdigest()[:12]
    dest = __import__("accounting_protocol.core.paths", fromlist=["scratch_root"]).scratch_root() / "lab-fa3-stop" / "build" / name
    dest.mkdir(exist_ok=True, parents=True)
    for key, s in files.items():
        fp = dest / key
        if not fp.exists() or fp.read_text() != s:
            fp.write_text(s)
    inc = [str(d) for d in (dest, path / "hopper", path / "csrc/cutlass/include",
                            path / "csrc/cutlass/tools/util/include", path / "csrc")]
    with patch.dict(os.environ, TORCH_CUDA_ARCH_LIST="9.0a", MAX_JOBS="4"):
        ext = load(name=name, build_directory=str(dest), sources=[str(dest / "launch.cu")],
                   extra_include_paths=inc, extra_cuda_cflags=flags, verbose=verbose)
    return ext, details


if __name__ == "__main__":
    print(build()[1])
