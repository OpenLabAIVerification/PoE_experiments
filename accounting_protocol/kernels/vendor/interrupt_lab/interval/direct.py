"""Direct CTA-to-tile mapping for QKV and gate-up at the two benchmark row counts.

The stock persistent scheduler chooses AlongM for N > M and uses unit
swizzle. The 2x1 cluster advances by full pairs of adjacent M tiles.
With 32 or 64 tiles along M, a mask and shift give the same coordinates.
The generic continuation can therefore consume the unmodified cursor.
"""
import functools
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import first
from first import change, igemm, tile_ext


def files(variant):
    return [HERE/"first.py",HERE/"late.py"]


def direct_schedule(src):
    # This first pass always starts at zero. Keep the existing consumer
    # startup offset, iteration strides and pipeline state progression.
    src = change(src, """    if (pause_start > 0) scheduler.advance_to_next_work(uint32_t(pause_start));   // PAUSE: resume""",
                 """    static_assert(size<0>(ClusterShape{}) == 2 && size<1>(ClusterShape{}) == 1);
    static_assert(size<0>(TileShape{}) == 128 && size<1>(TileShape{}) == 128);
    int linear = int(blockIdx.x);
    int const stride = int(gridDim.x);
    int const tiles_m = get<0>(params.problem_shape) >> 7;
    int const shift = tiles_m == 64 ? 6 : 5;
    int const limit = tiles_m * (get<1>(params.problem_shape) >> 7);
    auto direct_tile = [&](int idx) -> typename TileScheduler::WorkTileInfo {
      return {idx & (tiles_m - 1), idx >> shift, 0, idx < limit};
    };""")
    src = change(src, "scheduler.initial_work_tile_info(ClusterShape{})", "direct_tile(linear)")
    for old,new,count in (("scheduler.advance_to_next_work();","linear += stride;",4),
                          ("scheduler.advance_to_next_work(NumMmaWarpGroups);","linear += NumMmaWarpGroups * stride;",1),
                          ("scheduler.get_current_work();","direct_tile(linear);",4)):
        if src.count(old)!=count:
            raise RuntimeError(f"unexpected scheduler calls {old}")
        src = src.replace(old,new)
    return src


def sources(variant,period):
    if variant not in ("linear","tail"):
        raise ValueError(variant)
    src = first.sources("late",period)
    src["pause_pingpong.hpp"] = direct_schedule(src["pause_pingpong.hpp"])
    src["ahead.cu"] = change(src["ahead.cu"], "    if constexpr (Interruptible) args.pause = pause;",
                            """    TORCH_CHECK((M == 4096 || M == 8192) && (N == 10240 || N == 51200) && K == 5120);
    using Scheduler = typename Kernel::TileScheduler;
    args.scheduler.raster_order = Scheduler::RasterOrderOptions::AlongM;
    args.scheduler.max_swizzle_size = 1;
    if constexpr (Interruptible) args.pause = pause;""")
    if variant=="tail":
        # The last CTA has one fewer tile in these shapes. Put host
        # polling on it, leaving the fullest CTA free of that work. Its
        # own mainloop producer still signals when polling should end.
        latch = change(src["pause_latch.cuh"], "if (cta == 0) *reinterpret_cast",
                       "if (cta == int(gridDim.x)-1) *reinterpret_cast")
        src["pause_latch.cuh"] = change(latch, "if (cta != 0 || lane != 0)",
                                         "if (cta != int(gridDim.x)-1 || lane != 0)")
    tag = variant + str(period)
    return {k:v.replace("IntervalPingponglate"+str(period),"DirectPingpong"+tag)
               .replace("interval_lab_late"+str(period),"direct_lab_"+tag)
               .replace("interval_step_late"+str(period),"direct_step_"+tag) for k,v in src.items()}


@functools.cache
def ext(variant,period):
    from torch.utils.cpp_extension import load
    srcs = sources(variant,period)
    name = f"direct_{variant}_{period}_" + tile_ext.digest(srcs)[:14]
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
