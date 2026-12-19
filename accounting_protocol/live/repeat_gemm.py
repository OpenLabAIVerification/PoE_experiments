"""Repeatable prefill GEMMs on one serial worker stream.

Build the measured CUTLASS schedules with a host-only launcher change. Each
binding returns CUTLASS's current, by-value launch arguments (including TMA
descriptors). The native graph owns copies and updates both passes before
every eager launch. No tensor, graph or cache key per layer or address.
"""
from functools import cache
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
LAB = BASE / "interrupt_lab"


def sources():
    """For source manifests. Does not import builders or touch CUDA."""
    return [Path(__file__).resolve(), HERE / "repeat_gemm.cu", HERE / "gemm_stop.py",
            *(BASE / f for f in ("pause_lab/igemm.py", "pause_lab/igemm.cu", "pause_lab/pause_latch.cuh",
                                 "fast_start/tile_ext.py", "fast_start/tile_step.cuh")),
            *(LAB / f for f in ("initial/ahead_ext.py", "initial/fixed_ext.py", "interval/first.py",
                                "interval/late.py", "interval/direct.py", "resume/resume_ext.py",
                                "resume/pp_resume_ext.py"))]


# Exactly one argument (Kernel::Params) to cutlass::device_kernel. CUDA
# copies this blob synchronously on node insertion and parameter updates.
_PACK = """    auto const& params = gemm.params();
    auto grid = Device::get_grid_shape(params);
    auto block = Kernel::get_block_shape();
    static_assert(size<0>(ClusterShape{}) == 2 && size<1>(ClusterShape{}) == 1 &&
                  size<2>(ClusterShape{}) == 1);
    return pybind11::make_tuple(reinterpret_cast<uintptr_t>(cutlass::device_kernel<Kernel>),
      grid.x, grid.y, grid.z, block.x, block.y, block.z, int(Kernel::SharedStorageSize),
      pybind11::bytes(reinterpret_cast<char const*>(&params), sizeof(params)));"""


def _launcher(src, pingpong, change):
    # Reuse the checked tensor and scale ABI, scheduler settings, dynamic
    # shared-memory opt-in, and initialization. Only replace gemm.run().
    src = change(src, "  static void run(", "  static pybind11::tuple run(")
    src = change(src, '    TORCH_CHECK(gemm.run(stream) == cutlass::Status::kSuccess, "igemm: run");', _PACK)
    src = change(src, "void igemm(", "pybind11::tuple igemm(")
    start = src.index("  if (config == 0) {")
    end = src.index("\n}", start)
    choose = "T128, C21, PP, EPP" if pingpong else "T256, C21, CO, ECO"
    return src[:start] + f"""  TORCH_CHECK(config == {0 if pingpong else 1});
  return Gemm<{choose}, true>::run(out, a, b, sa, sb, p);""" + src[end:]


def _generated():
    # The builders use study-local, unqualified imports, including one
    # deferred import in first.sources(). Keep all their paths scoped here.
    old = sys.path[:]
    try:
        sys.path[:0] = [str(LAB / d) for d in ("interval", "resume", "initial")]
        import direct
        import pp_resume_ext
        import resume_ext
        import tile_ext
        cases = dict(co_first=tile_ext.sources(), co_more=resume_ext.sources(),
                     pp_first=direct.sources("tail", 2), pp_more=pp_resume_ext.sources())
        for key, files in cases.items():
            pp = key.startswith("pp")
            cu = "ahead.cu" if pp else "tile.cu"
            files[cu] = _launcher(files[cu], pp, tile_ext.change)
        cases["graph"] = {"repeat_gemm.cu": (HERE / "repeat_gemm.cu").read_text()}
        return cases, tile_ext.igemm.cutlass_include(), tile_ext.digest
    finally:
        sys.path[:] = old


def _build(tag, digest, files, include):
    from torch.utils.cpp_extension import load
    name = f"poe_repeat_{tag}_{digest[:14]}"
    root = Path(os.environ["POE_SCRATCH"]) / "live-repeat" / name
    for filename, body in files.items():
        path = root / filename
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists() or path.read_text() != body:
            path.write_text(body)
    with patch.dict(os.environ, TORCH_CUDA_ARCH_LIST="9.0a"):
        return load(name=name, sources=[str(root / f) for f in files if f.endswith(".cu")],
                    build_directory=str(root), extra_include_paths=[str(root), include],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++17",
                                       "--expt-relaxed-constexpr", "-DNDEBUG", "-lineinfo"])


@cache
def _extensions():
    generated, include, digest = _generated()
    hashes = {k: digest(v) for k, v in generated.items()}
    modules = {k: _build(k, hashes[k], v, include) for k, v in generated.items()}
    return modules, dict(generated_sha256=hashes, modules=[mod.__name__ for mod in modules.values()])


def schedule(m, gid):
    # The direct mask-and-shift mapping is exact for these two M values
    # only. Cooperative mode handles all other M, including 257 and 4831.
    return "pp" if gid % 1000 in (804, 802) and m in (4096, 8192) else "co"


class Repeat:
    def __init__(self):
        self.modules, self.info = _extensions()
        self.graphs = {kind: self.modules["graph"].Schedule() for kind in ("co", "pp")}
        self.calls = dict(co=0, pp=0)
        self.dispatch = dict(instantiate=0, update=0, capture=0)

    def project(self, out, a, b, sa, sb, gid, ptr, progress, *, force_after=-1):
        kind = schedule(a.shape[0], gid)
        pp = kind == "pp"
        args = (out, a, b, sa, sb, 0 if pp else 1, ptr, progress, force_after)
        if pp:
            args += (2,)  # two-tile polling period on both passes
        mode = self.graphs[kind].launch(
            torch.cuda.current_stream().cuda_stream, progress.data_ptr(), ptr, gid,
            self.modules[kind + "_first"].igemm(*args), self.modules[kind + "_more"].igemm(*args))
        self.calls[kind] += 1
        self.dispatch[("instantiate", "update", "capture")[mode]] += 1

    def report(self):
        return dict(**self.info, repeat_calls=dict(self.calls), repeat_dispatch=dict(self.dispatch))
