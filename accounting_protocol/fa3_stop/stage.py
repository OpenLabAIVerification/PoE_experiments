"""Generate private per-block checks with selected FP32 accumulator storage.

The PV path in this revision of FA3 backs up O across each FP8 MMA and
then adds it back in FP32. Keep the arithmetic and change where some of
those backup values live. No edits to the installed or pinned sources.
"""
import argparse

import build
from build import once

WIDTHS = (0, 16, 24, 32, 40, 48, 56)


def helper(path):
    # Generate a distinct helper for the inner PV call only. The final PV
    # and QK calls still use the original helper. Lane-private slots have
    # a stride of 256 between elements and one between adjacent threads.
    s = (path / "hopper/utils.h").read_text()
    a = s.index("template <bool zero_init=false, int wg_wait=0, bool SwapAB=false, int M_slice=-1,")
    s = s[a:s.index("\n}\n", a) + 3]
    s = once(s, "template <bool zero_init=", "template <int Saved, bool zero_init=")
    s = once(s, "void gemm(", "void gemm_staged(")
    s = once(s, "Tensor2& tCrC) {", """Tensor2& tCrC, volatile float* slot) {
    static_assert(!zero_init && wg_wait == 0 && !SwapAB && M_slice == -1);
    static_assert(CUTE_STATIC_V(size(tCrC)) == 64 && Saved <= 64);""")
    # Give the register remainder its own compile-time array, with no
    # dynamic indexing through the CUTE fragment or shared-store branch.
    a = s.index("    auto tCrC_original = ")
    b = s.index("#endif", a)
    s = s[:a] + """    static_assert(Use_Two_Level && Saved >= 0 && Saved < 64);
    float backup[64 - Saved];
    #pragma unroll
    for (int i = 0; i < Saved; ++i) slot[i * 256] = tCrC(i);
    #pragma unroll
    for (int i = Saved; i < 64; ++i) backup[i - Saved] = tCrC(i);
    cute::clear(tCrC);
""" + s[b:]
    a = s.index("    if constexpr (Use_Two_Level)")
    b = s.index("#endif", a)
    return s[:a] + """    #pragma unroll
    for (int i = 0; i < Saved; ++i) tCrC(i) = slot[i * 256] + tCrC(i);
    #pragma unroll
    for (int i = Saved; i < 64; ++i) tCrC(i) = backup[i - Saved] + tCrC(i);
""" + s[b:]


def sources(path, widths):
    files = build.sources(path)
    launch = once(files["launch.cu"], "int interval, int force)", "int interval, int force, int saved)")
    a = launch.index("    if (kind == -1)")
    b = launch.index("\n}\n}\nPYBIND11", a)
    dispatch = "\n".join(f"        case {n}: run(std::integral_constant<int, {100+n}>{{}}); break;" for n in widths)
    files["launch.cu"] = launch[:a] + """    if (kind != 1 || interval != 1)
        throw std::invalid_argument("per-block interrupt pass required");
    CHECK_CUDA(cudaMemsetAsync(stop.work + fa3stop::DONE, 0,
                              (fa3stop::WORDS - fa3stop::DONE) * sizeof(int), st));
    switch (saved) {
""" + dispatch + """
        default: throw std::invalid_argument("unsupported stage");
    }
    CHECK_CUDA(cudaMemsetAsync(p.tile_count_semaphore, 0, sizeof(int), st));""" + launch[b:]
    files[build.LAUNCH] = once(files[build.LAUNCH], "    kernel_params.stop = stop;", """    static_assert(AttnKernel::SharedStorageSize <= 227 * 1024);
    kernel_params.stop = stop;""")
    k = files[build.KERNEL]
    k = once(k, "static constexpr int fixed_mask = Policy == 1 ? 0 : Policy == 4 ? 3 : -1;", """static constexpr int fixed_mask = 0;
        static constexpr int Saved = Policy - 100;""")
    k = once(k, "        int token;", """        alignas(16) float backup[Saved > 0 ? 256 * Saved : 1];
        int token;""")
    files[build.KERNEL] = once(k, "Policy == 1 ? INT_MAX : params.stop.mask + 1", "INT_MAX")
    if max(widths) >= 0:
        main = files[build.MAIN]
        main = once(main, "using namespace cute;", "using namespace cute;\n\n" + helper(path))
        launch_point = "flash::gemm</*zero_init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, "
        args = "cute::conditional_return<MmaPV_is_RS>(tOrP, tOsP), tOrV(_, _, _, smem_pipe_read_v.index()), tOrO"
        main = once(main, launch_point + args + ");", """flash::gemm_staged<SharedStorage::Saved, false, 0>(
                    tiled_mma_pv, """ + args + """,
                    shared_storage.backup + (SharedStorage::Saved > 0 ? thread_idx : 0));""")
        # On both PV calls the FP32 add reads the WGMMA result immediately.
        # Wait here, before the add, to avoid assembler-inserted serialization.
        final = launch_point + args.replace("_read_v.index", "_read.index") + ");"
        files[build.MAIN] = once(main, final, final.replace("=*/-1", "=*/0"))
    return files


def flags(widths):
    return build.FLAGS + (["-Xptxas=--register-usage-level=3"] if widths == (-1,) else [])


def compile_set(widths):
    path = build.tree()
    return build.module(path, sources(path, widths), flags(widths), verbose=__name__ == "__main__")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", action="store_true")
    args = parser.parse_args()
    print(compile_set((-1,) if args.compiler else WIDTHS)[1])


class Variant:
    """Plug in a specialized first pass, keeping the verified persistent resume."""
    def __init__(self, base, custom, saved):
        self.base = base
        self.custom = custom
        self.saved = saved
        self.words = base.words

    def launch(self, ptr, stream, q, k, pages, kind, interval, force):
        args = (ptr, stream, q, k, pages, kind, interval, force)
        if kind == 1:
            self.custom.launch(*args, self.saved)
        else:
            self.base.launch(*args)
