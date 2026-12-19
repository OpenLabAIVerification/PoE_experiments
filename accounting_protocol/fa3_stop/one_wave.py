"""One-wave FA3 controls and pipelined stop requests on PV-first FA3."""
import argparse

import build
from build import once
import schedule

MODES = ("single", "early", "combined", "stagger")


def single(kernel):
    # Every active CTA has exactly one assignment in the initial wave.
    # Retain FA3's first assignment and L2 head grouping. Its next
    # assignment always lies beyond the active range, even on resume.
    key = "            for (auto work_tile_info = "
    for _ in range(2):
        a = kernel.index(key)
        b = kernel.index(";", a)
        end = kernel.index(") {", b) + 3
        kernel = (kernel[:a] + "            auto work_tile_info = " + kernel[a+len(key):b] +
                  ";\n            if (work_tile_info.is_valid(params.scheduler)) {" + kernel[end:])
    mid = kernel.index("                auto scheduler_prefetch = ")
    end = kernel.index("                // pipeline_vt", mid)
    kernel = kernel[:mid] + "                auto scheduler_prefetch = []() {};\n" + kernel[end:]
    mid = kernel.index("                // Do this here before the epilogue")
    end = kernel.index("                if (Policy > 0 && fa3stop::read_token", mid)
    return kernel[:mid] + kernel[end:]


def early(src):
    # Prologue grants the first extra step. Further decisions use the
    # same monotone token as the initial implementation. The one polling
    # lane starts its device read before issuing this step's K/V and
    # publishes the NEXT decision before transposing the previous V.
    # The original transpose barrier synchronizes all 128 producers.
    start = src.index("        int n_block_prev = n_block;")
    index = src.index("        #pragma unroll (!Transpose_V", start)
    end = src.index("            PipelineState smem_pipe_write_v =", index)
    return once(src[:index] + """        if constexpr (SharedStorage::interruptible) {
            static_assert(SharedStorage::fixed_mask == 0 && Transpose_V && PagedKVNonTMA);
            if (!threadIdx.x && n_block >= n_block_min) {
                bool const deny = fa3stop::gpu_load(stop.work + fa3stop::RELAY) || stop.force == 1;
                fa3stop::publish(shared_storage.token, deny ? ~(n_block + 1) : n_block);
            }
            __syncwarp();
        }
        #pragma unroll 1
        for (; n_block >= n_block_min; --n_block) {
            bool deny = false;
            if constexpr (SharedStorage::interruptible) {
                if (!fa3stop::key_granted(shared_storage.token, n_block)) break;
                if (!threadIdx.x && n_block > n_block_min)
                    deny = fa3stop::gpu_load(stop.work + fa3stop::RELAY);
            }
""" + src[end:], "            n_block_prev = n_block;\n            if constexpr (Transpose_V)", """            if constexpr (SharedStorage::interruptible) {
                if (!threadIdx.x && n_block > n_block_min) {
                    int const next = smem_pipe_write.count() + 1;
                    deny |= (stop.force > 0 && next >= stop.force);
                    fa3stop::publish(shared_storage.token, deny ? ~n_block : n_block - 1);
                }
            }
            n_block_prev = n_block;
            if constexpr (Transpose_V)""")


def sources(path, mode):
    if mode not in MODES:
        raise ValueError(mode)
    files = schedule.sources(path, "pv_first" if mode == "stagger" else "both")
    launch = once(files["launch.cu"], '        throw std::invalid_argument("unsupported timing pass");',
                  '        throw std::invalid_argument("unsupported wave pass");')
    launch = once(launch, "    if (kind == -1) {", """    if (kind == 2) {
        run(std::integral_constant<int, -2>{});
    } else if (kind == -1) {""")
    if mode != "early":
        files[build.KERNEL] = single(files[build.KERNEL])
        launch = once(launch, """    if (kind != 0)
        CHECK_CUDA(cudaMemsetAsync(p.tile_count_semaphore, 0, sizeof(int), st));
""", "")
    if mode != "single":
        files[build.MAIN] = early(files[build.MAIN])
    files["launch.cu"] = launch
    return files


def compile_one(mode):
    path = build.tree()
    return build.module(path, sources(path, mode), verbose=__name__ == "__main__")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    print(compile_one(parser.parse_args().mode)[1])
