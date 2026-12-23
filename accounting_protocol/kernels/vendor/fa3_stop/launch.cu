// Narrow, private binding for the single prefill shape family in bench.py.
// The builder stages the three headers in scratch, leaving vLLM intact.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include "cuda_check.h"
#include "stop.cuh"
#include "flash_fwd_launch_template.h"

namespace {
using U = uintptr_t;
void launch(std::array<U, 12> const& a, U stream, int queries, int keys, int pages,
            int kind, int interval, int force) {
    if (queries < 9 || queries > 256 || keys < queries || keys > 40960 ||
        pages < (keys + 15) / 16 || pages > 2568 || kind < -1 || kind > 2 || interval < 1 || interval > 128 ||
        (interval & (interval-1)) || force < 0)
        throw std::invalid_argument("unsupported FA3 microbenchmark");
    for (U v : a) if (!v) throw std::invalid_argument("missing pointer");
    cudaStream_t st = (cudaStream_t)stream;
    Flash_fwd_params p{};
    p.q_ptr = (void*)a[0];
    p.k_ptr = (void*)a[1];
    p.v_ptr = (void*)a[2];
    p.o_ptr = (void*)a[3];
    p.softmax_lse_ptr = (void*)a[4];
    p.q_descale_ptr = p.k_descale_ptr = p.v_descale_ptr = (float*)a[5];
    p.cu_seqlens_q = (int*)a[6];
    p.seqused_k = (int*)a[7];
    p.page_table = (int*)a[8];
    // Exactly one varlen request, prepared, causal, single split, no sorting.
    p.prepare_seqlen_q_ptr = (int*)a[9];
    p.num_nheads_in_l2_ptr = (int*)a[9] + 4;
    p.tile_count_semaphore = (int*)a[9] + 8;
    p.skip_scheduler_metadata_computation = true;
    p.cp_world_size = p.num_splits = p.b = p.b_k = 1;
    p.h = 64;
    p.h_k = 8;
    p.d = p.dv = p.d_rounded = p.dv_rounded = 128;
    p.is_causal = true;
    p.scale_softmax = 1.f / sqrtf(128.f);
    p.page_size = 16;
    p.page_table_batch_stride = (keys + 15) / 16;
    p.num_pages = pages;
    p.seqlen_q = p.total_q = queries;
    // Shape the page table by allocated slots. seqused_k holds the true length.
    p.seqlen_k = p.page_table_batch_stride * p.page_size;
    p.window_size_left = keys - 1;
    p.window_size_right = 0;
    p.q_row_stride = p.o_row_stride = 64 * 128;
    p.q_head_stride = p.o_head_stride = 128;
    p.k_batch_stride = p.v_batch_stride = 8 * 16 * 256;
    p.k_row_stride = p.v_row_stride = 256;
    p.k_head_stride = p.v_head_stride = 16 * 256;
    p.v_dim_stride = 1;
    p.arch = 90;
    p.num_sm = 132;
    fa3stop::Args stop{(int const*)a[10], (int*)a[11], (queries + 15) / 16,
                       interval - 1, force};
    auto run = [&](auto policy) {
        run_flash_fwd<decltype(policy)::value, 90, 128, 128, 1, cutlass::float_e4m3_t,
                      cutlass::bfloat16_t, true, false, false, true, true, false,
                      false, true, false, false, false, 8>(p, st, stop);
    };
    if (kind == -1) {
        run(std::integral_constant<int, -1>{}); // rebuilt varlen scheduler
    } else if (kind == 1) {
        CHECK_CUDA(cudaMemsetAsync(stop.work + fa3stop::DONE, 0,
                                  (fa3stop::WORDS - fa3stop::DONE) * sizeof(int), st));
        if (interval == 1) run(std::integral_constant<int, 1>{});
        else if (interval == 4) run(std::integral_constant<int, 4>{});
        else run(std::integral_constant<int, 8>{}); // runtime interval
    } else if (kind == 2) {
        run(std::integral_constant<int, -2>{}); // replay stopped blocks in the original order
    } else {
        run(std::integral_constant<int, 0>{}); // static control
    }
    if (kind != 0)
        CHECK_CUDA(cudaMemsetAsync(p.tile_count_semaphore, 0, sizeof(int), st));
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch", &launch);
    m.attr("words") = int(fa3stop::WORDS);
}
