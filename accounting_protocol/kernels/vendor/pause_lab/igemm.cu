// Interruptible FP8 GEMM for the pause lab: vLLM's two prefill configurations of its CUTLASS 3 kernel
// (cutlass_3x_gemm_sm90_fp8 with ScaledEpilogue: FP8 A [M, K] with one scale per row, FP8 B [N, K] (K-major) with one
// scale per tensor, BF16 D [M, N]):
//   config 0: 128x128x128 tile, 2x1x1 cluster, KernelTmaWarpSpecializedPingpongFP8FastAccum   (qkv, gate_up)
//   config 1: 256x128x128 tile, 2x1x1 cluster, KernelTmaWarpSpecializedCooperativeFP8FastAccum (o, down)
// each as CUTLASS's own kernel (plain) and as a patched copy that can stop at a tile boundary (pause_lab/igemm.py
// writes the copies from the installed CUTLASS headers; the changes are marked PAUSE there).
//
// Interruptible launch modes (PauseArgs.mode): 1 interruptible from the first tile; 2 interruptible from each CTA's
// saved progress; 3 from the saved progress, never stopping. On a pause request (the flag word nonzero) each cluster
// stops before its next tile: tiles already started finish, later ones are not started, and each CTA saves the
// iteration it stopped at. The usual sequence in a stream is: launch (mode 1), gate, launch (mode 3).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_load_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_compute_tma_warpspecialized.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"

#include "pause_latch.cuh"
#include "pause_pingpong.hpp"
#include "pause_cooperative.hpp"

using namespace cute;

namespace {

using ElementAB = cutlass::float_e4m3_t;
using ElementD = cutlass::bfloat16_t;
using ElementAcc = float;

// vLLM's ScaledEpilogue: D = bf16(scale_a[row] * (scale_b * acc)), with CUTLASS's own broadcast nodes
template <class TileShape>
struct Epi {
  using Accum = cutlass::epilogue::fusion::Sm90AccFetch;
  using ScaleA = cutlass::epilogue::fusion::Sm90ColBroadcast<0, TileShape, float, float, Stride<Int<1>, Int<0>, Int<0>>>;
  using ScaleB = cutlass::epilogue::fusion::Sm90ScalarBroadcast<float, Stride<Int<0>, Int<0>, Int<0>>>;
  using Compute0 = cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, float, float,
                                                          cutlass::FloatRoundStyle::round_to_nearest>;
  using EVT0 = cutlass::epilogue::fusion::Sm90EVT<Compute0, ScaleB, Accum>;
  using Compute1 = cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, ElementD, float,
                                                          cutlass::FloatRoundStyle::round_to_nearest>;
  using EVT = cutlass::epilogue::fusion::Sm90EVT<Compute1, ScaleA, EVT0>;
};

// (leading dimension, unit, batch stride) of a packed matrix, as cutlass::make_cute_packed_stride
template <class S>
S packed(int64_t ld, int64_t batch) {
  S s{};
  cute::get<0>(s) = ld;
  cute::get<2>(s) = batch;
  return s;
}

template <class TileShape, class ClusterShape, class KernelSchedule, class EpilogueSchedule, bool Interruptible>
struct Gemm {
  using EVT = typename Epi<TileShape>::EVT;
  static constexpr int AlignAB = 16, AlignCD = 8;
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAcc, float, ElementD, cutlass::layout::RowMajor,
      AlignCD, ElementD, cutlass::layout::RowMajor, AlignCD, EpilogueSchedule, EVT>::CollectiveOp;
  static constexpr size_t CEStorage = sizeof(typename CollectiveEpilogue::SharedStorage);
  using Stages = cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(CEStorage)>;
  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, ElementAB, cutlass::layout::RowMajor, AlignAB, ElementAB,
      cutlass::layout::ColumnMajor, AlignAB, ElementAcc, TileShape, ClusterShape, Stages,
      KernelSchedule>::CollectiveOp;
  using Problem = Shape<int, int, int, int>;
  static constexpr bool Pingpong =
      cute::is_base_of_v<cutlass::gemm::KernelTmaWarpSpecializedPingpong, KernelSchedule>;
  using Plain = cutlass::gemm::kernel::GemmUniversal<Problem, CollectiveMainloop, CollectiveEpilogue,
                                                     cutlass::gemm::PersistentScheduler>;
  using Patched = cute::conditional_t<
      Pingpong,
      cutlass::gemm::kernel::PausePingpong<Problem, CollectiveMainloop, CollectiveEpilogue,
                                           cutlass::gemm::PersistentScheduler>,
      cutlass::gemm::kernel::PauseCooperative<Problem, CollectiveMainloop, CollectiveEpilogue,
                                              cutlass::gemm::PersistentScheduler>>;
  using Kernel = cute::conditional_t<Interruptible, Patched, Plain>;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

  static void run(torch::Tensor& out, torch::Tensor const& a, torch::Tensor const& b, torch::Tensor const& sa,
                  torch::Tensor const& sb, pause_lab::PauseArgs pause) {
    int M = a.size(0), K = a.size(1), N = b.size(1);
    using StrideA = typename Kernel::StrideA;
    using StrideB = typename Kernel::StrideB;
    using StrideD = typename Kernel::StrideD;
    StrideA sA = packed<StrideA>(K, int64_t(M) * K);     // A [M, K], K contiguous
    StrideB sB = packed<StrideB>(K, int64_t(N) * K);     // B [N, K], K contiguous
    StrideD sD = packed<StrideD>(N, int64_t(M) * N);     // D [M, N], N contiguous
    auto* pa = reinterpret_cast<ElementAB const*>(a.data_ptr());
    auto* pb = reinterpret_cast<ElementAB const*>(b.data_ptr());
    auto* pd = reinterpret_cast<ElementD*>(out.data_ptr());
    typename Kernel::MainloopArguments ml{pa, sA, pb, sB};
    using E = Epi<TileShape>;
    typename E::ScaleA::Arguments a_args{sa.data_ptr<float>(), 0.f, {}};          // one scale per row of A
    typename E::ScaleB::Arguments b_args{{}, {sb.data_ptr<float>()}, {}};         // one scale for B
    typename E::EVT0::Arguments evt0{b_args, {}, {}};
    typename Kernel::EpilogueArguments ep{};
    ep.thread = typename E::EVT::Arguments{a_args, evt0, {}};
    ep.ptr_C = pd;
    ep.dC = sD;
    ep.ptr_D = pd;
    ep.dD = sD;
    typename Kernel::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1}, ml, ep};
    if constexpr (Interruptible) args.pause = pause;
    Device gemm;
    TORCH_CHECK(gemm.can_implement(args) == cutlass::Status::kSuccess, "igemm: cannot implement");
    size_t ws = Device::get_workspace_size(args);
    TORCH_CHECK(ws == 0, "igemm: workspace not supported");
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(gemm.initialize(args, nullptr, stream) == cutlass::Status::kSuccess, "igemm: initialize");
    TORCH_CHECK(gemm.run(stream) == cutlass::Status::kSuccess, "igemm: run");
  }
};

using T128 = Shape<_128, _128, _128>;
using T256 = Shape<_256, _128, _128>;
using C21 = Shape<_2, _1, _1>;
using PP = cutlass::gemm::KernelTmaWarpSpecializedPingpongFP8FastAccum;
using CO = cutlass::gemm::KernelTmaWarpSpecializedCooperativeFP8FastAccum;
using EPP = cutlass::epilogue::TmaWarpSpecialized;
using ECO = cutlass::epilogue::TmaWarpSpecializedCooperative;

}  // namespace

// config: 0 pingpong 128x128, 1 cooperative 256x128; mode 0: CUTLASS's kernel, 1-3: the patched kernel's modes
void igemm(torch::Tensor out, torch::Tensor a, torch::Tensor b, torch::Tensor sa, torch::Tensor sb, int64_t config,
           int64_t mode, int64_t flag_ptr, torch::Tensor progress, int64_t sleep_ns, bool relay) {
  TORCH_CHECK(a.dtype() == torch::kFloat8_e4m3fn && b.dtype() == torch::kFloat8_e4m3fn, "fp8 inputs");
  TORCH_CHECK(out.dtype() == torch::kBFloat16 && out.is_contiguous() && a.is_contiguous(), "layout");
  TORCH_CHECK(b.stride(0) == 1 && b.stride(1) == b.size(0), "b: [K, N] column-major (W.t())");
  TORCH_CHECK(sa.dtype() == torch::kFloat32 && sa.numel() == a.size(0) && sb.numel() == 1, "scales");
  TORCH_CHECK(progress.dtype() == torch::kInt32 && progress.numel() >= 256 && progress.is_cuda(), "progress");
  pause_lab::PauseArgs p;
  p.flag = reinterpret_cast<int const*>(flag_ptr);
  p.progress = progress.data_ptr<int>();
  p.mode = static_cast<int>(mode);
  p.sleep_ns = static_cast<int>(sleep_ns);
  p.relay = relay ? progress.data_ptr<int>() + 255 : nullptr;   // [255]: the relay word (pause_latch.cuh)
  if (config == 0) {
    if (mode == 0) Gemm<T128, C21, PP, EPP, false>::run(out, a, b, sa, sb, p);
    else Gemm<T128, C21, PP, EPP, true>::run(out, a, b, sa, sb, p);
  } else {
    if (mode == 0) Gemm<T256, C21, CO, ECO, false>::run(out, a, b, sa, sb, p);
    else Gemm<T256, C21, CO, ECO, true>::run(out, a, b, sa, sb, p);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("igemm", &igemm); }
