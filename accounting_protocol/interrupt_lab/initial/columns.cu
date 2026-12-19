// Appended to the unpatched launcher from pause_lab/igemm.cu.
// Unlike a packed output, a band of columns uses the full output row pitch.
void columns(torch::Tensor d, torch::Tensor a, torch::Tensor b,
             torch::Tensor sa, torch::Tensor sb, int64_t variant) {
  TORCH_CHECK(d.is_cuda() && a.device() == d.device() && b.device() == d.device() &&
              sa.device() == d.device() && sb.device() == d.device(), "device mismatch");
  TORCH_CHECK(d.dtype() == torch::kBFloat16 && a.dtype() == torch::kFloat8_e4m3fn &&
              b.dtype() == torch::kFloat8_e4m3fn, "expected fp8 inputs and bf16 output");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && d.dim() == 2 && a.size(0) == d.size(0) &&
              b.size(1) == d.size(1) && a.size(1) == b.size(0), "gemm dimensions");
  TORCH_CHECK(a.is_contiguous() && b.stride(0) == 1 && b.stride(1) == b.size(0) &&
              d.stride(0) >= d.size(1) && d.stride(1) == 1, "leading dimensions");
  TORCH_CHECK(sa.dtype() == torch::kFloat32 && sb.dtype() == torch::kFloat32 &&
              sa.is_contiguous() && sa.numel() == a.size(0) && sb.numel() == 1, "scales");
  TORCH_CHECK(d.size(0) % 512 == 0 && d.size(1) % 128 == 0 && a.size(1) % 128 == 0, "alignment");
  using C12 = Shape<_1,_2,_1>;
  switch (variant) {
    case 0: Gemm<T128,C21,PP,EPP>::run(d,a,b,sa,sb); break;
    case 1: Gemm<T256,C21,CO,ECO>::run(d,a,b,sa,sb); break;
    case 2: Gemm<T128,C12,PP,EPP>::run(d,a,b,sa,sb); break;
    default: TORCH_CHECK(false, "unknown schedule");
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("columns", &columns); }
