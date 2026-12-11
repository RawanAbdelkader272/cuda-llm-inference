// Residual add, out = a + b, for two FP16 tensors of the same shape.
//
// Design
// - The same grid-stride loop as silu_mul, over the flat array of n values.
// - __hadd adds in FP16 and rounds once to the nearest FP16 value. That gives
//   the same bits as PyTorch, which adds in FP32 and rounds the sum to FP16:
//   FP32 has 24 bits of precision, at least 2 * 11 + 2 for FP16's 11, and
//   with that much room rounding twice gives the same result as rounding once.
//   So the test checks for equal bits, not a tolerance.
// - FP16 arithmetic is fine here because this is a single operation on two
//   values. rmsnorm needed FP32 because it adds up thousands of squares.
// - Two values are read and one is written for each addition, so the speed
//   depends on memory alone. In decoding, a + b is 4 KB per add for Llama 3.2
//   1B, and the kernel launch costs more than the work. Phase 2 removes this
//   kernel by doing the add in the epilogue of the GEMV that produces b.
//
// Test: python -m pytest tests/test_ops.py -k add

#include <algorithm>

#include "common.cuh"

constexpr int kAddThreads = 256;
constexpr int64_t kAddMaxBlocks = 4096;

__global__ void add_kernel(const __half* __restrict__ a, const __half* __restrict__ b,
                           __half* __restrict__ out, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = __hadd(a[i], b[i]);
    }
}

at::Tensor add(const at::Tensor& a, const at::Tensor& b) {
    CHECK_INPUT(a, at::kHalf);
    CHECK_INPUT(b, at::kHalf);
    TORCH_CHECK(a.sizes() == b.sizes(), "a and b must have the same shape");
    TORCH_CHECK(a.device() == b.device(), "a and b must be on the same GPU");
    const c10::cuda::CUDAGuard guard(a.device());

    const int64_t n = a.numel();
    auto out = at::empty_like(a);
    if (n == 0) {
        return out;
    }
    const int blocks = static_cast<int>(std::min((n + kAddThreads - 1) / kAddThreads, kAddMaxBlocks));
    add_kernel<<<blocks, kAddThreads, 0, current_stream()>>>(fp16_in(a), fp16_in(b), fp16_out(out), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
