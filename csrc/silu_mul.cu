// SwiGLU activation, out = silu(gate) * up, with silu(g) = g / (1 + exp(-g)).
//
// gate, up and out are [T, ffn_dim] FP16. The op is elementwise, so the
// kernel treats them as flat arrays of n = T * ffn_dim values.
//
// Design
// - One thread per element, computed in FP32 and rounded once to FP16.
// - A grid-stride loop. Thread k of the grid handles k, k + G, k + 2G, ...,
//   where G is the number of threads in the grid, so any grid size covers any
//   n. The host caps the grid at 4096 blocks; larger inputs simply take more
//   loop iterations.
// - __expf is the fast hardware exponential. Its error, a few FP32 ulps, is far
//   below the FP16 rounding of the result.
// - The form g / (1 + exp(-g)) is safe at both ends. For very negative g,
//   exp(-g) overflows to inf and the quotient is -0, the correct limit. For
//   very positive g, exp(-g) goes to 0 and the quotient is g.
// - Fusing this op into the epilogue of the gate/up GEMV would keep the gate
//   and up vectors out of DRAM altogether.
//
// Test: python -m pytest tests/test_kernels.py -k silu_mul

#include <algorithm>

#include "common.cuh"

constexpr int kSiluThreads = 256;
constexpr int64_t kSiluMaxBlocks = 4096;

__global__ void silu_mul_kernel(const __half* __restrict__ gate,
                                const __half* __restrict__ up,
                                __half* __restrict__ out,
                                int64_t n) {
    // 64-bit indices, so that n beyond 2^31 cannot wrap around.
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float g = __half2float(gate[i]);
        const float u = __half2float(up[i]);
        out[i] = __float2half(g / (1.0f + __expf(-g)) * u);
    }
}

at::Tensor silu_mul(const at::Tensor& gate, const at::Tensor& up) {
    CHECK_INPUT(gate, at::kHalf);
    CHECK_INPUT(up, at::kHalf);
    TORCH_CHECK(gate.sizes() == up.sizes(), "gate and up must have the same shape");
    TORCH_CHECK(gate.device() == up.device(), "gate and up must be on the same GPU");
    const c10::cuda::CUDAGuard guard(gate.device());

    const int64_t n = gate.numel();
    auto out = at::empty_like(gate);
    if (n == 0) {
        return out;
    }
    const int blocks = static_cast<int>(std::min((n + kSiluThreads - 1) / kSiluThreads, kSiluMaxBlocks));
    silu_mul_kernel<<<blocks, kSiluThreads, 0, current_stream()>>>(fp16_in(gate), fp16_in(up), fp16_out(out), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
