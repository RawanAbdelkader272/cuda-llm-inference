// Matrix-vector product for one token, y = x @ w.T: the linear op at T = 1.
//
// x is [1, K] and w is [N, K], the nn.Linear layout with one output's weights
// per row. y is [1, N]. All FP16, with the sums kept in FP32.
//
// Why this kernel matters: in decoding, every linear layer is a GEMV, and
// together they read every weight of the model once per generated token. Each
// weight (2 bytes) is used for one multiply-add, so the GPU spends its time
// waiting for memory, not computing. The speed limit is the memory bandwidth:
// Llama 3.2 1B has about 2.5 GB of weights, and a T4's memory delivers at most
// 320 GB/s, so no implementation can go past about 130 tokens/s on it. The
// benchmark (runtime/bench.py) reports this kernel's GB/s next to that limit.
//
// Design
// - One warp per output row, 4 warps (4 rows) per block. The warp's 32 lanes
//   split the row's K weights and add up their partial sums with shuffles at
//   the end. Rows are independent, so there is no shared memory and no
//   __syncthreads().
// - 16-byte loads. In the vector path each lane reads 8 weights at once as a
//   uint4, so one load instruction of the warp covers 256 consecutive weights
//   (512 bytes). Fewer, wider loads keep more bytes in flight per instruction,
//   which is what a bandwidth-bound kernel needs. For K = 2048 each lane does
//   8 of these loads per row.
// - #pragma unroll 4 copies the loop body 4 times, so the loads of 4
//   iterations are separate instructions that do not depend on each other.
//   The compiler can then issue all of them before the multiply-adds that use
//   them, and a lane waits for memory once per 4 loads instead of once per
//   load. The PTX shows the 4 copies, each with two ld.global.nc.v4 loads;
//   the final order is up to ptxas, so check it in the SASS (cuobjdump -sass).
// - x is small (4 KB for K = 2048) and every warp reads all of it, so after
//   the first warps it comes from the L1 and L2 caches, not DRAM.
// - The vector path needs K to be a multiple of 8 and x and w to start on a
//   16-byte boundary; then every row starts on one too, since a row is 2K
//   bytes. Otherwise the scalar path reads one value per lane per step. All
//   target models have K = 576, 1536, 2048 or 8192, so they use the vector
//   path; the tests cover both.
// - A block whose last rows fall past N lets those warps return at once. The
//   whole warp shares one row, so the 32 lanes leave together, which the
//   shuffles need, and there is no __syncthreads() for them to miss.
//
// Test: python -m pytest tests/test_kernels.py -k gemv

#include "common.cuh"

constexpr int kGemvWarps = 4;  // output rows per block
constexpr int kGemvThreads = kGemvWarps * 32;

// sum + the dot product of 8 FP16 weights and 8 FP16 inputs, packed in uint4s.
__device__ __forceinline__ float dot8(uint4 w8, uint4 x8, float sum) {
    const __half2* w2 = reinterpret_cast<const __half2*>(&w8);
    const __half2* x2 = reinterpret_cast<const __half2*>(&x8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __half22float2(w2[i]);
        const float2 xf = __half22float2(x2[i]);
        sum = fmaf(wf.x, xf.x, sum);
        sum = fmaf(wf.y, xf.y, sum);
    }
    return sum;
}

template <bool kVector>
__global__ void gemv_kernel(const __half* __restrict__ x, const __half* __restrict__ w,
                            __half* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * kGemvWarps + threadIdx.x / 32;
    if (row >= N) {
        return;
    }
    const __half* w_row = w + static_cast<int64_t>(row) * K;

    float sum = 0.0f;
    if constexpr (kVector) {
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        const int n8 = K / 8;
#pragma unroll 4
        for (int i = lane; i < n8; i += 32) {
            sum = dot8(w8[i], x8[i], sum);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            sum = fmaf(__half2float(w_row[k]), __half2float(x[k]), sum);
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        y[row] = __float2half(sum);
    }
}

at::Tensor gemv(const at::Tensor& x, const at::Tensor& w) {
    CHECK_INPUT(x, at::kHalf);
    CHECK_INPUT(w, at::kHalf);
    TORCH_CHECK(x.dim() == 2 && x.size(0) == 1, "x must be [1, K]: gemv handles one token");
    TORCH_CHECK(w.dim() == 2 && w.size(1) == x.size(1), "w must be [N, K] with K = ", x.size(1));
    TORCH_CHECK(x.device() == w.device(), "x and w must be on the same GPU");
    const c10::cuda::CUDAGuard guard(x.device());

    const int64_t N = w.size(0);
    const int64_t K = w.size(1);
    TORCH_CHECK(N <= INT32_MAX && K <= INT32_MAX, "N and K must fit in 32 bits");
    auto y = at::empty({1, N}, x.options());
    if (N == 0) {
        return y;
    }
    const int blocks = static_cast<int>((N + kGemvWarps - 1) / kGemvWarps);
    const bool vector = K % 8 == 0 && is_aligned(x.const_data_ptr(), 16) && is_aligned(w.const_data_ptr(), 16);
    if (vector) {
        gemv_kernel<true><<<blocks, kGemvThreads, 0, current_stream()>>>(
            fp16_in(x), fp16_in(w), fp16_out(y), static_cast<int>(N), static_cast<int>(K));
    } else {
        gemv_kernel<false><<<blocks, kGemvThreads, 0, current_stream()>>>(
            fp16_in(x), fp16_in(w), fp16_out(y), static_cast<int>(N), static_cast<int>(K));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
