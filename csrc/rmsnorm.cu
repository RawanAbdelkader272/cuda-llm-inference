// RMSNorm over the last dimension:
//     out[t, i] = weight[i] * x[t, i] / sqrt(mean_j(x[t, j]^2) + eps)
//
// x and out are [T, dim] FP16, weight is [dim] FP16.
//
// Design
// - One block of 256 threads per row. Thread k handles elements k, k + 256,
//   k + 512, ..., so in every loop iteration the 32 threads of a warp read 32
//   consecutive values (one coalesced 64-byte access).
// - The sum of squares is kept in FP32. Real LLM activations have outlier
//   channels in the hundreds, and their squares overflow FP16 (largest value
//   65504).
// - norm_block_sum() combines the 256 partial sums. Shuffles first reduce inside
//   each warp, then one value per warp goes through shared memory.
// - The row is read twice, once for the sum of squares and once to scale it.
//   The second read comes from cache, since the row was read moments earlier.
//   Keeping the row in registers between the passes would remove it, at the
//   cost of a maximum row length fixed at compile time.
//
// Test: python -m pytest tests/test_kernels.py -k rmsnorm

#include "common.cuh"

constexpr int kNormThreads = 256;              // threads per block, a multiple of 32
constexpr int kNormWarps = kNormThreads / 32;

// Sum of v over all threads of the block; every thread gets the result.
// Every thread of the block must call it, because it contains __syncthreads().
__device__ float norm_block_sum(float v) {
    __shared__ float warp_sums[kNormWarps];
    __shared__ float total;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;

    // 1. Inside each warp. Each step adds the value held by the lane whose
    //    index differs in one bit (offsets 16, 8, 4, 2, 1). After five steps
    //    every lane holds the sum of all 32 lanes. Shuffles move registers
    //    between lanes directly, with no shared memory and no barrier.
    for (int offset = 16; offset > 0; offset /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    // 2. Lane 0 of each warp publishes its warp's sum.
    if (lane == 0) {
        warp_sums[warp] = v;
    }
    __syncthreads();  // every warp sum is written before warp 0 reads them

    // 3. Warp 0 adds up the per-warp sums the same way.
    if (warp == 0) {
        v = lane < kNormWarps ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset /= 2) {
            v += __shfl_xor_sync(0xffffffff, v, offset);
        }
        if (lane == 0) {
            total = v;
        }
    }
    __syncthreads();  // total is written before any thread reads it
    return total;
}

__global__ void rmsnorm_kernel(const __half* __restrict__ x,
                               const __half* __restrict__ weight,
                               __half* __restrict__ out,
                               int dim, float eps) {
    const int64_t row = blockIdx.x;
    const __half* x_row = x + row * dim;
    __half* out_row = out + row * dim;

    // Pass 1: each thread sums the squares of its elements. When dim is not a
    // multiple of 256, the loop condition keeps the last threads from reading
    // past the row; threads with no element contribute 0.
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += kNormThreads) {
        const float v = __half2float(x_row[i]);
        sum_sq += v * v;
    }
    const float inv_rms = rsqrtf(norm_block_sum(sum_sq) / dim + eps);

    // Pass 2: scale, multiply by the weight, round once to FP16.
    for (int i = threadIdx.x; i < dim; i += kNormThreads) {
        const float v = __half2float(x_row[i]) * inv_rms;
        out_row[i] = __float2half(v * __half2float(weight[i]));
    }
}

at::Tensor rmsnorm(const at::Tensor& x, const at::Tensor& weight, double eps) {
    CHECK_INPUT(x, at::kHalf);
    CHECK_INPUT(weight, at::kHalf);
    TORCH_CHECK(x.dim() == 2, "x must be 2-D [T, dim]");
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(1), "weight must be [dim]");
    TORCH_CHECK(x.device() == weight.device(), "x and weight must be on the same GPU");
    const c10::cuda::CUDAGuard guard(x.device());

    const int rows = static_cast<int>(x.size(0));
    const int dim = static_cast<int>(x.size(1));
    auto out = at::empty_like(x);
    if (rows == 0) {
        return out;
    }
    rmsnorm_kernel<<<rows, kNormThreads, 0, current_stream()>>>(
        fp16_in(x), fp16_in(weight), fp16_out(out), dim, static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
