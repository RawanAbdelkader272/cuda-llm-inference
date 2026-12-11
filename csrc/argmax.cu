// Index of the largest logit in each row: the argmax op, which picks the next
// token in greedy decoding.
//
// logits is [T, V] FP16 and the result is [T] int64. Like torch.argmax, ties
// go to the smallest index and NaN counts as larger than any number (so a row
// with a NaN returns the first NaN). The model never produces NaN, but
// matching torch exactly keeps the comparison with the reference simple.
//
// Design
// - One block of 1024 threads per row. Thread k scans k, k + 1024, ... and
//   keeps its best (value, index). It scans in increasing index order and
//   replaces its best only with a strictly better value, so it keeps its first
//   maximum.
// - The block then reduces the 1024 pairs the way rmsnorm reduces its sums:
//   shuffles inside each warp, one pair per warp through shared memory, then
//   warp 0. The only change is the comparison, better(): a larger value wins,
//   NaN beats every number, and equal values keep the smaller index. better()
//   orders all (value, index) pairs completely, since no two pairs share an
//   index, so the order in which the tree compares them cannot change the
//   result. It equals a left-to-right scan of the row.
// - A thread that has no element (V < 1024) keeps (-inf, INT32_MAX). It loses
//   to every element, even to -inf at a real index, because ties go to the
//   smaller index.
// - The index is int32 inside the kernel (V is at most 2^31 - 1) and int64 in
//   the output, the dtype torch.argmax returns.
// - For Llama 3.2 1B a row is 128256 values (256 KB), read by one block on one
//   SM. The benchmark shows whether that matters next to the 2.5 GB of
//   weights each token reads.
//
// Test: python -m pytest tests/test_kernels.py -k argmax

#include <cmath>
#include <cstdint>

#include "common.cuh"

constexpr int kArgmaxThreads = 1024;
constexpr int kArgmaxWarps = kArgmaxThreads / 32;

// True when (v, i) should replace (best_v, best_i).
__device__ __forceinline__ bool better(float v, int i, float best_v, int best_i) {
    if (isnan(v)) {
        return !isnan(best_v) || i < best_i;
    }
    if (isnan(best_v)) {
        return false;
    }
    return v > best_v || (v == best_v && i < best_i);
}

// After the call every lane of the warp holds the warp's best pair.
__device__ __forceinline__ void warp_argmax(float& v, int& i) {
    for (int offset = 16; offset > 0; offset /= 2) {
        const float other_v = __shfl_xor_sync(0xffffffff, v, offset);
        const int other_i = __shfl_xor_sync(0xffffffff, i, offset);
        if (better(other_v, other_i, v, i)) {
            v = other_v;
            i = other_i;
        }
    }
}

__global__ void argmax_kernel(const __half* __restrict__ logits, int64_t* __restrict__ out, int V) {
    const __half* row = logits + static_cast<int64_t>(blockIdx.x) * V;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;

    float best_v = -INFINITY;
    int best_i = INT32_MAX;
    for (int i = threadIdx.x; i < V; i += kArgmaxThreads) {
        const float v = __half2float(row[i]);
        if (better(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    warp_argmax(best_v, best_i);

    __shared__ float warp_v[kArgmaxWarps];
    __shared__ int warp_i[kArgmaxWarps];
    if (lane == 0) {
        warp_v[warp] = best_v;
        warp_i[warp] = best_i;
    }
    __syncthreads();  // every warp's best is written before warp 0 reads them
    if (warp == 0) {
        best_v = lane < kArgmaxWarps ? warp_v[lane] : -INFINITY;
        best_i = lane < kArgmaxWarps ? warp_i[lane] : INT32_MAX;
        warp_argmax(best_v, best_i);
        if (lane == 0) {
            out[blockIdx.x] = best_i;
        }
    }
}

at::Tensor argmax(const at::Tensor& logits) {
    CHECK_INPUT(logits, at::kHalf);
    TORCH_CHECK(logits.dim() == 2, "logits must be 2-D [T, vocab]");
    const int64_t T = logits.size(0);
    const int64_t V = logits.size(1);
    TORCH_CHECK(V > 0 && V <= INT32_MAX, "the vocabulary size must be between 1 and 2^31 - 1, got ", V);
    const c10::cuda::CUDAGuard guard(logits.device());

    auto out = at::empty({T}, logits.options().dtype(at::kLong));
    if (T == 0) {
        return out;
    }
    argmax_kernel<<<static_cast<int>(T), kArgmaxThreads, 0, current_stream()>>>(
        fp16_in(logits), out.mutable_data_ptr<int64_t>(), static_cast<int>(V));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
