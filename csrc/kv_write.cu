// Store the keys and values of the current tokens in the KV cache:
//     k_cache[h, start + t, :] = k[t, h, :]
//     v_cache[h, start + t, :] = v[t, h, :]
//
// k and v are [T, Hkv, hd] FP16, the layout the projections produce. The
// caches are [Hkv, S, hd] FP16, one layer's slice of the model's cache. The
// write is a copy that swaps the first two dimensions, so each head's keys
// end up next to each other in the cache, which is the order attention reads
// them in.
//
// Design
// - A 2-D grid. Block (t, h) copies one head's row, hd values, of both k and
//   v: blockIdx.x is the token and blockIdx.y the KV head. The block's
//   coordinates give the token and the head directly, with no division.
// - 64 threads per block, the head size of both target models. Thread d copies
//   element d, then d + 64, and so on, so a larger hd still works.
// - Both the read of k[t, h, :] and the write of k_cache[h, start + t, :] cover
//   hd consecutive values (128 bytes for hd = 64), so every warp access is
//   coalesced. Only the jump from one block's row to the next is far apart in
//   the cache, and that does not matter for coalescing.
// - Each thread copies a k value and a v value in the same iteration, so two
//   loads are in flight before either store waits on them.
// - The offsets are 64-bit. One layer's cache for Llama 3.2 1B at its full
//   128K context is 8 * 131072 * 64 = 67M values, which fits in 32 bits, but
//   larger models have more KV heads and come closer to 2^31. The 64-bit
//   arithmetic costs nothing next to the memory accesses.
// - The host function checks start + T <= S. Past the end of head h's rows
//   come head h + 1's rows, and past the last head comes the next layer's
//   cache, all in the one allocation the model makes. A write there is legal
//   memory, so compute-sanitizer would not report it. The unit test compares
//   the whole cache for the same reason.
//
// Test: python -m pytest tests/test_kernels.py -k kv_write

#include "common.cuh"

constexpr int kKvThreads = 64;

__global__ void kv_write_kernel(const __half* __restrict__ k, const __half* __restrict__ v,
                                __half* __restrict__ k_cache, __half* __restrict__ v_cache,
                                int head_dim, int64_t cache_len, int64_t start) {
    const int64_t t = blockIdx.x;
    const int64_t h = blockIdx.y;
    const int64_t n_kv_heads = gridDim.y;
    const int64_t src = (t * n_kv_heads + h) * head_dim;             // row (t, h) of k and v
    const int64_t dst = (h * cache_len + start + t) * head_dim;      // row (h, start + t) of the caches
    for (int d = threadIdx.x; d < head_dim; d += kKvThreads) {
        k_cache[dst + d] = k[src + d];
        v_cache[dst + d] = v[src + d];
    }
}

void kv_write(const at::Tensor& k_cache, const at::Tensor& v_cache, const at::Tensor& k, const at::Tensor& v,
              int64_t start) {
    CHECK_INPUT(k_cache, at::kHalf);
    CHECK_INPUT(v_cache, at::kHalf);
    CHECK_INPUT(k, at::kHalf);
    CHECK_INPUT(v, at::kHalf);
    TORCH_CHECK(k_cache.dim() == 3, "k_cache must be 3-D [kv_heads, cache_len, head_dim]");
    TORCH_CHECK(v_cache.sizes() == k_cache.sizes(), "v_cache must have the same shape as k_cache");
    TORCH_CHECK(k.dim() == 3, "k must be 3-D [T, kv_heads, head_dim]");
    TORCH_CHECK(v.sizes() == k.sizes(), "v must have the same shape as k");
    TORCH_CHECK(k.size(1) == k_cache.size(0) && k.size(2) == k_cache.size(2),
                "k is [T, ", k.size(1), ", ", k.size(2), "] but the cache is [", k_cache.size(0), ", S, ",
                k_cache.size(2), "]");
    const int64_t T = k.size(0);
    const int64_t cache_len = k_cache.size(1);
    TORCH_CHECK(start >= 0 && start + T <= cache_len, "positions ", start, " .. ", start + T - 1,
                " do not fit in a cache of length ", cache_len);
    TORCH_CHECK(v_cache.device() == k_cache.device() && k.device() == k_cache.device() &&
                v.device() == k_cache.device(), "the caches, k and v must be on the same GPU");
    TORCH_CHECK(k.size(1) <= 65535, "at most 65535 KV heads (the grid's y limit)");
    const c10::cuda::CUDAGuard guard(k.device());

    if (T == 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(k.size(1)));
    kv_write_kernel<<<grid, kKvThreads, 0, current_stream()>>>(
        fp16_in(k), fp16_in(v), fp16_out(k_cache), fp16_out(v_cache),
        static_cast<int>(k.size(2)), cache_len, start);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
