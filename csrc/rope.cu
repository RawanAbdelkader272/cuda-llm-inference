// Rotary position embedding (RoPE) on the queries and keys of T tokens.
//
// q is [T, H, hd] and k is [T, Hkv, hd], both FP16. cos and sin are FP32
// [T, hd/2], already taken at the T positions. Hugging Face checkpoints pair
// element i of each head with element i + hd/2 (not 2i with 2i+1), and both
// elements of a pair turn by the same angle:
//     out[i]        = x[i] * cos[i] - x[i + hd/2] * sin[i]
//     out[i + hd/2] = x[i + hd/2] * cos[i] + x[i] * sin[i]
// The op returns new tensors and leaves q and k unchanged, like the
// reference in runtime/reference.py.
//
// Design
// - One block per token. The block's threads stride over every pair of every
//   head of that token, query heads first, then key heads. With hd = 64 a
//   Llama 3.2 1B token has (32 + 8) * 32 = 1280 pairs, so 256 threads do 5
//   iterations each.
// - Thread j handles pair i = j % (hd/2) of head j / (hd/2). The 32 threads
//   of a warp take 32 consecutive i, so the reads of x[i] form one coalesced
//   64-byte access and the reads of x[i + hd/2] form another.
// - The heads of one token sit next to each other in memory (q[t, h, :] starts
//   at (t * H + h) * hd), so the same flat loop walks across head boundaries
//   with no gaps.
// - The query and key tensors are handled in the same launch. A warp whose 32
//   pairs straddle the last query head and the first key head takes both
//   branches of the if, one after the other. That costs one extra pass in one
//   warp per token, which does not matter here.
// - cos[i] and sin[i] are read once per head, so H + Hkv times per token.
//   After the first read they come from the L1 cache. Staging them in shared
//   memory is not needed.
// - The math is in FP32 with the FP32 angles, rounded once to FP16 at the end.
//   transformers rounds cos and sin to FP16 first and rounds each product, so
//   this kernel is a little more accurate than PyTorch's own FP16 path.
//
// Test: python -m pytest tests/test_kernels.py -k rope

#include <tuple>

#include "common.cuh"

constexpr int kRopeThreads = 256;

// Rotates pair (i, i + half) of one head. src and dst point at the start of
// the head.
__device__ __forceinline__ void rotate_pair(const __half* __restrict__ src, __half* __restrict__ dst,
                                            int i, int half, float c, float s) {
    const float x1 = __half2float(src[i]);
    const float x2 = __half2float(src[i + half]);
    dst[i] = __float2half(x1 * c - x2 * s);
    dst[i + half] = __float2half(x2 * c + x1 * s);
}

__global__ void rope_kernel(const __half* __restrict__ q, const __half* __restrict__ k,
                            const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
                            __half* __restrict__ q_out, __half* __restrict__ k_out,
                            int n_heads, int n_kv_heads, int head_dim) {
    const int64_t t = blockIdx.x;
    const int half = head_dim / 2;
    const int pairs = (n_heads + n_kv_heads) * half;  // pairs in this token, query and key heads together

    for (int j = threadIdx.x; j < pairs; j += kRopeThreads) {
        const int head = j / half;     // 0 .. H-1 are query heads, H .. H+Hkv-1 are key heads
        const int i = j - head * half;  // the pair inside the head, same as j % half
        const float c = cos_tab[t * half + i];
        const float s = sin_tab[t * half + i];
        if (head < n_heads) {
            const int64_t off = (t * n_heads + head) * head_dim;
            rotate_pair(q + off, q_out + off, i, half, c, s);
        } else {
            const int64_t off = (t * n_kv_heads + (head - n_heads)) * head_dim;
            rotate_pair(k + off, k_out + off, i, half, c, s);
        }
    }
}

std::tuple<at::Tensor, at::Tensor> rope(const at::Tensor& q, const at::Tensor& k,
                                        const at::Tensor& cos, const at::Tensor& sin) {
    CHECK_INPUT(q, at::kHalf);
    CHECK_INPUT(k, at::kHalf);
    CHECK_INPUT(cos, at::kFloat);
    CHECK_INPUT(sin, at::kFloat);
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3, "q and k must be 3-D [T, heads, head_dim]");
    TORCH_CHECK(k.size(0) == q.size(0) && k.size(2) == q.size(2), "q and k must have the same T and head_dim");
    const int64_t head_dim = q.size(2);
    TORCH_CHECK(head_dim % 2 == 0, "head_dim must be even, got ", head_dim);
    TORCH_CHECK(cos.dim() == 2 && cos.size(0) == q.size(0) && cos.size(1) == head_dim / 2,
                "cos must be [T, head_dim / 2]");
    TORCH_CHECK(sin.sizes() == cos.sizes(), "sin must have the same shape as cos");
    TORCH_CHECK(k.device() == q.device() && cos.device() == q.device() && sin.device() == q.device(),
                "q, k, cos and sin must be on the same GPU");
    const c10::cuda::CUDAGuard guard(q.device());

    const int T = static_cast<int>(q.size(0));
    auto q_out = at::empty_like(q);
    auto k_out = at::empty_like(k);
    if (T == 0) {
        return {q_out, k_out};
    }
    rope_kernel<<<T, kRopeThreads, 0, current_stream()>>>(
        fp16_in(q), fp16_in(k), cos.const_data_ptr<float>(), sin.const_data_ptr<float>(),
        fp16_out(q_out), fp16_out(k_out),
        static_cast<int>(q.size(1)), static_cast<int>(k.size(1)), static_cast<int>(head_dim));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_out, k_out};
}
