// Attention for one query token: the attention op at T = 1, used in decoding.
//
// q is [1, H, hd], the rotated query of the token at position `start`.
// k_cache and v_cache are [Hkv, S, hd]. Positions 0 .. start hold the keys and
// values of every token so far, this one included, since kv_write ran just
// before. Query head h reads KV head h / (H / Hkv) (grouped-query attention).
// For each query head, with L = start + 1 positions:
//     s_j = (q . k_j) / sqrt(hd)                          for j = 0 .. L-1
//     out = sum_j exp(s_j - m) v_j / sum_j exp(s_j - m)   with m = max_j s_j
// Subtracting the largest score m changes nothing mathematically, but keeps
// every exp() at or below 1, so it cannot overflow.
//
// Design
// - One block of 8 warps per query head. The warps split the positions: warp
//   w takes j = w, w + 8, w + 16, ...
// - For each position the warp reads k_j as one __half2 per lane, so 32 lanes
//   cover 64 values, one 128-byte row for hd = 64 (larger heads take more
//   pairs per lane). Each lane multiplies its two values by its two q values,
//   and warp_sum() adds the 32 partial products, so every lane gets s_j.
// - Online softmax. A warp never stores its scores. It keeps a running max m,
//   a running sum l = sum exp(s_j - m) and a running output
//   acc = sum exp(s_j - m) v_j, each lane holding its own elements of acc.
//   When a new score raises the max from m_old to m_new, l and acc are
//   multiplied by exp(m_old - m_new), which is what they would have been with
//   m_new from the start. So one pass over the cache handles any context
//   length, with no buffer for the scores. FlashAttention is built on the same
//   idea, and step 7 uses it for prefill.
// - At the end the 8 warps combine their (m, l, acc) through shared memory
//   with the same rescaling: warp w's part is weighted by exp(m_w - M), where M
//   is the largest of the warp maxima. A warp that had no position (L < 8)
//   has m_w = -inf, so its weight is exp(-inf) = 0.
// - The scale 1/sqrt(hd) is applied to q once, not to every score.
// - The math is in FP32 and the output is rounded once to FP16.
// - head_dim is a template parameter (64, 128 or 256), so q, acc and the
//   shared-memory arrays have sizes known at compile time and stay in
//   registers.
//
// Known limits, left for Phase 2, where the benchmark can measure them:
// - The H / Hkv query heads of a group each read the same K and V rows (4
//   times over for Llama 3.2 1B). The L2 cache serves part of the repeats.
// - There are only H blocks (32 for Llama 3.2 1B, 9 for SmolLM2), so at long
//   contexts most SMs sit idle. Splitting the positions of each head across
//   several blocks ("split-K" or "flash decoding") fixes that.
// - Each position is a chain of dependent steps for its warp (load,
//   shuffle-sum, exp, rescale), so a warp spends much of its time waiting.
//
// Test: python -m pytest tests/test_ops.py -k decode_attention

#include <cmath>

#include "common.cuh"

constexpr int kAttnWarps = 8;
constexpr int kAttnThreads = kAttnWarps * 32;

template <int HD>
__global__ void decode_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                                        const __half* __restrict__ v_cache, __half* __restrict__ out,
                                        int group, int64_t cache_len, int L, float scale) {
    constexpr int kPairs = HD / 64;  // __half2 values per lane in a row of HD values
    const int h = blockIdx.x;
    const int kv = h / group;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;

    // Rows as __half2, HD / 2 per row.
    const __half2* q2 = reinterpret_cast<const __half2*>(q) + static_cast<int64_t>(h) * (HD / 2);
    const __half2* k2 = reinterpret_cast<const __half2*>(k_cache) + kv * cache_len * (HD / 2);
    const __half2* v2 = reinterpret_cast<const __half2*>(v_cache) + kv * cache_len * (HD / 2);

    float2 qf[kPairs];
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        const float2 t = __half22float2(q2[lane + 32 * p]);
        qf[p] = make_float2(t.x * scale, t.y * scale);
    }

    float m = -INFINITY;  // running max of this warp's scores
    float l = 0.0f;       // running sum of exp(s_j - m)
    float2 acc[kPairs];   // running sum of exp(s_j - m) * v_j, this lane's elements
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        acc[p] = make_float2(0.0f, 0.0f);
    }

    for (int j = warp; j < L; j += kAttnWarps) {
        const __half2* k_row = k2 + static_cast<int64_t>(j) * (HD / 2);
        const __half2* v_row = v2 + static_cast<int64_t>(j) * (HD / 2);
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const float2 kf = __half22float2(k_row[lane + 32 * p]);
            s = fmaf(qf[p].x, kf.x, s);
            s = fmaf(qf[p].y, kf.y, s);
        }
        s = warp_sum(s);

        const float m_new = fmaxf(m, s);
        const float rescale = __expf(m - m_new);  // 0 on the first position, where m = -inf
        const float weight = __expf(s - m_new);
        l = l * rescale + weight;
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const float2 vf = __half22float2(v_row[lane + 32 * p]);
            acc[p].x = fmaf(weight, vf.x, acc[p].x * rescale);
            acc[p].y = fmaf(weight, vf.y, acc[p].y * rescale);
        }
        m = m_new;
    }

    // Combine the warps.
    __shared__ float warp_m[kAttnWarps];
    __shared__ float warp_l[kAttnWarps];
    __shared__ float2 warp_acc[kAttnWarps][HD / 2];
    if (lane == 0) {
        warp_m[warp] = m;
        warp_l[warp] = l;
    }
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        warp_acc[warp][lane + 32 * p] = acc[p];
    }
    __syncthreads();  // every warp's part is written before any thread combines them

    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < kAttnWarps; ++w) {
        M = fmaxf(M, warp_m[w]);
    }
    // Thread i finishes output pair i. Warp 0 always has position 0, so M is finite.
    __half2* out2 = reinterpret_cast<__half2*>(out) + static_cast<int64_t>(h) * (HD / 2);
    for (int i = threadIdx.x; i < HD / 2; i += kAttnThreads) {
        float total = 0.0f;
        float2 o = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
            const float c = __expf(warp_m[w] - M);
            total = fmaf(warp_l[w], c, total);
            o.x = fmaf(warp_acc[w][i].x, c, o.x);
            o.y = fmaf(warp_acc[w][i].y, c, o.y);
        }
        const float inv = 1.0f / total;
        out2[i] = __floats2half2_rn(o.x * inv, o.y * inv);
    }
}

template <int HD>
void launch_decode_attention(const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
                             const at::Tensor& out, int group, int L) {
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(HD)));
    decode_attention_kernel<HD><<<static_cast<int>(q.size(1)), kAttnThreads, 0, current_stream()>>>(
        fp16_in(q), fp16_in(k_cache), fp16_in(v_cache), fp16_out(out), group, k_cache.size(1), L, scale);
}

at::Tensor decode_attention(const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
                            int64_t start) {
    CHECK_INPUT(q, at::kHalf);
    CHECK_INPUT(k_cache, at::kHalf);
    CHECK_INPUT(v_cache, at::kHalf);
    TORCH_CHECK(q.dim() == 3 && q.size(0) == 1, "q must be [1, heads, head_dim]: decode_attention handles one token");
    TORCH_CHECK(k_cache.dim() == 3, "k_cache must be 3-D [kv_heads, cache_len, head_dim]");
    TORCH_CHECK(v_cache.sizes() == k_cache.sizes(), "v_cache must have the same shape as k_cache");
    const int64_t n_heads = q.size(1);
    const int64_t head_dim = q.size(2);
    const int64_t n_kv_heads = k_cache.size(0);
    const int64_t cache_len = k_cache.size(1);
    TORCH_CHECK(k_cache.size(2) == head_dim, "q and the cache must have the same head_dim");
    TORCH_CHECK(n_kv_heads > 0 && n_heads % n_kv_heads == 0, "query heads (", n_heads,
                ") must be a multiple of KV heads (", n_kv_heads, ")");
    TORCH_CHECK(start >= 0 && start < cache_len, "position ", start, " is outside a cache of length ", cache_len);
    TORCH_CHECK(cache_len <= INT32_MAX, "the cache length must fit in 32 bits");
    TORCH_CHECK(k_cache.device() == q.device() && v_cache.device() == q.device(),
                "q and the caches must be on the same GPU");
    TORCH_CHECK(is_aligned(q.const_data_ptr(), 4) && is_aligned(k_cache.const_data_ptr(), 4) &&
                is_aligned(v_cache.const_data_ptr(), 4), "q and the caches must be 4-byte aligned for __half2 loads");
    const c10::cuda::CUDAGuard guard(q.device());

    auto out = at::empty_like(q);
    const int group = static_cast<int>(n_heads / n_kv_heads);
    const int L = static_cast<int>(start + 1);
    switch (head_dim) {
        case 64: launch_decode_attention<64>(q, k_cache, v_cache, out, group, L); break;
        case 128: launch_decode_attention<128>(q, k_cache, v_cache, out, group, L); break;
        case 256: launch_decode_attention<256>(q, k_cache, v_cache, out, group, L); break;
        default: TORCH_CHECK(false, "head_dim must be 64, 128 or 256, got ", head_dim);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
