// Token embedding lookup, out[t, :] = table[ids[t], :].
//
// This is the worked example. Every op in this folder follows the same
// pattern:
//   1. a __global__ kernel that does the work,
//   2. a host function that checks the inputs, allocates the output and
//      launches the kernel on PyTorch's current stream,
//   3. a declaration in ops.h and one line in bindings.cpp.
//
// The kernel is a plain copy. Each block copies one token's row, and the
// block's threads stride across the row, so consecutive threads touch
// consecutive addresses and every warp access is coalesced.

#include "common.cuh"

__global__ void embedding_kernel(const int64_t* __restrict__ ids,
                                 const __half* __restrict__ table,
                                 __half* __restrict__ out,
                                 int64_t vocab, int dim) {
    const int t = blockIdx.x;
    const int64_t id = ids[t];
    CUDA_KERNEL_ASSERT(id >= 0 && id < vocab);
    const __half* src = table + id * dim;
    __half* dst = out + static_cast<int64_t>(t) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = src[i];
    }
}

at::Tensor embedding(const at::Tensor& ids, const at::Tensor& table) {
    CHECK_INPUT(ids, at::kLong);
    CHECK_INPUT(table, at::kHalf);
    TORCH_CHECK(ids.dim() == 1, "ids must be 1-D [T]");
    TORCH_CHECK(table.dim() == 2, "table must be 2-D [vocab, dim]");
    TORCH_CHECK(ids.device() == table.device(), "ids and table must be on the same GPU");
    const c10::cuda::CUDAGuard guard(table.device());

    const int T = static_cast<int>(ids.size(0));
    const int dim = static_cast<int>(table.size(1));
    auto out = at::empty({T, dim}, table.options());
    if (T == 0) {
        return out;
    }
    const int threads = 256;
    embedding_kernel<<<T, threads, 0, current_stream()>>>(
        ids.const_data_ptr<int64_t>(), fp16_in(table), fp16_out(out), table.size(0), dim);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
