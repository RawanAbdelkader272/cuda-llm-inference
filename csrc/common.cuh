// Helpers shared by the kernels in this folder.
#pragma once

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>

// Input check used by every op. A failed check raises a Python RuntimeError.
#define CHECK_INPUT(t, dtype)                                                     \
    do {                                                                          \
        TORCH_CHECK((t).is_cuda(), #t " must be on the GPU");                     \
        TORCH_CHECK((t).scalar_type() == (dtype), #t " must be ", (dtype),        \
                    ", got ", (t).scalar_type());                                 \
        TORCH_CHECK((t).is_contiguous(), #t " must be contiguous");               \
    } while (0)

// FP16 data pointers as CUDA's __half. PyTorch stores FP16 as at::Half, which
// has the same 16 bits.
inline const __half* fp16_in(const at::Tensor& t) {
    return reinterpret_cast<const __half*>(t.const_data_ptr<at::Half>());
}
inline __half* fp16_out(const at::Tensor& t) {
    return reinterpret_cast<__half*>(t.mutable_data_ptr<at::Half>());
}

// The stream PyTorch is using, so our kernels run in order with its ops.
inline cudaStream_t current_stream() {
    return c10::cuda::getCurrentCUDAStream();
}

// True when p is a multiple of `bytes`. Vector loads (4 bytes for __half2, 16
// bytes for uint4) need their address aligned to their size; a misaligned one
// stops the kernel with cudaErrorMisalignedAddress. PyTorch allocations start
// on a 256-byte boundary, but a view such as x[:, 1:] does not.
inline bool is_aligned(const void* p, int bytes) {
    return reinterpret_cast<uintptr_t>(p) % bytes == 0;
}

// Sum of v over the 32 lanes of a warp; every lane gets the result. Each step
// adds the value of the lane whose index differs in one bit (offsets 16, 8, 4,
// 2, 1). All 32 lanes must call it.
__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}
