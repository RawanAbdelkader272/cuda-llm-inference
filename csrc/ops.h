// Host functions of the CUDA ops. Each one checks its inputs, launches its
// kernel on PyTorch's current stream and returns the result. The signatures
// match the functions with the same names in runtime/reference.py; gemv and
// decode_attention match linear and attention for one token (T = 1).
#pragma once

#include <ATen/ATen.h>

#include <tuple>

at::Tensor embedding(const at::Tensor& ids, const at::Tensor& table);
at::Tensor rmsnorm(const at::Tensor& x, const at::Tensor& weight, double eps);
at::Tensor silu_mul(const at::Tensor& gate, const at::Tensor& up);
std::tuple<at::Tensor, at::Tensor> rope(const at::Tensor& q, const at::Tensor& k,
                                        const at::Tensor& cos, const at::Tensor& sin);
void kv_write(const at::Tensor& k_cache, const at::Tensor& v_cache, const at::Tensor& k, const at::Tensor& v,
              int64_t start);
at::Tensor add(const at::Tensor& a, const at::Tensor& b);
at::Tensor gemv(const at::Tensor& x, const at::Tensor& w);
at::Tensor decode_attention(const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
                            int64_t start);
at::Tensor argmax(const at::Tensor& logits);
