// Host functions of the CUDA ops. Each one checks its inputs, launches its
// kernel on PyTorch's current stream and returns the result. The signatures
// match the functions with the same names in engine/ops_torch.py.
#pragma once

#include <ATen/ATen.h>

at::Tensor embedding(const at::Tensor& ids, const at::Tensor& table);
at::Tensor rmsnorm(const at::Tensor& x, const at::Tensor& weight, double eps);
at::Tensor silu_mul(const at::Tensor& gate, const at::Tensor& up);
