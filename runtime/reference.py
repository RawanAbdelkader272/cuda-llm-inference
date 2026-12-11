"""PyTorch reference implementation of every op.

Each function is one op of the Llama forward pass in plain PyTorch. The math
and the rounding steps follow transformers' Llama code, so this backend
matches Hugging Face (tests/test_reference.py checks it). Each CUDA kernel in
csrc/ has the same signature as its function here and is tested against it.

Shapes use T for the tokens in this forward pass, D for the model dim, H and
Hkv for the query and key/value heads, hd for the head dim and S for the cache
length.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def embedding(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """ids [T] int64, table [V, D] -> [T, D]."""
    return table[ids]


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """x [T, D], weight [D] -> [T, D]. The mean of squares is taken in FP32."""
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    return weight * (xf * torch.rsqrt(var + eps)).to(x.dtype)


def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [T, K], w [N, K] (the nn.Linear layout) -> x @ w.T, [T, N]."""
    return F.linear(x, w)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Rotary position embedding.

    q [T, H, hd] and k [T, Hkv, hd]; cos and sin are float32 [T, hd/2] for the
    T positions. Hugging Face checkpoints pair element i with element i + hd/2
    (not 2i with 2i+1):
        out[i]        = x[i] * cos[i] - x[i + hd/2] * sin[i]
        out[i + hd/2] = x[i + hd/2] * cos[i] + x[i] * sin[i]
    Returns the rotated (q, k).
    """
    c = torch.cat((cos, cos), dim=-1).to(q.dtype)[:, None, :]
    s = torch.cat((sin, sin), dim=-1).to(q.dtype)[:, None, :]
    return q * c + _rotate_half(q) * s, k * c + _rotate_half(k) * s


def kv_write(k_cache: torch.Tensor, v_cache: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
             start: int) -> None:
    """Store the keys and values of the current tokens.

    Caches are [Hkv, S, hd]. k and v are [T, Hkv, hd] and go to positions
    start .. start+T-1.
    """
    T = k.shape[0]
    k_cache[:, start:start + T] = k.transpose(0, 1)
    v_cache[:, start:start + T] = v.transpose(0, 1)


def attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, start: int) -> torch.Tensor:
    """Causal attention over the KV cache, returns [T, H, hd].

    q [T, H, hd] holds the queries at positions start .. start+T-1, and query t
    sees cache positions 0 .. start+t. Query head h reads key/value head
    h // (H / Hkv) (grouped-query attention).
    """
    T, H, hd = q.shape
    group = H // k_cache.shape[0]
    S = start + T
    k = k_cache[:, :S].repeat_interleave(group, dim=0)                       # [H, S, hd]
    v = v_cache[:, :S].repeat_interleave(group, dim=0)
    scores = torch.matmul(q.transpose(0, 1), k.transpose(1, 2)) * hd ** -0.5  # [H, T, S]
    pos = torch.arange(S, device=q.device)
    future = pos[None, :] > start + torch.arange(T, device=q.device)[:, None]
    scores = scores.masked_fill(future, float("-inf"))
    p = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(p, v).transpose(0, 1).contiguous()


def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """SwiGLU activation silu(gate) * up, both [T, F]."""
    return F.silu(gate) * up


def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Residual add."""
    return a + b


def argmax(logits: torch.Tensor) -> torch.Tensor:
    """logits [T, V] -> [T] int64. On ties it returns the first index, like torch.argmax."""
    return logits.argmax(dim=-1)
