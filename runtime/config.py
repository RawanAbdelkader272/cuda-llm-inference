"""Model shape and options, read from a Hugging Face config.json.

The supported architecture is Llama (model_type "llama"), which covers Llama
3.x, SmolLM2, TinyLlama and similar checkpoints. Options it does not implement
raise NotImplementedError instead of being ignored.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Config:
    vocab_size: int
    dim: int                   # hidden size
    ffn_dim: int               # inner size of the MLP
    n_layers: int
    n_heads: int               # query heads
    n_kv_heads: int            # key/value heads, fewer than n_heads with grouped-query attention
    head_dim: int
    norm_eps: float
    rope_theta: float
    rope_scaling: dict | None  # None, or the Llama 3 scaling parameters
    tie_embeddings: bool       # the output layer reuses the embedding table

    @classmethod
    def from_hf(cls, d: dict) -> Config:
        if d.get("model_type") != "llama":
            raise NotImplementedError(
                f"only Llama-architecture models are supported, not model_type={d.get('model_type')!r}")
        if d.get("attention_bias") or d.get("mlp_bias"):
            raise NotImplementedError("bias terms in the attention or MLP layers are not supported")
        if d.get("hidden_act", "silu") != "silu":
            raise NotImplementedError(f"activation {d['hidden_act']!r} is not supported, only silu")

        # Checkpoints on the Hub give rope_theta and rope_scaling. transformers 5
        # writes both into a single rope_parameters dict instead.
        rope = dict(d.get("rope_scaling") or {})
        rope.update(d.get("rope_parameters") or {})
        theta = float(rope.pop("rope_theta", d.get("rope_theta", 10000.0)))
        if rope.get("partial_rotary_factor", 1.0) != 1.0:
            raise NotImplementedError("partial rotary embeddings are not supported")
        kind = rope.get("rope_type", rope.get("type", "default"))
        if kind == "default":
            scaling = None
        elif kind == "llama3":
            keys = ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings")
            scaling = {k: float(rope[k]) for k in keys}
        else:
            raise NotImplementedError(f"RoPE type {kind!r} is not supported, only default and llama3")

        n_heads = d["num_attention_heads"]
        n_kv_heads = d.get("num_key_value_heads") or n_heads
        if n_heads % n_kv_heads:
            raise ValueError(f"{n_heads} query heads do not split evenly over {n_kv_heads} key/value heads")
        return cls(
            vocab_size=d["vocab_size"],
            dim=d["hidden_size"],
            ffn_dim=d["intermediate_size"],
            n_layers=d["num_hidden_layers"],
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=d.get("head_dim") or d["hidden_size"] // n_heads,
            norm_eps=float(d.get("rms_norm_eps", 1e-6)),
            rope_theta=theta,
            rope_scaling=scaling,
            tie_embeddings=bool(d.get("tie_word_embeddings", False)),
        )

    @classmethod
    def load(cls, folder: str) -> Config:
        with open(os.path.join(folder, "config.json")) as f:
            return cls.from_hf(json.load(f))


def rope_inv_freq(cfg: Config) -> torch.Tensor:
    """Rotation frequency of each pair of dimensions, float32 [head_dim // 2].

    Computed with the same float32 steps as transformers, so the result is
    bit-identical to its inv_freq buffer (tests/test_reference.py checks this).
    """
    dim = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
    s = cfg.rope_scaling
    if s is None:
        return inv_freq
    # Llama 3 scaling keeps the high frequencies, divides the low frequencies
    # by `factor`, and blends the two in between.
    factor, low, high = s["factor"], s["low_freq_factor"], s["high_freq_factor"]
    old_len = s["original_max_position_embeddings"]
    low_freq_wavelen = old_len / low
    high_freq_wavelen = old_len / high
    wavelen = 2 * math.pi / inv_freq
    scaled = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
    smooth = (old_len / wavelen - low) / (high - low)
    smoothed = (1 - smooth) * scaled / factor + smooth * scaled
    is_medium = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    return torch.where(is_medium, smoothed, scaled)


def rope_tables(cfg: Config, n_positions: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of the rotation angles, float32 [n_positions, head_dim // 2]."""
    inv_freq = rope_inv_freq(cfg).to(device)
    pos = torch.arange(n_positions, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    return angles.cos(), angles.sin()
