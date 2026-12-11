"""Llama forward pass with a KV cache, written against a table of ops.

The same code runs on both backends. With runtime/reference.py every op is
the PyTorch reference implementation. With an op table from
runtime/kernels.py, the selected ops run on the CUDA kernels in csrc/.
"""
from __future__ import annotations

import torch

from . import reference
from .config import Config, rope_tables
from .weights import Weights, load_weights, resolve


class Llama:
    def __init__(self, cfg: Config, weights: Weights, ops=reference, max_seq_len: int = 2048):
        self.cfg, self.w, self.ops = cfg, weights, ops
        self.max_seq_len = max_seq_len
        device, dtype = weights.embed.device, weights.embed.dtype
        # Keys and values of every past token, [layer, kv head, position, head_dim].
        shape = (cfg.n_layers, cfg.n_kv_heads, max_seq_len, cfg.head_dim)
        self.k_cache = torch.zeros(shape, dtype=dtype, device=device)
        self.v_cache = torch.zeros(shape, dtype=dtype, device=device)
        # Rotation angles for every position, float32 [max_seq_len, head_dim / 2].
        self.cos, self.sin = rope_tables(cfg, max_seq_len, device)

    @property
    def device(self) -> torch.device:
        return self.w.embed.device

    @torch.no_grad()
    def forward(self, ids: torch.Tensor, start_pos: int, all_logits: bool = False) -> torch.Tensor:
        """Run the tokens `ids` [T] at positions start_pos .. start_pos+T-1.

        Positions before start_pos must already be in the KV cache. Returns the
        logits of the last token [1, vocab], or of every token [T, vocab] with
        all_logits=True.
        """
        cfg, w, ops = self.cfg, self.w, self.ops
        T = ids.shape[0]
        if start_pos + T > self.max_seq_len:
            raise ValueError(f"positions up to {start_pos + T} do not fit in max_seq_len={self.max_seq_len}")
        cos = self.cos[start_pos:start_pos + T]
        sin = self.sin[start_pos:start_pos + T]

        x = ops.embedding(ids, w.embed)                                         # [T, dim]
        for i, layer in enumerate(w.layers):
            # Attention block
            h = ops.rmsnorm(x, layer.attn_norm, cfg.norm_eps)
            q = ops.linear(h, layer.wq).view(T, cfg.n_heads, cfg.head_dim)
            k = ops.linear(h, layer.wk).view(T, cfg.n_kv_heads, cfg.head_dim)
            v = ops.linear(h, layer.wv).view(T, cfg.n_kv_heads, cfg.head_dim)
            q, k = ops.rope(q, k, cos, sin)
            ops.kv_write(self.k_cache[i], self.v_cache[i], k, v, start_pos)
            a = ops.attention(q, self.k_cache[i], self.v_cache[i], start_pos)  # [T, n_heads, head_dim]
            x = ops.add(x, ops.linear(a.view(T, -1), layer.wo))
            # MLP block
            h = ops.rmsnorm(x, layer.mlp_norm, cfg.norm_eps)
            gate = ops.linear(h, layer.w_gate)
            up = ops.linear(h, layer.w_up)
            x = ops.add(x, ops.linear(ops.silu_mul(gate, up), layer.w_down))

        if not all_logits:
            x = x[-1:]
        x = ops.rmsnorm(x, w.norm, cfg.norm_eps)
        return ops.linear(x, w.lm_head)                                         # [T or 1, vocab]


def load_model(model: str, ops=reference, dtype: torch.dtype = torch.float16, device="cuda",
               max_seq_len: int = 2048) -> Llama:
    """Load a local folder or a Hub repo id such as HuggingFaceTB/SmolLM2-135M."""
    folder = resolve(model)
    cfg = Config.load(folder)
    weights = load_weights(folder, cfg, dtype, torch.device(device))
    llama = Llama(cfg, weights, ops, max_seq_len)
    llama.folder = folder
    return llama
