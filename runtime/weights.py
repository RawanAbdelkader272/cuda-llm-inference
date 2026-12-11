"""Load a Llama checkpoint (safetensors) as plain tensors."""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import torch
from safetensors import safe_open

from .config import Config

# Files to fetch from the Hub. Weights in other formats are skipped (some
# repos also keep a full copy as original/consolidated.00.pth).
HUB_FILES = [
    "config.json", "generation_config.json", "*.safetensors", "*.safetensors.index.json",
    "tokenizer*", "special_tokens_map.json", "vocab.json", "merges.txt",
]


def resolve(model: str) -> str:
    """Return a local folder for `model`, either a folder path or a Hub repo id to download."""
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(model, allow_patterns=HUB_FILES)


@dataclass
class Layer:
    attn_norm: torch.Tensor  # [dim]
    wq: torch.Tensor         # [n_heads * head_dim, dim]
    wk: torch.Tensor         # [n_kv_heads * head_dim, dim]
    wv: torch.Tensor         # [n_kv_heads * head_dim, dim]
    wo: torch.Tensor         # [dim, n_heads * head_dim]
    mlp_norm: torch.Tensor   # [dim]
    w_gate: torch.Tensor     # [ffn_dim, dim]
    w_up: torch.Tensor       # [ffn_dim, dim]
    w_down: torch.Tensor     # [dim, ffn_dim]


@dataclass
class Weights:
    embed: torch.Tensor      # [vocab, dim]
    layers: list[Layer]
    norm: torch.Tensor       # [dim]
    lm_head: torch.Tensor    # [vocab, dim], the same tensor as embed when tied


def load_weights(folder: str, cfg: Config, dtype: torch.dtype, device) -> Weights:
    """Read every tensor, convert it to `dtype` on `device`, and check its shape."""
    files = sorted(glob.glob(os.path.join(folder, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {folder}")
    raw = {}
    for path in files:
        with safe_open(path, framework="pt") as f:
            for name in f.keys():
                raw[name] = f.get_tensor(name).to(device=device, dtype=dtype)

    def take(name: str, *shape: int) -> torch.Tensor:
        if name not in raw:
            raise KeyError(f"the checkpoint has no tensor {name}")
        t = raw.pop(name)
        if tuple(t.shape) != shape:
            raise ValueError(f"{name} has shape {tuple(t.shape)}, expected {shape}")
        return t.contiguous()

    D, F = cfg.dim, cfg.ffn_dim
    q_dim, kv_dim = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim
    layers = []
    for i in range(cfg.n_layers):
        p = f"model.layers.{i}."
        layers.append(Layer(
            attn_norm=take(p + "input_layernorm.weight", D),
            wq=take(p + "self_attn.q_proj.weight", q_dim, D),
            wk=take(p + "self_attn.k_proj.weight", kv_dim, D),
            wv=take(p + "self_attn.v_proj.weight", kv_dim, D),
            wo=take(p + "self_attn.o_proj.weight", D, q_dim),
            mlp_norm=take(p + "post_attention_layernorm.weight", D),
            w_gate=take(p + "mlp.gate_proj.weight", F, D),
            w_up=take(p + "mlp.up_proj.weight", F, D),
            w_down=take(p + "mlp.down_proj.weight", D, F),
        ))
    embed = take("model.embed_tokens.weight", cfg.vocab_size, D)
    norm = take("model.norm.weight", D)
    if cfg.tie_embeddings:
        raw.pop("lm_head.weight", None)  # some checkpoints store a copy anyway
        lm_head = embed
    else:
        lm_head = take("lm_head.weight", cfg.vocab_size, D)

    leftover = [n for n in raw if not n.endswith("rotary_emb.inv_freq")]
    if leftover:
        raise ValueError(f"unexpected tensors in the checkpoint: {leftover[:5]}")
    return Weights(embed=embed, layers=layers, norm=norm, lm_head=lm_head)
