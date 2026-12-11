"""The whole model on the GPU in FP16 with our kernels.

Three engines load the same small random model. The FP32 engine on the
reference ops is the golden result. The FP16 engine on the reference ops
shows how far plain PyTorch in FP16 is from it. The FP16 engine with our
kernels passes when it is no further from the golden result than twice that.

The kernel set is ops_cuda.VALIDATED by default. ENGINE_KERNELS takes the same
specs as --ops in engine/generate.py, for example ENGINE_KERNELS=all.
"""
from __future__ import annotations

import os

import pytest
import torch

from engine import ops_torch
from engine.model import load_model
from engine.ops_cuda import make_ops, parse_ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_fp16_engine_with_our_kernels(tiny_llama):
    # Shaped like the real models (head_dim 64, grouped-query attention), only smaller.
    folder, _ = tiny_llama(vocab_size=2048, hidden_size=256, intermediate_size=688, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=64, tie_word_embeddings=True)
    kw = dict(device="cuda", max_seq_len=64)
    golden = load_model(folder, ops=ops_torch, dtype=torch.float32, **kw)
    pytorch = load_model(folder, ops=ops_torch, dtype=torch.float16, **kw)
    kernels = parse_ops(os.environ.get("ENGINE_KERNELS", "validated"))
    ours = load_model(folder, ops=make_ops(kernels), dtype=torch.float16, **kw)

    ids = torch.randint(0, 2048, (40,), device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
    err = {"pytorch": 0.0, "ours": 0.0}
    for a, b in [(0, 32)] + [(p, p + 1) for p in range(32, 40)]:  # prefill, then decode steps
        ref = golden.forward(ids[a:b], a, all_logits=True)
        for name, engine in (("pytorch", pytorch), ("ours", ours)):
            out = engine.forward(ids[a:b], a, all_logits=True).float()
            assert torch.isfinite(out).all(), f"{name}: non-finite logits at positions {a}..{b - 1}"
            err[name] = max(err[name], (out - ref).abs().max().item())

    print(f"\nlargest logit error vs FP32: PyTorch FP16 {err['pytorch']:.4f}, ours {err['ours']:.4f} "
          f"(our kernels: {', '.join(kernels)})")
    assert err["ours"] <= 2 * err["pytorch"] + 1e-3, err
