"""The whole model on the GPU in FP16 with our kernels.

Three instances load the same small random model. The FP32 instance on the
reference ops is the baseline. The FP16 instance on the reference ops shows
how far plain PyTorch in FP16 is from it. The FP16 instance with our kernels
passes when it is no further from the baseline than twice that.

The kernel set is runtime.kernels.VALIDATED by default. TEST_KERNELS takes the same
specs as --kernels in runtime/generate.py, for example TEST_KERNELS=all.
"""
from __future__ import annotations

import os

import pytest
import torch

from runtime import reference
from runtime.model import load_model
from runtime.kernels import make_ops, parse_kernels

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_fp16_model_with_our_kernels(tiny_llama):
    # Shaped like the real models (head_dim 64, grouped-query attention), only smaller.
    folder, _ = tiny_llama(vocab_size=2048, hidden_size=256, intermediate_size=688, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=64, tie_word_embeddings=True)
    kw = dict(device="cuda", max_seq_len=64)
    baseline = load_model(folder, ops=reference, dtype=torch.float32, **kw)
    pytorch = load_model(folder, ops=reference, dtype=torch.float16, **kw)
    kernels = parse_kernels(os.environ.get("TEST_KERNELS", "validated"))
    ours = load_model(folder, ops=make_ops(kernels), dtype=torch.float16, **kw)

    ids = torch.randint(0, 2048, (40,), device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
    err = {"pytorch": 0.0, "ours": 0.0}
    for a, b in [(0, 32)] + [(p, p + 1) for p in range(32, 40)]:  # prefill, then decode steps
        ref = baseline.forward(ids[a:b], a, all_logits=True)
        for name, model in (("pytorch", pytorch), ("ours", ours)):
            out = model.forward(ids[a:b], a, all_logits=True).float()
            assert torch.isfinite(out).all(), f"{name}: non-finite logits at positions {a}..{b - 1}"
            err[name] = max(err[name], (out - ref).abs().max().item())

    print(f"\nlargest logit error vs FP32: PyTorch FP16 {err['pytorch']:.4f}, ours {err['ours']:.4f} "
          f"(our kernels: {', '.join(kernels)})")
    assert err["ours"] <= 2 * err["pytorch"] + 1e-3, err
