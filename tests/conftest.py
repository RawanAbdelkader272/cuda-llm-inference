from __future__ import annotations

import pytest
import torch


@pytest.fixture
def tiny_llama(tmp_path):
    """Factory for small random Llama models.

    make(**config) builds a transformers LlamaForCausalLM, gives it random
    weights large enough to make attention non-uniform, saves it as a normal
    checkpoint folder and returns (folder, model). The model stays in FP32 on
    the CPU.
    """
    from transformers import LlamaConfig, LlamaForCausalLM

    def make(seed: int = 0, **overrides):
        kw = dict(vocab_size=384, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
                  num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=2048,
                  rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=False)
        kw.update(overrides)
        torch.manual_seed(seed)
        model = LlamaForCausalLM(LlamaConfig(**kw)).eval()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith("norm.weight"):
                    p.uniform_(0.5, 1.5)
                else:
                    p.normal_(0.0, 0.15)
        folder = tmp_path / f"tiny_{seed}"
        model.save_pretrained(folder)
        return str(folder), model

    return make
