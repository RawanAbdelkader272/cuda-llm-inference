"""The model on the reference ops (runtime/reference.py) against transformers' Llama.

These run on the CPU in FP32 and need no GPU. Small random models cover the
options of the target checkpoints: grouped-query attention, tied embeddings,
Llama 3 RoPE scaling, and a head size that differs from dim / n_heads.
"""
from __future__ import annotations

import pytest
import torch

from runtime import reference
from runtime.config import Config, rope_inv_freq
from runtime.generate import generate, hf_greedy
from runtime.model import load_model

LLAMA3_ROPE = {"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
               "original_max_position_embeddings": 8192}

VARIANTS = {
    # Llama 3.2 style. With head_dim 8 and theta 5e5, the frequencies fall in
    # all three bands of the Llama 3 scaling (kept, blended, divided).
    "gqa_tied_llama3": dict(num_attention_heads=8, num_key_value_heads=2, tie_word_embeddings=True,
                            rope_theta=500000.0, rope_scaling=LLAMA3_ROPE, max_position_embeddings=131072),
    "mha_untied": dict(num_attention_heads=4, num_key_value_heads=4),
    # One key/value head, and n_heads * head_dim (128) larger than dim (64).
    "mqa_wide_heads": dict(num_attention_heads=4, num_key_value_heads=1, head_dim=32),
}


@pytest.fixture(params=sorted(VARIANTS))
def pair(request, tiny_llama):
    folder, hf = tiny_llama(**VARIANTS[request.param])
    model = load_model(folder, ops=reference, dtype=torch.float32, device="cpu", max_seq_len=64)
    return model, hf


def token_ids(model, n, seed=1):
    return torch.randint(0, model.cfg.vocab_size, (n,), generator=torch.Generator().manual_seed(seed))


def test_rope_frequencies_match_hf(pair):
    model, hf = pair
    assert torch.equal(rope_inv_freq(model.cfg), hf.model.rotary_emb.inv_freq)


def test_prefill_matches_hf(pair):
    model, hf = pair
    ids = token_ids(model, 24)
    ours = model.forward(ids, 0, all_logits=True)
    with torch.no_grad():
        ref = hf(ids[None]).logits[0]
    torch.testing.assert_close(ours, ref, rtol=1e-4, atol=1e-4)


def test_cached_steps_match_hf(pair):
    """Prefill 10 tokens, then a chunk of 5, then one token at a time.

    Every step reads the earlier positions from the KV cache and must give the
    same logits as one full forward pass over the whole sequence.
    """
    model, hf = pair
    ids = token_ids(model, 24)
    with torch.no_grad():
        ref = hf(ids[None]).logits[0]
    steps = [(0, 10), (10, 15)] + [(p, p + 1) for p in range(15, 24)]
    for a, b in steps:
        out = model.forward(ids[a:b], a, all_logits=True)
        torch.testing.assert_close(out, ref[a:b], rtol=1e-4, atol=1e-4, msg=lambda m: f"positions {a}..{b - 1}: {m}")


def test_greedy_matches_hf(pair):
    model, hf = pair
    prompt = token_ids(model, 6, seed=2).tolist()
    ours, _, _ = generate(model, prompt, 12)
    theirs, _ = hf_greedy(hf, prompt, 12)
    assert ours == theirs


# config.json of Llama 3.2 1B as published on the Hub (the fields we read).
LLAMA32_1B = {
    "model_type": "llama", "hidden_size": 2048, "intermediate_size": 8192, "num_hidden_layers": 16,
    "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 64, "vocab_size": 128256,
    "rms_norm_eps": 1e-05, "rope_theta": 500000.0, "rope_scaling": LLAMA3_ROPE, "tie_word_embeddings": True,
    "attention_bias": False, "mlp_bias": False, "hidden_act": "silu", "max_position_embeddings": 131072,
}


def test_config_reads_old_and_new_rope_format():
    old = dict(LLAMA32_1B)
    new = {k: v for k, v in old.items() if k not in ("rope_theta", "rope_scaling")}
    new["rope_parameters"] = {**LLAMA3_ROPE, "rope_theta": 500000.0}  # transformers 5 layout
    cfg = Config.from_hf(old)
    assert Config.from_hf(new) == cfg
    assert (cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim) == (2048, 32, 8, 64)
    assert cfg.rope_scaling["factor"] == 32.0 and cfg.tie_embeddings


@pytest.mark.parametrize("change", [
    {"model_type": "qwen2"},
    {"attention_bias": True},
    {"hidden_act": "gelu"},
    {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
])
def test_unsupported_options_raise(change):
    with pytest.raises(NotImplementedError):
        Config.from_hf({**LLAMA32_1B, **change})
