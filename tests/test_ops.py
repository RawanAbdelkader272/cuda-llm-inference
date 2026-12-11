"""Each CUDA op against the reference op in engine/ops_torch.py.

The reference runs in FP32 on the same FP16 inputs. Shapes come from the
target models (SmolLM2-135M has dim 576 and ffn 1536, Llama 3.2 1B has dim
2048 and ffn 8192), plus odd sizes that are not a multiple of a warp, a block
or a vector width, so the edge handling runs too.

An output passes when |out - ref| <= atol + rtol * |ref| for every element.
A kernel that computes in FP32 and rounds once to FP16 is within half an FP16
step of the reference (2^-11, about 5e-4, relative), so rtol = 2e-3 leaves
room for about four steps. Computing in FP16 inside the kernel does not pass.
"""
from __future__ import annotations

import pytest
import torch

from engine import ops_torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

DEV = "cuda"


@pytest.fixture(scope="module")
def ext():
    from engine.ops_cuda import ext as build

    return build()


def gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def assert_close(out, ref, rtol, atol, what):
    assert out.shape == ref.shape, f"{what}: shape {tuple(out.shape)}, expected {tuple(ref.shape)}"
    out, ref = out.float(), ref.float()
    err = (out - ref).abs()
    bad = ~(err <= atol + rtol * ref.abs())  # NaN counts as bad
    if bad.any():
        idx = tuple(int(i) for i in bad.nonzero()[0])
        raise AssertionError(
            f"{what}: {int(bad.sum())} of {bad.numel()} values out of tolerance. First at {idx}, "
            f"got {out[idx].item():.6g}, expected {ref[idx].item():.6g}. Largest error {err.max().item():.3g}.")


# ---------------------------------------------------------------- embedding

@pytest.mark.parametrize("vocab,dim,T", [
    (49152, 576, 1), (49152, 576, 37), (128256, 2048, 1), (128256, 2048, 300), (1000, 13, 5),
])
def test_embedding(ext, vocab, dim, T):
    g = gen(vocab + dim + T)
    table = torch.randn(vocab, dim, device=DEV, generator=g).half()
    ids = torch.randint(0, vocab, (T,), device=DEV, generator=g)
    ids[0] = vocab - 1  # the last row of the table
    if T > 1:
        ids[1] = 0
    out = ext.embedding(ids, table)
    assert torch.equal(out, table[ids]), "embedding must copy the rows exactly"


# ---------------------------------------------------------------- rmsnorm

ROWS = [(1, 576), (1, 2048), (7, 2048), (128, 2048), (1, 8192), (3, 1000), (2, 4097), (4, 1)]


@pytest.mark.parametrize("scale", [1.0, 1e-3])
@pytest.mark.parametrize("T,dim", ROWS)
def test_rmsnorm(ext, T, dim, scale):
    g = gen(T * 7919 + dim)
    x = scale * torch.randn(T, dim, device=DEV, generator=g)
    if scale == 1.0:
        # Outlier channels like the ones in real LLM activations. Their squares
        # overflow FP16 (max 65504), so the sum of squares must stay in FP32.
        x[:, ::7] *= 300.0
    # With scale 1e-3 the mean of squares is about 1e-6, smaller than eps, so
    # a kernel that drops eps or adds it in the wrong place fails.
    w = 1.0 + 0.1 * torch.randn(dim, device=DEV, generator=g)
    x, w = x.half(), w.half()
    out = ext.rmsnorm(x, w, 1e-5)
    ref = ops_torch.rmsnorm(x.float(), w.float(), 1e-5)
    assert_close(out, ref, rtol=2e-3, atol=1e-5, what=f"rmsnorm T={T} dim={dim} scale={scale}")


def test_rmsnorm_zero_row(ext):
    x = torch.zeros(2, 2048, device=DEV, dtype=torch.half)
    x[1].normal_(generator=gen(5))
    w = torch.ones(2048, device=DEV, dtype=torch.half)
    out = ext.rmsnorm(x, w, 1e-5)
    assert_close(out, ops_torch.rmsnorm(x.float(), w.float(), 1e-5), rtol=2e-3, atol=1e-5,
                 what="rmsnorm with an all-zero row")


# ---------------------------------------------------------------- silu_mul

@pytest.mark.parametrize("T,n", [(1, 1536), (1, 8192), (7, 8192), (64, 8192), (3, 1001), (1, 1)])
def test_silu_mul(ext, T, n):
    g = gen(T * 104729 + n)
    gate = (8.0 * torch.randn(T, n, device=DEV, generator=g)).half()  # reaches both flat ends of the sigmoid
    up = (2.0 * torch.randn(T, n, device=DEV, generator=g)).half()
    out = ext.silu_mul(gate, up)
    ref = ops_torch.silu_mul(gate.float(), up.float())
    assert_close(out, ref, rtol=2e-3, atol=1e-5, what=f"silu_mul T={T} n={n}")


# ---------------------------------------------------------------- rope

def rope_angles(T: int, head_dim: int, start: int, theta: float = 500000.0):
    """cos and sin, float32 [T, head_dim / 2], for positions start .. start+T-1 (Llama 3's theta)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=DEV).float() / head_dim))
    pos = torch.arange(start, start + T, device=DEV, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    return angles.cos(), angles.sin()


@pytest.mark.parametrize("T,H,Hkv,hd,start", [
    (1, 9, 3, 64, 37),         # SmolLM2-135M, one decode step
    (37, 9, 3, 64, 0),         # SmolLM2-135M prefill; position 0 is the identity rotation
    (1, 32, 8, 64, 5000),      # Llama 3.2 1B, one decode step
    (300, 32, 8, 64, 0),       # Llama 3.2 1B prefill
    (1, 32, 8, 64, 131000),    # a position near the end of the 128K context
    (5, 4, 4, 128, 11),        # as many key heads as query heads, head_dim 128
    (3, 5, 1, 34, 2),          # 17 pairs per head, so warps straddle heads
    (2, 1, 1, 2, 9),           # one pair per head
])
def test_rope(ext, T, H, Hkv, hd, start):
    g = gen(T * 31 + H * 7 + hd + start)
    q = (3.0 * torch.randn(T, H, hd, device=DEV, generator=g)).half()
    k = (3.0 * torch.randn(T, Hkv, hd, device=DEV, generator=g)).half()
    cos, sin = rope_angles(T, hd, start)
    q_out, k_out = ext.rope(q, k, cos, sin)
    q_ref, k_ref = ops_torch.rope(q.float(), k.float(), cos, sin)
    what = f"rope T={T} H={H} Hkv={Hkv} hd={hd} start={start}"
    assert_close(q_out, q_ref, rtol=2e-3, atol=1e-5, what=what + " (q)")
    assert_close(k_out, k_ref, rtol=2e-3, atol=1e-5, what=what + " (k)")


def test_rope_leaves_inputs_unchanged(ext):
    g = gen(11)
    q = torch.randn(4, 9, 64, device=DEV, generator=g).half()
    k = torch.randn(4, 3, 64, device=DEV, generator=g).half()
    q0, k0 = q.clone(), k.clone()
    ext.rope(q, k, *rope_angles(4, 64, 100))
    assert torch.equal(q, q0) and torch.equal(k, k0), "rope must return new tensors, not rotate q and k in place"


# ---------------------------------------------------------------- kv_write

@pytest.mark.parametrize("Hkv,S,hd,T,start", [
    (3, 2048, 64, 1, 0),       # the first position
    (3, 2048, 64, 1, 2047),    # the last position
    (8, 2048, 64, 300, 0),     # Llama 3.2 1B prefill
    (8, 2048, 64, 37, 100),
    (2, 50, 13, 5, 45),        # odd head_dim, ends exactly at the end of the cache
    (2, 16, 130, 3, 2),        # head_dim above the 64 threads of a block
    (1, 8, 64, 8, 0),          # fills the whole cache
])
def test_kv_write(ext, Hkv, S, hd, T, start):
    g = gen(Hkv * 13 + S + hd + T + start)
    # Two layers, like the model's cache, and the kernel writes into layer 1.
    # The cache starts with random values, so an untouched slot is not mistaken
    # for a written zero. Comparing both layers whole also catches writes to
    # wrong positions, other heads or the other layer, which memcheck cannot
    # see because they stay inside the allocation.
    k_cache = torch.randn(2, Hkv, S, hd, device=DEV, generator=g).half()
    v_cache = torch.randn(2, Hkv, S, hd, device=DEV, generator=g).half()
    k = torch.randn(T, Hkv, hd, device=DEV, generator=g).half()
    v = torch.randn(T, Hkv, hd, device=DEV, generator=g).half()
    k_ref, v_ref = k_cache.clone(), v_cache.clone()
    ops_torch.kv_write(k_ref[1], v_ref[1], k, v, start)
    out = ext.kv_write(k_cache[1], v_cache[1], k, v, start)
    assert out is None
    assert torch.equal(k_cache, k_ref), f"k_cache differs (Hkv={Hkv} S={S} hd={hd} T={T} start={start})"
    assert torch.equal(v_cache, v_ref), f"v_cache differs (Hkv={Hkv} S={S} hd={hd} T={T} start={start})"


@pytest.mark.parametrize("start", [-1, 61])
def test_kv_write_out_of_range(ext, start):
    k_cache = torch.zeros(2, 64, 64, device=DEV, dtype=torch.half)
    v_cache = torch.zeros_like(k_cache)
    k = torch.ones(4, 2, 64, device=DEV, dtype=torch.half)
    with pytest.raises(RuntimeError, match="do not fit"):
        ext.kv_write(k_cache, v_cache, k, k, start)  # -1 .. 2 and 61 .. 64 are outside 0 .. 63
    assert not k_cache.any(), "nothing may be written when the positions do not fit"


# ---------------------------------------------------------------- add

@pytest.mark.parametrize("values", ["normal", "subnormal", "overflow"])
@pytest.mark.parametrize("T,n", [(1, 576), (1, 2048), (300, 2048), (3, 1001), (1, 1)])
def test_add(ext, T, n, values):
    g = gen(T * 3 + n)
    if values == "normal":
        a = 10.0 * torch.randn(T, n, device=DEV, generator=g)
        b = 10.0 * torch.randn(T, n, device=DEV, generator=g)
    elif values == "subnormal":  # below 6.1e-5, the smallest normal FP16 value
        a = 1e-5 * torch.randn(T, n, device=DEV, generator=g)
        b = 1e-5 * torch.randn(T, n, device=DEV, generator=g)
    else:  # many sums pass 65504 and become inf
        a = 60000.0 * (2 * torch.rand(T, n, device=DEV, generator=g) - 1)
        b = 60000.0 * (2 * torch.rand(T, n, device=DEV, generator=g) - 1)
    a, b = a.half(), b.half()
    out = ext.add(a, b)
    ref = ops_torch.add(a, b)
    assert torch.equal(out, ref), (f"add T={T} n={n} {values}: {int((out != ref).sum())} values differ; "
                                   "an FP16 add rounded once must give exactly PyTorch's bits")
