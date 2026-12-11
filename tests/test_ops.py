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
