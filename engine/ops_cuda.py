"""Ops backed by the CUDA kernels in csrc/.

make_ops(names) returns a table with the same functions as ops_torch. The
kernels it names are used and every other op runs on the reference
implementation, so the model runs end to end with any subset of kernels.

Most ops have one kernel. linear and attention have two each, picked by the
number of tokens T in the call: decoding passes one token (T = 1), which is a
matrix-vector product (GEMV) and attention for a single query, while prefill
passes the whole prompt (T > 1), which is a matrix-matrix product (GEMM) and
attention with a causal mask.
"""
from __future__ import annotations

import glob
import os
from types import SimpleNamespace

import torch

from . import ops_torch

# Every kernel name, in the order of the forward pass.
KERNELS = ("embedding", "rmsnorm", "gemv", "gemm", "rope", "kv_write", "decode_attention", "prefill_attention",
           "silu_mul", "add", "argmax")

# Kernels that have passed their unit tests and the compute-sanitizer checks on
# a GPU. They are the default set for tests/test_engine.py, engine/generate.py
# and engine/bench.py.
VALIDATED = ["embedding", "rmsnorm", "silu_mul", "rope", "kv_write", "add"]

CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "csrc")

_ext = None


def ext(verbose: bool = False):
    """Compile csrc/ on first use and return the extension module.

    Needs nvcc and ninja. The build is cached, and ninja recompiles only the
    files that changed since the last build.
    """
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load

        if "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"  # build for this GPU only
        sources = sorted(glob.glob(os.path.join(CSRC, "*.cu"))) + [os.path.join(CSRC, "bindings.cpp")]
        _ext = load(
            name="llm_engine_ext",
            sources=sources,
            extra_include_paths=[CSRC],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-lineinfo"],  # -lineinfo lets Nsight Compute show source lines
            verbose=verbose,
        )
    return _ext


def parse_ops(spec: str) -> list[str]:
    """Kernel names from a spec.

    'none' (the reference ops only), 'validated' (the VALIDATED list), 'all'
    (every kernel the compiled extension provides), or a comma-separated list
    such as 'embedding,rmsnorm'.
    """
    if spec == "none":
        return []
    if spec == "validated":
        return list(VALIDATED)
    if spec == "all":
        module = ext()
        return [name for name in KERNELS if hasattr(module, name)]
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [n for n in names if n not in KERNELS]
    if unknown:
        raise ValueError(f"unknown kernels {unknown}, choose from {KERNELS}")
    return names


def make_ops(names) -> SimpleNamespace:
    """Op table that uses the kernels in `names` and the reference ops for everything else."""
    names = list(names)
    unknown = [n for n in names if n not in KERNELS]
    if unknown:
        raise ValueError(f"unknown kernels {unknown}, choose from {KERNELS}")
    module = ext() if names else None

    def pick(kernel: str, reference):
        if kernel not in names:
            return reference
        if not hasattr(module, kernel):
            raise RuntimeError(f"{kernel!r} has no kernel yet; declare it in csrc/ops.h and bind it "
                               "in csrc/bindings.cpp")
        return getattr(module, kernel)

    table = {op: pick(op, getattr(ops_torch, op))
             for op in ("embedding", "rmsnorm", "rope", "kv_write", "silu_mul", "add", "argmax")}

    gemv, gemm = pick("gemv", ops_torch.linear), pick("gemm", ops_torch.linear)
    table["linear"] = lambda x, w: gemv(x, w) if x.shape[0] == 1 else gemm(x, w)

    decode, prefill = pick("decode_attention", ops_torch.attention), pick("prefill_attention", ops_torch.attention)
    table["attention"] = lambda q, k_cache, v_cache, start: (
        decode(q, k_cache, v_cache, start) if q.shape[0] == 1 else prefill(q, k_cache, v_cache, start))

    ops = SimpleNamespace(**table)
    ops.on_cuda = tuple(names)
    return ops


if __name__ == "__main__":
    # python -m engine.ops_cuda builds csrc/ and prints the full compiler output.
    module = ext(verbose=True)
    print("built", module.__file__)
    print("kernels built:", ", ".join(n for n in KERNELS if hasattr(module, n)))
    print("kernels in VALIDATED:", ", ".join(VALIDATED))
