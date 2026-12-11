"""Ops backed by the CUDA kernels in csrc/.

make_ops(names) returns a table with the same functions as ops_torch. The ops
it names call the compiled kernels and the rest keep the reference version,
so the model runs end to end at every step of the bring-up.
"""
from __future__ import annotations

import glob
import os
from types import SimpleNamespace

import torch

from . import ops_torch

OPS = ("embedding", "rmsnorm", "linear", "rope", "kv_write", "attention", "silu_mul", "add", "argmax")

# Ops whose kernel passes its test in tests/test_ops.py. Add an op here once
# its test passes. tests/test_engine.py and engine/generate.py then run it.
DONE = ["embedding", "rmsnorm", "silu_mul", "rope", "kv_write", "add"]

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
    """'none', 'done', 'all', or a comma-separated list such as 'embedding,rmsnorm'."""
    if spec == "none":
        return []
    if spec == "done":
        return list(DONE)
    if spec == "all":
        return list(OPS)
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [n for n in names if n not in OPS]
    if unknown:
        raise ValueError(f"unknown ops {unknown}, choose from {OPS}")
    return names


def make_ops(names) -> SimpleNamespace:
    """Op table where the ops in `names` run on our kernels and the rest on ops_torch."""
    table = {name: getattr(ops_torch, name) for name in OPS}
    if names:
        module = ext()
        for name in names:
            if not hasattr(module, name):
                raise RuntimeError(f"op {name!r} has no kernel yet; declare it in csrc/ops.h and bind it "
                                   "in csrc/bindings.cpp")
            table[name] = getattr(module, name)
    ops = SimpleNamespace(**table)
    ops.on_cuda = tuple(names)
    return ops


if __name__ == "__main__":
    # python -m engine.ops_cuda builds csrc/ and prints the full compiler output.
    module = ext(verbose=True)
    print("built", module.__file__)
    print("ops with a kernel:", ", ".join(n for n in OPS if hasattr(module, n)))
    print("ops in DONE:", ", ".join(DONE))
