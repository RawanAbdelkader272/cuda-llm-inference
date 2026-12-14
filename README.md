# Bandwidth-Aware CUDA Kernels for LLM Decoding

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RawanAbdelkader272/cuda-llm-inference/blob/main/colab.ipynb)

At batch size 1, generating a token reads every weight of the model once and uses it for a single multiply-add, so memory bandwidth limits decoding speed rather than compute. This project implements every op of the Llama decode step as a custom CUDA kernel designed around that limit, with coalesced and vectorized loads, single-pass attention over the KV cache, and fused ops that avoid intermediate reads and writes. Each kernel has a PyTorch reference op and its own unit tests.

The runtime loads Llama-architecture checkpoints in safetensors format (Llama 3.2, SmolLM2, TinyLlama) and runs the forward pass in FP16, with FP32 accumulation inside the kernels. The forward pass covers RMSNorm, grouped-query attention (GQA) with rotary position embeddings (RoPE, including Llama 3 frequency scaling), a SwiGLU MLP and a preallocated KV cache. The kernels are built as a PyTorch C++/CUDA extension. The model calls its ops through a table that is assembled at load time, so any subset of kernels can replace the PyTorch reference ops. A single-token decode step runs entirely on the custom kernels; prefill runs its projections and attention on PyTorch (cuBLAS).

## Kernels

| Kernel | Op | Implementation |
|---|---|---|
| `embedding` | Token embedding | One block per token; coalesced row copy. |
| `rmsnorm` | RMSNorm | One block per row; FP32 sum of squares reduced with `__shfl_xor_sync` within each warp, then across warps through shared memory. |
| `gemv` | Linear, one token | One warp per output row; 128-bit vectorized loads (`uint4`, 8 FP16 values) in a loop unrolled 4×; FP32 accumulation with a warp-shuffle reduction; scalar path for unaligned pointers or K not divisible by 8. |
| `rope` | Rotary embedding | Query and key heads in one launch; half-split pairing (i, i + d/2); FP32 math with FP32 cos/sin tables. |
| `kv_write` | KV-cache append | 2-D grid over (token, KV head); transposes `[T, H_kv, d]` into the head-major cache layout; positions bounds-checked on the host. |
| `decode_attention` | Attention, one query | One block of 8 warps per query head, with GQA head mapping; `half2` loads; each warp runs an online softmax (running max, sum and output) over its part of the cache, and the warps are merged in shared memory; head_dim 64, 128 or 256 as a template parameter. |
| `silu_mul` | SwiGLU | Fused `silu(gate) * up` with `__expf`; grid-stride loop. |
| `add` | Residual add | `__hadd`; bit-exact with PyTorch's FP16 add. |
| `argmax` | Greedy sampling | One 1024-thread block per row; (value, index) warp-shuffle reduction; ties and NaN handled exactly like `torch.argmax`. |

## Runtime

- `runtime/model.py` runs one forward pass over T tokens at positions `[start, start + T)`. The KV cache is one `[layers, H_kv, max_seq_len, d]` buffer per tensor (K and V). It is head-major, so attention reads each head's keys contiguously. The RoPE cos/sin tables are precomputed in FP32 for every position.
- `runtime/kernels.py` compiles `csrc/` with `torch.utils.cpp_extension` for the local GPU and builds the op table. linear and attention dispatch on T: a decode step (T = 1) goes to `gemv` and `decode_attention`.
- Each host wrapper checks shapes, dtypes, devices and, where vector loads need it, alignment, then launches on PyTorch's current CUDA stream.
- `runtime/generate.py` keeps the sampled token ids on the GPU, so the decode loop never waits on a device-to-host copy.

## Testing

- `tests/test_kernels.py` tests each kernel against its PyTorch reference op, computed in FP32 or FP64 from the same FP16 inputs. Shapes come from Llama 3.2 1B and SmolLM2, plus sizes that are not multiples of the warp, block or vector width. Inputs include outlier activations, attention scores that overflow a softmax without max subtraction, unaligned pointers, ties, NaN, and NaN-filled KV-cache slots past the current position. Tolerance is rtol 2e-3; `embedding`, `kv_write`, `add` and `argmax` must match bit for bit.
- `tests/test_reference.py` tests the PyTorch reference model against Hugging Face transformers in FP32, with logits within 1e-4, for prefill, cached decoding and greedy tokens. The test models cover GQA, tied embeddings, Llama 3 RoPE scaling and a head size that differs from dim / n_heads.
- `tests/test_model.py` runs the full FP16 model on the kernels against the FP32 reference through prefill and decode steps. Its logit error must stay within twice PyTorch's own FP16 error.
- `python -m runtime.generate --compare-hf` checks token-for-token parity with Hugging Face greedy decoding. At the first differing token, it reports the logit gap between the two candidates.
- `compute-sanitizer` memcheck runs the kernel tests with `PYTORCH_NO_CUDA_MEMORY_CACHING=1`, so out-of-bounds accesses are not hidden by PyTorch's caching allocator. racecheck covers the kernels that use shared memory.

## Quickstart

Requirements: an NVIDIA GPU with compute capability 7.5 or newer (T4 and up), PyTorch with CUDA, and a CUDA toolkit with the same major version as PyTorch's CUDA build. On Windows, use WSL2.

```bash
git clone https://github.com/RawanAbdelkader272/cuda-llm-inference.git
cd cuda-llm-inference
pip install -r requirements.txt

python -m runtime.kernels      # build the CUDA extension for the local GPU
python -m pytest               # kernel, reference and full-model tests
python -m runtime.generate --model HuggingFaceTB/SmolLM2-135M \
    --prompt "The capital of France is" --max-new 48 --compare-hf
```

`--kernels` takes `validated` (the default), `all`, `none` (PyTorch reference only), or a comma-separated list such as `rmsnorm,gemv`. `TEST_KERNELS` sets the kernels for `tests/test_model.py` the same way.

Benchmarks and sanitizers:

```bash
python -m runtime.bench kernels    # per-kernel latency and DRAM bandwidth next to PyTorch
python -m runtime.bench decode --model HuggingFaceTB/SmolLM2-135M --profile

PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck python -m pytest -q tests/test_kernels.py
compute-sanitizer --tool racecheck python -m pytest -q tests/test_kernels.py -k "rmsnorm or decode_attention or argmax"
```

`colab.ipynb` runs the tests, sanitizers and benchmarks on a Colab T4. Llama 3.2 1B is gated on Hugging Face: accept its license and run `hf auth login` (or set `HF_TOKEN`) before using `--model meta-llama/Llama-3.2-1B`.

## Repository layout

```
csrc/
  common.cuh            input checks, warp reductions, alignment helpers
  ops.h, bindings.cpp   C++ declarations and pybind11 bindings
  *.cu                  one kernel per file
runtime/
  config.py             config.json parsing, RoPE frequencies, Llama 3 scaling
  weights.py            safetensors loading with shape checks
  model.py              forward pass and KV cache over the op table
  reference.py          PyTorch reference ops
  kernels.py            extension build and kernel selection per op
  generate.py           greedy decoding, Hugging Face comparison
  bench.py              kernel and decode benchmarks
tests/
  test_kernels.py       each kernel against its reference op
  test_reference.py     reference model against Hugging Face transformers
  test_model.py         full FP16 model on the kernels
colab.ipynb             tests, sanitizers and benchmarks on a Colab T4
```
