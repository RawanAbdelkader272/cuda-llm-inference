# LLM inference on hand-written CUDA kernels

An inference engine for Llama-architecture language models in which every op of the forward pass runs on a CUDA kernel written for this project. PyTorch only loads the weights, tokenizes and checks the results. The target models are Llama 3.2 1B and SmolLM2, in FP16 first and quantized later, on a T4 GPU first.

## Status

Phase 1, step 1 done. The reference engine matches Hugging Face, and the step 1 kernels pass their tests on a T4. The step 2 kernels are written and wait for their first GPU run. The other ops are being added one step at a time.

| Op | Step | Kernel |
|---|---|---|
| embedding | 1 | passes its tests on a T4 |
| rmsnorm | 1 | passes its tests on a T4 |
| silu_mul | 1 | passes its tests on a T4 |
| rope | 2 | written, not yet run on a GPU |
| kv_write | 2 | written, not yet run on a GPU |
| add | 2 | written, not yet run on a GPU |
| linear at T = 1 (GEMV) | 3 | |
| attention at T = 1 | 4 | |
| argmax | 5 | |
| linear at T > 1 (GEMM) | 6 | |
| attention at T > 1 | 7 | |

## How the results are checked

The checks follow the structure of a UVM testbench, with a golden model, directed and random stimulus, and a scoreboard.

1. The golden model is `engine/model.py` running the ops in `engine/ops_torch.py`, which follow transformers' Llama code op by op. `tests/test_reference.py` compares it with transformers on small random models that cover grouped-query attention, tied embeddings, Llama 3 RoPE scaling and a head size that differs from dim / n_heads. In FP32 the logits agree to about 5e-6. Planted bugs (interleaved RoPE pairs, an off-by-one causal mask, a wrong grouped-query head mapping, eps outside the square root, missing RoPE scaling) move them by 2e-3 to 6.5, so each one fails the 1e-4 tolerance.
2. `tests/test_ops.py` tests each kernel alone against the reference op computed in FP32. The shapes come from the target models plus odd sizes, and the inputs include outlier channels whose squares overflow FP16.
3. `tests/test_engine.py` runs the whole model in FP16 with the finished kernels. It passes when the logits are no further from the FP32 result than twice the distance of PyTorch's own FP16 run.
4. `python -m engine.generate --compare-hf` decodes a real checkpoint greedily next to transformers. It reports where the tokens first differ and how far apart the two candidates were in Hugging Face's logits, which separates FP16 near-ties from bugs.

## Run it

On Colab, open `colab.ipynb` with a T4 runtime and run the cells in order. For a Windows laptop, [SETUP_WINDOWS.md](SETUP_WINDOWS.md) sets up WSL2, CUDA 13.2 and PyTorch. On any machine with an NVIDIA GPU, nvcc and PyTorch:

```bash
pip install -r requirements.txt
python -m pytest                    # reference, kernel and engine tests
python -m engine.generate --model HuggingFaceTB/SmolLM2-135M --compare-hf
```

Llama 3.2 1B is gated. Accept the license on its Hugging Face page, then log in with `hf auth login` or set `HF_TOKEN` (on Colab, add it in the Secrets panel) before using `--model meta-llama/Llama-3.2-1B`.

## Checking a kernel

Run these from the repository root (in Colab, put `!` in front of each line). The example op is rmsnorm.

```bash
python -m engine.ops_cuda                                  # build csrc/ and show the compiler output
python -m pytest tests/test_ops.py -k rmsnorm -v           # the kernel against the FP32 reference
PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck python -m pytest tests/test_ops.py -k rmsnorm -x -q
compute-sanitizer --tool racecheck python -m pytest tests/test_ops.py -k rmsnorm -x -q
# add the op to DONE in engine/ops_cuda.py, then
python -m pytest tests/test_engine.py -s                   # the whole FP16 engine against FP32
python -m engine.generate --model HuggingFaceTB/SmolLM2-135M --max-new 48 --compare-hf
```

An op joins `DONE` only after its unit test passes; from then on the engine test and the generate script run the whole model with it. The variable in the memcheck line makes PyTorch allocate every tensor separately, so a read past the end of a tensor is not hidden inside PyTorch's memory pool. The two sanitizer runs are slow and are needed once per new kernel; racecheck only matters for kernels that use shared memory.

## Plan

| Phase | Goal |
|---|---|
| 1. Correctness | Every op on a hand-written kernel, checked as above |
| 2. Decode speed | Get close to the memory-bandwidth limit. Llama 3.2 1B in FP16 reads about 2.5 GB of weights per generated token, so a T4 at 320 GB/s cannot go past about 130 tokens/s. The work uses a bytes-per-token model, Nsight Compute, fused kernels, CUDA graphs and split-K attention for long contexts |
| 3. Quantization | W8A16 and W4A16 weights with group scales, dequantized inside the GEMV, then W8A8 on INT8 tensor cores with outlier handling. Perplexity on WikiText-2 next to tokens/s |
| 4. Two GPUs | Tensor parallel over Kaggle's two T4s with NCCL |
| 5. Write-up | Comparison with llama.cpp and vLLM on the same GPU |

## Layout

```
engine/config.py     model shape from config.json, RoPE frequencies
engine/weights.py    safetensors loading and shape checks
engine/model.py      the forward pass and KV cache, written against a table of ops
engine/ops_torch.py  reference ops (the golden model)
engine/ops_cuda.py   builds csrc/ and swaps kernels in, op by op
engine/generate.py   greedy decoding, timing and the comparison with transformers
csrc/                one .cu file per op, plus ops.h and bindings.cpp
tests/               reference, kernel and whole-engine tests
```
