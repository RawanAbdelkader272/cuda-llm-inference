# LLM inference on hand-written CUDA kernels

An inference engine for Llama-architecture language models, written in CUDA C++ and Python. The forward pass is written against a table of ops. Each op has a reference implementation in PyTorch, which serves as the golden model, and the CUDA kernels in `csrc/` replace the reference op by op. Every kernel is tested against the reference before the engine uses it by default.

Supported models are Llama-architecture checkpoints in safetensors format, such as Llama 3.2 1B, SmolLM2 and TinyLlama, including grouped-query attention, tied embeddings and Llama 3 RoPE scaling. Options the engine does not implement raise an error when the config is read. Weights and activations are FP16 on the GPU. Inside the kernels, reductions and exponentials run in FP32, with one rounding to FP16 at the end. The target GPUs are Turing (sm_75, T4) and newer.

## Architecture

```mermaid
flowchart LR
    C[config.json] --> CFG[config.py<br/>model shape, RoPE tables]
    W[safetensors] --> WT[weights.py<br/>loading, shape checks]
    CFG --> M[model.py<br/>forward pass, KV cache]
    WT --> M
    M -- "ops.linear, ops.attention, ..." --> T[ops_cuda.make_ops<br/>op table]
    T --> K[CUDA kernels<br/>csrc/*.cu]
    T --> R[reference ops<br/>ops_torch.py]
```

### Model

`engine/model.py` runs one forward pass over T tokens at positions `start .. start+T-1`. Prefill passes the whole prompt; each decoding step passes one token. The KV cache is allocated once as `[layers, kv_heads, max_seq_len, head_dim]`, so each head's keys are contiguous in the order attention reads them. RoPE cos/sin tables are precomputed in FP32 for every position.

### Op table

`make_ops(names)` in `engine/ops_cuda.py` returns the functions the model calls. An op uses its CUDA kernel when the kernel is in `names` and the reference implementation otherwise, so any subset of kernels runs end to end. linear and attention are dispatched on the number of tokens. A single token (decoding) goes to `gemv` and `decode_attention`. Several tokens (prefill) go to the `gemm` and `prefill_attention` slots, which run the reference implementation (cuBLAS through PyTorch for linear) when no kernel is provided.

### Kernels

`csrc/` has one `.cu` file per kernel, each with a host function that checks shapes, dtypes and devices (and alignment, where vector loads need it), then launches on PyTorch's current stream. `torch.utils.cpp_extension` compiles them on first use for the GPU that is present.

### Decoding

`engine/generate.py` decodes greedily. The chosen tokens stay on the GPU until the end, so the host never waits for the GPU inside the loop.

## Forward pass

Each layer runs `rmsnorm → linear (q, k, v) → rope → kv_write → attention → linear (o) → add → rmsnorm → linear (gate, up) → silu_mul → linear (down) → add`, and the model ends with `rmsnorm → linear (lm_head) → argmax`.

| Kernel | Op | Design |
|---|---|---|
| `embedding` | token lookup | One block per token copies its row, coalesced. |
| `rmsnorm` | RMSNorm | One block per row. The sum of squares stays in FP32, since outlier activations overflow FP16. Warp shuffles, then shared memory, combine the partial sums. |
| `gemv` | linear, one token | One warp per output row, 16-byte vector loads, FP32 accumulation. A scalar path handles unaligned inputs and K not divisible by 8. Decoding is bound by memory bandwidth, and this kernel reads every weight once per token. |
| `rope` | rotary embedding | Query and key heads of a token in one launch, with Hugging Face's half-split pairing (i with i + hd/2). FP32 math with FP32 angles. |
| `kv_write` | KV cache store | 2-D grid over (token, KV head), transposing `[T, Hkv, hd]` into the cache layout. Positions are bounds-checked on the host. |
| `decode_attention` | attention, one query | One block per query head with grouped-query head mapping. Each warp makes one pass over its share of the cache with an online softmax (running max, sum and output), and the warps are combined through shared memory. head_dim 64, 128 or 256. |
| `silu_mul` | SwiGLU activation | `silu(gate) * up` in one pass, grid-stride loop. |
| `add` | residual add | Bit-exact with PyTorch's FP16 add. |
| `argmax` | greedy token choice | One block per row with a (value, index) tree reduction. Ties and NaN follow `torch.argmax`. |

## Verification

The tests are organized like a UVM testbench, with a golden model, directed and random stimulus, and a scoreboard at each level.

### Golden model

`engine/ops_torch.py` follows transformers' Llama code op by op, including where it rounds. `tests/test_reference.py` compares the whole engine with transformers in FP32, at a 1e-4 tolerance on the logits. The test models cover grouped-query attention, tied embeddings, Llama 3 RoPE scaling and a head size that differs from dim / n_heads. Prefill, single-token steps with the KV cache, and greedy tokens are each checked.

### Kernel tests

`tests/test_ops.py` tests each kernel alone against the reference op, computed in FP32 or FP64 on the same FP16 inputs. The shapes come from the target models plus sizes that are not multiples of a warp, a block or a vector width. The inputs include outlier channels, scores large enough to overflow a softmax without max subtraction, unaligned pointers, ties and NaN. Unused cache positions are filled with NaN, so a read past the last position fails the test. The tolerance is rtol 2e-3 (about four FP16 rounding steps). Ops with an exact answer (embedding, kv_write, add, argmax) must match bit for bit.

### Sanitizers

compute-sanitizer memcheck runs every kernel test with `PYTORCH_NO_CUDA_MEMORY_CACHING=1`, so an out-of-bounds access is not hidden inside PyTorch's memory pool. racecheck runs on the kernels that use shared memory.

### Engine test

`tests/test_engine.py` runs the FP16 engine with the kernels against the FP32 golden model, through prefill and decoding steps. It passes when the logit error is at most twice that of PyTorch's own FP16 run.

### End-to-end comparison

`engine/generate.py --compare-hf` decodes a real checkpoint greedily next to transformers. At the first differing token it reports how far apart the two candidates were in transformers' logits, which tells an FP16 near-tie from a bug.

### Validated kernels

A kernel goes into `VALIDATED` in `engine/ops_cuda.py` only after it passes its kernel tests and the sanitizers on a GPU. `VALIDATED` is the default kernel set of the engine test, the generate script and the benchmark.

## Usage

The engine needs an NVIDIA GPU (sm_75 or newer), a CUDA toolkit with the same major version as PyTorch's CUDA build, and PyTorch. On Windows, use WSL2. On Colab, open `colab.ipynb` with a T4 runtime and choose Run all.

```bash
pip install -r requirements.txt
python -m pytest                    # reference, kernel and engine tests
python -m engine.generate --model HuggingFaceTB/SmolLM2-135M --prompt "The capital of France is" --compare-hf
python -m engine.bench kernels      # kernel time and memory bandwidth next to PyTorch
python -m engine.bench decode       # decoding tokens/s for several kernel sets
```

`--ops` selects the kernels. It takes `validated` (the default), `all` (every compiled kernel), `none` (reference ops only), or a list such as `embedding,rmsnorm,gemv`. `ENGINE_KERNELS` does the same for the engine test.

Llama 3.2 1B is gated. Accept the license on its Hugging Face page, then log in with `hf auth login` or set `HF_TOKEN` before using `--model meta-llama/Llama-3.2-1B`.

## Validating a kernel

```bash
python -m engine.ops_cuda                                    # build csrc/ and show the compiler output
python -m pytest tests/test_ops.py -k gemv -v                # the kernel against the reference
PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck python -m pytest tests/test_ops.py -k gemv -x -q
compute-sanitizer --tool racecheck python -m pytest tests/test_ops.py -k gemv -x -q   # kernels with shared memory
ENGINE_KERNELS=all python -m pytest tests/test_engine.py -s  # the whole engine with every kernel
python -m engine.generate --ops all --max-new 48 --compare-hf
```

Then add the kernel to `VALIDATED`.

## Layout

```
engine/config.py     model shape from config.json, RoPE frequencies and Llama 3 scaling
engine/weights.py    safetensors loading and shape checks
engine/model.py      forward pass and KV cache, written against an op table
engine/ops_torch.py  reference ops (the golden model)
engine/ops_cuda.py   builds csrc/ and selects kernels per op and token count
engine/generate.py   greedy decoding and the comparison with transformers
engine/bench.py      kernel and decoding benchmarks
csrc/                one .cu file per kernel, ops.h and bindings.cpp
tests/               reference, kernel and engine tests
colab.ipynb          the full test and benchmark run on a Colab T4
```
