"""Greedy generation, optionally side by side with Hugging Face.

    python -m runtime.generate --model HuggingFaceTB/SmolLM2-135M \\
        --prompt "The capital of France is" --max-new 48 --compare-hf

--kernels picks the kernels to use: 'validated' (the default, the kernels in
runtime.kernels.VALIDATED), 'all' (every compiled kernel), 'none', or a list
of names from runtime.kernels.KERNELS such as 'embedding,rmsnorm,gemv'.
Without a GPU the reference ops run in FP32 on the CPU.
"""
from __future__ import annotations

import argparse
import time

import torch

from .model import load_model
from .kernels import make_ops, parse_kernels


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def generate(model, prompt_ids: list[int], max_new: int):
    """Greedy decoding. Returns (new token ids, prefill seconds, decode seconds).

    The chosen tokens stay on the GPU until the end, so the host never waits
    for the GPU inside the loop.
    """
    device = model.device
    ids = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    _sync(device)
    t0 = time.perf_counter()
    nxt = model.ops.argmax(model.forward(ids, 0))
    _sync(device)
    t1 = time.perf_counter()
    out = [nxt]
    pos = len(prompt_ids)
    for _ in range(max_new - 1):
        nxt = model.ops.argmax(model.forward(nxt, pos))
        out.append(nxt)
        pos += 1
    _sync(device)
    t2 = time.perf_counter()
    return torch.cat(out).tolist(), t1 - t0, t2 - t1


@torch.no_grad()
def hf_greedy(hf, prompt_ids: list[int], max_new: int):
    """Greedy decoding with a transformers model, as an independent reference.

    It recomputes the whole sequence at every step, with no KV cache. Returns
    (new token ids, the float32 logits of every step).
    """
    device = next(hf.parameters()).device
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    steps = []
    for _ in range(max_new):
        logits = hf(ids).logits[0, -1].float()
        steps.append(logits)
        ids = torch.cat([ids, logits.argmax().view(1, 1)], dim=1)
    return ids[0, len(prompt_ids):].tolist(), steps


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M", help="Hub repo id or local folder")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--max-new", type=int, default=32, help="tokens to generate")
    p.add_argument("--kernels", default="validated", help="kernels to use: validated, all, none, or a list")
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--compare-hf", action="store_true", help="also run transformers and compare tokens")
    args = p.parse_args()

    if torch.cuda.is_available():
        device, dtype = torch.device("cuda"), torch.float16
        ops = make_ops(parse_kernels(args.kernels))
    else:
        device, dtype = torch.device("cpu"), torch.float32
        ops = make_ops([])
        print("No GPU found, so the reference ops run in FP32 on the CPU.")
    model = load_model(args.model, ops=ops, dtype=dtype, device=device, max_seq_len=args.max_seq_len)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model.folder)
    prompt_ids = tok(args.prompt).input_ids
    generate(model, prompt_ids, min(4, args.max_new))  # warm-up: first launches, cuBLAS setup
    new_ids, t_prefill, t_decode = generate(model, prompt_ids, args.max_new)

    print(f"our kernels: {', '.join(ops.on_cuda) or 'none'}")
    print(f"prompt  ({len(prompt_ids)} tokens) {args.prompt!r}")
    print(f"ours    {tok.decode(new_ids)!r}")
    rate = (len(new_ids) - 1) / t_decode if len(new_ids) > 1 else float("nan")
    print(f"timing  prefill {t_prefill * 1e3:.1f} ms, decode {rate:.1f} tokens/s on {device.type}")

    if args.compare_hf:
        from transformers import AutoModelForCausalLM

        hf = AutoModelForCausalLM.from_pretrained(model.folder).to(device=device, dtype=dtype).eval()
        hf_ids, hf_logits = hf_greedy(hf, prompt_ids, args.max_new)
        print(f"hf      {tok.decode(hf_ids)!r}")
        first = next((i for i, (a, b) in enumerate(zip(new_ids, hf_ids)) if a != b), None)
        if first is None:
            print(f"match   all {len(new_ids)} tokens are the same")
        else:
            logits = hf_logits[first]
            gap = (logits[hf_ids[first]] - logits[new_ids[first]]).item()
            print(f"match   the first {first} tokens are the same. At token {first} ours chose "
                  f"{tok.decode([new_ids[first]])!r} and HF chose {tok.decode([hf_ids[first]])!r}.")
            print(f"        HF scores its token {gap:.4f} higher. A gap of a few hundredths is FP16 rounding "
                  "between two nearly tied tokens; a large gap points to a bug.")


if __name__ == "__main__":
    main()
