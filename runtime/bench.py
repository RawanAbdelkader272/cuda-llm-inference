"""Speed measurements: our kernels next to PyTorch, and tokens per second.

    python -m runtime.bench kernels
    python -m runtime.bench decode --model HuggingFaceTB/SmolLM2-135M --profile

`kernels` times GEMV, decode attention and argmax on the shapes of Llama 3.2
1B and SmolLM2-135M, with random inputs, so nothing is downloaded. For each it
prints the time per call, the memory bandwidth reached and its share of the
measured copy bandwidth, next to the same op in PyTorch.

`decode` loads a checkpoint and measures greedy decoding with several sets of
kernels, by default PyTorch alone ('none') and the validated kernels
('validated').
The runs of the sets alternate, so a slow moment on a shared GPU affects all of
them, and each number is the median of several runs with the range next to it.
With --profile it also shows how much of a decoding step the GPU spends running
kernels, and which kernels take the most time.

How the kernel times are taken:
- CUDA events time the work on the GPU, not on the host clock.
- The calls are captured in a CUDA graph and replayed, so the time is the
  kernels' alone, without the Python and launch costs between calls. Decoding
  is measured with those costs, as a user sees it.
- The inputs rotate through enough copies to overflow the L2 cache, so every
  call reads its weights from DRAM, as in the model, where each layer's
  weights are read once per token. Without this, a small matrix stays in L2
  and its bandwidth looks higher than DRAM can deliver.
- Each number is the median of 21 replays.
"""
from __future__ import annotations

import argparse
import math
import statistics

import torch
import torch.nn.functional as F

from . import reference

MB = 2**20

# The linear layers (name, K, N) and attention heads (H, Hkv, head_dim) of the target models.
MODELS = {
    "Llama 3.2 1B": dict(
        layers=16, heads=(32, 8, 64), lm_head=(2048, 128256),
        linears=[("q_proj", 2048, 2048), ("k_proj", 2048, 512), ("v_proj", 2048, 512), ("o_proj", 2048, 2048),
                 ("gate_proj", 2048, 8192), ("up_proj", 2048, 8192), ("down_proj", 8192, 2048)]),
    "SmolLM2-135M": dict(
        layers=30, heads=(9, 3, 64), lm_head=(576, 49152),
        linears=[("q_proj", 576, 576), ("k_proj", 576, 192), ("v_proj", 576, 192), ("o_proj", 576, 576),
                 ("gate_proj", 576, 1536), ("up_proj", 576, 1536), ("down_proj", 1536, 576)]),
}


# ---------------------------------------------------------------- timing helpers

def gpu_time_us(fn, arg_sets, calls: int | None = None, repeats: int = 21):
    """GPU time of one call of fn in microseconds: (median, fastest, slowest) over the repeats.

    fn is called on each argument tuple of arg_sets in turn, `calls` times per
    repeat. The calls are captured in a CUDA graph when possible.
    """
    calls = calls or max(len(arg_sets), 20)

    def run_all():
        for i in range(calls):
            fn(*arg_sets[i % len(arg_sets)])

    # Warm-up on a side stream, as CUDA graph capture requires: the first calls
    # compile, allocate and set up cuBLAS.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            run_all()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    replay = run_all
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            run_all()
        replay = graph.replay
    except RuntimeError as e:
        torch.cuda.synchronize()
        print(f"    (CUDA graph capture failed, timing plain launches instead: {str(e).splitlines()[0]})")

    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / calls)
    return statistics.median(times), min(times), max(times)


def copies_to_overflow_l2(nbytes: int) -> int:
    """How many copies of an input set, used in turn, add up to 8 times the L2 cache."""
    l2 = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0) or 4 * MB
    return max(1, math.ceil(8 * l2 / nbytes))


def spec_bandwidth() -> float | None:
    """The GPU's DRAM bandwidth from its clock and bus width in GB/s (320 for a T4), or None if unknown."""
    p = torch.cuda.get_device_properties(0)
    clock_khz, bus_bits = getattr(p, "memory_clock_rate", 0), getattr(p, "memory_bus_width", 0)
    if not clock_khz or not bus_bits:
        return None
    return 2 * clock_khz * 1e3 * bus_bits / 8 / 1e9  # two transfers per clock


def copy_bandwidth() -> float:
    """GB/s of a large device-to-device copy, counting bytes read plus bytes written.

    This is about the most a kernel that streams through memory can reach, so
    the kernel bandwidths are reported as a share of it.
    """
    n = 256 * MB
    src = torch.empty(n, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    median, _, _ = gpu_time_us(lambda: dst.copy_(src), [()], calls=10)
    return 2 * n / median / 1e3


def line(name: str, nbytes: int, ours, theirs, copy_bw: float) -> None:
    def cell(t):
        if t is None:
            return f"{'-':>9} {'-':>7} {'-':>5}"
        bw = nbytes / t[0] / 1e3
        return f"{t[0]:9.1f} {bw:7.1f} {100 * bw / copy_bw:4.0f}%"
    print(f"  {name:<22} {nbytes / MB:8.2f}  {cell(ours)}   {cell(theirs)}")


def header(what: str) -> None:
    print(f"\n{what}")
    print(f"  {'':<22} {'MB':>8}  {'ours us':>9} {'GB/s':>7} {'copy':>5}   {'torch us':>9} {'GB/s':>7} {'copy':>5}")


# ---------------------------------------------------------------- kernels

def bench_kernels() -> None:
    from .kernels import ext

    module = ext()
    have = {name: hasattr(module, name) for name in ("gemv", "decode_attention", "argmax")}
    props = torch.cuda.get_device_properties(0)
    copy_bw = copy_bandwidth()
    spec = spec_bandwidth()
    print(f"GPU: {props.name}, {props.multi_processor_count} SMs, L2 {props.L2_cache_size / MB:.0f} MB")
    print(f"DRAM bandwidth: {spec:.0f} GB/s on the spec sheet, {copy_bw:.0f} GB/s measured with a copy"
          if spec else f"DRAM bandwidth: {copy_bw:.0f} GB/s measured with a copy")
    print("Each row: time per call, bandwidth, and bandwidth as a share of the copy.")

    for model, m in MODELS.items():
        header(f"GEMV (linear at T = 1), {model}")
        per_token = {"ours": 0.0, "torch": 0.0}
        for name, K, N in m["linears"] + [("lm_head", *m["lm_head"])]:
            nbytes = (N * K + K + N) * 2
            n = copies_to_overflow_l2(nbytes)
            sets = [(torch.randn(1, K, device="cuda").half(), torch.randn(N, K, device="cuda").div(K ** 0.5).half())
                    for _ in range(n)]
            ours = gpu_time_us(module.gemv, sets) if have["gemv"] else None
            theirs = gpu_time_us(F.linear, sets)
            line(f"{name} {K}x{N}", nbytes, ours, theirs, copy_bw)
            count = 1 if name == "lm_head" else m["layers"]
            per_token["ours"] += count * (ours[0] if ours else math.nan)
            per_token["torch"] += count * theirs[0]
            del sets
        print(f"  all linear layers of one token: ours {per_token['ours'] / 1e3:.2f} ms, "
              f"torch {per_token['torch'] / 1e3:.2f} ms; with nothing else, "
              f"{1e6 / per_token['ours']:.0f} and {1e6 / per_token['torch']:.0f} tokens/s")

    H, Hkv, hd = MODELS["Llama 3.2 1B"]["heads"]
    header(f"decode attention, Llama 3.2 1B heads ({H} query, {Hkv} KV, head_dim {hd})")
    for L in (256, 1024, 2048, 8192):
        nbytes = 2 * Hkv * L * hd * 2 + 2 * H * hd * 2  # K and V rows, plus q and the output
        n = copies_to_overflow_l2(nbytes)
        sets = [(torch.randn(1, H, hd, device="cuda").half(), torch.randn(Hkv, L, hd, device="cuda").half(),
                 torch.randn(Hkv, L, hd, device="cuda").half(), L - 1) for _ in range(n)]
        ours = gpu_time_us(module.decode_attention, sets) if have["decode_attention"] else None
        theirs = gpu_time_us(reference.attention, sets)
        line(f"{L} positions", nbytes, ours, theirs, copy_bw)
        del sets

    header("argmax over one row of logits")
    for V in (49152, 128256):
        nbytes = V * 2
        n = copies_to_overflow_l2(nbytes)
        sets = [(torch.randn(1, V, device="cuda").half(),) for _ in range(n)]
        ours = gpu_time_us(module.argmax, sets) if have["argmax"] else None
        theirs = gpu_time_us(reference.argmax, sets)
        line(f"vocab {V}", nbytes, ours, theirs, copy_bw)
        del sets


# ---------------------------------------------------------------- decoding

def decode_bytes(model) -> int:
    """Bytes of weights one decoding step reads.

    Every linear layer and norm is read whole, and so is the output layer. The
    embedding table gives one row, unless it is also the output layer.
    """
    w = model.w
    size = lambda t: t.numel() * t.element_size()
    total = sum(size(t) for layer in w.layers for t in vars(layer).values())
    total += size(w.norm) + size(w.lm_head)
    if w.embed.data_ptr() != w.lm_head.data_ptr():
        total += w.embed.shape[1] * w.embed.element_size()
    return total


def profile_step(model, prompt_len: int, steps: int = 8) -> None:
    """How much of a decoding step the GPU spends in kernels, and the top kernels by GPU time."""
    import time

    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    ids = torch.randint(0, model.cfg.vocab_size, (prompt_len,), device="cuda")
    nxt = model.ops.argmax(model.forward(ids, 0))
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        for i in range(steps):
            nxt = model.ops.argmax(model.forward(nxt, prompt_len + i))
        torch.cuda.synchronize()
        wall_us = (time.perf_counter() - t0) * 1e6
    kernel_us = sum(e.time_range.elapsed_us() for e in prof.events() if e.device_type == DeviceType.CUDA)
    print(f"  per step under the profiler: {wall_us / steps / 1e3:.2f} ms wall, "
          f"{kernel_us / steps / 1e3:.2f} ms of kernels, so the GPU is busy {100 * kernel_us / wall_us:.0f}% "
          "of the time (the profiler itself slows the host, so take the share as a rough guide)")
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12, max_name_column_width=60))


def bench_decode(args) -> None:
    from .generate import generate
    from .model import load_model
    from .kernels import make_ops, parse_kernels

    configs = {spec: load_model(args.model, ops=make_ops(parse_kernels(spec)), dtype=torch.float16, device="cuda",
                                max_seq_len=args.prompt_len + args.tokens + 8)
               for spec in args.kernels}
    first = next(iter(configs.values()))
    weights = decode_bytes(first)
    copy_bw, spec = copy_bandwidth(), spec_bandwidth()
    print(f"{args.model}: {weights / MB:.0f} MB of weights read per token")
    print(f"ceiling at the copy bandwidth ({copy_bw:.0f} GB/s): {copy_bw * 1e9 / weights:.0f} tokens/s"
          + (f"; at the spec bandwidth ({spec:.0f} GB/s): {spec * 1e9 / weights:.0f} tokens/s" if spec else ""))

    prompt = torch.randint(0, first.cfg.vocab_size, (args.prompt_len,), generator=torch.Generator().manual_seed(0))
    prompt = prompt.tolist()
    for model in configs.values():
        generate(model, prompt, 4)  # warm-up: builds the extension, first launches, cuBLAS setup

    rates = {spec: [] for spec in configs}
    prefill = {spec: [] for spec in configs}
    for _ in range(args.repeats):  # the sets take turns
        for spec, model in configs.items():
            new, t_prefill, t_decode = generate(model, prompt, args.tokens)
            rates[spec].append((len(new) - 1) / t_decode)
            prefill[spec].append(t_prefill * 1e3)

    print(f"\n{args.tokens} tokens after a {args.prompt_len}-token prompt, median of {args.repeats} runs [range]")
    for spec, model in configs.items():
        r, p = rates[spec], prefill[spec]
        print(f"  {spec:<6} decode {statistics.median(r):7.1f} tokens/s [{min(r):.1f} .. {max(r):.1f}]   "
              f"prefill {statistics.median(p):6.1f} ms [{min(p):.1f} .. {max(p):.1f}]   "
              f"kernels: {', '.join(model.ops.on_cuda) or 'none'}")

    if args.profile:
        for spec, model in configs.items():
            print(f"\nprofile of '{spec}'")
            try:
                profile_step(model, args.prompt_len)
            except Exception as e:  # the profiler API changes between torch versions
                print(f"  profiling failed: {type(e).__name__}: {e}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    sub.add_parser("kernels", help="each kernel next to PyTorch")
    d = sub.add_parser("decode", help="tokens per second of the whole model")
    d.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M", help="Hub repo id or local folder")
    d.add_argument("--kernels", nargs="+", default=["none", "validated"],
                   help="kernel sets to compare, each 'none', 'validated', 'all' or a comma-separated list")
    d.add_argument("--tokens", type=int, default=64, help="tokens to generate per run")
    d.add_argument("--prompt-len", type=int, default=16)
    d.add_argument("--repeats", type=int, default=5)
    d.add_argument("--profile", action="store_true", help="also profile a few decoding steps of each set")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("the benchmark needs a CUDA GPU")
    torch.manual_seed(0)
    if args.what == "kernels":
        bench_kernels()
    else:
        bench_decode(args)


if __name__ == "__main__":
    main()
