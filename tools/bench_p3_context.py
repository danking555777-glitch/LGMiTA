"""Measure what a P3 global-context encoder would actually cost.

P3 is the stride-8 feature map: 80x80=6400 tokens at 640px, 160x160=25600 at
1280px.  A vanilla global attention there is O(N^2); MiTA is O(N*M*K).
The point of this script is to separate three things people conflate:

  * FLOPs            -- unchanged by flash attention, still O(N^2)
  * peak memory      -- flash attention makes it O(N) instead of O(N^2)
  * wall-clock       -- follows FLOPs, so flash does not save it

Run:
    python tools/bench_p3_context.py
"""
import statistics
import sys

import torch
import torch.nn as nn

sys.path.insert(0, ".")
from src.zoo.rtdetr.mita_self_attention import MiTASelfAttention

D_MODEL, NHEAD, POOL, TOPK = 256, 8, 5, 16


def measure(fn, repeat=20, warmup=5):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeat):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    return statistics.median(times), peak


def bench(name, layer, tokens, side, batch, backend=None):
    x = torch.randn(batch, tokens, D_MODEL, device="cuda")
    pos = torch.randn(batch, tokens, D_MODEL, device="cuda")
    shapes = [(side, side)]

    def run():
        with torch.autocast("cuda", dtype=torch.float16):
            if name == "mita":
                layer(x, pos=pos, spatial_shapes=shapes)
            else:
                layer(x, x, x, need_weights=False)

    try:
        ms, peak = measure(run)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None, None
    del x, pos
    torch.cuda.empty_cache()
    return ms, peak


def flops(tokens, name):
    """Attention-only multiply-accumulates, in GMACs."""
    n, d = tokens, D_MODEL
    qkv = n * d * 3 * d
    proj = n * d * d
    if name == "vanilla":
        attn = 2 * n * n * d
    else:
        landmarks = POOL * POOL
        attn = (landmarks * n * d          # router-key assignment (top-k)
                + landmarks * n * d        # compression branch values
                + n * TOPK * d             # routed attention
                + n * landmarks * d)       # fusion with the compression branch
    return (qkv + proj + attn) / 1e9


def main():
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"flash_sdp={torch.backends.cuda.flash_sdp_enabled()} "
          f"mem_efficient_sdp={torch.backends.cuda.mem_efficient_sdp_enabled()} "
          f"math_sdp={torch.backends.cuda.math_sdp_enabled()}")
    print()
    header = (f"{'tokens':>7s} {'res':>5s} {'impl':>8s} {'batch':>6s} "
              f"{'ms':>9s} {'peakGB':>8s} {'GMACs':>8s}  note")
    print(header)
    print("-" * len(header))

    for tokens, side, res in ((6400, 80, 640), (25600, 160, 1280)):
        vanilla = nn.MultiheadAttention(D_MODEL, NHEAD, dropout=0.0,
                                        batch_first=True).cuda().eval()
        mita = MiTASelfAttention(D_MODEL, NHEAD, pool_size=POOL,
                                 topk=TOPK).cuda().eval()
        for batch in (1, 2):
            for name, layer in (("vanilla", vanilla), ("mita", mita)):
                ms, peak = bench(name, layer, tokens, side, batch)
                g = flops(tokens, name)
                if ms is None:
                    print(f"{tokens:7d} {res:5d} {name:>8s} {batch:6d} "
                          f"{'OOM':>9s} {'---':>8s} {g:8.1f}  naive O(N^2) buffer")
                else:
                    print(f"{tokens:7d} {res:5d} {name:>8s} {batch:6d} "
                          f"{ms:9.2f} {peak:8.2f} {g:8.1f}")
        del vanilla, mita
        torch.cuda.empty_cache()

    # Show what flash attention is hiding: force the naive math backend.
    print()
    print("forcing the naive (math) SDPA backend to expose the O(N^2) buffer:")
    vanilla = nn.MultiheadAttention(D_MODEL, NHEAD, dropout=0.0,
                                    batch_first=True).cuda().eval()
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for tokens, side, batch in ((6400, 80, 2), (25600, 160, 1)):
            ms, peak = bench("vanilla", vanilla, tokens, side, batch)
            label = "OOM" if ms is None else f"{ms:.2f} ms"
            print(f"  tokens={tokens:6d} batch={batch}  {label:>10s}  "
                  f"peak={'---' if peak is None else f'{peak:.2f} GB'}")


if __name__ == "__main__":
    main()
