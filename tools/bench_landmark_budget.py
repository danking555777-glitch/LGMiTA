"""Cost of raising the landmark budget at P3 token counts.

At P3 / 1280 the token count is 25600, so ``pool_size=5`` gives only 25
landmarks and each one average-pools a 32x32 token region (256x256 px).  A
32 px object therefore occupies 1/64 of a landmark's area and is washed out by
the average.  Raising the pool size is the cheap fix -- but the attention
intermediates grow as ``[B, H, N, M]``, so the memory has to be checked before
committing to a 27 h training run.

Reported per (pool_size): attention-only GMACs, forward+backward wall clock and
peak memory for the attention module alone.  Run while the GPU is otherwise
idle for clean timings.
"""
import statistics
import sys

import torch

sys.path.insert(0, ".")
from src.zoo.rtdetr.mita_self_attention import MiTASelfAttention

D_MODEL, NHEAD, TOPK = 256, 8, 16
TOKENS, SIDE = 25600, 160


def flops(tokens, pool, topk=TOPK, d=D_MODEL):
    """Attention-only multiply-accumulates, in GMACs."""
    m = pool * pool
    shared = tokens * d * 3 * d + tokens * d * d          # qkv + proj
    land = 4 * m * tokens * d                              # 4 x [N,M] / [M,N] einsums
    routed = 2 * tokens * topk * d
    return (shared + land + routed) / 1e9, (land + routed) / 1e9


def measure(pool, batch=2, repeat=3):
    attn = MiTASelfAttention(D_MODEL, NHEAD, pool_size=pool, topk=TOPK).cuda()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times = []
    try:
        for _ in range(repeat):
            x = torch.randn(batch, TOKENS, D_MODEL, device="cuda", requires_grad=True)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start.record()
            out = attn(x, spatial_shapes=[(SIDE, SIDE)])
            loss = out.float().square().mean()
            loss.backward()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
            del x, out, loss
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        return statistics.median(times), peak
    except torch.cuda.OutOfMemoryError:
        return None, None
    finally:
        del attn
        torch.cuda.empty_cache()


def main():
    print(f"P3 @1280: tokens={TOKENS}, side={SIDE}, d={D_MODEL}, heads={NHEAD}, topk={TOPK}")
    print(f"landmark region per level: pool=5 -> 32x32 token (256x256 px), "
          f"pool=10 -> 16x16 (128x128 px), pool=16 -> 10x10 (80x80 px)\n")
    header = (f"{'pool':>5s} {'M':>5s} {'attn GMACs':>11s} {'vs vanilla':>11s} "
              f"{'fwd+bwd ms':>11s} {'peak GB':>8s}")
    print(header)
    print("-" * len(header))
    vanilla = 2 * TOKENS * TOKENS * D_MODEL / 1e9
    for pool in (5, 10, 16, 20):
        _, attn_only = flops(TOKENS, pool)
        ms, peak = measure(pool)
        ratio = f"{vanilla / attn_only:.0f}x cheaper" if attn_only else "-"
        ms_txt = f"{ms:.1f}" if ms else "OOM"
        peak_txt = f"{peak:.2f}" if peak else "-"
        print(f"{pool:5d} {pool*pool:5d} {attn_only:11.2f} {ratio:>11s} "
              f"{ms_txt:>11s} {peak_txt:>8s}")
    print(f"\nvanilla attention at this size = {vanilla:.1f} GMACs "
          f"(measured 26.4 ms single fwd)")


if __name__ == "__main__":
    main()
