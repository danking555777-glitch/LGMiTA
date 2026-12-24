"""How much do pool_size and topk actually cost in MiTA?

MiTA's per-layer cost has two terms:

    compression branch : ~4 * M * N * d      (M = pool_size^2 landmarks)
    routing branch     : ~2 * N * K * d      (K = topk)

At P3 / 1280 (N = 25600) the first term dominates as soon as M grows, because
it is linear in M *and* linear in N.  With pool_size 16 (M = 256) the
compression branch alone is 4*256*25600*256 = 6.7 GMACs, while the routed
attention is only 0.1 GMACs -- i.e. 98% of the layer's arithmetic is landmark
bookkeeping, not attention.

This script sweeps (pool, topk) and reports both the arithmetic and the measured
latency, so the cost of the current setting and of the alternatives is explicit.
"""
import statistics
import sys

import torch

sys.path.insert(0, ".")
from src.zoo.rtdetr.mita_self_attention import MiTASelfAttention

D = 256
NHEAD = 8
TOKENS = 25600
SIDE = 160


def gmacs(m, k, n=TOKENS, d=D):
    qkv = n * d * 3 * d
    proj = n * d * d
    compression = 4 * m * n * d
    routing = 2 * n * k * d
    total = qkv + proj + compression + routing
    return total / 1e9, compression / 1e9, routing / 1e9


def measure(pool, topk, batch=1, repeat=15, warmup=5):
    attn = MiTASelfAttention(D, NHEAD, pool_size=pool, topk=topk).cuda().eval()
    x = torch.randn(batch, TOKENS, D, device="cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.no_grad():
            for _ in range(warmup):
                with torch.autocast("cuda", dtype=torch.float16):
                    attn(x, spatial_shapes=[(SIDE, SIDE)])
            torch.cuda.synchronize()
            times = []
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            for _ in range(repeat):
                s.record()
                with torch.autocast("cuda", dtype=torch.float16):
                    attn(x, spatial_shapes=[(SIDE, SIDE)])
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e))
            peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        return statistics.median(times), peak
    except torch.cuda.OutOfMemoryError:
        return None, None
    finally:
        del attn, x
        torch.cuda.empty_cache()


def main():
    print(f"P3 @1280: N = {TOKENS} tokens, d = {D}, heads = {NHEAD}, batch = 1")
    print("当前 P3 配置用的是 pool=16 (M=256, topk=16)；R3 的 P4 配置用 pool=5\n")
    header = (f"{'pool':>5s}{'M':>6s}{'topk':>6s}{'总 GMACs':>11s}"
              f"{'压缩分支':>10s}{'路由':>8s}{'中位 ms':>10s}{'峰值 GB':>9s}")
    print(header)
    print("-" * len(header))

    for pool in (5, 8, 10, 16):
        for topk in (16, 32, 64):
            m = pool * pool
            tot, comp, rout = gmacs(m, topk)
            ms, peak = measure(pool, topk)
            ms_txt = f"{ms:.2f}" if ms else "OOM"
            pk_txt = f"{peak:.2f}" if peak else "-"
            print(f"{pool:5d}{m:6d}{topk:6d}{tot:11.2f}{comp:10.2f}{rout:8.2f}"
                  f"{ms_txt:>10s}{pk_txt:>9s}")

    print()
    print("=" * 78)
    print("参照")
    print("=" * 78)
    v = 2 * TOKENS * TOKENS * D / 1e9
    print(f"  vanilla 全注意力 @25600 token = {v:.1f} GMACs")
    print(f"  全模型 @1280 基线             = 268 GMACs（注意力占 {v/268*100:.0f}%）")
    print()
    print("  关键：压缩分支 4*M*N*d 线性于 M。pool 5->16 让 M 从 25 涨到 256，")
    print("  压缩项涨 10.2 倍，而路由项 (2*N*K*d) 只随 topk 线性变化。")


if __name__ == "__main__":
    main()
