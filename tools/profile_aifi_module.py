"""Micro-benchmark the AIFI self-attention layer: vanilla MHA vs MiTA.

The end-to-end comparison lives in ``tools/profile_aifi.py``. This script
isolates the single AIFI encoder layer used by RT-DETR (stride-32 feature
map, d_model=256, 8 heads) and reports forward / backward latency plus peak
memory at the token counts seen for 640 and 1280 inputs.
"""
import argparse
import gc
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.zoo.rtdetr.hybrid_encoder import TransformerEncoderLayer


def build_layer(attn_type, d_model=256, nhead=8, dim_ff=1024):
    return TransformerEncoderLayer(
        d_model, nhead, dim_feedforward=dim_ff, dropout=0.0,
        activation="gelu", attn_type=attn_type).cuda()


def bench(attn_type, tokens, batch=1, d_model=256, backward=False,
          amp=True, warmup=20, repeat=100):
    gc.collect()
    torch.cuda.empty_cache()
    layer = build_layer(attn_type, d_model=d_model)
    layer.train(backward)

    x = torch.randn(batch, tokens, d_model, device="cuda")
    pos = torch.randn(batch, tokens, d_model, device="cuda")
    if backward:
        x.requires_grad_(True)

    def step():
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = layer(x, pos_embed=pos)
            loss = out.float().square().mean()
        if backward:
            layer.zero_grad(set_to_none=True)
            loss.backward()

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        step()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    del layer, x, pos
    torch.cuda.empty_cache()
    return statistics.median(times), statistics.mean(times), peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 1280])
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    mode = "train (fwd+bwd)" if args.backward else "eval (fwd only)"
    print(f"AIFI layer micro-benchmark, batch=1, amp={not args.no_amp}, {mode}")
    print(f"{'input':>6} {'tokens':>7} {'attn':>8} {'median_ms':>10} "
          f"{'mean_ms':>8} {'peak_GiB':>9}")

    for size in args.sizes:
        tokens = (size // args.stride) ** 2
        rows = {}
        for attn in ("vanilla", "mita"):
            med, mean, peak = bench(
                attn, tokens, backward=args.backward,
                amp=not args.no_amp, repeat=args.repeat)
            rows[attn] = (med, mean, peak)
            print(f"{size:>6} {tokens:>7} {attn:>8} {med:>10.2f} "
                  f"{mean:>8.2f} {peak:>9.2f}")
        v, m = rows["vanilla"], rows["mita"]
        print(f"{'':>6} {'':>7} {'ratio':>8} {m[0]/v[0]:>10.2f} "
              f"{m[1]/v[1]:>8.2f} {m[2]/v[2]:>9.2f}")


if __name__ == "__main__":
    main()
