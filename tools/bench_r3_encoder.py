"""Inference cost of the four R3 encoder configurations.

Builds only the HybridEncoder (the part that differs) and times a forward pass
on random tensors at 640 and 1280, so the comparison is not polluted by the
backbone or the decoder.  Reports latency, peak memory and parameters.

Note: another training job may be sharing the GPU; the relative ordering is
reliable but absolute numbers are slightly inflated under contention.
"""
import statistics
import sys

import torch

sys.path.insert(0, ".")
from src.zoo.rtdetr.hybrid_encoder import HybridEncoder

D = 256
NHEAD = 8
EST = [512, 1024, 2048]


def build(use_idx, attn, fuse_blocks=None):
    return HybridEncoder(
        in_channels=EST,
        feat_strides=[8, 16, 32],
        hidden_dim=D,
        nhead=NHEAD,
        dim_feedforward=1024,
        dropout=0.0,
        enc_act="gelu",
        use_encoder_idx=use_idx,
        num_encoder_layers=1,
        expansion=1.0,
        depth_mult=1.0,
        act="silu",
        eval_spatial_size=None,
        attn_type=attn,
        mita_pool_size=5,
        mita_topk=16,
        fuse_type="cnn",
        version="v2",
    ).cuda().eval()


def bench(enc, size, repeat=40, warmup=8):
    b = 2 if size == 1280 else 2
    feats = [
        torch.randn(b, 512, size // 8, size // 8, device="cuda"),
        torch.randn(b, 1024, size // 16, size // 16, device="cuda"),
        torch.randn(b, 2048, size // 32, size // 32, device="cuda"),
    ]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(warmup):
            with torch.autocast("cuda", dtype=torch.float16):
                enc(feats)
        torch.cuda.synchronize()
        times = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(repeat):
            start.record()
            with torch.autocast("cuda", dtype=torch.float16):
                enc(feats)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    for f in feats:
        del f
    torch.cuda.empty_cache()
    return statistics.median(times), peak


CONFIGS = [
    ("V-C3  P5 van", [2], "vanilla"),
    ("R3-A  P4+P5 van", [1, 2], ["vanilla", "vanilla"]),
    ("R3-B  P4 MiTA", [1, 2], ["mita", "vanilla"]),
    ("R3-C  P4+P5 MiTA", [1, 2], ["mita", "mita"]),
]


def main():
    print(f"device = {torch.cuda.get_device_name(0)}  batch = 2  fp16")
    print("（GPU 上另有训练任务，绝对数值偏高；相对比较有效）")
    for size in (640, 1280):
        print()
        print("=" * 78)
        print(f"HybridEncoder forward @ {size}x{size}")
        print("=" * 78)
        print(f"{'配置':22s}{'中位 ms':>10s}{'峰值 GB':>10s}{'参数 M':>10s}{'相对 V-C3':>11s}")
        base = None
        for label, idx, attn in CONFIGS:
            enc = build(idx, attn)
            params = sum(p.numel() for p in enc.parameters()) / 1e6
            ms, peak = bench(enc, size)
            if base is None:
                base = ms
                rel = "1.000x"
            else:
                rel = f"{ms/base:.3f}x"
            print(f"{label:22s}{ms:10.2f}{peak:10.2f}{params:10.3f}{rel:>11s}")
            del enc
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
