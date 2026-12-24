"""Profile P3-free HR-LGMiTA variants: params, latency, peak memory.

Usage:
  python tools/profile_p3free.py
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.core import YAMLConfig


CONFIGS = [
    ("V-C3", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml"),
    ("P3F-B0", "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_b0_36e_anneal.yml"),
    ("P3F-B1", "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_b1_36e_anneal.yml"),
    ("P3F-A", "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_a_36e_anneal.yml"),
    ("P3S-A", "configs/rtdetrv2/20pct/rtdetr_r50_640_p3sa_36e_anneal.yml"),
]


def profile(name, config, size, batch, device, warmup=5, repeat=10):
    cfg = YAMLConfig(config)
    cfg.yaml_cfg["PResNet"]["pretrained"] = False
    cfg.yaml_cfg["eval_spatial_size"] = [size, size]
    model = cfg.model.to(device).eval()
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    x = torch.randn(batch, 3, size, size, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeat):
            model(x)
        torch.cuda.synchronize()
        latency = (time.perf_counter() - t0) / repeat * 1000
        torch.cuda.reset_peak_memory_stats()
        model(x)
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    print(f"{name:8s} size={size:4d} batch={batch} "
          f"params={params/1e6:7.3f}M trainable={trainable/1e6:7.3f}M "
          f"latency={latency:8.2f} ms peak_mem={peak:5.2f} GB")
    del model, x
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 1280])
    args = parser.parse_args()
    device = torch.device(args.device)
    for size in args.sizes:
        batches = [1, 8] if size == 640 else [1]
        for batch in batches:
            for name, cfg in CONFIGS:
                try:
                    profile(name, cfg, size, batch, device)
                except torch.cuda.OutOfMemoryError:
                    print(f"OOM: {name} size={size} batch={batch}")
                    torch.cuda.empty_cache()
