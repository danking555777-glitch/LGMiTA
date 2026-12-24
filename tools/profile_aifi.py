"""Compare end-to-end latency / peak memory for AIFI-vanilla vs AIFI-MiTA."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.core import YAMLConfig


def profile(config, size, device, warmup=10, repeat=30):
    cfg = YAMLConfig(config)
    cfg.yaml_cfg["PResNet"]["pretrained"] = False
    model = cfg.model.to(device).eval()
    x = torch.randn(1, 3, size, size, device=device)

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

    print(f"{config.split('/')[-1]:32s} size={size:4d} "
          f"latency={latency:7.2f} ms  peak_mem={peak:5.2f} GB")
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, nargs="+", default=[640, 960, 1280])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    for size in args.size:
        for tag in ("vanilla", "mita"):
            cfg = f"configs/rtdetrv2/rtdetr_r50_{size}_{tag}.yml"
            try:
                profile(cfg, size, device)
            except FileNotFoundError:
                print(f"skip missing config: {cfg}")
            except torch.cuda.OutOfMemoryError:
                print(f"OOM: {cfg} size={size}")
                torch.cuda.empty_cache()
