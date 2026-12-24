"""End-to-end latency of the P3 variants, measured today with random weights.

Latency depends on the architecture and input size, not on the trained
parameters, so the P3 timing question can be answered without running the
167 GPU-h training.  Training is only needed for AP.

Compares:
    V-C3    original RT-DETR (attention only at P5)
    P3-A    vanilla global attention at P3   (352 GMACs of attention)
    P3-B16  MiTA at P3, pool 16              (6.9 GMACs)
    P3-C    deformable attention at P3       (linear cost)
"""
import statistics
import sys

import torch

sys.path.insert(0, ".")
from src.core import YAMLConfig

CONFIGS = [
    ("V-C3  baseline", "configs/rtdetrv2/20pct/rtdetr_r50_1280_vanilla_8e.yml", 1280),
    ("P3-A  vanilla@P3",
     "configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_vanilla_24e.yml", 1280),
    ("P3-B16 MiTA@P3 pool16",
     "configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_mita_p16_24e.yml", 1280),
    ("P3-C  msda@P3",
     "configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_msda_24e.yml", 1280),
]


def build(cfg_path):
    cfg = YAMLConfig(cfg_path)
    cfg.yaml_cfg["PResNet"]["pretrained"] = False
    return cfg.model.cuda().eval()


def bench(model, size, batch=1, repeat=20, warmup=5):
    x = torch.randn(batch, 3, size, size, device="cuda")
    with torch.no_grad():
        for _ in range(warmup):
            with torch.autocast("cuda", dtype=torch.float16):
                model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        for _ in range(repeat):
            s.record()
            with torch.autocast("cuda", dtype=torch.float16):
                model(x)
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    del x
    torch.cuda.empty_cache()
    return statistics.median(times), peak


def main():
    free, total = torch.cuda.mem_get_info()
    print(f"device = {torch.cuda.get_device_name(0)}")
    print(f"GPU 空闲 {free/1024**3:.1f} / {total/1024**3:.1f} GB"
          "（若另有训练在跑，绝对数值偏高）")
    print()
    print(f"{'配置':26s}{'端到端 ms':>12s}{'峰值 GB':>10s}{'参数 M':>10s}{'相对基线':>10s}")
    print("-" * 72)
    base = None
    for label, cfg_path, size in CONFIGS:
        model = build(cfg_path)
        params = sum(p.numel() for p in model.parameters()) / 1e6
        try:
            ms, peak = bench(model, size)
        except torch.cuda.OutOfMemoryError:
            print(f"{label:26s}{'OOM':>12s}")
            del model
            torch.cuda.empty_cache()
            continue
        if base is None:
            base = ms
            rel = "1.000x"
        else:
            rel = f"{ms/base:.2f}x"
        print(f"{label:26s}{ms:12.2f}{peak:10.2f}{params:10.3f}{rel:>10s}")
        del model
        torch.cuda.empty_cache()

    print()
    print("注：延迟只取决于结构与输入尺寸，与训练权重无关；")
    print("    因此 P3 的时间成本现在就能测，不需要等 167 GPU·h 的训练。")


if __name__ == "__main__":
    main()
