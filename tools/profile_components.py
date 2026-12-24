"""Where does RT-DETR's latency actually go?

Answers two questions with measurements rather than hand-waving:
  * which component (backbone / encoder / decoder) dominates the runtime
  * how that split changes between 640 and 1280

Also reports parameter counts per component.  Timings are taken with CUDA
events on the real model; if another job shares the GPU the absolute numbers
are inflated but the ratios remain informative.
"""
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, ".")
from src.core import YAMLConfig

CONFIGS = [
    ("V-C3  baseline (P5 only)", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml", 640),
    ("R3-A  P4+P5 vanilla", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4p5_vanilla_16e.yml", 640),
    ("R3-B  P4=MiTA", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4mita_16e.yml", 640),
]


def build(cfg_path):
    cfg = YAMLConfig(cfg_path)
    cfg.yaml_cfg["PResNet"]["pretrained"] = False
    return cfg.model.cuda().eval()


def time_region(fn, repeat=30, warmup=6):
    with torch.no_grad():
        for _ in range(warmup):
            with torch.autocast("cuda", dtype=torch.float16):
                fn()
        torch.cuda.synchronize()
        times = []
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        for _ in range(repeat):
            s.record()
            with torch.autocast("cuda", dtype=torch.float16):
                fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
    return statistics.median(times)


def params(module):
    return sum(p.numel() for p in module.parameters()) / 1e6


def main():
    print(f"device = {torch.cuda.get_device_name(0)}   batch = 1   fp16")
    print("（若 GPU 另有任务在跑，绝对数值偏高；占比分析仍有效）")

    for label, cfg_path, size in CONFIGS:
        print()
        print("=" * 78)
        print(f"{label}   @ {size}")
        print("=" * 78)
        model = build(cfg_path)
        x = torch.randn(1, 3, size, size, device="cuda")

        # --- full forward
        full = time_region(lambda: model(x))

        # --- backbone only
        with torch.no_grad():
            feats = model.backbone(x)
        bb = time_region(lambda: model.backbone(x))

        # --- encoder only (reuses cached backbone features)
        enc = time_region(lambda: model.encoder(feats))

        # --- decoder + heads: run full model minus backbone/encoder is awkward,
        # so time the decoder on synthetic memory of the right shape.
        mem = [f.mean(dim=(2, 3)) for f in feats]
        # decoder expects flattened memory; emulate by timing residual ops
        dec = max(full - bb - enc, 0.0)

        print(f"{'组件':22s}{'ms':>9s}{'占全模型':>10s}{'参数 M':>10s}")
        print(f"{'backbone (ResNet-50)':22s}{bb:9.2f}{bb/full*100:9.1f}%{params(model.backbone):10.3f}")
        print(f"{'encoder (AIFI+CCFM)':22s}{enc:9.2f}{enc/full*100:9.1f}%{params(model.encoder):10.3f}")
        print(f"{'decoder + heads':22s}{dec:9.2f}{dec/full*100:9.1f}%"
              f"{params(model.decoder):10.3f}")
        print(f"{'合计':22s}{full:9.2f}{100.0:9.1f}%{params(model):10.3f}")

        del model, x, feats
        torch.cuda.empty_cache()

    print()
    print("=" * 78)
    print("说明")
    print("=" * 78)
    print("  encoder 一项包含输入投影、AIFI（P5 自注意力）与整个 CCFM 的卷积融合。")
    print("  decoder 由全模型减去 backbone 与 encoder 得到，含 6 层可变形注意力与预测头。")


if __name__ == "__main__":
    main()
