"""End-to-end latency of every P3 option, including the MiTA landmark sweep.

Latency depends on architecture and input size only, not on trained weights, so
this answers the cost question without the 167 GPU-h training.

If another job shares the GPU the absolute numbers are inflated; the relative
ordering and ratios stay valid.
"""
import statistics
import sys

import torch

sys.path.insert(0, ".")
from src.core import YAMLConfig

P = "configs/rtdetrv2/20pct/pivot/"
CONFIGS = [
    ("baseline (P5 only)", "configs/rtdetrv2/20pct/rtdetr_r50_1280_vanilla_8e.yml"),
    ("P3-C  msda@P3", P + "rtdetr_r50_1280_p3_msda_24e.yml"),
    ("P3-B5  MiTA pool5", P + "rtdetr_r50_1280_p3_mita_p5_24e.yml"),
    ("P3-B8  MiTA pool8", P + "rtdetr_r50_1280_p3_mita_p8_24e.yml"),
    ("P3-B16 MiTA pool16", P + "rtdetr_r50_1280_p3_mita_p16_24e.yml"),
    ("P3-A  vanilla@P3", P + "rtdetr_r50_1280_p3_vanilla_24e.yml"),
]


def build(cfg_path):
    cfg = YAMLConfig(cfg_path)
    cfg.yaml_cfg["PResNet"]["pretrained"] = False
    return cfg.model.cuda().eval()


def bench(model, size=1280, batch=1, repeat=20, warmup=5):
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
    print(f"device = {torch.cuda.get_device_name(0)}   1280x1280  batch 1  fp16")
    print(f"显存: 空闲 {free/1024**3:.1f} / {total/1024**3:.1f} GB")
    if free < total * 0.5:
        print("注意: GPU 另有任务，绝对时延偏高；比值仍有效")
    print()
    print(f"{'配置':24s}{'端到端 ms':>12s}{'相对基线':>10s}{'峰值 GB':>10s}{'参数 M':>9s}")
    print("-" * 68)
    base = None
    rows = []
    for label, cfg_path in CONFIGS:
        model = build(cfg_path)
        params = sum(p.numel() for p in model.parameters()) / 1e6
        try:
            ms, peak = bench(model)
        except torch.cuda.OutOfMemoryError:
            print(f"{label:24s}{'OOM':>12s}")
            del model
            torch.cuda.empty_cache()
            continue
        if base is None:
            base = ms
            rel = "1.00x"
        else:
            rel = f"{ms/base:.2f}x"
        print(f"{label:24s}{ms:12.2f}{rel:>10s}{peak:10.2f}{params:9.3f}")
        rows.append((label, ms))
        del model
        torch.cuda.empty_cache()

    print()
    print("=" * 68)
    print("成本排序")
    print("=" * 68)
    for label, ms in sorted(rows, key=lambda r: r[1]):
        extra = ms - base
        print(f"  {label:24s}{ms:8.2f} ms   (+{extra:5.2f} ms)")


if __name__ == "__main__":
    main()
