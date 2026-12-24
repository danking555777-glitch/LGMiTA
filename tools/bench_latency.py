"""Measure model-forward latency and peak memory for the run checkpoints.

Usage:
    python tools/bench_latency.py
"""
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.core import YAMLConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RUNS = [
    ("V-C3", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml", "output/20pct/runs/V-C3/last.pth", 640),
    ("M-C3", "configs/rtdetrv2/20pct/rtdetr_r50_640_mita_8e.yml", "output/20pct/runs/M-C3/last.pth", 640),
    ("V-C2", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml", "output/20pct/runs/V-C2/last.pth", 640),
    ("M-C2", "configs/rtdetrv2/20pct/rtdetr_r50_640_mita_cnn2_8e.yml", "output/20pct/runs/M-C2/last.pth", 640),
    ("V-LG2", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml", "output/20pct/runs/V-LG2/last.pth", 640),
    ("M-LG2", "configs/rtdetrv2/20pct/rtdetr_r50_640_mita_lgmita_8e.yml", "output/20pct/runs/M-LG2/last.pth", 640),
    ("V-CS2", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_csmita_8e.yml", "output/20pct/runs/V-CS2/last.pth", 640),
    ("M-CS2", "configs/rtdetrv2/20pct/rtdetr_r50_640_mita_csmita_8e.yml", "output/20pct/runs/M-CS2/last.pth", 640),
    ("M-LG3", "configs/rtdetrv2/20pct/rtdetr_r50_640_mita_lgmita_local3_8e.yml", "output/20pct/runs/M-LG3/last.pth", 640),
    ("1280-V", "configs/rtdetrv2/20pct/rtdetr_r50_1280_vanilla_8e.yml", "output/20pct/rtdetr_r50_1280_vanilla/last.pth", 1280),
    ("1280-M", "configs/rtdetrv2/20pct/rtdetr_r50_1280_mita_8e.yml", "output/20pct/rtdetr_r50_1280_mita/last.pth", 1280),
]


def load_model(cfg_path, ckpt_path):
    cfg = YAMLConfig(cfg_path)
    cfg.yaml_cfg["PResNet"]["pretrained"] = False
    model = cfg.model.cuda().eval()
    state = torch.load(os.path.join(ROOT, ckpt_path), map_location="cpu")
    weights = state.get("ema", {}).get("module", state.get("model"))
    if weights is None:
        raise RuntimeError(f"no model/ema weights in {ckpt_path}")
    model.load_state_dict(weights)
    return model


def bench(model, size, batch, warmup=10, repeat=50, amp=False):
    x = torch.randn(batch, 3, size, size, device="cuda")
    with torch.no_grad():
        for _ in range(warmup):
            if amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    model(x)
            else:
                model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(repeat):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            if amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    model(x)
            else:
                model(x)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    del x
    torch.cuda.empty_cache()
    return statistics.median(times), statistics.mean(times), statistics.pstdev(times), peak


def main():
    rows = []
    for name, cfg, ckpt, size in RUNS:
        print(f"\n=== {name} ({size}) ===", flush=True)
        model = load_model(cfg, ckpt)
        params = sum(p.numel() for p in model.parameters()) / 1e6
        for batch in (1, 8):
            for amp in (False, True):
                try:
                    med, mean, std, peak = bench(model, size, batch, amp=amp)
                except torch.cuda.OutOfMemoryError:
                    print(f"  batch={batch} amp={amp}: OOM", flush=True)
                    torch.cuda.empty_cache()
                    continue
                print(
                    f"  batch={batch} amp={amp}: "
                    f"median={med:.2f} ms mean={mean:.2f} std={std:.2f} peak={peak:.2f} GB",
                    flush=True,
                )
                rows.append({
                    "run": name, "size": size, "batch": batch,
                    "amp": int(amp), "median_ms": round(med, 3),
                    "mean_ms": round(mean, 3), "std_ms": round(std, 3),
                    "peak_GB": round(peak, 3), "params_M": round(params, 3),
                })
        del model
        torch.cuda.empty_cache()

    out = os.path.join(ROOT, "output/20pct/latency_results.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "run", "size", "batch", "amp", "median_ms", "mean_ms",
            "std_ms", "peak_GB", "params_M",
        ])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
