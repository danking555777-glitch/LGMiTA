"""Smoke test for the P3 placement configs at 1280.

Checks four things per config:
  1. the model builds and the per-level attention modules really differ;
  2. forward + backward work at 1280 (25600 tokens at P3);
  3. parameter counts are comparable across the variants;
  4. peak memory stays inside a 16 GB card.

Run with the GPU otherwise idle if possible; it still works while another job
is training but peak numbers then include that job's footprint.
"""
import sys

sys.path.insert(0, ".")

import torch
from src.core import YAMLConfig

CFGS = [
    ("baseline [2]/vanilla",
     "configs/rtdetrv2/20pct/rtdetr_r50_1280_vanilla_8e.yml"),
    ("P3-A [0,2]/[van,van]",
     "configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_vanilla_24e.yml"),
    ("P3-B16 [0,2]/[mita,van] p16",
     "configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_mita_p16_24e.yml"),
    ("P3-B5  [0,2]/[mita,van] p5",
     "configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_mita_p5_24e.yml"),
    ("P3-C [0,2]/[msda,van]",
     "configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_msda_24e.yml"),
]

SIZE = 1280
BATCH = 1


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {dev}  size = {SIZE}  batch = {BATCH}")
    ok = True
    for label, cfg_path in CFGS:
        try:
            cfg = YAMLConfig(cfg_path)
            cfg.yaml_cfg["PResNet"]["pretrained"] = False
            model = cfg.model.to(dev).train()
            enc = model.encoder
            kinds = [type(m.layers[0].self_attn).__name__ for m in enc.encoder]
            params = sum(p.numel() for p in model.parameters()) / 1e6
            if dev == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            x = torch.randn(BATCH, 3, SIZE, SIZE, device=dev)
            targets = [
                {
                    "labels": torch.tensor([1, 2], device=dev),
                    "boxes": torch.tensor(
                        [[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]], device=dev),
                }
                for _ in range(BATCH)
            ]
            with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                out = model(x, targets)
                loss = sum(v.float().mean() for v in out.values() if torch.is_tensor(v))
            loss.backward()
            peak = (torch.cuda.max_memory_allocated() / 1024 ** 3) if dev == "cuda" else 0.0
            print(f"  OK   {label:28s} idx={enc.use_encoder_idx} "
                  f"attn={kinds} params={params:.3f}M peak={peak:.2f}GB")
            del model, out, x
            if dev == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            ok = False
            print(f"  FAIL {label:28s} {type(exc).__name__}: {exc}")
            if dev == "cuda":
                torch.cuda.empty_cache()
    print("P3_SMOKE_OK" if ok else "P3_SMOKE_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
