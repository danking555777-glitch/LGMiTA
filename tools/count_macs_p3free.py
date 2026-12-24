"""Conv/Linear MAC counts for the P3-free variants (attention matmuls not included)."""
import sys

import torch
import torch.nn as nn

sys.path.insert(0, ".")
from src.core import YAMLConfig


CONFIGS = [
    ("V-C3  baseline", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml", 640),
    ("P3F-B0", "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_b0_36e_anneal.yml", 640),
    ("P3F-B1", "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_b1_36e_anneal.yml", 640),
    ("P3F-A", "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_a_36e_anneal.yml", 640),
    ("P3S-A", "configs/rtdetrv2/20pct/rtdetr_r50_640_p3sa_36e_anneal.yml", 640),
    ("V-C3  baseline", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml", 1280),
    ("P3F-A", "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_a_36e_anneal.yml", 1280),
    ("P3S-A", "configs/rtdetrv2/20pct/rtdetr_r50_640_p3sa_36e_anneal.yml", 1280),
]


class Counter:
    def __init__(self):
        self.macs = 0

    def hook(self, module, inp, out):
        if isinstance(module, nn.Conv2d):
            out_elems = out.numel() // out.shape[0]
            k = module.kernel_size[0] * module.kernel_size[1]
            self.macs += out_elems * module.in_channels * k / module.groups
        elif isinstance(module, nn.Linear):
            self.macs += inp[0].numel() * module.out_features


def main():
    print(f"{'配置':28s}{'总GMACs':>10s}{'backbone':>10s}{'encoder':>10s}{'decoder':>10s}")
    for label, cfg_path, size in CONFIGS:
        cfg = YAMLConfig(cfg_path)
        cfg.yaml_cfg["PResNet"]["pretrained"] = False
        cfg.yaml_cfg["eval_spatial_size"] = [size, size]
        model = cfg.model.eval()
        total = Counter()
        sub = {"backbone": Counter(), "encoder": Counter(), "decoder": Counter()}
        handles = []
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                handles.append(m.register_forward_hook(total.hook))
        for key in ("backbone", "encoder", "decoder"):
            for m in getattr(model, key).modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    handles.append(m.register_forward_hook(sub[key].hook))
        with torch.no_grad():
            model(torch.randn(1, 3, size, size))
        for h in handles:
            h.remove()
        g = lambda c: c.macs / 1e9
        print(f"{label + '@' + str(size):28s}{g(total):10.2f}{g(sub['backbone']):10.2f}"
              f"{g(sub['encoder']):10.2f}{g(sub['decoder']):10.2f}")


if __name__ == "__main__":
    main()
