"""Exact per-component MAC counts for the RT-DETR variants.

Latency measurements taken while another job shares the GPU are unreliable, so
this script counts multiply-accumulates analytically via forward hooks on
Conv2d / Linear layers.  The result is exact for a given input size and does
not depend on GPU load.

Reports backbone / encoder / decoder split, which answers "is the CNN part
really that cheap".
"""
import sys

import torch
import torch.nn as nn

sys.path.insert(0, ".")
from src.core import YAMLConfig

CONFIGS = [
    ("V-C3  baseline (P5 only)", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml", 640),
    ("V-C3  baseline (P5 only)", "configs/rtdetrv2/20pct/rtdetr_r50_1280_vanilla_8e.yml", 1280),
    ("R3-A  P4+P5 vanilla", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4p5_vanilla_16e.yml", 640),
    ("R3-B  P4=MiTA", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4mita_16e.yml", 640),
    ("P3-A  vanilla at P3 (@1280)", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_vanilla_24e.yml", 1280),
    ("P3-B16 MiTA at P3 (@1280)", "configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_mita_p16_24e.yml", 1280),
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


def count(model, component):
    counter = Counter()
    handles = [m.register_forward_hook(counter.hook)
               for m in component.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    return counter, handles


def main():
    print(f"{'配置':32s}{'总 GMACs':>10s}{'backbone':>10s}{'encoder':>10s}{'decoder':>10s}")
    print("-" * 76)
    for label, cfg_path, size in CONFIGS:
        cfg = YAMLConfig(cfg_path)
        cfg.yaml_cfg["PResNet"]["pretrained"] = False
        model = cfg.model.eval()

        total = Counter()
        sub = {"backbone": Counter(), "encoder": Counter(), "decoder": Counter()}
        handles = []
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                handles.append(m.register_forward_hook(total.hook))

        names = {id(model.backbone): "backbone", id(model.encoder): "encoder",
                 id(model.decoder): "decoder"}
        for root_id, key in names.items():
            pass
        # per-submodule counters via temporary attributes
        for key in ("backbone", "encoder", "decoder"):
            mod = getattr(model, key)
            for m in mod.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    handles.append(m.register_forward_hook(sub[key].hook))

        with torch.no_grad():
            model(torch.randn(1, 3, size, size))

        for h in handles:
            h.remove()

        g = lambda c: c.macs / 1e9
        print(f"{label + ' @' + str(size):32s}{g(total):10.1f}{g(sub['backbone']):10.1f}"
              f"{g(sub['encoder']):10.1f}{g(sub['decoder']):10.1f}")
        del model

    print()
    print("注：只统计 Conv2d 与 Linear 的乘加；注意力内部的 matmul 未计入，")
    print("    需要看注意力项时请用 tools/bench_p3_context.py 的 GMACs 列。")


if __name__ == "__main__":
    main()
