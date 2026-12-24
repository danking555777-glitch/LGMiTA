"""Forward/backward smoke test for the AIFI-vanilla and AIFI-MiTA configs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.core import YAMLConfig


def run(config, size, train=False):
    cfg = YAMLConfig(config)
    cfg.yaml_cfg["PResNet"]["pretrained"] = False
    model = cfg.model.to("cuda")
    model.train(train)
    x = torch.randn(1, 3, size, size, device="cuda")
    targets = None
    if train:
        targets = [{
            "labels": torch.tensor([1, 2], device="cuda"),
            "boxes": torch.tensor(
                [[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]], device="cuda"),
        }]
    out = model(x, targets)
    shapes = {k: tuple(v.shape) for k, v in out.items() if torch.is_tensor(v)}
    print(f"{Path(config).name:32s} size={size} train={train} -> {shapes}")
    if train:
        loss = sum(v.float().mean() for v in out.values() if torch.is_tensor(v))
        loss.backward()
        grads = sum(1 for p in model.parameters() if p.grad is not None)
        print(f"  backward ok, grads={grads}")
    del model, out
    torch.cuda.empty_cache()


if __name__ == "__main__":
    run("configs/rtdetrv2/rtdetr_r50_640_vanilla.yml", 640, train=False)
    run("configs/rtdetrv2/rtdetr_r50_640_mita.yml", 640, train=True)
    run("configs/rtdetrv2/rtdetr_r50_1280_mita.yml", 1280, train=False)
    print("AIFI_SMOKE_OK")
