"""Forward/backward smoke test for the P3-free HybridEncoderP3Free variants."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.core import YAMLConfig


CONFIGS = {
    "P3F-B0": "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_b0_36e_anneal.yml",
    "P3F-B1": "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_b1_36e_anneal.yml",
    "P3F-A": "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_a_36e_anneal.yml",
}


def run(name, size, batch, train=False):
    cfg = YAMLConfig(CONFIGS[name])
    cfg.yaml_cfg["PResNet"]["pretrained"] = False
    cfg.yaml_cfg["eval_spatial_size"] = [size, size]
    model = cfg.model.to("cuda")
    model.train(train)
    x = torch.randn(batch, 3, size, size, device="cuda")
    targets = None
    if train:
        targets = [{
            "labels": torch.tensor([1, 2], device="cuda"),
            "boxes": torch.tensor(
                [[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]], device="cuda"),
        } for _ in range(batch)]
    out = model(x, targets)
    shapes = {k: tuple(v.shape) for k, v in out.items() if torch.is_tensor(v)}
    enc = model.encoder
    print(f"{name:8s} size={size} batch={batch} train={train}")
    print(f"  detail_enabled={getattr(enc, 'detail_enabled', '?')} use_mita={getattr(enc, 'detail_use_mita', '?')}")
    print(f"  outputs={shapes}")
    if train:
        loss = sum(v.float().mean() for v in out.values() if torch.is_tensor(v))
        loss.backward()
        grads = sum(1 for p in model.parameters() if p.grad is not None)
        gamma = None
        if enc.detail_fusion is not None and hasattr(enc.detail_fusion, "gamma"):
            gamma = float(enc.detail_fusion.gamma.detach().cpu())
            gamma_grad = float(enc.detail_fusion.gamma.grad.detach().cpu()) if enc.detail_fusion.gamma.grad is not None else None
            print(f"  gamma={gamma} gamma_grad={gamma_grad}")
        print(f"  backward ok, grads={grads}")
    del model, out
    torch.cuda.empty_cache()


if __name__ == "__main__":
    run("P3F-B0", 640, 2, train=True)
    run("P3F-B1", 640, 2, train=True)
    run("P3F-A", 640, 2, train=True)
    run("P3F-A", 1280, 1, train=False)
    print("P3FREE_SMOKE_OK")
