"""Forward/backward smoke test for P3S-A (HybridEncoderP3Free + P3*)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.core import YAMLConfig

CONFIG = "configs/rtdetrv2/20pct/rtdetr_r50_640_p3sa_36e_anneal.yml"


def run(size, batch, train=False):
    cfg = YAMLConfig(CONFIG)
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
    print(f"P3S-A size={size} batch={batch} train={train}")
    print(f"  p3star_enabled={enc.p3star_enabled} pools={enc.p3star.global_attn.pool_size}")
    print(f"  out_channels={enc.out_channels} out_strides={enc.out_strides}")
    print(f"  outputs={shapes}")
    if train:
        loss = sum(v.float().mean() for v in out.values() if torch.is_tensor(v))
        loss.backward()
        grads = sum(1 for p in model.parameters() if p.grad is not None)
        gamma = float(enc.p3star.gamma.detach().cpu())
        ggrad = float(enc.p3star.gamma.grad.detach().cpu()) if enc.p3star.gamma.grad is not None else None
        print(f"  backward ok, grads={grads}, p3star_gamma={gamma}, gamma_grad={ggrad}")
    del model, out
    torch.cuda.empty_cache()


if __name__ == "__main__":
    run(640, 2, train=True)
    run(640, 2, train=False)
    run(1280, 1, train=False)
    print("P3SA_SMOKE_OK")
