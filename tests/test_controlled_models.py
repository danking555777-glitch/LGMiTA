"""Smoke test for the controlled DETR / RT-DETR comparison configs.

Builds each of the four configs, runs forward + criterion + backward, then an
eval forward through the postprocessor. Verifies that all four models expose
the same prediction interface and that the shared CE criterion accepts both.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.core import YAMLConfig


CONFIGS = [
    "configs/controlled/detr_r50_640_vanilla.yml",
    "configs/controlled/detr_r50_640_mita.yml",
    "configs/controlled/rtdetr_r50_640_vanilla.yml",
    "configs/controlled/rtdetr_r50_640_mita.yml",
]


def make_targets(device, batch=2):
    targets = []
    for i in range(batch):
        targets.append({
            "labels": torch.tensor([1, 7], device=device),
            "boxes": torch.tensor(
                [[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]], device=device),
        })
    return targets


def run(cfg_path, size=640, batch=2):
    cfg = YAMLConfig(cfg_path)
    cfg.yaml_cfg["PResNet"]["pretrained"] = False
    model = cfg.model.cuda()
    criterion = cfg.criterion.cuda()
    postprocessor = cfg.postprocessor.cuda()

    n_params = sum(p.numel() for p in model.parameters())
    model.train()
    x = torch.randn(batch, 3, size, size, device="cuda")
    targets = make_targets(x.device, batch)

    out = model(x, targets)
    assert "pred_logits" in out and "pred_boxes" in out, out.keys()
    loss_dict = criterion(out, targets)
    loss = sum(loss_dict.values())
    loss.backward()

    grads = sum(1 for p in model.parameters() if p.grad is not None)
    model.eval()
    with torch.no_grad():
        out_eval = model(x)
        results = postprocessor(
            out_eval, torch.full((batch, 2), size, device="cuda"))
    n_det = len(results[0]["scores"])
    assert n_det == 300, n_det
    assert results[0]["labels"].min() >= 0

    print(f"{Path(cfg_path).name:34s} params={n_params:,} "
          f"loss={loss.item():6.2f} keys={sorted(loss_dict)[:4]} "
          f"grads={grads} dets={n_det} aux={len(out.get('aux_outputs', []))} "
          f"enc_aux={len(out.get('enc_aux_outputs', []))}")

    del model, criterion, out, loss
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for path in CONFIGS:
        run(path)
    print("CONTROLLED_SMOKE_OK")
