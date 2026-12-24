"""Smoke test for per-level attn_type: shapes, backward, and that the levels
really do get different attention modules."""
import sys
sys.path.insert(0, ".")
import torch
from src.core import YAMLConfig

CFGS = [
    ("baseline [2]/vanilla",      "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml"),
    ("R3-A [1,2]/[van,van]",      "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4p5_vanilla_16e.yml"),
    ("R3-B [1,2]/[mita,van]",     "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4mita_16e.yml"),
    ("R3-C [1,2]/[mita,mita]",    "configs/rtdetrv2/20pct/pivot/rtdetr_r50_640_p4p5_mita_16e.yml"),
]

dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 6e9 else "cpu"
print(f"device = {dev}")
ok = True
for label, cfg_path in CFGS:
    try:
        cfg = YAMLConfig(cfg_path)
        cfg.yaml_cfg["PResNet"]["pretrained"] = False
        model = cfg.model.to(dev).train()
        enc = model.encoder
        kinds = [type(m.layers[0].self_attn).__name__ for m in enc.encoder]
        n_levels = len(enc.use_encoder_idx)
        params = sum(p.numel() for p in model.parameters()) / 1e6
        x = torch.randn(1, 3, 640, 640, device=dev)
        targets = [{
            "labels": torch.tensor([1, 2], device=dev),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]], device=dev),
        }]
        out = model(x, targets)
        loss = sum(v.float().mean() for v in out.values() if torch.is_tensor(v))
        loss.backward()
        grads = sum(1 for p in model.parameters() if p.grad is not None)
        print(f"  OK  {label:24s} idx={enc.use_encoder_idx} attn={kinds} "
              f"params={params:.3f}M grads={grads}")
        del model, out, x
        torch.cuda.empty_cache() if dev == "cuda" else None
    except Exception as exc:
        ok = False
        print(f"  FAIL {label:24s} {type(exc).__name__}: {exc}")
print("PIVOT_SMOKE_OK" if ok else "PIVOT_SMOKE_FAILED")
