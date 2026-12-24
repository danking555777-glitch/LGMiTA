#!/usr/bin/env python
"""Evaluate a RT-DETR checkpoint with an explicit COCO AP_tiny bucket.

COCO's standard summary does not include AP for area < 16^2.  This script uses
faster-coco-eval with four explicit area ranges:

    tiny   : [0, 16^2]
    small  : [16^2, 32^2]   (note: this is AP for 16-32, not standard APS)
    medium : [32^2, 96^2]
    large  : [96^2, inf]

The final dictionary keeps standard AP/AP50/AP75 plus AP_tiny, AP_small_16_32,
AR_tiny, etc.

Usage:
  python tools/eval_ap_tiny.py \
    --config configs/rtdetrv2/20pct/p3/..yml \
    --ckpt output/.../last.pth --out output/.../ap_tiny.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from faster_coco_eval.utils.pytorch import FasterCocoEvaluator  # noqa: E402
from src.core import YAMLConfig  # noqa: E402
from src.data import get_coco_api_from_dataset  # noqa: E402
from src.solver.det_engine import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ema", action="store_true", default=True)
    args = ap.parse_args()

    device = torch.device(args.device)
    cfg = YAMLConfig(args.config)
    cfg.yaml_cfg["PResNet"]["pretrained"] = False
    model = cfg.model.to(device).eval()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt.get("ema", {}).get("module", None) if args.ema else None
    if state is None:
        state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[load] missing={len(missing)} unexpected={len(unexpected)}")
    for p in model.parameters():
        p.requires_grad_(False)

    dataset = cfg.val_dataloader.dataset
    coco_gt = get_coco_api_from_dataset(dataset)
    ranges = {
        "tiny": [0, 16 ** 2],
        "small": [16 ** 2, 32 ** 2],
        "medium": [32 ** 2, 96 ** 2],
        "large": [96 ** 2, 1e10],
    }
    evaluator = FasterCocoEvaluator(coco_gt, ["bbox"], ranges=ranges)
    stats, _ = evaluate(model, cfg.criterion, cfg.postprocessor,
                        cfg.val_dataloader, evaluator, device)
    d = evaluator.coco_eval["bbox"].stats_as_dict
    out = {
        "config": args.config,
        "ckpt": args.ckpt,
        "ranges": ranges,
        "stats_as_dict": d,
        "standard_stats_from_evaluator": {
            "AP_all": d.get("AP_all"),
            "AP_50": d.get("AP_50"),
            "AP_75": d.get("AP_75"),
            "AP_tiny": d.get("AP_tiny"),
            "AP_small_16_32": d.get("AP_small"),
            "AP_medium": d.get("AP_medium"),
            "AP_large": d.get("AP_large"),
            "AR_tiny": d.get("AR_tiny"),
            "AR_small_16_32": d.get("AR_small"),
            "AR_medium": d.get("AR_medium"),
            "AR_large": d.get("AR_large"),
        },
        "raw_eval_stats": stats,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"), indent=2)
    print("\nAP/AR (custom ranges):")
    for k, v in out["standard_stats_from_evaluator"].items():
        print(f"  {k}: {v}")
    if args.out:
        print("wrote", args.out)


if __name__ == "__main__":
    main()
