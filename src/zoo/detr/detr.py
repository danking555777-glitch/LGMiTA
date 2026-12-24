"""DETR model wrapper: backbone -> transformer -> prediction dict."""
import torch
import torch.nn as nn

from ...core import register


__all__ = ["DETR"]


@register()
class DETR(nn.Module):
    __inject__ = ["backbone", "transformer"]

    def __init__(self, backbone: nn.Module, transformer: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.transformer = transformer

    def forward(self, x, targets=None):
        feats = self.backbone(x)
        return self.transformer(feats)
