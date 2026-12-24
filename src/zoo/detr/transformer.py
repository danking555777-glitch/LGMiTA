"""DETR transformer with a swappable encoder self-attention.

The encoder layer is the same ``TransformerEncoderLayer`` used by RT-DETR's
AIFI block, so the two detectors differ only in where global attention sits
(6-layer encoder vs 1-layer AIFI + CNN fusion), not in the layer itself.

The decoder is the standard DETR decoder: vanilla self-attention + vanilla
cross-attention over the encoder memory. Classification heads emit
``num_classes`` logits; the criterion appends a fixed zero no-object logit so
DETR and RT-DETR share exactly the same CE loss.
"""
from typing import Optional

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..rtdetr.hybrid_encoder import (
    HybridEncoder,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from ...core import register


__all__ = ["DETRTransformer", "DETRDecoderLayer", "DETRDecoder"]


class DETRDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=1024, dropout=0.0,
                 normalize_before=False):
        super().__init__()
        self.normalize_before = normalize_before
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = F.relu

    def forward(self, tgt, memory, query_pos, pos):
        tgt2 = self.norm1(tgt) if self.normalize_before else tgt
        q = k = tgt2 + query_pos
        attn, _ = self.self_attn(q, k, tgt2, need_weights=False)
        tgt = tgt + self.dropout1(attn)
        if not self.normalize_before:
            tgt = self.norm1(tgt)

        tgt2 = self.norm2(tgt) if self.normalize_before else tgt
        q = tgt2 + query_pos
        kv = memory + pos
        attn, _ = self.cross_attn(q, kv, memory, need_weights=False)
        tgt = tgt + self.dropout2(attn)
        if not self.normalize_before:
            tgt = self.norm2(tgt)

        tgt2 = self.norm3(tgt) if self.normalize_before else tgt
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        if not self.normalize_before:
            tgt = self.norm3(tgt)
        return tgt


class DETRDecoder(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_layers=6,
                 dim_feedforward=1024, dropout=0.0, num_queries=300,
                 num_classes=80, normalize_before=False):
        super().__init__()
        self.d_model = d_model
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.layers = nn.ModuleList([
            DETRDecoderLayer(
                d_model, nhead, dim_feedforward, dropout, normalize_before)
            for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.query_embed = nn.Embedding(num_queries, d_model)
        # num_classes + 1: the last logit is a learnable no-object class,
        # as in the original DETR. This lets matched and unmatched queries
        # separate cleanly instead of all logits being pushed negative.
        self.class_embed = nn.Linear(d_model, num_classes + 1)
        self.bbox_embed = MLP(d_model, d_model, 4, 3)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.query_embed.weight)
        nn.init.xavier_uniform_(self.class_embed.weight)
        nn.init.constant_(self.class_embed.bias, 0.0)
        # original DETR: zero-init the final box layer so the initial
        # prediction is (0.5, 0.5, 0, 0) and the GIoU loss starts stable
        nn.init.constant_(self.bbox_embed.layers[-1].weight, 0.0)
        nn.init.constant_(self.bbox_embed.layers[-1].bias, 0.0)

    def forward(self, memory, pos, aux_loss=True):
        b = memory.shape[0]
        tgt = torch.zeros(b, self.num_queries, self.d_model,
                          device=memory.device, dtype=memory.dtype)
        query_pos = self.query_embed.weight.unsqueeze(0).expand(b, -1, -1)

        hs = []
        for layer in self.layers:
            tgt = layer(tgt, memory, query_pos, pos)
            hs.append(self.norm(tgt))
        hs = torch.stack(hs)  # [L, B, Q, C]

        logits = self.class_embed(hs)
        boxes = self.bbox_embed(hs).sigmoid()
        # keep boxes in cxcywh normalized form, matching RT-DETR

        out = {"pred_logits": logits[-1], "pred_boxes": boxes[-1]}
        if self.training and aux_loss:
            out["aux_outputs"] = [
                {"pred_logits": l, "pred_boxes": bx}
                for l, bx in zip(logits[:-1], boxes[:-1])]
        return out


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList([
            nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)])
        self.num_layers = num_layers

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


@register()
class DETRTransformer(nn.Module):
    __share__ = ["num_classes", "eval_spatial_size"]

    def __init__(self,
                 in_channels=(2048,),
                 hidden_dim=256,
                 nhead=8,
                 num_encoder_layers=6,
                 num_decoder_layers=6,
                 dim_feedforward=1024,
                 dropout=0.0,
                 attn_type="vanilla",
                 mita_pool_size=5,
                 mita_topk=16,
                 num_queries=300,
                 num_classes=80,
                 eval_spatial_size=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.eval_spatial_size = eval_spatial_size

        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels[-1], hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
        )

        encoder_layer = TransformerEncoderLayer(
            hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            attn_type=attn_type,
            mita_pool_size=mita_pool_size,
            mita_topk=mita_topk,
        )
        self.encoder = TransformerEncoder(
            encoder_layer, num_encoder_layers, norm=nn.LayerNorm(hidden_dim))

        self.decoder = DETRDecoder(
            hidden_dim,
            nhead=nhead,
            num_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            num_queries=num_queries,
            num_classes=num_classes,
        )

    @staticmethod
    def _sincos_pos_embed(h, w, embed_dim, temperature=10000.0):
        # match DETR's PositionEmbeddingSine(normalize=True): coordinates in
        # [0, 2*pi]. The AIFI grid-index variant is fine for one layer, but a
        # 6-layer global encoder needs the same frequency layout as DETR.
        grid_w = (torch.arange(w, dtype=torch.float32) + 0.5) / w * 2.0 * math.pi
        grid_h = (torch.arange(h, dtype=torch.float32) + 0.5) / h * 2.0 * math.pi
        grid_h, grid_w = torch.meshgrid(grid_h, grid_w, indexing="ij")
        assert embed_dim % 4 == 0, "embed_dim must be divisible by 4"
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1.0 / (temperature ** omega)
        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]
        return torch.cat(
            [out_h.sin(), out_h.cos(), out_w.sin(), out_w.cos()], dim=1)[None]

    def forward(self, feats):
        src = feats[-1] if isinstance(feats, (list, tuple)) else feats
        b, _, h, w = src.shape

        memory = self.input_proj(src)
        memory = memory.flatten(2).permute(0, 2, 1)

        pos = self._sincos_pos_embed(h, w, self.hidden_dim)
        pos = pos.to(device=src.device, dtype=memory.dtype)
        if pos.shape[0] == 1 and b > 1:
            pos = pos.expand(b, -1, -1)

        memory = self.encoder(
            memory, src_mask=None, pos_embed=pos, spatial_shape=(h, w))
        return self.decoder(memory, pos)
