"""Deformable self-attention for the HybridEncoder, used as the cheap baseline
for the P3 placement study.

Why this exists
---------------
The claim we want to test is "MiTA makes P3-level global context affordable".
That claim is only meaningful against the obvious cheaper alternative: a
Deformable-DETR style deformable attention encoder, whose cost is linear in the
number of tokens.  Without this baseline a reviewer can dismiss the whole P3
experiment with "just use multi-scale deformable attention".

The ``MSDeformableAttention`` class in ``rtdetrv2_decoder`` cannot be reused
here: it is written for the decoder's call convention (multi-level reference
points of shape ``[B, Nq, L, 4]`` produced by iterative box refinement) and
raises on the single-level encoder usage, as verified by
``tools/_test_msda.py``.  This module implements the same idea directly with
``F.grid_sample``, restricted to one feature level, which is all the encoder
needs.

Cost at P3 / 1280 (25600 tokens, 8 heads, 4 points): the sampling grid is
``8 x 25600 x 4`` locations, i.e. linear in N -- three orders of magnitude
cheaper than the ``N^2`` attention map of vanilla self-attention.
"""
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MSDeformAttnSelfAttention(nn.Module):
    """Single-level deformable self-attention.

    ``offsets`` and ``weights`` are predicted from (src + pos), which is what
    makes the sampling positions content-adaptive.  Both are zero-initialised,
    so at initialisation every point samples the token centre with uniform
    weight: the block starts close to an identity plus a learned projection,
    the same safe-init property the other blocks in this repo use.
    """

    def __init__(self, d_model, nhead, num_points=4, offset_scale=1.0, dropout=0.0):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = self.d_model // self.nhead
        self.num_points = int(num_points)
        self.offset_scale = float(offset_scale)

        self.query_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.offset_proj = nn.Linear(d_model, 2 * self.nhead * self.num_points)
        self.weight_proj = nn.Linear(d_model, self.nhead * self.num_points)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self):
        for layer in (self.query_proj, self.value_proj, self.out_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        # Zero offsets / weights => sample the token centre, uniform weights.
        nn.init.zeros_(self.offset_proj.weight)
        nn.init.zeros_(self.offset_proj.bias)
        nn.init.zeros_(self.weight_proj.weight)
        nn.init.zeros_(self.weight_proj.bias)

    def forward(self, x, pos=None, mask=None, spatial_shape=None, spatial_shapes=None):
        b, n, c = x.shape
        if spatial_shapes is not None:
            shapes = [tuple(s) for s in spatial_shapes]
            if len(shapes) != 1:
                raise ValueError("MSDeformAttnSelfAttention handles one level only")
            h, w = shapes[0]
        elif spatial_shape is not None:
            h, w = tuple(spatial_shape)
        else:
            side = int(round(n ** 0.5))
            h = w = side
        if int(h) * int(w) != n:
            raise ValueError(f"spatial shape {h}x{w} does not cover {n} tokens")

        x_in = x if pos is None else x + pos
        offsets = self.offset_proj(x_in).view(
            b, n, self.nhead, self.num_points, 2).tanh() * self.offset_scale
        weights = self.weight_proj(x_in).view(
            b, n, self.nhead, self.num_points).softmax(dim=-1)

        value = self.value_proj(x).view(b, n, self.nhead, self.head_dim)
        value = value.permute(0, 2, 3, 1).reshape(b * self.nhead, self.head_dim, h, w)

        # Token centres; align_corners=False maps [0, 1] to the whole image,
        # so (i + 0.5) / size is exactly the centre of token i.
        yy, xx = torch.meshgrid(
            (torch.arange(h, device=x.device, dtype=x.dtype) + 0.5) / h,
            (torch.arange(w, device=x.device, dtype=x.dtype) + 0.5) / w,
            indexing="ij")
        centres = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
        centres = centres.view(1, n, 1, 1, 2)
        normaliser = torch.tensor([w, h], device=x.device, dtype=x.dtype).view(1, 1, 1, 1, 2)
        locations = (centres + offsets.to(x.dtype) / normaliser).to(value.dtype)

        grid = locations.permute(0, 2, 1, 3, 4).reshape(
            b * self.nhead, n, self.num_points, 2)
        sampled = F.grid_sample(
            value, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

        weight_view = weights.permute(0, 2, 1, 3).reshape(
            b * self.nhead, 1, n, self.num_points).to(sampled.dtype)
        out = (sampled * weight_view).sum(dim=-1)
        out = out.view(b, self.nhead, self.head_dim, n).permute(0, 3, 1, 2).reshape(b, n, c)

        if mask is not None:
            out = out * (~mask).to(out.dtype).unsqueeze(-1)
        return self.dropout(self.out_proj(out))


__all__ = ["MSDeformAttnSelfAttention"]
