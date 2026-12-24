"""P3-free HR-LGMiTA encoder for RT-DETR.

The original RT-DETR hybrid encoder uses three feature levels (P3/P4/P5).  This
module keeps only P4 and P5 and replaces the missing P3 detail with an explicit
high-resolution branch taken from the backbone's stride-4 feature C2:

    C2 -> DetailBranch -> D4 (stride 16)
    P4' = CSPRep(concat(P4, D4)) + gamma * global_scale * MiTA(Q=P4, KV=[D4, P4])
    P4'' = CCFM top-down fusion of P5 with P4'
    P5'' = CCFM bottom-up fusion of P4'' with P5

The decoder therefore receives two memory levels only.  ``detail_enabled`` and
``detail_use_mita`` make the P3-free baseline (B0), the local-detail-only
variant (B1), and the full model (A) different configurations of the same
class.
"""
from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hybrid_encoder import (
    ConvNormLayer,
    CSPRepLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from .mita_fusion import _build_2d_sincos
from .mita_self_attention import MiTACrossAttention
from .utils import get_activation
from ...core import register


__all__ = ["DetailBranch", "DetailFusionBlock", "P3StarBlock", "HybridEncoderP3Free"]


class _DepthwiseSeparableBlock(nn.Module):
    """Cheap local block for the stride-4 detail branch."""

    def __init__(self, channels: int, act: str = "silu") -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            channels, channels, 3, 1, padding=1, groups=channels, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.pw = nn.Conv2d(channels, channels, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = get_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.dw(x)))
        y = self.act(self.bn2(self.pw(y)))
        return y


class DetailBranch(nn.Module):
    """Extract high-resolution detail from C2 (stride 4) and align it to P4."""

    def __init__(
        self,
        in_channels: int = 256,
        channels: int = 64,
        depth: int = 2,
        downsample_factor: int = 4,
        act: str = "silu",
    ) -> None:
        super().__init__()
        if downsample_factor not in (2, 4, 8):
            raise ValueError("downsample_factor must be 2, 4 or 8")
        self.channels = int(channels)
        self.downsample_factor = int(downsample_factor)

        self.stem = ConvNormLayer(
            in_channels, self.channels, 1, 1, act=act
        )
        self.blocks = nn.Sequential(
            *[_DepthwiseSeparableBlock(self.channels, act=act) for _ in range(int(depth))]
        )
        downs = []
        factor = self.downsample_factor
        while factor > 1:
            downs.append(
                ConvNormLayer(self.channels, self.channels, 3, 2, act=act)
            )
            factor //= 2
        self.downsample = nn.Sequential(*downs)

    def forward(self, x: torch.Tensor, return_d3: bool = False):
        x = self.stem(x)
        x = self.blocks(x)
        if not return_d3:
            return self.downsample(x)
        if self.downsample_factor != 4:
            raise ValueError("return_d3 requires downsample_factor=4 (D3 at stride 8)")
        d3 = self.downsample[0](x)
        d4 = self.downsample[1](d3)
        return d3, d4


class DetailFusionBlock(nn.Module):
    """LG-MiTA-style fusion of one coarse P4 map with a detail D4 map.

    Local branch: ``CSPRep(concat(P4, D4))``.
    Global branch (optional): ``MiTA_cross(Q=P4, KV=[D4, P4])`` with a
    zero-initialized scalar gate, matching the LG-MiTA injection pattern.
    """

    def __init__(
        self,
        channels: int = 256,
        detail_channels: int = 64,
        nhead: int = 8,
        local_blocks: int = 2,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        pool_size: int = 5,
        topk: int = 16,
        use_mita_global: bool = True,
        global_scale: float = 0.1,
        gamma_init: float = 0.0,
        act: str = "silu",
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.detail_channels = int(detail_channels)
        self.use_mita_global = bool(use_mita_global)
        self.global_scale = float(global_scale)

        self.local = CSPRepLayer(
            channels + detail_channels,
            channels,
            num_blocks=int(local_blocks),
            act=act,
        )

        if self.use_mita_global:
            self.norm_q = nn.LayerNorm(channels)
            self.norm_kv = nn.LayerNorm(channels)
            self.norm_g = nn.LayerNorm(channels)
            # project the low-channel detail map into the hidden width before
            # it is used as MiTA key/value tokens
            self.detail_proj = nn.Conv2d(detail_channels, channels, 1, bias=False)
            self.global_attn = MiTACrossAttention(
                channels,
                nhead,
                pool_size=pool_size,
                topk=topk,
                dropout=dropout,
                router_source="memory",
            )
            self.level_embed = nn.Parameter(torch.zeros(2, 1, channels))
            if dim_feedforward and dim_feedforward > 0:
                self.ffn = nn.Sequential(
                    nn.Linear(channels, dim_feedforward),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(dim_feedforward, channels),
                )
            else:
                self.ffn = None
            self.gamma = nn.Parameter(torch.full((1,), float(gamma_init)))

    def forward(self, p4: torch.Tensor, d4: torch.Tensor) -> torch.Tensor:
        if p4.shape[-2:] != d4.shape[-2:]:
            raise ValueError(
                f"detail and P4 spatial sizes differ: {tuple(d4.shape)} vs {tuple(p4.shape)}"
            )
        local = self.local(torch.cat([p4, d4], dim=1))
        if not self.use_mita_global:
            return local

        b, c, h, w = p4.shape
        q = p4.flatten(2).transpose(1, 2)       # [B, N4, C]
        kv_d = self.detail_proj(d4).flatten(2).transpose(1, 2)  # [B, N4, C]
        kv_p = q                                 # [B, N4, C]
        q = q + self.level_embed[1]
        kv_d = kv_d + self.level_embed[0]
        kv_p = kv_p + self.level_embed[1]

        pos = _build_2d_sincos(h, w, c, device=q.device, dtype=q.dtype)
        kv = torch.cat([kv_d, kv_p], dim=1)
        kv_pos = torch.cat([pos, pos], dim=1)

        y = self.global_attn(
            self.norm_q(q),
            self.norm_kv(kv),
            query_pos=pos,
            key_value_pos=kv_pos,
            spatial_shapes=[(h, w), (h, w)],
        )
        if self.ffn is not None:
            y = y + self.ffn(self.norm_g(y))
        else:
            y = self.norm_g(y)
        y = y.transpose(1, 2).reshape(b, c, h, w)
        return local + self.gamma * (self.global_scale * y)


@register()
class P3StarBlock(nn.Module):
    """Rebuild a stride-8 P3* memory from D3 and the final P4 map.

    The block is intentionally decoder-only: it never writes back into P4/P5.
    It mirrors the P4 DetailFusion design:

    local  = Conv3x3(D3)
    global = FFN(MiTA(Q=D3p, KV=[D3p, P4b])) + residual
    P3*    = local + gamma * global_scale * global

    D3p is the 1x1 projection of D3 used for both the query and its D3 keys.
    Level 0 is D3, level 1 is P4b; pool sizes can be finer on D3 (default
    ``(8, 5)``), matching the landmark-granularity plan.
    """

    def __init__(
        self,
        channels: int = 256,
        detail_channels: int = 64,
        nhead: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.0,
        pool_size=(8, 5),
        topk: int = 32,
        global_scale: float = 0.1,
        gamma_init: float = 0.0,
        act: str = "silu",
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.detail_channels = int(detail_channels)
        self.global_scale = float(global_scale)
        self.pool_size = pool_size

        self.local = ConvNormLayer(
            self.detail_channels, self.channels, 3, 1, act=act
        )
        self.norm_q = nn.LayerNorm(self.channels)
        self.norm_kv = nn.LayerNorm(self.channels)
        self.norm_g = nn.LayerNorm(self.channels)
        self.detail_proj = nn.Conv2d(self.detail_channels, self.channels, 1, bias=False)
        self.global_attn = MiTACrossAttention(
            self.channels,
            nhead,
            pool_size=pool_size,
            topk=topk,
            dropout=dropout,
            router_source="memory",
        )
        self.level_embed = nn.Parameter(torch.zeros(2, 1, self.channels))
        if dim_feedforward and dim_feedforward > 0:
            self.ffn = nn.Sequential(
                nn.Linear(self.channels, dim_feedforward),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim_feedforward, self.channels),
            )
        else:
            self.ffn = None
        self.gamma = nn.Parameter(torch.full((1,), float(gamma_init)))

    def forward(self, d3: torch.Tensor, p4: torch.Tensor) -> torch.Tensor:
        b, c_in, h3, w3 = d3.shape
        h4, w4 = p4.shape[-2:]
        if c_in != self.detail_channels:
            raise ValueError(
                f"P3* expects D3 with {self.detail_channels} channels, got {c_in}"
            )
        if p4.shape[0] != b or (h4, w4) != (h3 // 2, w3 // 2):
            raise ValueError(
                f"P3* expects P4 at half the D3 grid: d3={(h3, w3)} p4={(h4, w4)}"
            )
        if p4.shape[1] != self.channels:
            raise ValueError(
                f"P3* expects P4 with {self.channels} channels, got {p4.shape[1]}"
            )

        local = self.local(d3)
        d3p = self.detail_proj(d3)
        q = d3p.flatten(2).transpose(1, 2)          # [B, N3, C]
        kv_d = q
        kv_p = p4.flatten(2).transpose(1, 2)        # [B, N4, C]

        # Level 0: D3; level 1: final P4b.
        q = q + self.level_embed[0]
        kv_d = kv_d + self.level_embed[0]
        kv_p = kv_p + self.level_embed[1]

        pos3 = _build_2d_sincos(h3, w3, self.channels, device=q.device, dtype=q.dtype)
        pos4 = _build_2d_sincos(h4, w4, self.channels, device=q.device, dtype=q.dtype)
        kv = torch.cat([kv_d, kv_p], dim=1)
        kv_pos = torch.cat([pos3, pos4], dim=1)

        y = self.global_attn(
            self.norm_q(q),
            self.norm_kv(kv),
            query_pos=pos3,
            key_value_pos=kv_pos,
            spatial_shapes=[(h3, w3), (h4, w4)],
        )
        if self.ffn is not None:
            y = y + self.ffn(self.norm_g(y))
        else:
            y = self.norm_g(y)
        y = y.transpose(1, 2).reshape(b, self.channels, h3, w3)
        return local + self.gamma * (self.global_scale * y)


@register()
class HybridEncoderP3Free(nn.Module):
    """Two-level hybrid encoder (P4/P5) with an optional C2 detail branch."""

    __share__ = ["eval_spatial_size"]

    def __init__(
        self,
        in_channels=[1024, 2048],
        feat_strides=[16, 32],
        hidden_dim=256,
        nhead=8,
        dim_feedforward=1024,
        dropout=0.0,
        enc_act="gelu",
        use_encoder_idx=[1],
        num_encoder_layers=1,
        pe_temperature=10000,
        expansion=1.0,
        depth_mult=1.0,
        act="silu",
        eval_spatial_size=None,
        attn_type="vanilla",
        mita_pool_size=5,
        mita_topk=16,
        msda_points=4,
        detail_enabled=True,
        detail_in_channels=256,
        detail_dim=64,
        detail_depth=2,
        detail_downsample=4,
        detail_local_blocks=2,
        detail_ffn=1024,
        detail_pool_size=5,
        detail_topk=16,
        detail_use_mita=True,
        detail_global_scale=0.1,
        detail_gamma_init=0.0,
        p3star_enabled=False,
        p3star_ffn=512,
        p3star_pool_sizes=(8, 5),
        p3star_topk=32,
        p3star_global_scale=0.1,
        p3star_gamma_init=0.0,
    ):
        super().__init__()
        if len(in_channels) != 2:
            raise ValueError("HybridEncoderP3Free expects exactly two level channels (P4, P5)")
        self.in_channels = list(in_channels)
        self.feat_strides = list(feat_strides)
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = list(use_encoder_idx)
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.p3star_enabled = bool(p3star_enabled)
        if self.p3star_enabled and not bool(detail_enabled):
            raise ValueError("p3star_enabled=True requires detail_enabled=True")
        if self.p3star_enabled and int(detail_downsample) != 4:
            raise ValueError("p3star_enabled=True requires detail_downsample=4 (D3 at stride 8)")
        self.out_channels = [hidden_dim for _ in range(3 if self.p3star_enabled else len(in_channels))]
        self.out_strides = [8, 16, 32] if self.p3star_enabled else list(feat_strides)
        self.detail_enabled = bool(detail_enabled)
        self.detail_use_mita = bool(detail_use_mita)

        # channel projection for P4/P5 (the last two backbone features)
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            self.input_proj.append(
                nn.Sequential(
                    OrderedDict(
                        [
                            ("conv", nn.Conv2d(in_channel, hidden_dim, 1, bias=False)),
                            ("norm", nn.BatchNorm2d(hidden_dim)),
                        ]
                    )
                )
            )

        # optional C2 detail branch
        if self.detail_enabled:
            self.detail_branch = DetailBranch(
                in_channels=detail_in_channels,
                channels=detail_dim,
                depth=detail_depth,
                downsample_factor=detail_downsample,
                act=act,
            )
            self.detail_fusion = DetailFusionBlock(
                channels=hidden_dim,
                detail_channels=detail_dim,
                nhead=nhead,
                local_blocks=detail_local_blocks,
                dim_feedforward=detail_ffn,
                dropout=dropout,
                pool_size=detail_pool_size,
                topk=detail_topk,
                use_mita_global=self.detail_use_mita,
                global_scale=detail_global_scale,
                gamma_init=detail_gamma_init,
                act=act,
            )
        else:
            self.detail_branch = None
            self.detail_fusion = None

        self.p3star = None
        if self.p3star_enabled:
            self.p3star = P3StarBlock(
                channels=hidden_dim,
                detail_channels=detail_dim,
                nhead=nhead,
                dim_feedforward=p3star_ffn,
                dropout=dropout,
                pool_size=p3star_pool_sizes,
                topk=p3star_topk,
                global_scale=p3star_global_scale,
                gamma_init=p3star_gamma_init,
                act=act,
            )

        # AIFI encoder (normally only on P5, index 1 of the two-level stack)
        attn_types = (
            list(attn_type) if isinstance(attn_type, (list, tuple)) else [attn_type] * len(self.use_encoder_idx)
        )
        if len(attn_types) != len(self.use_encoder_idx):
            raise ValueError("attn_type length must match use_encoder_idx")
        self.attn_types = attn_types
        self.encoder = nn.ModuleList()
        for level_attn_type in attn_types:
            encoder_layer = TransformerEncoderLayer(
                hidden_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=enc_act,
                attn_type=level_attn_type,
                mita_pool_size=mita_pool_size,
                mita_topk=mita_topk,
                msda_points=msda_points,
            )
            self.encoder.append(
                TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers)
            )

        # CCFM: only the single P5->P4 and single P4->P5 fusion remain.
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.lateral_convs.append(
                ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act)
            )
            self.fpn_blocks.append(
                CSPRepLayer(
                    hidden_dim * 2,
                    hidden_dim,
                    round(3 * depth_mult),
                    act=act,
                    expansion=expansion,
                )
            )
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            self.pan_blocks.append(
                CSPRepLayer(
                    hidden_dim * 2,
                    hidden_dim,
                    round(3 * depth_mult),
                    act=act,
                    expansion=expansion,
                )
            )

        self._reset_parameters()

    def _reset_parameters(self):
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride,
                    self.eval_spatial_size[0] // stride,
                    self.hidden_dim,
                    self.pe_temperature,
                )
                self.register_buffer(f"pos_embed{idx}", pos_embed, persistent=False)

    @staticmethod
    def build_2d_sincos_position_embedding(
        w: int, h: int, embed_dim: int = 256, temperature: float = 10000.0
    ):
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_h, grid_w = torch.meshgrid(grid_h, grid_w, indexing="ij")
        assert embed_dim % 4 == 0
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1.0 / (temperature ** omega)
        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]
        return torch.cat(
            [out_h.sin(), out_h.cos(), out_w.sin(), out_w.cos()], dim=1
        )[None]

    def forward(self, feats):
        # Accept [C4, C5] (detail disabled) or [C2, C4, C5] (detail enabled).
        if len(feats) == len(self.in_channels) + 1:
            detail_feat = feats[0]
            level_feats = feats[1:]
        elif len(feats) == len(self.in_channels):
            detail_feat = None
            level_feats = feats
        else:
            raise ValueError(
                f"expected {len(self.in_channels)} or {len(self.in_channels) + 1} "
                f"feature maps, got {len(feats)}"
            )
        if self.detail_enabled and detail_feat is None:
            raise ValueError("detail_enabled=True requires C2 as the first feature")
        if self.detail_enabled:
            if detail_feat.shape[1] != self.detail_branch.stem.conv.in_channels:
                raise ValueError(
                    f"detail input channels {detail_feat.shape[1]} != "
                    f"{self.detail_branch.stem.conv.in_channels}"
                )

        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(level_feats)]

        # intra-scale self-attention (normally P5)
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature
                    ).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f"pos_embed{enc_ind}", None)
                memory = self.encoder[i](
                    src_flatten, pos_embed=pos_embed, spatial_shape=(h, w)
                )
                proj_feats[enc_ind] = (
                    memory.permute(0, 2, 1)
                    .reshape(-1, self.hidden_dim, h, w)
                    .contiguous()
                )

        p4, p5 = proj_feats[0], proj_feats[1]

        d3 = None
        if self.detail_enabled:
            if self.p3star_enabled:
                d3, d4 = self.detail_branch(detail_feat, return_d3=True)
            else:
                d4 = self.detail_branch(detail_feat)
            p4 = self.detail_fusion(p4, d4)

        # top-down: P5 -> P4, then bottom-up: P4 -> P5
        p5_lateral = self.lateral_convs[0](p5)
        p4_up = F.interpolate(p5_lateral, scale_factor=2.0, mode="nearest")
        p4_out = self.fpn_blocks[0](torch.cat([p4_up, p4], dim=1))

        p4_down = self.downsample_convs[0](p4_out)
        p5_out = self.pan_blocks[0](torch.cat([p4_down, p5_lateral], dim=1))

        if self.p3star_enabled:
            p3star = self.p3star(d3, p4_out)
            return [p3star, p4_out, p5_out]
        return [p4_out, p5_out]
