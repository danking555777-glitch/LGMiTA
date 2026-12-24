"""MiTA-based cross-scale fusion block for RT-DETR's CCFM.

This replaces one ``CSPRepLayer`` in CCFM (by default ``fpn_blocks[0]``) with
a joint MiTA self-attention over the two levels that are being fused:

    x_high: upsampled S5 at S4 resolution, [B, C, H, W]
    x_low:  S4,                              [B, C, H, W]

Both levels are flattened to token sequences, tagged with a learned level
embedding and a 2D sine position embedding, concatenated, and processed by
one MiTA self-attention layer (+ optional FFN).  The S4 half of the output is
reshaped back to ``[B, C, H, W]`` and added to the original S4 feature as a
residual.  The output projection is zero-initialized, so at initialization the
block is an identity on S4 and cannot damage the pretrained decoder queries.

The rest of CCFM (lateral 1x1 convs, upsampling, downsampling, other fusion
blocks) remains unchanged and stays CNN-based.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .mita_self_attention import MiTACrossAttention, MiTASelfAttention


def _build_2d_sincos(
    height: int,
    width: int,
    dim: int,
    temperature: float = 10000.0,
    device=None,
    dtype=None,
) -> torch.Tensor:
    """Return ``[1, H*W, dim]`` 2D sine-cosine encodings.

    Matches the row-major layout used by ``HybridEncoder``'s AIFI position
    embedding, so features flattened with ``flatten(2).transpose(1, 2)`` line
    up with the encodings.
    """
    if dim % 4 != 0:
        raise ValueError("dim must be divisible by 4 for 2D sincos encoding")
    grid_w = torch.arange(width, dtype=torch.float32, device=device)
    grid_h = torch.arange(height, dtype=torch.float32, device=device)
    grid_h, grid_w = torch.meshgrid(grid_h, grid_w, indexing="ij")
    pos_dim = dim // 4
    omega = torch.arange(pos_dim, dtype=torch.float32, device=device) / pos_dim
    omega = 1.0 / (temperature ** omega)
    out_w = grid_w.flatten()[..., None] @ omega[None]
    out_h = grid_h.flatten()[..., None] @ omega[None]
    pos = torch.cat(
        [out_h.sin(), out_h.cos(), out_w.sin(), out_w.cos()], dim=1
    )[None]
    return pos.to(dtype=dtype or torch.float32)


class MiTAFusionBlock(nn.Module):
    """Joint MiTA attention over two feature levels.

    Args:
        channels: feature width (256 in RT-DETR).
        nhead: attention heads.
        dim_feedforward: FFN width; 0 disables the FFN.
        dropout: dropout on attention output and FFN.
        pool_size: landmark grid size per level (5 -> 25 landmarks/level).
        topk: reusable top-k key/value pairs per landmark.
        level_embed: add a learned per-level embedding.
        zero_init: zero-init the output projection (identity at init).
    """

    def __init__(
        self,
        channels: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        pool_size: int = 5,
        topk: int = 16,
        level_embed: bool = True,
        zero_init: bool = True,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.nhead = int(nhead)
        self.pool_size = int(pool_size)
        self.topk = int(topk)
        self.level_embed_enabled = bool(level_embed)

        self.norm1 = nn.LayerNorm(channels)
        self.attn = MiTASelfAttention(
            channels, nhead, pool_size=pool_size, topk=topk, dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)

        if dim_feedforward and dim_feedforward > 0:
            self.norm2 = nn.LayerNorm(channels)
            self.ffn = nn.Sequential(
                nn.Linear(channels, dim_feedforward),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim_feedforward, channels),
            )
        else:
            self.norm2 = None
            self.ffn = None

        if self.level_embed_enabled:
            # [level, 1, C], broadcast over tokens.
            self.level_embed = nn.Parameter(torch.zeros(2, 1, channels))
        else:
            self.register_parameter("level_embed", None)

        self.out_proj = nn.Linear(channels, channels)
        if zero_init:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        else:
            nn.init.xavier_uniform_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def _sincos_for(self, height: int, width: int, x: torch.Tensor) -> torch.Tensor:
        pos = _build_2d_sincos(
            height,
            width,
            self.channels,
            device=x.device,
            dtype=x.dtype,
        )
        return pos

    def forward(self, x_high: torch.Tensor, x_low: torch.Tensor) -> torch.Tensor:
        """Fuse two ``[B, C, H, W]`` maps and return ``[B, C, H, W]``."""
        if x_high.shape != x_low.shape:
            raise ValueError(
                "MiTAFusionBlock expects x_high and x_low to have the same "
                f"shape, got {tuple(x_high.shape)} vs {tuple(x_low.shape)}"
            )
        b, c, height, width = x_low.shape
        if c != self.channels:
            raise ValueError(
                f"expected {self.channels} channels, got {c}"
            )

        high = x_high.flatten(2).transpose(1, 2)  # [B, N, C]
        low = x_low.flatten(2).transpose(1, 2)    # [B, N, C]
        n = height * width

        if self.level_embed_enabled:
            high = high + self.level_embed[0]
            low = low + self.level_embed[1]

        tokens = torch.cat([high, low], dim=1)  # [B, 2N, C]
        pos = self._sincos_for(height, width, tokens)
        pos = torch.cat([pos, pos], dim=1)      # [1, 2N, C]

        attn_in = self.norm1(tokens)
        attn_out = self.attn(
            attn_in,
            pos=pos,
            spatial_shapes=[(height, width), (height, width)],
        )
        tokens = tokens + self.dropout(attn_out)

        if self.ffn is not None:
            tokens = tokens + self.ffn(self.norm2(tokens))

        low_out = tokens[:, n:]                 # S4 half
        low_out = self.dropout(self.out_proj(low_out))
        low_out = low_out + x_low.flatten(2).transpose(1, 2)
        return low_out.transpose(1, 2).reshape(b, c, height, width)


class LGMiTAFusionBlock(nn.Module):
    """Local-Global fusion for the C5+C4 block.

    The original CCFM fusion is kept as a local CNN branch.  A MiTA
    cross-attention branch adds global context from the *original* S5 tokens
    (20x20 at 640) and the S4 tokens (40x40 at 640).  The two branches are
    combined with a learnable gate:

        y = y_local + gamma * global_scale * y_global

    ``gamma`` starts at 0, so the block is exactly the original CSPRep at
    initialization.  ``y_global`` is deliberately *not* zero-initialized:
    otherwise both gamma and the global branch would receive zero gradient
    and the branch would never start learning.
    """

    def __init__(
        self,
        local_block: nn.Module,
        channels: int = 256,
        nhead: int = 8,
        global_ffn: int = 1024,
        dropout: float = 0.0,
        pool_size: int = 5,
        topk: int = 16,
        level_embed: bool = True,
        gamma_init: float = 0.0,
        global_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.local_block = local_block
        self.channels = int(channels)
        self.global_scale = float(global_scale)

        self.norm_q = nn.LayerNorm(channels)
        self.norm_kv = nn.LayerNorm(channels)
        self.norm_g = nn.LayerNorm(channels)
        self.global_attn = MiTACrossAttention(
            channels,
            nhead,
            pool_size=pool_size,
            topk=topk,
            dropout=dropout,
            router_source="memory",
        )

        if global_ffn and global_ffn > 0:
            self.ffn = nn.Sequential(
                nn.Linear(channels, global_ffn),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(global_ffn, channels),
            )
        else:
            self.ffn = None

        if level_embed:
            self.level_embed = nn.Parameter(torch.zeros(2, 1, channels))
        else:
            self.register_parameter("level_embed", None)

        # gamma=0 gives exact identity to the local branch at init.  The
        # global branch output stays non-zero, so gamma receives gradient.
        self.gamma = nn.Parameter(torch.full((1,), float(gamma_init)))

    def forward(self, x_high: torch.Tensor, x_low: torch.Tensor) -> torch.Tensor:
        """x_high: S5 at its original resolution, x_low: S4."""
        if x_high.ndim != 4 or x_low.ndim != 4:
            raise ValueError("LGMiTAFusionBlock expects two BCHW tensors")
        if x_high.shape[1] != self.channels or x_low.shape[1] != self.channels:
            raise ValueError(
                f"expected {self.channels} channels, got "
                f"{x_high.shape[1]} and {x_low.shape[1]}"
            )

        b, c, h4, w4 = x_low.shape
        h5, w5 = x_high.shape[-2:]

        # ---- local branch: exactly the original CCFM fusion ----
        x_high_up = torch.nn.functional.interpolate(
            x_high, size=(h4, w4), mode="nearest"
        )
        y_local = self.local_block(torch.cat([x_high_up, x_low], dim=1))

        # ---- global branch: S4 query over original S5 + S4 keys/values ----
        q = x_low.flatten(2).transpose(1, 2)       # [B, N4, C]
        kv5 = x_high.flatten(2).transpose(1, 2)    # [B, N5, C]
        kv4 = q

        if self.level_embed is not None:
            q = q + self.level_embed[1]
            kv5 = kv5 + self.level_embed[0]
            kv4 = kv4 + self.level_embed[1]

        kv = torch.cat([kv5, kv4], dim=1)          # [B, N5+N4, C]
        pos4 = _build_2d_sincos(h4, w4, c, device=q.device, dtype=q.dtype)
        pos5 = _build_2d_sincos(h5, w5, c, device=q.device, dtype=q.dtype)
        kv_pos = torch.cat([pos5, pos4], dim=1)

        y_global = self.global_attn(
            self.norm_q(q),
            self.norm_kv(kv),
            query_pos=pos4,
            key_value_pos=kv_pos,
            spatial_shapes=[(h5, w5), (h4, w4)],
        )
        if self.ffn is not None:
            y_global = y_global + self.ffn(self.norm_g(y_global))
        else:
            y_global = self.norm_g(y_global)

        y_global = y_global.transpose(1, 2).reshape(b, c, h4, w4)
        return y_local + self.gamma * (self.global_scale * y_global)


class CSMiTAFusionBlock(nn.Module):
    """Cross-Scale MiTA fusion with two independent level experts.

    Same local branch as LG-MiTA, but the global branch is split into:
      - an S5 expert: Q = S4 tokens, KV = original S5 tokens;
      - an S4 expert: Q = S4 tokens, KV = S4 tokens.

    Each expert has its own landmarks and top-k set, so S5 can never be
    crowded out by the 4x larger S4 token set.  The two expert outputs are
    fused with learnable scalar weights and a zero-initialized gamma gate:

        y = y_local + gamma * global_scale * (w5 * g5 + w4 * g4)
    """

    def __init__(
        self,
        local_block: nn.Module,
        channels: int = 256,
        nhead: int = 8,
        global_ffn: int = 1024,
        dropout: float = 0.0,
        pool_size: int = 5,
        topk: int = 16,
        level_embed: bool = True,
        gamma_init: float = 0.0,
        global_scale: float = 0.1,
        w5_init: float = 0.5,
        w4_init: float = 0.5,
    ) -> None:
        super().__init__()
        self.local_block = local_block
        self.channels = int(channels)
        self.global_scale = float(global_scale)

        self.norm_q = nn.LayerNorm(channels)
        self.norm_kv5 = nn.LayerNorm(channels)
        self.norm_kv4 = nn.LayerNorm(channels)
        self.norm_g = nn.LayerNorm(channels)

        # Two independent level experts.  They do not share routing/top-k.
        self.attn5 = MiTACrossAttention(
            channels, nhead, pool_size=pool_size, topk=topk,
            dropout=dropout, router_source="memory",
        )
        self.attn4 = MiTACrossAttention(
            channels, nhead, pool_size=pool_size, topk=topk,
            dropout=dropout, router_source="memory",
        )

        if global_ffn and global_ffn > 0:
            self.ffn = nn.Sequential(
                nn.Linear(channels, global_ffn),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(global_ffn, channels),
            )
        else:
            self.ffn = None

        if level_embed:
            self.level_embed = nn.Parameter(torch.zeros(2, 1, channels))
        else:
            self.register_parameter("level_embed", None)

        self.w5 = nn.Parameter(torch.tensor(float(w5_init)))
        self.w4 = nn.Parameter(torch.tensor(float(w4_init)))
        self.gamma = nn.Parameter(torch.full((1,), float(gamma_init)))

    def forward(self, x_high: torch.Tensor, x_low: torch.Tensor) -> torch.Tensor:
        """x_high: S5 at original resolution, x_low: S4."""
        if x_high.ndim != 4 or x_low.ndim != 4:
            raise ValueError("CSMiTAFusionBlock expects two BCHW tensors")
        if x_high.shape[1] != self.channels or x_low.shape[1] != self.channels:
            raise ValueError(
                f"expected {self.channels} channels, got "
                f"{x_high.shape[1]} and {x_low.shape[1]}"
            )

        b, c, h4, w4 = x_low.shape
        h5, w5 = x_high.shape[-2:]

        # ---- local branch: same as the original CCFM Fusion1 ----
        x_high_up = torch.nn.functional.interpolate(
            x_high, size=(h4, w4), mode="nearest"
        )
        y_local = self.local_block(torch.cat([x_high_up, x_low], dim=1))

        # ---- global branch: two level experts ----
        q_tokens = x_low.flatten(2).transpose(1, 2)       # [B, N4, C]
        kv5 = x_high.flatten(2).transpose(1, 2)           # [B, N5, C]
        kv4 = q_tokens

        if self.level_embed is not None:
            q_tokens = q_tokens + self.level_embed[1]
            kv5 = kv5 + self.level_embed[0]
            kv4 = kv4 + self.level_embed[1]

        pos4 = _build_2d_sincos(h4, w4, c, device=q_tokens.device, dtype=q_tokens.dtype)
        pos5 = _build_2d_sincos(h5, w5, c, device=q_tokens.device, dtype=q_tokens.dtype)

        q_in = self.norm_q(q_tokens)
        g5 = self.attn5(
            q_in,
            self.norm_kv5(kv5),
            query_pos=pos4,
            key_value_pos=pos5,
            spatial_shapes=[(h5, w5)],
        )
        g4 = self.attn4(
            q_in,
            self.norm_kv4(kv4),
            query_pos=pos4,
            key_value_pos=pos4,
            spatial_shapes=[(h4, w4)],
        )

        g = self.w5 * g5 + self.w4 * g4
        if self.ffn is not None:
            g = g + self.ffn(self.norm_g(g))
        else:
            g = self.norm_g(g)

        g = g.transpose(1, 2).reshape(b, c, h4, w4)
        return y_local + self.gamma * (self.global_scale * g)


__all__ = ["MiTAFusionBlock", "LGMiTAFusionBlock", "CSMiTAFusionBlock"]
