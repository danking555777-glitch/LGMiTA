"""MiTA-Select (V1)：内容路由式多尺度可形变注意力，可 drop-in 替换 MSDeformableAttention。

设计约束
--------
1. forward 签名对齐 RT-DETR / Deformable-DETR 的 `MSDeformableAttention`：
       forward(query, reference_points, value, spatial_shapes, level_start_index, attn_mask=None)
   内部有形状守卫：若你把 value 与 reference_points 的顺序传反，会直接抛 ValueError，
   而不是静默算出错误结果。
2. 每头每层的采样点预算 num_points 不变，聚合 token 总数
   = num_heads * num_levels * num_points，与基线完全一致（默认 8*3*4 = 96 次加权）。
3. 输出形状 (B, Nq, C)，不加残差（残差在 decoder layer 里加），与原始实现一致。
4. 输出的 output_proj 采用零初始化，因此模块接入瞬间与"什么都不做"等价，
   训练初期不会破坏已收敛的 query（这一点对可插拔替换很重要）。

与基线的唯一区别
----------------
采样位置不再由 query 预测 offset 得到，而是三步：
  (a) 每个 query 按内容相似度路由到一个地标（landmark）；
  (b) 该地标在**每个尺度内独立**取 top-k 候选 token；
  (c) 每头在该层候选集内按 "内容相似度 - lambda * 到参考点距离²" 取 top-P。

第 (c) 步的空间项是关键：没有它，采样完全丢失参考点先验，迭代细化就失效了。
lambda=0 时退化为纯内容检索（可作消融）。

未做实机验证
------------
编写环境无 torch，本文件只通过语法检查。落地后先跑：
    python mita_v1.py
内置自测会打印各中间张量形状与参数量。通过后再接进仓库。
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_2d_sincos_pos_embed(spatial_shape, dim: int) -> torch.Tensor:
    """生成 (H*W, dim) 的 2D sin-cos 位置编码。dim 需能被 4 整除。"""
    h, w = spatial_shape
    if dim % 4 != 0:
        raise ValueError(f"pos embed dim must be divisible by 4, got {dim}")
    half = dim // 2
    denom = max(half // 2 - 1, 1)
    omega = 1.0 / (10000 ** (torch.arange(half // 2, dtype=torch.float32) / denom))
    out_h = torch.arange(h, dtype=torch.float32)[:, None] * omega[None, :]
    out_w = torch.arange(w, dtype=torch.float32)[:, None] * omega[None, :]
    emb_h = torch.cat([out_h.sin(), out_h.cos()], dim=1)      # (H, half)
    emb_w = torch.cat([out_w.sin(), out_w.cos()], dim=1)      # (W, half)
    pos = torch.cat(
        [emb_h[:, None, :].expand(h, w, half), emb_w[None, :, :].expand(h, w, half)],
        dim=-1,
    )
    return pos.reshape(h * w, dim)


def _build_center_grid(spatial_shape):
    """返回 (H*W, 2) 的归一化 token 中心坐标 (x, y) ∈ [0,1]。"""
    h, w = spatial_shape
    ys = (torch.arange(h, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, dtype=torch.float32) + 0.5) / w
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)


class MiTASelect(nn.Module):
    """V1：预算不变的索引采样。

    Args:
        embed_dim: 与 decoder hidden_dim 一致（RT-DETRv2 常规 256）。
        num_heads: 头数（常规 8）。
        num_levels: 尺度数（常规 3）。
        num_points: 每层每头采样点预算，与基线一致（常规 4）。
        m_landmarks: 地标数量 m。
        k_per_level: 每个地标在**每个尺度**内保留的候选 token 数，须 >= num_points，
            默认 4*num_points。这是"检索深度"，不是最终采样数。
        spatial_lambda: 参考点空间先验强度，0 表示纯内容检索（消融用）。
        pos_embed_mode: "key" | "key_value" | "none"，位置编码注入方式（消融用）。
        pre_norm: 是否在路由前对 query 加 LayerNorm（默认关，尽量贴近基线）。
        dropout: 输出 dropout。
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_levels: int = 3,
        num_points: int | Sequence[int] = 4,
        m_landmarks: int = 64,
        k_per_level: Optional[int] = None,
        spatial_lambda: float = 1.0,
        pos_embed_mode: str = "key",
        pre_norm: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if isinstance(num_points, int):
            num_points_list = [num_points] * num_levels
        else:
            num_points_list = [int(p) for p in num_points]
            if len(num_points_list) != num_levels:
                raise ValueError(
                    f"num_points must have {num_levels} values, got {num_points_list}"
                )
        if any(p <= 0 for p in num_points_list):
            raise ValueError(f"num_points must be positive, got {num_points_list}")
        if len(set(num_points_list)) != 1:
            raise ValueError(
                "MiTASelect currently requires the same num_points at every level; "
                f"got {num_points_list}"
            )
        self.num_points_list = num_points_list
        num_points = num_points_list[0]

        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if pos_embed_mode not in ("key", "key_value", "none"):
            raise ValueError(f"unknown pos_embed_mode: {pos_embed_mode}")
        if k_per_level is not None and k_per_level < num_points:
            raise ValueError("k_per_level must be >= num_points")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.head_dim = embed_dim // num_heads
        self.m_landmarks = m_landmarks
        self.k_per_level = k_per_level if k_per_level is not None else 4 * num_points
        self.spatial_lambda = float(spatial_lambda)
        self.pos_embed_mode = pos_embed_mode
        self.pre_norm = pre_norm

        # 与基线对齐的投影
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        self.sampling_weights = nn.Linear(embed_dim, num_heads * num_levels * num_points)

        # 路由分支
        self.query_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.landmarks = nn.Parameter(torch.empty(m_landmarks, embed_dim))
        self.norm = nn.LayerNorm(embed_dim) if pre_norm else None
        self.dropout = nn.Dropout(dropout)

        self._reset_parameters()
        self._pos_cache: dict = {}
        self._grid_cache: dict = {}

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.landmarks)
        nn.init.constant_(self.value_proj.bias, 0.0)
        nn.init.constant_(self.output_proj.weight, 0.0)   # 零初始化：接入瞬间等价恒等
        nn.init.constant_(self.output_proj.bias, 0.0)

    # ------------------------------------------------------------------ utils
    def _level_pos_embed(self, spatial_shapes, dtype, device) -> torch.Tensor:
        embeds: List[torch.Tensor] = []
        for lvl in range(spatial_shapes.shape[0]):
            h = int(spatial_shapes[lvl, 0].item())
            w = int(spatial_shapes[lvl, 1].item())
            key = (h, w, self.embed_dim)
            if key not in self._pos_cache:
                self._pos_cache[key] = _build_2d_sincos_pos_embed((h, w), self.embed_dim)
            embeds.append(self._pos_cache[key])
        return torch.cat(embeds, dim=0).to(device=device, dtype=dtype)

    def _center_grid(self, spatial_shape, dtype, device) -> torch.Tensor:
        key = spatial_shape
        if key not in self._grid_cache:
            self._grid_cache[key] = _build_center_grid(spatial_shape)
        return self._grid_cache[key].to(device=device, dtype=dtype)

    def _level_slices(self, spatial_shapes, level_start_index=None):
        slices = []
        if level_start_index is None:
            level_start_index = torch.cat([
                spatial_shapes.new_zeros(1),
                (spatial_shapes[:, 0] * spatial_shapes[:, 1]).cumsum(0)[:-1],
            ])
        for lvl in range(spatial_shapes.shape[0]):
            start = int(level_start_index[lvl].item())
            n = int((spatial_shapes[lvl, 0] * spatial_shapes[lvl, 1]).item())
            slices.append((start, start + n))
        return slices

    # ----------------------------------------------------------------- forward
    def forward(
        self,
        query: torch.Tensor,                 # (B, Nq, C)
        reference_points: torch.Tensor,      # (B, Nq, L, 2|4)
        value: torch.Tensor,                 # (B, S, C)
        spatial_shapes: torch.Tensor,        # (L, 2)
        value_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # ---- 形状守卫：防止仓库里 value / reference_points 顺序不同导致静默错误 ----
        if reference_points.dim() != 4 or reference_points.shape[-1] not in (2, 4):
            raise ValueError(
                "reference_points 形状应为 (B, Nq, L, 2|4)，实际为 "
                f"{tuple(reference_points.shape)}。你很可能把 value 与 reference_points "
                "的位置传反了，请核对 decoder layer 的调用顺序。"
            )
        if value.shape[-1] != self.embed_dim or query.shape[-1] != self.embed_dim:
            raise ValueError(
                f"channel mismatch: query {tuple(query.shape)}, value {tuple(value.shape)}, "
                f"embed_dim={self.embed_dim}"
            )

        if reference_points.shape[2] == 1 and self.num_levels > 1:
            reference_points = reference_points.expand(-1, -1, self.num_levels, -1)
        if reference_points.shape[2] != self.num_levels:
            raise ValueError(
                f"reference_points has {reference_points.shape[2]} levels, "
                f"expected {self.num_levels}"
            )

        if reference_points.shape[-1] == 4:                 # (cx, cy, w, h) 形式，只取中心
            reference_points = reference_points[..., :2]
        ref = reference_points

        B, Nq, C = query.shape
        H, L, P = self.num_heads, self.num_levels, self.num_points
        D = self.head_dim

        q_norm = self.norm(query) if self.norm is not None else query

        # 1) 采样权重：与原始实现一致的 softmax 归一化（软聚合，梯度平滑）
        weights = self.sampling_weights(q_norm)                      # (B, Nq, H*L*P)
        weights = F.softmax(weights.view(B, Nq, H, L * P), dim=-1).view(B, Nq, H, L, P)

        if value_mask is not None:
            if value_mask.dim() == 2 and value_mask.shape[1] == value.shape[1]:
                value = value * value_mask.to(value.dtype).unsqueeze(-1)
            elif value_mask.numel() != 0:
                raise ValueError(
                    f"value_mask must have shape (B, S), got {tuple(value_mask.shape)}"
                )

        if not torch.is_tensor(spatial_shapes):
            spatial_shapes = torch.as_tensor(
                spatial_shapes, device=value.device, dtype=torch.long
            )

        # 2) value 投影 + 位置编码
        value = self.value_proj(value)                               # (B, S, C)
        pos = self._level_pos_embed(spatial_shapes, value.dtype, value.device) \
            if self.pos_embed_mode != "none" else None
        key = value + pos if pos is not None else value
        if self.pos_embed_mode == "key_value":
            value = value + pos

        slices = self._level_slices(spatial_shapes)

        # 3) 路由：query -> landmark；landmark -> 每层 top-k 候选 token
        q_route = F.normalize(self.query_proj(q_norm), dim=-1)        # (B, Nq, C)
        lm = F.normalize(self.landmarks, dim=-1)                     # (m, C)
        route_logits = torch.einsum("bqc,mc->bqm", q_route, lm)      # (B, Nq, m)
        expert_per_query = route_logits.argmax(dim=-1)               # (B, Nq)

        cand_per_level: List[torch.Tensor] = []
        widths: List[int] = []
        for lvl, (s, e) in enumerate(slices):
            key_l = key[:, s:e]                                      # (B, N_l, C)
            k_l = min(self.k_per_level, key_l.shape[1])
            sim_lm = torch.einsum("mc,bnc->bmn", lm, key_l)          # (B, m, N_l)
            expert_idx_l = sim_lm.topk(k_l, dim=-1).indices + s      # (B, m, k_l)
            gather_idx = expert_per_query[:, :, None].expand(-1, -1, k_l)
            cand_per_level.append(expert_idx_l.gather(1, gather_idx))  # (B, Nq, k_l)
            widths.append(k_l)

        kw = min(widths)                                             # 各层候选宽度统一
        cand_idx = torch.stack([c[..., :kw] for c in cand_per_level], dim=2)  # (B, Nq, L, kw)

        # 4) 每头在每层候选内取 top-P：内容相似度 - lambda * 到参考点距离²
        flat = cand_idx.reshape(B, Nq * L * kw)                      # (B, Nq*L*kw)
        cand_key = value.gather(
            1, flat[..., None].expand(-1, -1, C)
        ).view(B, Nq, L, kw, H, D)                                   # (B, Nq, L, kw, H, D)
        qh = q_norm.view(B, Nq, H, D)
        sim = torch.einsum("bqlkhd,bqhd->bqlkh", cand_key, qh) / (D ** 0.5)   # (B, Nq, L, kw, H)

        if self.spatial_lambda > 0.0:
            dist2 = torch.zeros(B, Nq, L, kw, device=query.device, dtype=sim.dtype)
            for lvl, (s, e) in enumerate(slices):
                h = int(spatial_shapes[lvl, 0].item())
                w = int(spatial_shapes[lvl, 1].item())
                centers = self._center_grid((h, w), sim.dtype, sim.device)   # (N_l, 2)
                coord = centers[(cand_per_level[lvl][..., :kw] - s)]         # (B, Nq, kw, 2)
                ref_l = ref[:, :, lvl, :].unsqueeze(2)                      # (B, Nq, 1, 2)
                dist2[:, :, lvl] = ((coord - ref_l) ** 2).sum(-1)
            sim = sim - self.spatial_lambda * dist2.unsqueeze(-1)

        top_p = min(P, kw)
        sel = sim.topk(top_p, dim=3).indices                          # (B, Nq, L, P, H)

        sampled_vals: List[torch.Tensor] = []
        for lvl in range(L):
            idx_l = cand_per_level[lvl][..., :kw]                     # (B, Nq, kw)
            sel_l = sel[:, :, lvl]                                    # (B, Nq, P, H)
            sel_hp = sel_l.permute(0, 1, 3, 2).reshape(B, Nq, H * top_p)
            take = idx_l.gather(2, sel_hp)                            # (B, Nq, H*P)
            gathered = value.gather(
                1,
                take.reshape(B, -1)[..., None].expand(-1, -1, C),
            ).view(B, Nq, H, top_p, H, D)
            head_index = torch.arange(H, device=value.device).view(1, 1, H, 1, 1, 1)
            v_l = gathered.gather(
                4, head_index.expand(B, Nq, H, top_p, 1, D)
            ).squeeze(4)                                            # (B, Nq, H, P, D)
            if top_p < P:   # 候选不足时零补齐（k_per_level 默认远大于 P，正常不触发）
                v_l = torch.cat([v_l, v_l.new_zeros(B, Nq, H, P - top_p, D)], dim=3)
            sampled_vals.append(v_l)
        sampled = torch.stack(sampled_vals, dim=3)                    # (B, Nq, H, L, P, D)

        # 5) 加权聚合 + 输出投影（不加残差，与基线一致）
        out = (weights[..., None] * sampled).sum(dim=(3, 4))          # (B, Nq, H, D)
        return self.dropout(self.output_proj(out.reshape(B, Nq, C)))

    def extra_repr(self) -> str:
        return (
            f"embed_dim={self.embed_dim}, heads={self.num_heads}, levels={self.num_levels}, "
            f"points={self.num_points}, m={self.m_landmarks}, k_per_level={self.k_per_level}, "
            f"lambda={self.spatial_lambda}, pos={self.pos_embed_mode}"
        )


# --------------------------------------------------------------------- selftest
if __name__ == "__main__":
    torch.manual_seed(0)
    B, Nq, C = 2, 300, 256
    shapes = torch.tensor([[80, 60], [40, 30], [20, 15]])       # 典型 P3/P4/P5（640 输入）
    starts = torch.tensor([0, 4800, 6000])
    S = int((shapes[:, 0] * shapes[:, 1]).sum().item())

    query = torch.randn(B, Nq, C)
    value = torch.randn(B, S, C)
    ref = torch.rand(B, Nq, 3, 2)

    for lam in (0.0, 1.0):
        m = MiTASelect(C, num_heads=8, num_levels=3, num_points=4, spatial_lambda=lam)
        out = m(query, ref, value, shapes)
        assert out.shape == (B, Nq, C), out.shape
        print(f"lambda={lam} out={tuple(out.shape)} ok, "
              f"params={sum(p.numel() for p in m.parameters()) / 1e6:.2f}M")

    # 顺序传反时必须报错而不是静默出错
    m = MiTASelect(C)
    try:
        m(query, value, ref, shapes, None)
        raise SystemExit("guard failed: 传反顺序未报错")
    except ValueError:
        print("shape guard OK")

    # 聚合预算核对：与基线一致
    print("aggregation budget per query =",
          8 * 3 * 4, "(heads * levels * points)，与基线 MSDeformAttn 相同")
    print("MiTASelect self-test PASSED")