"""Mixture-of-Top-k Attention (MiTA), pure PyTorch port for detection.

This follows the official implementation in ``E:/Learning/MiTA/mita``:

* ``router`` (a.k.a. agents) are obtained by average pooling a 2D token grid.
* The **compression** branch lets each router attend over the full KV cache and
  then lets each query attend over the routers.
* The **routing** branch assigns every router a reusable top-k KV set, routes
  each query to one router (argmax), and attends only over that router's top-k
  KV set.
* The two branches are merged with an exact log-sum-exp fusion (the same
  online-softmax algebra used by the official ``MixedAttention`` Triton kernel),
  so no custom CUDA / flash-attn extension is required.

Differences from the official ViT implementation (documented on purpose):

* No class token is dropped; detection features have no CLS token.
* Padding masks are honoured: padded keys never win a top-k slot and never
  contribute to the compressed values.
* ``spatial_lambda`` optionally adds a reference-point distance prior to the
  routed logits. It is 0 by default so the faithful MiTA behaviour is kept.
"""
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_NEG = -1e4


def _pool_tokens(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    spatial_shapes: Optional[Sequence[Tuple[int, int]]],
    pool_size,
) -> torch.Tensor:
    """Build routers from a token sequence.

    ``x`` is ``[B, N, C]``. When ``spatial_shapes`` is given (possibly several
    levels whose sizes sum to N) routers come from 2D average pooling, matching
    the official MiTA.  ``pool_size`` may be a scalar or one value per level;
    the latter is used by P3* to keep the D3 landmarks finer than P4.
    Otherwise the sequence is split into ``pool_size**2`` contiguous groups
    (useful for object-query sequences that are not a grid).
    """
    b, n, c = x.shape
    if mask is None:
        valid = x.new_ones(b, n, 1)
    else:
        valid = (~mask).to(x.dtype).unsqueeze(-1)

    is_per_level = isinstance(pool_size, (list, tuple))
    if spatial_shapes is not None:
        if is_per_level and len(pool_size) != len(spatial_shapes):
            raise ValueError("pool_size list must have one value per spatial level")
        routers = []
        start = 0
        for level_idx, (h, w) in enumerate(spatial_shapes):
            size = h * w
            xs = x[:, start : start + size, :] * valid[:, start : start + size, :]
            vs = valid[:, start : start + size, :]
            x4 = xs.transpose(1, 2).reshape(b, c, h, w)
            v4 = vs.transpose(1, 2).reshape(b, 1, h, w)
            p = pool_size[level_idx] if is_per_level else pool_size
            p = max(1, min(int(p), h, w))
            # adaptive_avg_pool returns the mean; multiply back to get a sum so
            # padded pixels do not bias the router.
            x_sum = F.adaptive_avg_pool2d(x4, (p, p)) * (h * w)
            v_sum = F.adaptive_avg_pool2d(v4, (p, p)) * (h * w)
            router = x_sum / v_sum.clamp_min(1.0)
            routers.append(router.flatten(2).transpose(1, 2))
            start += size
        if start != n:
            raise ValueError("spatial_shapes do not cover the token length")
        return torch.cat(routers, dim=1)

    # 1D fallback: contiguous groups, masked mean.
    p0 = int(pool_size[0]) if is_per_level else int(pool_size)
    groups = max(1, min(p0 * p0, n))
    xs = x * valid
    pooled = F.adaptive_avg_pool1d(xs.transpose(1, 2), groups).transpose(1, 2)
    vpool = F.adaptive_avg_pool1d(valid.transpose(1, 2), groups).transpose(1, 2)
    scale = n / groups
    return pooled * scale / (vpool * scale).clamp_min(1.0)


def _mita_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    router: torch.Tensor,
    mask: Optional[torch.Tensor],
    topk: int,
    scale: float,
    coords: Optional[torch.Tensor] = None,
    reference: Optional[torch.Tensor] = None,
    spatial_lambda: float = 0.0,
) -> torch.Tensor:
    """q/k/v: ``[B,H,N,d]``, router: ``[B,H,M,d]`` -> ``[B,H,N,d]``."""
    b, h, n, d = q.shape
    router = router.to(q.dtype)
    topk = min(topk, n)

    # ---- compression branch -------------------------------------------------
    router_key = torch.einsum("bhmd,bhnd->bhmn", router, k) * scale
    if mask is not None:
        router_key = router_key.masked_fill(mask[:, None, None, :], _NEG)
    agent_attn = torch.softmax(router_key, dim=-1)
    agent_value = torch.einsum("bhmn,bhnd->bhmd", agent_attn, v)

    # ---- routing branch -----------------------------------------------------
    router_key_idx = torch.topk(router_key, k=topk, dim=-1).indices
    b_idx = torch.arange(b, device=q.device).view(b, 1, 1, 1)
    h_idx = torch.arange(h, device=q.device).view(1, h, 1, 1)
    k_top = k[b_idx, h_idx, router_key_idx]  # [B,H,M,K,d]
    v_top = v[b_idx, h_idx, router_key_idx]

    gate = torch.einsum("bhnd,bhmd->bhnm", q, router) * scale
    expert = gate.argmax(dim=-1)  # [B,H,N]
    b2 = torch.arange(b, device=q.device).view(b, 1, 1)
    h2 = torch.arange(h, device=q.device).view(1, h, 1)
    k_routed = k_top[b2, h2, expert]  # [B,H,N,K,d]
    v_routed = v_top[b2, h2, expert]

    logits_r = torch.einsum("bhnd,bhnkd->bhnk", q, k_routed) * scale
    if spatial_lambda != 0.0 and coords is not None and reference is not None:
        coords_top = coords[router_key_idx]  # [B,H,M,K,2]
        coords_routed = coords_top[b2, h2, expert]  # [B,H,N,K,2]
        ref = reference[:, None, :, None, :]  # [B,1,Nq,1,2]
        logits_r = logits_r - spatial_lambda * (
            (coords_routed - ref) ** 2
        ).sum(-1)

    # ---- exact log-sum-exp fusion ------------------------------------------
    lse_c = torch.logsumexp(gate, dim=-1)
    attn_c = torch.softmax(gate, dim=-1)
    out_c = torch.einsum("bhnm,bhmd->bhnd", attn_c, agent_value)

    lse_r = torch.logsumexp(logits_r, dim=-1)
    attn_r = torch.softmax(logits_r, dim=-1)
    out_r = torch.einsum("bhnk,bhnkd->bhnd", attn_r, v_routed)

    lse = torch.logaddexp(lse_c, lse_r)
    w_c = torch.exp(lse_c - lse)
    w_r = torch.exp(lse_r - lse)
    return w_c[..., None] * out_c + w_r[..., None] * out_r


def _token_coords(
    spatial_shapes: Sequence[Tuple[int, int]], device, dtype
) -> torch.Tensor:
    coords = []
    for hgt, wid in spatial_shapes:
        yy, xx = torch.meshgrid(
            (torch.arange(hgt, device=device, dtype=dtype) + 0.5) / hgt,
            (torch.arange(wid, device=device, dtype=dtype) + 0.5) / wid,
            indexing="ij",
        )
        coords.append(torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1))
    return torch.cat(coords, dim=0)


class MiTASelfAttention(nn.Module):
    def __init__(self, d_model, nhead, pool_size=5, topk=16, dropout=0.0):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.pool_size = int(pool_size)
        self.topk = int(topk)

        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.constant_(self.qkv.bias, 0.0)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.constant_(self.proj.bias, 0.0)

    def forward(self, x, pos=None, mask=None, spatial_shape=None, spatial_shapes=None):
        b, n, c = x.shape
        x_in = x if pos is None else x + pos
        q, k, v = self.qkv(x_in).reshape(b, n, 3, c).permute(2, 0, 1, 3).unbind(0)

        if spatial_shapes is not None:
            shapes = [tuple(s) for s in spatial_shapes]
            if sum(int(h) * int(w) for h, w in shapes) != n:
                raise ValueError("spatial_shapes do not cover the token length")
        elif spatial_shape is not None:
            shapes = [tuple(spatial_shape)]
        else:
            side = int(round(n ** 0.5))
            shapes = [(side, side)] if side * side == n else None

        router = _pool_tokens(q, mask, shapes, self.pool_size)  # [B,M,C]
        router = router.reshape(b, -1, self.nhead, self.head_dim).permute(0, 2, 1, 3)

        q = q.reshape(b, n, self.nhead, self.head_dim).permute(0, 2, 1, 3)
        k = k.reshape(b, n, self.nhead, self.head_dim).permute(0, 2, 1, 3)
        v = v.reshape(b, n, self.nhead, self.head_dim).permute(0, 2, 1, 3)

        out = _mita_core(
            q, k, v, router, mask, self.topk, self.head_dim ** -0.5
        )
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.dropout(self.proj(out))


class MiTACrossAttention(nn.Module):
    def __init__(
        self,
        d_model,
        nhead,
        pool_size=5,
        topk=16,
        spatial_lambda=0.0,
        dropout=0.0,
        router_source="memory",
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.pool_size = (
            tuple(int(p) for p in pool_size)
            if isinstance(pool_size, (list, tuple))
            else int(pool_size)
        )
        self.topk = int(topk)
        self.spatial_lambda = float(spatial_lambda)
        self.router_source = router_source

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self):
        for layer in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.constant_(layer.bias, 0.0)

    def forward(
        self,
        query,
        key_value,
        query_pos=None,
        key_value_pos=None,
        mask=None,
        spatial_shapes=None,
        reference_points=None,
    ):
        b, nq, c = query.shape
        q_in = query if query_pos is None else query + query_pos
        kv_in = key_value if key_value_pos is None else key_value + key_value_pos

        q = self.q_proj(q_in)
        k = self.k_proj(kv_in)
        v = self.v_proj(key_value)
        if mask is not None:
            valid = (~mask).to(v.dtype).unsqueeze(-1)
            k = k * valid
            v = v * valid

        # Routers are pooled from the memory (or from the query side).
        if self.router_source == "query":
            router = _pool_tokens(q, None, spatial_shapes=None, pool_size=self.pool_size)
        else:
            router = _pool_tokens(kv_in, mask, spatial_shapes, self.pool_size)
        router = router.reshape(b, -1, self.nhead, self.head_dim).permute(0, 2, 1, 3)

        q = q.reshape(b, nq, self.nhead, self.head_dim).permute(0, 2, 1, 3)
        k = k.reshape(b, -1, self.nhead, self.head_dim).permute(0, 2, 1, 3)
        v = v.reshape(b, -1, self.nhead, self.head_dim).permute(0, 2, 1, 3)

        routed_bias = None
        coords = None
        reference = None
        if self.spatial_lambda != 0.0 and reference_points is not None:
            if spatial_shapes is None:
                raise ValueError("spatial_lambda requires spatial_shapes")
            coords = _token_coords(spatial_shapes, query.device, query.dtype)
            refs = reference_points
            if refs.shape[-1] == 4:
                refs = refs[..., :2] + refs[..., 2:] * 0.5
            reference = refs if refs.dim() == 3 else refs[..., :2].mean(dim=2)

        out = _mita_core(
            q,
            k,
            v,
            router,
            mask,
            self.topk,
            self.head_dim ** -0.5,
            coords=coords,
            reference=reference,
            spatial_lambda=self.spatial_lambda,
        )
        out = out.transpose(1, 2).reshape(b, nq, c)
        return self.dropout(self.out_proj(out))


__all__ = ["MiTASelfAttention", "MiTACrossAttention"]
