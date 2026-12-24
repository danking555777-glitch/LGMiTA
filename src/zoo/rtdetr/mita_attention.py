"""Faithful Mixture-of-Top-k Attention adapted to RT-DETRv2 cross-attention."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MiTAAttention(nn.Module):
    """MiTA cross-attention with shared and routed experts.

    The module keeps the decoder cross-attention contract and does not add a
    residual connection. Landmark queries are pooled from the current query
    sequence; each landmark builds one reusable top-k key/value expert. Every
    query attends jointly to all shared landmark pairs and one routed expert.
    """

    def __init__(
        self,
        embed_dim=256,
        num_heads=8,
        num_levels=3,
        num_points=4,
        m_landmarks=64,
        k_per_level=16,
        spatial_lambda=0.0,
        spatial_lambda_route=0.0,
        spatial_lambda_compress=0.0,
        landmark_source="query_pool",
        dropout=0.0,
        landmark_chunk=64,
        query_chunk=512,
        shared_impl="manual",
    ): 
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if landmark_source != "query_pool":
            raise ValueError("only landmark_source='query_pool' is supported")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.m_landmarks = int(m_landmarks)
        self.k_per_level = int(k_per_level)
        self.spatial_lambda = float(spatial_lambda)
        self.spatial_lambda_route = float(spatial_lambda_route)
        self.spatial_lambda_compress = float(spatial_lambda_compress)
        self.landmark_chunk = max(1, int(landmark_chunk))
        self.query_chunk = max(1, int(query_chunk))
        if shared_impl not in ("manual", "sdpa"):
            raise ValueError("shared_impl must be 'manual' or 'sdpa'")
        self.shared_impl = shared_impl
        self.head_dim = embed_dim // num_heads

        self.query_proj = nn.Linear(embed_dim, embed_dim)
        self.key_proj = nn.Linear(embed_dim, embed_dim)
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self):
        for layer in (self.query_proj, self.key_proj, self.value_proj, self.output_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.constant_(layer.bias, 0.)

    @staticmethod
    def _as_shapes(spatial_shapes, value):
        if not torch.is_tensor(spatial_shapes):
            spatial_shapes = torch.as_tensor(
                spatial_shapes, device=value.device, dtype=torch.long
            )
        else:
            spatial_shapes = spatial_shapes.to(device=value.device, dtype=torch.long)
        return spatial_shapes

    @staticmethod
    def _starts(spatial_shapes):
        sizes = spatial_shapes[:, 0] * spatial_shapes[:, 1]
        return torch.cat([sizes.new_zeros(1), sizes.cumsum(0)[:-1]])

    def _landmarks(self, query):
        # Adaptive pooling gives every batch/query sequence its own landmarks.
        pooled = F.adaptive_avg_pool1d(
            query.transpose(1, 2), self.m_landmarks
        ).transpose(1, 2)
        return pooled

    def forward(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        value: torch.Tensor,
        value_spatial_shapes,
        value_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if query.ndim != 3 or value.ndim != 3:
            raise ValueError("query and value must have shape (B,N,C)")
        if reference_points.ndim != 4 or reference_points.shape[-1] not in (2, 4):
            raise ValueError("reference_points must have shape (B,N,L,2|4)")
        if query.shape[-1] != self.embed_dim or value.shape[-1] != self.embed_dim:
            raise ValueError("query/value channel size does not match embed_dim")

        shapes = self._as_shapes(value_spatial_shapes, value)
        if shapes.shape[0] != self.num_levels:
            raise ValueError("spatial level count does not match num_levels")
        starts = self._starts(shapes)
        if not torch.is_tensor(value_spatial_shapes):
            expected_value_length = sum(int(h) * int(w) for h, w in value_spatial_shapes)
            if expected_value_length != value.shape[1]:
                raise ValueError("spatial_shapes do not describe value length")

        if reference_points.shape[2] == 1 and self.num_levels > 1:
            reference_points = reference_points.expand(-1, -1, self.num_levels, -1)
        if reference_points.shape[2] != self.num_levels:
            raise ValueError("reference_points level count does not match num_levels")
        refs = reference_points[..., :2]

        # Two-level spatial prior (method 1):
        #   level 1: query reference point -> landmark position
        #   level 2: landmark position      -> memory token coordinate
        # The landmark position is the pooled reference point of the queries
        # that formed it, so no extra parameters are introduced.
        need_route_bias = self.spatial_lambda_route != 0.0
        need_compress_bias = self.spatial_lambda_compress != 0.0
        ref_center = None
        landmark_pos = None
        if need_route_bias or need_compress_bias:
            ref_center = refs.mean(dim=2)  # [B, Nq, 2]
            landmark_pos = F.adaptive_avg_pool1d(
                ref_center.transpose(1, 2), self.m_landmarks
            ).transpose(1, 2)  # [B, M, 2]

        coords = None
        if self.spatial_lambda != 0.0 or need_compress_bias:
            coords = []
            for level, start in enumerate(starts.tolist()):
                h, w = shapes[level].tolist()
                yy, xx = torch.meshgrid(
                    (torch.arange(h, device=value.device, dtype=query.dtype) + .5) / h,
                    (torch.arange(w, device=value.device, dtype=query.dtype) + .5) / w,
                    indexing="ij",
                )
                coords.append(torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1))
            coords = torch.cat(coords, dim=0)  # [S, 2]

        B, Nq, C = query.shape
        H = self.num_heads
        D = self.head_dim
        q = self.query_proj(query).reshape(B, Nq, H, D).permute(0, 2, 1, 3)
        # Keep projected K/V in contiguous (B,S,H,D) layout to avoid copying
        # the full memory tensor into (B,H,S,D) on every decoder layer.
        k = self.key_proj(value).reshape(B, value.shape[1], H, D)
        v = self.value_proj(value).reshape(B, value.shape[1], H, D)
        if value_mask is not None:
            if value_mask.ndim != 2 or value_mask.shape != value.shape[:2]:
                raise ValueError("value_mask must have shape (B,S)")
            valid = value_mask[:, :, None, None].to(v.dtype)
            k = k * valid
            v = v * valid

        # Each head builds landmarks and routes using its own projected subspace.
        landmarks = F.adaptive_avg_pool1d(
            q.reshape(B * H, D, Nq), self.m_landmarks
        ).reshape(B, H, D, self.m_landmarks).transpose(-1, -2)
        scale = D ** -0.5
        k_width = min(self.k_per_level, value.shape[1])

        # Process landmarks in chunks to control score and softmax intermediates.
        landmark_chunk = self.landmark_chunk
        shared_value_chunks = []
        expert_index_chunks = []
        vis_landmark_weights = [] if getattr(self, 'store_attention', False) else None
        for m0 in range(0, self.m_landmarks, landmark_chunk):
            landmark_chunk_values = landmarks[:, :, m0:m0 + landmark_chunk]
            landmark_scores = torch.einsum(
                "bhmd,bshd->bhms", landmark_chunk_values, k
            ) * scale
            if need_compress_bias and coords is not None:
                pos_chunk = landmark_pos[:, m0:m0 + landmark_chunk]  # [B,C,2]
                dist2 = (
                    (pos_chunk[:, :, None, :] - coords[None, None, :, :]) ** 2
                ).sum(-1)  # [B,C,S]
                landmark_scores = landmark_scores - (
                    self.spatial_lambda_compress * dist2[:, None, :, :]
                )
            if value_mask is not None:
                landmark_scores = landmark_scores.masked_fill(
                    ~value_mask[:, None, None, :].bool(),
                    torch.finfo(landmark_scores.dtype).min,
                )

            # Shared expert: each head softly compresses the complete memory.
            if self.shared_impl == "sdpa":
                if value_mask is None:
                    sdpa_mask = None
                else:
                    sdpa_mask = value_mask[:, None, None, :]
                shared_chunk = F.scaled_dot_product_attention(
                    landmark_chunk_values,
                    k.permute(0, 2, 1, 3),
                    v.permute(0, 2, 1, 3),
                    attn_mask=sdpa_mask,
                    dropout_p=0.0,
                    scale=scale,
                )
            else:
                landmark_weights = F.softmax(landmark_scores, dim=-1)
                shared_chunk = torch.einsum(
                    "bhms,bshd->bhmd", landmark_weights, v
                )
            shared_value_chunks.append(shared_chunk)
            expert_index_chunks.append(
                landmark_scores.topk(k_width, dim=-1, sorted=False).indices
            )
            if vis_landmark_weights is not None:
                vis_landmark_weights.append(
                    F.softmax(landmark_scores, dim=-1).detach()
                )

        shared_values = torch.cat(shared_value_chunks, dim=2)
        expert_indices = torch.cat(expert_index_chunks, dim=2)

        # Hard top-1 routing follows the paper's practical s=1 setting, per head.
        route_scores = torch.einsum("bhnd,bhmd->bhnm", q, landmarks) * scale
        if need_route_bias:
            dist1 = (
                (ref_center[:, :, None, :] - landmark_pos[:, None, :, :]) ** 2
            ).sum(-1)  # [B,Nq,M]
            route_scores = route_scores - (
                self.spatial_lambda_route * dist1[:, None, :, :]
            )
        expert_id = route_scores.argmax(dim=-1)
        routed_token_indices = expert_indices.gather(
            2, expert_id[..., None].expand(-1, -1, -1, k_width)
        )

        # `coords` is built once above; it feeds both the compress-level prior
        # and the optional routed-token prior below.

        # Process queries in chunks: gather routed K/V directly from memory,
        # and keep the shared+routed softmax joint over all m+k entries.
        query_chunk = self.query_chunk
        output_chunks = []
        vis_joint_attention = [] if getattr(self, 'store_attention', False) else None
        for n0 in range(0, Nq, query_chunk):
            n1 = min(n0 + query_chunk, Nq)
            q_chunk = q[:, :, n0:n1]
            indices_chunk = routed_token_indices[:, :, n0:n1]
            batch_index = torch.arange(B, device=query.device)[:, None, None, None]
            head_index = torch.arange(H, device=query.device)[None, :, None, None]
            routed_keys = k[batch_index, indices_chunk, head_index]
            routed_logits = torch.einsum(
                "bhnkd,bhnd->bhnk", routed_keys, q_chunk
            ) * scale
            del routed_keys

            if coords is not None:
                routed_coords = coords[indices_chunk]
                ref_chunk = refs[:, n0:n1].mean(dim=2)[:, None, :, None, :]
                spatial_bias = -self.spatial_lambda * (
                    (routed_coords - ref_chunk) ** 2
                ).sum(-1)
                routed_logits = routed_logits + spatial_bias

            # route_scores is the same q·landmark dot product as the shared
            # logits, so reuse it rather than calculating and storing a duplicate.
            logits = torch.cat(
                [route_scores[:, :, n0:n1], routed_logits], dim=-1
            )
            attention = F.softmax(logits, dim=-1)
            if vis_joint_attention is not None:
                vis_joint_attention.append(attention.detach())
            shared_output = torch.einsum(
                "bhnm,bhmd->bhnd", attention[..., :self.m_landmarks], shared_values
            )
            routed_attention = attention[..., self.m_landmarks:]
            del logits, routed_logits, attention

            routed_values = v[
                batch_index, indices_chunk, head_index
            ]
            routed_output = torch.einsum(
                "bhnk,bhnkd->bhnd", routed_attention, routed_values
            )
            output_chunks.append(shared_output + routed_output)
            del routed_values, shared_output, routed_output, routed_attention
            del indices_chunk, batch_index, head_index

        output = torch.cat(output_chunks, dim=2).transpose(1, 2).reshape(B, Nq, C)
        if vis_joint_attention is not None:
            self._vis = {
                'kind': 'mita',
                'landmark_weights': torch.cat(vis_landmark_weights, dim=2),
                'joint_attention': torch.cat(vis_joint_attention, dim=2),
                'routed_indices': routed_token_indices.detach(),
                'spatial_shapes': [(int(h), int(w)) for h, w in shapes],
                'num_landmarks': self.m_landmarks,
                'num_points': k_width,
            }
        return self.dropout(self.output_proj(output))

    def extra_repr(self):
        return (
            f"heads={self.num_heads}, head_dim={self.head_dim}, "
            f"levels={self.num_levels}, m={self.m_landmarks}, "
            f"k={self.k_per_level}, lambda={self.spatial_lambda}, "
            f"lambda_route={self.spatial_lambda_route}, "
            f"lambda_compress={self.spatial_lambda_compress}, "
            f"shared_impl={self.shared_impl}, "
            f"landmark_chunk={self.landmark_chunk}, "
            f"query_chunk={self.query_chunk}"
        )
