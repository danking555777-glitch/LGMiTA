"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import copy
from collections import OrderedDict

import torch 
import torch.nn as nn 
import torch.nn.functional as F 

from .utils import get_activation
from .mita_self_attention import MiTASelfAttention
from .mita_fusion import CSMiTAFusionBlock, LGMiTAFusionBlock, MiTAFusionBlock
from .msda_attention import MSDeformAttnSelfAttention

from ...core import register


__all__ = ['HybridEncoder']



class ConvNormLayer(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in, 
            ch_out, 
            kernel_size, 
            stride, 
            padding=(kernel_size-1)//2 if padding is None else padding, 
            bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act) 

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class RepVggBlock(nn.Module):
    def __init__(self, ch_in, ch_out, act='relu'):
        super().__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
        self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
        self.act = nn.Identity() if act is None else get_activation(act) 

    def forward(self, x):
        if hasattr(self, 'conv'):
            y = self.conv(x)
        else:
            y = self.conv1(x) + self.conv2(x)

        return self.act(y)

    def convert_to_deploy(self):
        if not hasattr(self, 'conv'):
            self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv.weight.data = kernel
        self.conv.bias.data = bias 

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return F.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch: ConvNormLayer):
        if branch is None:
            return 0, 0
        kernel = branch.conv.weight
        running_mean = branch.norm.running_mean
        running_var = branch.norm.running_var
        gamma = branch.norm.weight
        beta = branch.norm.bias
        eps = branch.norm.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std


class CSPRepLayer(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 num_blocks=3,
                 expansion=1.0,
                 bias=None,
                 act="silu"):
        super(CSPRepLayer, self).__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.bottlenecks = nn.Sequential(*[
            RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
        ])
        if hidden_channels != out_channels:
            self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
        else:
            self.conv3 = nn.Identity()

    def forward(self, x):
        x_1 = self.conv1(x)
        x_1 = self.bottlenecks(x_1)
        x_2 = self.conv2(x)
        return self.conv3(x_1 + x_2)


# transformer
class TransformerEncoderLayer(nn.Module):
    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="relu",
                 normalize_before=False,
                 attn_type='vanilla',
                 mita_pool_size=5,
                 mita_topk=16,
                 msda_points=4):
        super().__init__()
        self.normalize_before = normalize_before
        self.attn_type = attn_type

        if attn_type == 'vanilla':
            self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)
        elif attn_type == 'mita':
            self.self_attn = MiTASelfAttention(
                d_model, nhead, pool_size=mita_pool_size, topk=mita_topk, dropout=dropout)
        elif attn_type == 'msda':
            # Cheap linear-cost baseline for the placement study.
            self.self_attn = MSDeformAttnSelfAttention(
                d_model, nhead, num_points=msda_points, dropout=dropout)
        else:
            raise ValueError(f'unknown attn_type: {attn_type}')

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = get_activation(activation) 

    @staticmethod
    def with_pos_embed(tensor, pos_embed):
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(self, src, src_mask=None, pos_embed=None, spatial_shape=None) -> torch.Tensor:
        residual = src
        if self.normalize_before:
            src = self.norm1(src)
        if self.attn_type == 'mita':
            src2 = self.self_attn(
                src, pos=pos_embed, mask=src_mask, spatial_shape=spatial_shape)
        elif self.attn_type == 'msda':
            src2 = self.self_attn(
                src, pos=pos_embed, mask=src_mask, spatial_shape=spatial_shape)
        else:
            q = k = self.with_pos_embed(src, pos_embed)
            src2, _ = self.self_attn(q, k, value=src, attn_mask=src_mask, need_weights=False)

        src = residual + self.dropout1(src2)
        if not self.normalize_before:
            src = self.norm1(src)

        residual = src
        if self.normalize_before:
            src = self.norm2(src)
        src = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = residual + self.dropout2(src)
        if not self.normalize_before:
            src = self.norm2(src)
        return src


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super(TransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, src_mask=None, pos_embed=None, spatial_shape=None) -> torch.Tensor:
        output = src
        for layer in self.layers:
            output = layer(output, src_mask=src_mask, pos_embed=pos_embed, spatial_shape=spatial_shape)

        if self.norm is not None:
            output = self.norm(output)

        return output


@register()
class HybridEncoder(nn.Module):
    __share__ = ['eval_spatial_size', ]

    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward = 1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None, 
                 attn_type='vanilla',
                 mita_pool_size=5,
                 mita_topk=16,
                 msda_points=4,
                 fuse_type='cnn',
                 fuse_blocks=None,
                 fuse_ffn=1024,
                 fuse_dropout=0.0,
                 fuse_pool_size=5,
                 fuse_topk=16,
                 fuse_level_embed=True,
                 fuse_zero_init=True,
                 fuse_local_blocks=3,
                 fuse_gamma_init=0.0,
                 fuse_global_scale=0.1,
                 fuse_w5_init=0.5,
                 fuse_w4_init=0.5,
                 fpn_local_blocks=None,
                 version='v2'):
        super().__init__()
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size        
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides

        self.fuse_type = fuse_type
        self.fuse_blocks = set(fuse_blocks) if fuse_blocks is not None else set()
        if self.fuse_type in ('mita', 'lg_mita', 'cs_mita') and not self.fuse_blocks:
            self.fuse_blocks = {0}
        if self.fuse_type not in ('cnn', 'mita', 'lg_mita', 'cs_mita'):
            raise ValueError(f'unknown fuse_type: {fuse_type}')

        # Number of RepVGG blocks in the *local* CNN branch of each fusion
        # block.  ``fpn_local_blocks`` also lets us build a pure CSPRep-N
        # capacity control without changing ``fuse_type``.
        self.fpn_local_blocks = (
            round(3 * depth_mult) if fpn_local_blocks is None else int(fpn_local_blocks)
        )
        self.fuse_local_blocks = int(fuse_local_blocks)
        
        # channel projection
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            if version == 'v1':
                proj = nn.Sequential(
                    nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden_dim))
            elif version == 'v2':
                proj = nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                    ('norm', nn.BatchNorm2d(hidden_dim))
                ]))
            else:
                raise AttributeError()
                
            self.input_proj.append(proj)

        # encoder transformer
        #
        # ``attn_type`` may also be a list parallel to ``use_encoder_idx`` so
        # that different levels can use different attention.  This is what
        # makes a placement study possible: with ``use_encoder_idx: [1, 2]``
        # and ``attn_type: [mita, vanilla]`` only the stride-16 level gets
        # MiTA, so any AP change is attributable to that level alone.
        if isinstance(attn_type, (list, tuple)):
            if len(attn_type) != len(self.use_encoder_idx):
                raise ValueError(
                    f'attn_type has {len(attn_type)} entries but '
                    f'use_encoder_idx has {len(self.use_encoder_idx)}')
            attn_types = list(attn_type)
        else:
            attn_types = [attn_type] * len(self.use_encoder_idx)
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
                msda_points=msda_points)
            self.encoder.append(
                TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers)
            )

        # top-down fpn
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for block_idx, _ in enumerate(range(len(in_channels) - 1, 0, -1)):
            self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
            if self.fuse_type == 'mita' and block_idx in self.fuse_blocks:
                self.fpn_blocks.append(
                    MiTAFusionBlock(
                        channels=hidden_dim,
                        nhead=nhead,
                        dim_feedforward=fuse_ffn,
                        dropout=fuse_dropout,
                        pool_size=fuse_pool_size,
                        topk=fuse_topk,
                        level_embed=fuse_level_embed,
                        zero_init=fuse_zero_init,
                    )
                )
            elif self.fuse_type == 'lg_mita' and block_idx in self.fuse_blocks:
                local_block = CSPRepLayer(
                    hidden_dim * 2,
                    hidden_dim,
                    self.fuse_local_blocks,
                    act=act,
                    expansion=expansion,
                )
                self.fpn_blocks.append(
                    LGMiTAFusionBlock(
                        local_block=local_block,
                        channels=hidden_dim,
                        nhead=nhead,
                        global_ffn=fuse_ffn,
                        dropout=fuse_dropout,
                        pool_size=fuse_pool_size,
                        topk=fuse_topk,
                        level_embed=fuse_level_embed,
                        gamma_init=fuse_gamma_init,
                        global_scale=fuse_global_scale,
                    )
                )
            elif self.fuse_type == 'cs_mita' and block_idx in self.fuse_blocks:
                local_block = CSPRepLayer(
                    hidden_dim * 2,
                    hidden_dim,
                    self.fuse_local_blocks,
                    act=act,
                    expansion=expansion,
                )
                self.fpn_blocks.append(
                    CSMiTAFusionBlock(
                        local_block=local_block,
                        channels=hidden_dim,
                        nhead=nhead,
                        global_ffn=fuse_ffn,
                        dropout=fuse_dropout,
                        pool_size=fuse_pool_size,
                        topk=fuse_topk,
                        level_embed=fuse_level_embed,
                        gamma_init=fuse_gamma_init,
                        global_scale=fuse_global_scale,
                        w5_init=fuse_w5_init,
                        w4_init=fuse_w4_init,
                    )
                )
            else:
                self.fpn_blocks.append(
                    CSPRepLayer(
                        hidden_dim * 2,
                        hidden_dim,
                        self.fpn_local_blocks,
                        act=act,
                        expansion=expansion,
                    )
                )

        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            self.pan_blocks.append(
                CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
            )

        self._reset_parameters()

    def _reset_parameters(self):
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                # persistent=False keeps it out of state_dict, so released
                # checkpoints still load with strict=True
                self.register_buffer(f'pos_embed{idx}', pos_embed, persistent=False)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        """
        """
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        # tokens are flattened row-major from [B, C, H, W], so the grid must be (h, w)
        grid_h, grid_w = torch.meshgrid(grid_h, grid_w, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        # row encoding first keeps square inputs identical to the original layout
        return torch.concat([out_h.sin(), out_h.cos(), out_w.sin(), out_w.cos()], dim=1)[None, :, :]

    def forward(self, feats):
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
        # encoder
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                # flatten [B, C, H, W] to [B, HxW, C]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f'pos_embed{enc_ind}', None)

                memory :torch.Tensor = self.encoder[i](
                    src_flatten, pos_embed=pos_embed, spatial_shape=(h, w))
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

        # broadcasting and fusion
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_heigh = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_heigh)
            inner_outs[0] = feat_heigh
            upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode='nearest')
            fpn_idx = len(self.in_channels) - 1 - idx
            if self.fuse_type == 'mita' and fpn_idx in self.fuse_blocks:
                inner_out = self.fpn_blocks[fpn_idx](upsample_feat, feat_low)
            elif self.fuse_type in ('lg_mita', 'cs_mita') and fpn_idx in self.fuse_blocks:
                # local branch upsamples internally; global branch uses the
                # original-resolution P5 tokens (no 4x duplicated tokens).
                inner_out = self.fpn_blocks[fpn_idx](feat_heigh, feat_low)
            else:
                inner_out = self.fpn_blocks[fpn_idx](torch.concat([upsample_feat, feat_low], dim=1))
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_height], dim=1))
            outs.append(out)

        return outs
