"""Generate detailed serpentine flowcharts for the P3-free model family."""
from __future__ import annotations

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "docs", "figs")
os.makedirs(FIGS, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "backbone": ("#E8F1FB", "#2E5C8A"),
    "proj": ("#F7FAFD", "#5D6D7E"),
    "input": ("#F2F2F2", "#666666"),
    "cnn": ("#E8F5E9", "#2E7D32"),
    "attn": ("#FDEBD0", "#B9770E"),
    "mita": ("#F4ECF7", "#6C3483"),
    "decoder": ("#D6EAF8", "#1F618D"),
    "op": ("#FFFFFF", "#7F8C8D"),
    "output": ("#FEF9E7", "#7D6608"),
}


def circled(n: int) -> str:
    # Plain two-digit numbers are safer than circled digits across CJK fonts.
    return f"{n:02d}"


def draw_serpentine(steps, title, subtitle, out_name, footnote="", box_h=0.78, gap_h=0.13):
    rows = math.ceil(len(steps) / 2)
    fig_w = 14.0
    fig_h = 1.45 + rows * box_h + max(0, rows - 1) * gap_h
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    # Title area: keep fixed physical offsets so short and tall figures both
    # leave enough room between the title, the subtitle and the first row.
    title_y = 1.0 - 0.30 / fig_h
    subtitle_y = 1.0 - 0.58 / fig_h
    fig.text(0.5, title_y, title, ha="center", va="top", fontsize=14, fontweight="bold", color="#1B4F72")
    if subtitle:
        fig.text(0.5, subtitle_y, subtitle, ha="center", va="top", fontsize=9.5, color="#555555")

    left_x = 0.30
    gap_x = 0.35
    box_w = (fig_w - 2 * left_x - gap_x) / 2
    right_x = left_x + box_w + gap_x
    top_y = fig_h - 1.30

    pos = {}
    for i, (step_title, body, kind) in enumerate(steps, start=1):
        row = (i - 1) // 2
        is_left = ((i - 1) % 2 == 0) if row % 2 == 0 else ((i - 1) % 2 == 1)
        # row 0: left=1 right=2; row 1: left=4 right=3; row 2: left=5 right=6...
        x = left_x if is_left else right_x
        y = top_y - box_h - row * (box_h + gap_h)
        w, h = box_w, box_h
        fill, edge = COLORS.get(kind, COLORS["op"])
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.015,rounding_size=0.08",
            linewidth=0.9, edgecolor=edge, facecolor=fill, zorder=2,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2, y + h - 0.07, f"{circled(i)} {step_title}",
            ha="center", va="top", fontsize=10.2, fontweight="bold", color="#1B2631", zorder=3,
        )
        ax.text(
            x + w / 2, y + (h - 0.24) / 2 - 0.01, body,
            ha="center", va="center", fontsize=8.9, linespacing=1.16, color="#1B2631", zorder=3,
        )
        pos[i] = (x, y, w, h)

    # Snake arrows.
    for i in range(1, len(steps)):
        # horizontal arrow within the row, if both steps exist
        row = (i - 1) // 2
        if i % 2 == 1 and i + 1 <= len(steps):
            x1, y1, w1, h1 = pos[i]
            x2, _, _, _ = pos[i + 1]
            ymid = y1 + h1 / 2
            if row % 2 == 0:
                start = (x1 + w1, ymid)
                end = (x2, ymid)
            else:
                start = (x1, ymid)
                end = (x2 + pos[i + 1][2], ymid)
            ax.add_patch(FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=9, linewidth=1.1,
                color="#455A64", shrinkA=2, shrinkB=2, zorder=1,
            ))
        # vertical arrow to the next row
        row_end = 2 * (row + 1)
        if row_end < len(steps) and i == row_end:
            x1, y1, w1, _ = pos[i]
            x2, y2, w2, h2 = pos[i + 1]
            ax.add_patch(FancyArrowPatch(
                (x1 + w1 / 2, y1), (x2 + w2 / 2, y2 + h2),
                arrowstyle="-|>", mutation_scale=9, linewidth=1.1,
                color="#455A64", shrinkA=1, shrinkB=1, zorder=1,
            ))

    if footnote:
        fig.text(0.5, 0.018, footnote, ha="center", va="bottom", fontsize=8.0, color="#666666")

    out = os.path.join(FIGS, out_name)
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print(out)


# ---------------------------------------------------------------- main models
V_C3 = [
    ("输入 + PResNet-50", "in: x [B,3,640,640]\nout: C3 512×80×80; C4 1024×40×40; C5 2048×20×20", "backbone"),
    ("1×1 通道投影", "C3→P3; C4→P4; C5→P5\nout: [B,256,H,W] each", "proj"),
    ("AIFI(P5)", "1× TransformerEncoderLayer\n8 heads; FFN 1024; post-norm; 2D sincos\nP5→P5a [B,256,20,20]", "attn"),
    ("lateral 1×1", "P5a → P5_lat [B,256,20,20]", "op"),
    ("nearest ↑2× + concat P4", "P5_lat ↑ → 256×40×40\nconcat P4 → 512×40×40", "op"),
    ("fpn_blocks[0] CSPRep-3", "CSPRep-3(512→256)\nP4_t [B,256,40,40]", "cnn"),
    ("lateral 1×1", "P4_t → P4_lat [B,256,40,40]", "op"),
    ("nearest ↑2× + concat P3", "P4_lat ↑ → 256×80×80\nconcat P3 → 512×80×80", "op"),
    ("fpn_blocks[1] CSPRep-3", "CSPRep-3(512→256)\nP3_t [B,256,80,80]", "cnn"),
    ("PAN: downsample + concat", "Conv3×3 s2(P3_t) → 256×40×40\nconcat P4_lat → 512×40×40", "op"),
    ("pan_blocks[0] CSPRep-3", "CSPRep-3(512→256)\nP4_p [B,256,40,40]", "cnn"),
    ("PAN: downsample + concat", "Conv3×3 s2(P4_p) → 256×20×20\nconcat P5_lat → 512×20×20", "op"),
    ("pan_blocks[1] CSPRep-3", "CSPRep-3(512→256)\nP5_p [B,256,20,20]", "cnn"),
    ("Encoder outputs", "[P3_t, P4_p, P5_p]\nflatten: 6400+1600+400 = 8400 tokens", "output"),
    ("Decoder input + query selection", "1×1 input_proj + BN for each level\nanchors; top-300 queries; denoise=100", "decoder"),
    ("6 decoder layers + heads", "self-attn; deformable cross-attn (3 levels, 4 pts)\nFFN; class/box heads → logits/boxes", "decoder"),
]

B0 = [
    ("输入 + PResNet-50", "return C4 [B,1024,40,40], C5 [B,2048,20,20]\n(C3 computed internally but not used)", "backbone"),
    ("1×1 通道投影", "C4→P4 [B,256,40,40]\nC5→P5 [B,256,20,20]", "proj"),
    ("AIFI(P5)", "1× TransformerEncoderLayer\n8 heads; FFN 1024; post-norm; 2D sincos", "attn"),
    ("lateral 1×1", "P5a → P5_lat [B,256,20,20]", "op"),
    ("nearest ↑2× + concat P4", "P5_lat ↑ → 256×40×40\nconcat P4 → 512×40×40", "op"),
    ("fpn_blocks[0] CSPRep-3", "CSPRep-3(512→256)\nP4_t [B,256,40,40]", "cnn"),
    ("PAN: downsample + concat", "Conv3×3 s2(P4_t) → 256×20×20\nconcat P5_lat → 512×20×20", "op"),
    ("pan_blocks[0] CSPRep-3", "CSPRep-3(512→256)\nP5_p [B,256,20,20]", "cnn"),
    ("Encoder outputs", "[P4_t, P5_p]\nflatten: 1600+400 = 2000 tokens", "output"),
    ("Decoder input + query selection", "input_proj for 2 levels; anchors (2 levels)\ntop-300 queries; denoise=100", "decoder"),
    ("6 decoder layers", "self-attn; deformable cross-attn (2 levels, 4 pts)\nFFN; residual/norm", "decoder"),
    ("Heads", "class linear; box MLP; sigmoid\npred_logits [B,300,80]; pred_boxes [B,300,4]", "decoder"),
]

B1 = [
    ("输入 + PResNet-50", "return C2 [B,256,160,160], C4 [B,1024,40,40]\nC5 [B,2048,20,20]", "backbone"),
    ("1×1 通道投影", "C4→P4 [B,256,40,40]\nC5→P5 [B,256,20,20]", "proj"),
    ("AIFI(P5) + lateral", "AIFI(P5)→P5a; lateral 1×1\nP5_lat [B,256,20,20]", "attn"),
    ("DetailBranch: stem + local", "C2 → 1×1 256→64 + BN + SiLU\n→ 2×[DW3×3+BN+SiLU; PW1×1+BN+SiLU]\n→ E4 [B,64,160,160]", "cnn"),
    ("DetailBranch: downsample", "Conv3×3 s2 → D3 [B,64,80,80]  (intermediate)\nConv3×3 s2 → D4 [B,64,40,40]", "cnn"),
    ("P4 local fusion", "concat(P4,D4) → 320×40×40\n→ CSPRep-2 → P4^a [B,256,40,40]", "cnn"),
    ("top-down fusion", "P5_lat ↑2× → 256×40×40; concat P4^a → 512×40×40\n→ fpn_blocks[0] CSPRep-3 → P4^b", "cnn"),
    ("PAN bottom-up fusion", "Conv3×3 s2(P4^b) → 256×20×20; concat P5_lat\n→ pan_blocks[0] CSPRep-3 → P5^b [B,256,20,20]", "cnn"),
    ("Encoder outputs", "[P4^b, P5^b]\nflatten: 1600+400 = 2000 tokens", "output"),
    ("Decoder input + query selection", "2 levels; 1×1 input_proj; anchors; top-300 queries\nno denoising change; denoise=100", "decoder"),
    ("6 decoder layers", "self-attn; deformable cross-attn (2 levels, 4 pts)\nFFN; residual/norm", "decoder"),
    ("Heads", "class linear; box MLP; sigmoid\npred_logits [B,300,80]; pred_boxes [B,300,4]", "decoder"),
]

A = [
    ("输入 + PResNet-50", "return C2 [B,256,160,160], C4 [B,1024,40,40]\nC5 [B,2048,20,20]", "backbone"),
    ("1×1 通道投影", "C4→P4 [B,256,40,40]\nC5→P5 [B,256,20,20]", "proj"),
    ("AIFI(P5) + lateral", "AIFI(P5)→P5a; lateral 1×1\nP5_lat [B,256,20,20]", "attn"),
    ("DetailBranch: stem + local", "C2 → 1×1 256→64 + BN + SiLU\n→ 2×[DW3×3+BN+SiLU; PW1×1+BN+SiLU]\n→ E4 [B,64,160,160]", "cnn"),
    ("DetailBranch: downsample", "Conv3×3 s2 → D3 [B,64,80,80] (internal)\nConv3×3 s2 → D4 [B,64,40,40]", "cnn"),
    ("P4 local branch", "concat(P4,D4) → 320×40×40\n→ CSPRep-2 → local [B,256,40,40]", "cnn"),
    ("P4 global: tokens + embeddings", "D4→1×1 64→256 → D4h [B,256,40,40]\nQ=P4 tokens (1600); KV=[D4h,P4] (3200)\nlevel embed + 2D sincos", "mita"),
    ("P4 MiTA global", "router pooling 5×5/level → 50 landmarks\ncompression + routing; topk=16; LSE fusion\n→ out_proj → global [B,256,40,40]", "mita"),
    ("FFN + gate → P4^a", "global + FFN(LN(global));\nP4^a = local + γ1·0.1·global (γ1 init=0)", "mita"),
    ("top-down fusion", "P5_lat ↑2×; concat P4^a → 512×40×40\n→ fpn_blocks[0] CSPRep-3 → P4^b", "cnn"),
    ("PAN bottom-up fusion", "Conv3×3 s2(P4^b); concat P5_lat\n→ pan_blocks[0] CSPRep-3 → P5^b [B,256,20,20]", "cnn"),
    ("Encoder outputs", "[P4^b, P5^b]\nflatten: 1600+400 = 2000 tokens", "output"),
    ("Decoder input + query selection", "2 levels; 1×1 input_proj; anchors; top-300 queries\ndenoise=100", "decoder"),
    ("6 decoder layers", "self-attn; deformable cross-attn (2 levels, 4 pts)\nFFN; residual/norm", "decoder"),
    ("Heads", "class linear; box MLP; sigmoid\npred_logits [B,300,80]; pred_boxes [B,300,4]", "decoder"),
]

P3SA = [
    ("输入 + PResNet-50", "return C2 [B,256,160,160], C4 [B,1024,40,40]\nC5 [B,2048,20,20]", "backbone"),
    ("1×1 通道投影", "C4→P4 [B,256,40,40]\nC5→P5 [B,256,20,20]", "proj"),
    ("AIFI(P5) + lateral", "AIFI(P5)→P5a; lateral 1×1\nP5_lat [B,256,20,20]", "attn"),
    ("DetailBranch: stem + local", "C2 → 1×1 256→64 + BN + SiLU\n→ 2×[DW3×3+BN+SiLU; PW1×1+BN+SiLU]\n→ E4 [B,64,160,160]", "cnn"),
    ("DetailBranch: downsample", "Conv3×3 s2 → D3 [B,64,80,80]\nConv3×3 s2 → D4 [B,64,40,40]", "cnn"),
    ("P4 local branch", "concat(P4,D4) → 320×40×40\n→ CSPRep-2 → local [B,256,40,40]", "cnn"),
    ("P4 global: tokens + embeddings", "D4→1×1 64→256 → D4h\nQ=P4 tokens; KV=[D4h,P4]; level embed + 2D sincos", "mita"),
    ("P4 MiTA global", "router pooling 5×5/level → 50 landmarks; topk16\ncompression + routing; LSE; FFN 1024", "mita"),
    ("P4 gate + CCFM top-down", "P4^a = local + γ1·0.1·global\nP5_lat ↑2× + P4^a → fpn_blocks[0] CSPRep-3 → P4^b", "cnn"),
    ("PAN bottom-up", "Conv3×3 s2(P4^b); concat P5_lat\n→ pan_blocks[0] CSPRep-3 → P5^b [B,256,20,20]", "cnn"),
    ("P3* local + projection", "D3 → 1×1 64→256 → D3p [B,256,80,80]\nlocal3 = Conv3×3(D3→256) [B,256,80,80]", "mita"),
    ("P3* MiTA global", "Q=D3p (6400); KV=[D3p,P4^b] (8000)\nlevel embed (D3=0,P4=1) + 2D sincos\nper-level pool (8,5)→89; topk32; LSE; FFN512", "mita"),
    ("P3* gate", "P3* = local3 + γ3·s3·global3 (γ3 init=0)\nP3* [B,256,80,80]", "mita"),
    ("Decoder memory", "[P3*, P4^b, P5^b]\nflatten: 6400+1600+400 = 8400 tokens", "output"),
    ("Decoder input + query selection", "3 levels; 1×1 input_proj; anchors (3 levels)\ntop-300 queries; denoise=100", "decoder"),
    ("6 decoder layers", "self-attn; deformable cross-attn (3 levels, 4 pts)\nFFN; residual/norm", "decoder"),
    ("Heads", "class linear; box MLP; sigmoid\npred_logits [B,300,80]; pred_boxes [B,300,4]", "decoder"),
]


AIFI = [
    ("输入 + 位置编码", "P5 tokens [B,400,256] (640 输入)\n2D sincos pos [1,400,256]", "attn"),
    ("构造 Q/K/V", "q = P5 + pos;  k = P5 + pos;  v = P5\n(位置编码只加到 Q、K)", "attn"),
    ("多头自注意力", "8 heads; head_dim = 32\nscaled dot-product; out projection; dropout=0", "attn"),
    ("残差 + LayerNorm1", "src = P5 + dropout(attn)\nsrc = LayerNorm1(src)  (仓库实现为 post-norm)", "attn"),
    ("FFN", "Linear 256→1024; GELU; dropout=0\nLinear 1024→256; dropout=0", "attn"),
    ("残差 + LayerNorm2", "src = src + dropout(ffn)\nsrc = LayerNorm2(src)\nout: P5a [B,400,256]", "attn"),
]

CSPREP = [
    ("输入 + 双分支", "in: x [B,Cin,H,W]  (Cin=512: CCFM; 320: DetailFusion local)\n两个 1×1 Conv+BN+SiLU 分支 → 256 通道", "cnn"),
    ("主分支 bottleneck", "conv1 → N × RepVGG\n每个 RepVGG: 3×3 Conv+BN ⊕ 1×1 Conv+BN → SiLU\nCCFM N=3; DetailFusion local N=2", "cnn"),
    ("旁路分支", "conv2 1×1 Conv+BN+SiLU → 256 通道", "cnn"),
    ("加法 + 输出", "out = conv3(main + side)\nconv3 = Identity (hidden=out)\nout [B,256,H,W]", "cnn"),
]

DETAIL = [
    ("输入 C2", "C2 [B,256,160,160] (stride 4)", "cnn"),
    ("stem 降维", "1×1 Conv 256→64 + BN + SiLU\nE4 [B,64,160,160]", "cnn"),
    ("局部块 ×2", "DW 3×3 (groups=64) + BN + SiLU\n→ PW 1×1 64→64 + BN + SiLU", "cnn"),
    ("下采样 1", "Conv 3×3 stride-2 + BN + SiLU\nD3 [B,64,80,80] (stride 8)", "cnn"),
    ("下采样 2", "Conv 3×3 stride-2 + BN + SiLU\nD4 [B,64,40,40] (stride 16)", "cnn"),
]

MITA = [
    ("输入与路由器", "Q [B,H,Nq,D];  K,V [B,H,Nk,D]\nR = 从 KV memory 池化得到的 router [B,H,M,D]\n(池化发生在 level/位置编码之后、k_proj 之前)", "mita"),
    ("router-key 分数", "router_key = R·K^T·scale\n[B,H,M,Nk];  padding mask", "mita"),
    ("compression 分支", "agent_attn = softmax(router_key)\nagent_value = agent_attn·V [B,H,M,D]", "mita"),
    ("routing: 每个 router 的 top-k", "topk(router_key, K) → K_top, V_top\n[B,H,M,K,D]; 每个 router 的专家 KV 可复用", "mita"),
    ("query → router 门控", "gate = Q·R^T·scale [B,H,Nq,M]\nexpert = argmax(gate, dim=M)", "mita"),
    ("routing 分支", "按 expert gather K_top/V_top → K_r, V_r\nlogits_r = Q·K_r^T·scale\nout_r = softmax(logits_r)·V_r; lse_r=logsumexp(logits_r)", "mita"),
    ("compression 分支输出", "attn_c = softmax(gate)\nout_c = attn_c·agent_value; lse_c=logsumexp(gate)", "mita"),
    ("LSE 融合", "lse = logaddexp(lse_c,lse_r)\nw_c = exp(lse_c-lse); w_r = exp(lse_r-lse)\nout = w_c·out_c + w_r·out_r [B,H,Nq,D]", "mita"),
    ("输出投影", "合并 heads → [B,Nq,C]; out_proj Linear C→C\n之后接 DetailFusion 的 FFN + γ 门控", "mita"),
]

DECODER = [
    ("输入特征准备", "各 level [B,256,H,W] → input_proj 1×1+BN\nflatten → concat; 保存 spatial_shapes 与 level_start_index", "decoder"),
    ("生成 anchors", "每 level 生成 grid anchor; wh = 0.05 × 2^level\nvalid mask; logit 变换", "decoder"),
    ("query selection", "enc_output = Linear+LayerNorm\nenc_score_head → max class → top-300 queries\nenc_bbox_head + anchors → reference boxes; denoise=100", "decoder"),
    ("6 个 decoder layer", "query self-attn; deformable cross-attn\n(8 heads, num_levels, num_points/level)\nFFN; residual+norm; 每层 aux 输出", "decoder"),
    ("heads", "class Linear; box MLP (3 层)\npred_logits / pred_boxes", "decoder"),
]

LG = [
    ("输入", "x_high = P5_lat [B,256,20,20] (stride 32)\nx_low = P4^a [B,256,40,40] (stride 16)", "mita"),
    ("局部分支", "nearest ↑2× P5_lat → 256×40×40\nconcat P4^a → 512×40×40\nCSPRep_N (N=2/3) → local [B,256,40,40]", "cnn"),
    ("全局分支", "Q=P4^a tokens;  KV=[P5_lat, P4^a]\nlevel embed + 2D sincos; router pooling 5×5/level\n→ 50 landmarks; topk16; MiTA core; FFN1024\n→ global [B,256,40,40]", "mita"),
    ("门控融合", "P4^b = local + γ_LG·s·global\nγ_LG init=0; s=0.1", "mita"),
    ("后续", "P4^b 进入 PAN bottom-up; decoder 仍用 [P4^b, P5^b]",
     "decoder"),
]


def main():
    draw_serpentine(
        AIFI, "AIFI 内部：1 层 TransformerEncoderLayer",
        "AIFI 只作用于 P5；本图按仓库实现展开 self-attn、残差、LayerNorm 和 FFN",
        "flow_aifi.png",
        "注：TransformerEncoderLayer 默认 normalize_before=False（post-norm）；FFN 为 Linear→GELU→Linear。",
    )
    draw_serpentine(
        CSPREP, "CSPRep 内部：双 1×1 分支 + RepVGG bottleneck",
        "CCFM 的 fpn_blocks / pan_blocks 使用 N=3；DetailFusion 的 local 分支使用 N=2",
        "flow_csprep.png",
        "注：CSPRep-3 的输入通道为 512；DetailFusion local 的输入通道为 320（P4 256 + D4 64）。",
    )
    draw_serpentine(
        DETAIL, "DetailBranch 内部：C2 → D3 / D4",
        "当前代码的 DetailBranch 会依次产生 D3、D4；B1/A 只取 D4，P3S-A 还会取 D3",
        "flow_detail.png",
        "注：stem 与下采样均为 Conv+BN+SiLU；局部块为 depthwise-separable。",
    )
    draw_serpentine(
        MITA, "MiTA core 内部：compression + routing + LSE",
        "A/P4 DetailFusion: Nq=1600, Nk=3200, M=50, K=16；P3*: Nq=6400, Nk=8000, M=89, K=32",
        "flow_mita.png",
        "注：R 是从 KV memory 池化的 router；compression 与 routing 的输出由 log-sum-exp 精确融合。",
    )
    draw_serpentine(
        DECODER, "RTDETRTransformerv2 内部：从 memory 到检测输出",
        "A/B0/B1: 2 levels；V-C3: 3 levels；P3S-A: 3 levels（P3* 为额外 memory）",
        "flow_decoder.png",
        "注：decoder 的 query 数与 denoise 数对全部新模型保持一致；num_points=[4,4] 或 [4,4,4]。",
    )
    draw_serpentine(
        LG, "旧 LG-MiTA 扩展：fpn_blocks[0] 的 P5→P4 分支",
        "A+LG 会在已有 P4 DetailFusion MiTA 之外再增加这个分支；B1+LG 只保留这个 MiTA",
        "flow_lg.png",
        "注：这是可选扩展，不在当前 A/P3S-A 的默认结构中。",
    )
    draw_serpentine(
        V_C3, "原版 RT-DETRv2-R50（V-C3）— 完整数据流",
        "3-level encoder/decoder；编号按箭头蛇形顺序阅读；框内 in/out 给出关键张量",
        "flow_vc3.png",
        "注：AIFI 只作用于 P5；P3/P4/P5 均为 256 通道；CSPRep-3 见内部展开图。",
    )
    draw_serpentine(
        B0, "P3F-B0 — 只删除 P3 的 2-level 结构",
        "P4/P5 only；所有编号与步骤表一致",
        "flow_b0.png",
        "注：C3 仍在 backbone 内计算，只是不作为 encoder 输出；decoder 仅 2 levels。",
    )
    draw_serpentine(
        B1, "P3F-B1 — P3-free + C2 细节支路 + P4 局部融合",
        "DetailBranch 内部为 1×1 降维 + 2 个 DW-sep 块 + 2 次 stride-2 下采样",
        "flow_b1.png",
        "注：B1 的 DetailBranch 只使用 D4；D3 是内部中间张量；P4^a 来自 CSPRep-2 局部融合。",
    )
    draw_serpentine(
        A, "P3F-A — P3-free + P4 DetailFusion 的 MiTA 全局检索",
        "局部：CSPRep-2(concat(P4,D4))；全局：Q=P4, KV=[D4h,P4]；γ1 门控",
        "flow_a.png",
        "注：MiTA 的 50 个 landmark = D4 层 5×5 + P4 层 5×5；topk=16；FFN=1024。",
    )
    draw_serpentine(
        P3SA, "P3S-A — 用 C2/D3 重建 stride-8 P3*（设计稿）",
        "P3* 仅作为 decoder memory；P3* 不向 P4 做 bottom-up；decoder 回到 3 levels",
        "flow_p3sa.png",
        "注：P3* 的局部 3×3 与 MiTA 为设计值；per-level pool=(D3=8,P4=5), topk=32, FFN=512。",
    )


if __name__ == "__main__":
    main()

