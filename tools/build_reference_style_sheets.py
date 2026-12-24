"""Reference-style, detailed architecture sheets with 3D feature-map cubes."""
from __future__ import annotations

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figs_reference")
os.makedirs(OUT, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

INK = "#222222"
MUTED = "#666666"
EDGE = "#5A5A5A"
C = {
    "p5": ("#C9DDF0", "#4F81BD"),
    "p4": ("#CFE8CF", "#548235"),
    "p3": ("#F4E3B2", "#BF9000"),
    "c2": ("#FCE4D6", "#C55A11"),
    "d3": ("#FCE4D6", "#C55A11"),
    "d4": ("#FFF2CC", "#BF9000"),
    "p3star": ("#F4B183", "#C55A11"),
    "module": ("#E2EFDA", "#548235"),
    "aifi": ("#FCE4D6", "#C55A11"),
    "white": ("#FFFFFF", "#666666"),
    "gray": ("#F2F2F2", "#777777"),
    "decoder": ("#DDEBF7", "#2E75B6"),
    "ns": ("#F4ECF7", "#7030A0"),
}


def canvas(title, subtitle):
    fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.text(2, 98.2, title, ha="left", va="top", fontsize=19, fontweight="bold", color="#1F3864")
    ax.text(2, 94.2, subtitle, ha="left", va="top", fontsize=9.5, color=MUTED)
    return fig, ax


def panel(ax, x, y, w, h, title, title_size=12):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.6",
        linewidth=0.85, edgecolor="#7F7F7F", facecolor="white",
        linestyle=(0, (5, 3)), zorder=0,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h + 0.15, title, ha="center", va="center", fontsize=title_size,
            fontweight="bold", color="#444444", zorder=8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="none"))


def cube(ax, x, y, w, h, depth, label, shape, kind="p5", label_size=8.8, shape_size=7.7):
    fill, edge = C.get(kind, C["p5"])
    dx, dy = depth, depth * 0.42
    front = Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=1.0, zorder=3)
    top = Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                  closed=True, facecolor=fill, edgecolor=edge, linewidth=0.9, zorder=3)
    side = Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                   closed=True, facecolor=fill, edgecolor=edge, linewidth=0.9, zorder=3)
    ax.add_patch(front)
    ax.add_patch(top)
    ax.add_patch(side)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=label_size,
            fontweight="bold", color=INK, zorder=4)
    if shape:
        ax.text(x + w / 2, y - 1.8, shape, ha="center", va="top", fontsize=shape_size, color=MUTED, zorder=4)


def box(ax, x, y, w, h, title, body="", kind="module", title_size=8.8, body_size=7.6,
        title_weight="bold"):
    fill, edge = C.get(kind, C["module"])
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.35",
        linewidth=1.0, edgecolor=edge, facecolor=fill, zorder=3,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=title_size, fontweight=title_weight, color=INK, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center",
                fontsize=body_size, color=INK, linespacing=1.08, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight=title_weight, color=INK, zorder=4)


def arrow(ax, x1, y1, x2, y2, label=None, rad=0.0, color="#4D4D4D", lw=1.05,
          label_size=7.6, label_offset=(0, 0), ls="-", head=9):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=head, linewidth=lw,
        color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1,
        zorder=1, linestyle=ls,
    ))
    if label:
        ax.text((x1 + x2) / 2 + label_offset[0], (y1 + y2) / 2 + label_offset[1], label,
                ha="center", va="center", fontsize=label_size, color="#444444", zorder=6,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.9))


def add_panel_csprep(ax):
    panel(ax, 1.5, 52, 53, 39, "CSPRep-3 / Fusion module", title_size=11.5)
    # input / branches / output
    cube(ax, 4, 69, 7.5, 6.8, 1.5, "X", "512×H×W", "p5", label_size=9.0, shape_size=7.5)
    box(ax, 14.5, 79, 10.5, 5.0, "1×1 CBS")
    box(ax, 14.5, 65.5, 10.5, 5.0, "1×1 CBS")
    box(ax, 27, 65.5, 11.5, 5.6, "RepBlock ×3", "3×3+BN ⊕ 1×1+BN → SiLU", "module", title_size=7.8, body_size=5.9)
    # add symbol
    ax.text(42, 74.5, "⊕", ha="center", va="center", fontsize=16, color=INK, zorder=5)
    cube(ax, 45.0, 68.0, 7.5, 6.8, 1.5, "Y", "256×H×W", "p4", label_size=9.0, shape_size=7.5)
    # arrows
    arrow(ax, 11.5, 72.4, 14.5, 81.2, label="split", label_offset=(-1.0, 0.7), label_size=6.6)
    arrow(ax, 11.5, 70.5, 14.5, 68.0, label="split", label_offset=(-1.0, -0.9), label_size=6.6)
    arrow(ax, 25.0, 81.5, 40.6, 76.0, rad=-0.05)
    arrow(ax, 25.0, 68.5, 27.0, 68.4)
    arrow(ax, 38.5, 68.4, 40.8, 73.0)
    arrow(ax, 43.0, 74.0, 45.0, 72.0, label="conv3=Id", label_offset=(0, 1.3), label_size=6.2)
    # RepBlock detail strip
    ax.text(4, 59.2, "RepBlock:", fontsize=8.0, fontweight="bold", color=INK)
    box(ax, 12, 57.0, 9.5, 4.8, "3×3 Conv+BN", "", "module", title_size=7.2)
    box(ax, 23, 57.0, 9.5, 4.8, "1×1 Conv+BN", "", "module", title_size=7.2)
    ax.text(35.5, 59.4, "⊕", fontsize=13, ha="center", va="center", color=INK)
    box(ax, 39, 57.0, 7.0, 4.8, "SiLU", "", "module", title_size=7.4)
    arrow(ax, 21.5, 59.4, 23.0, 59.4)
    arrow(ax, 32.5, 59.4, 35.0, 59.4)
    arrow(ax, 36.0, 59.4, 39.0, 59.4)
    ax.text(4, 55.2, "inference: 3×3+1×1 → fused 3×3", fontsize=7.0, color=MUTED)


def add_panel_aifi(ax):
    panel(ax, 56.5, 52, 42, 39, "AIFI (P5, 1 TransformerEncoderLayer)", title_size=11.5)
    cube(ax, 59, 79, 7.0, 6.2, 1.4, "P5", "256×H/32×W/32\n400 tokens @640", "p5", label_size=8.8, shape_size=6.7)
    box(ax, 68.0, 82.0, 6.5, 4.8, "Q K V", "+2D pos", "aifi", title_size=6.8, body_size=5.2)
    box(ax, 76.0, 82.0, 6.8, 4.8, "8-head\nMHA", "", "aifi", title_size=6.8)
    box(ax, 84.3, 82.0, 6.8, 4.8, "Add\nLayerNorm", "", "aifi", title_size=6.2)
    box(ax, 84.3, 71.0, 6.8, 4.8, "FFN\n1024", "", "aifi", title_size=6.6)
    box(ax, 74.5, 71.0, 6.8, 4.8, "Add\nLayerNorm", "", "aifi", title_size=6.2)
    cube(ax, 68.0, 62.2, 7.0, 5.8, 1.4, "P5a", "256×H/32×W/32", "p5", label_size=8.4, shape_size=6.6)
    # arrows
    arrow(ax, 66.0, 81.0, 68.0, 84.0)
    arrow(ax, 74.5, 84.2, 76.0, 84.2)
    arrow(ax, 82.8, 84.2, 84.3, 84.2)
    arrow(ax, 88.0, 82.0, 88.0, 76.0, label="residual", label_offset=(2.4, 0.0), label_size=6.0)
    arrow(ax, 88.0, 70.8, 81.4, 73.0, rad=0.0)
    arrow(ax, 74.5, 73.0, 71.5, 68.2)


def add_main_flow(ax, levels=3, detail=False, p3star=False):
    panel(ax, 1.5, 1.5, 67, 47, "CCFM flow (feature maps and tensor sizes)", title_size=11.5)
    y5, y4, y3 = 36, 24, 12
    # input feature cubes and 1x1 projections
    cube(ax, 3, y5, 5.2, 4.8, 1.1, "C5", "2048×H/32×W/32", "p5", label_size=7.4, shape_size=5.9)
    cube(ax, 3, y4, 5.2, 4.8, 1.1, "C4", "1024×H/16×W/16", "p4", label_size=7.4, shape_size=5.9)
    if levels == 3:
        cube(ax, 3, y3, 5.2, 4.8, 1.1, "C3", "512×H/8×W/8", "p3", label_size=7.4, shape_size=5.9)
    shape_of = {"P5": "256×H/32×W/32", "P4": "256×H/16×W/16", "P3": "256×H/8×W/8"}
    for yy, lab in ((y5, "P5"), (y4, "P4"), (y3, "P3")):
        if lab == "P3" and levels != 3:
            continue
        box(ax, 11.0, yy, 5.0, 4.8, "1×1", "", "proj", title_size=7.4)
        arrow(ax, 8.2, yy + 2.4, 11.0, yy + 2.4)
        cube(ax, 17.5, yy, 5.2, 4.8, 1.1, lab, shape_of[lab], "p5" if lab == "P5" else ("p4" if lab == "P4" else "p3"),
             label_size=7.4, shape_size=5.8)
        arrow(ax, 16.0, yy + 2.4, 17.5, yy + 2.4)
    # P5 AIFI -> P5_lat
    box(ax, 25.5, y5, 7.0, 4.8, "AIFI", "1 layer", "aifi", title_size=7.2, body_size=5.8)
    cube(ax, 35.0, y5, 5.2, 4.8, 1.1, "P5_lat", "256×H/32×W/32", "p5", label_size=6.4, shape_size=5.9)
    arrow(ax, 22.7, y5 + 2.4, 25.5, y5 + 2.4)
    arrow(ax, 32.5, y5 + 2.4, 35.0, y5 + 2.4, label="lateral 1×1", label_offset=(0, 1.3), label_size=5.6)
    # FPN / PAN boxes
    fpn_y = 27.0
    pan_y = 7.0
    box(ax, 44.0, fpn_y, 12.0, 10.5, "FPN", "top-down\nCSPRep-3\nlateral 1×1", "module", title_size=7.6, body_size=6.0)
    box(ax, 44.0, pan_y, 12.0, 10.5, "PAN", "bottom-up\nCSPRep-3", "module", title_size=7.6, body_size=6.0)
    # FPN inputs
    arrow(ax, 39.0, y5, 44.0, fpn_y + 8.2, label="P5_lat", label_offset=(-0.5, 1.0), label_size=6.0, rad=0.05)
    arrow(ax, 22.7, y4 + 2.4, 44.0, fpn_y + 5.0, label="P4", label_offset=(1.0, 1.0), label_size=6.0)
    if levels == 3:
        arrow(ax, 22.7, y3 + 2.4, 44.0, fpn_y + 1.8, label="P3", label_offset=(1.0, 0.8), label_size=6.0)
    # FPN outputs / PAN inputs (conceptual)
    arrow(ax, 56.0, fpn_y + 6.0, 44.0, pan_y + 8.0, label="P4_t, P3_t", label_offset=(1.0, 0.5), label_size=5.8, rad=0.10)
    arrow(ax, 39.0, y5 + 0.8, 44.0, pan_y + 8.4, label="P5_lat", label_offset=(1.3, 1.0), label_size=6.0, rad=0.12)
    # outputs cubes
    cube(ax, 58.5, 34.0, 5.2, 4.8, 1.1, "P3_t", "256×H/8×W/8", "p3", label_size=6.2, shape_size=5.8)
    cube(ax, 58.5, 22.0, 5.2, 4.8, 1.1, "P4_p", "256×H/16×W/16", "p4", label_size=6.2, shape_size=5.8)
    cube(ax, 58.5, 10.0, 5.2, 4.8, 1.1, "P5_p", "256×H/32×W/32", "p5", label_size=6.2, shape_size=5.8)
    # arrows from FPN/PAN to output cubes
    arrow(ax, 56.0, fpn_y + 8.0, 58.5, 36.4)
    arrow(ax, 56.0, pan_y + 8.5, 58.5, 24.4)
    arrow(ax, 56.0, pan_y + 6.0, 58.5, 12.4)
    # legend-like note
    ax.text(2.8, 4.3, "P5/P4/P3 are 256 channels; C5/C4/C3 are 2048/1024/512; H,W = input size. "
                       "Decoded memory: 6400+1600+400=8400 tokens @640.", fontsize=6.4, color=MUTED)


def add_decoder(ax, levels=3, memory="P3_t 6400 + P4_p 1600 + P5_p 400 = 8400 × 256"):
    panel(ax, 70.5, 1.5, 28, 47, "Decoder (6 layers)", title_size=11.5)
    points = f"{levels} levels × 4 points"
    box(ax, 73.0, 38.5, 23.0, 6.5, "Encoder memory", memory, "decoder", title_size=7.5, body_size=5.8)
    box(ax, 73.0, 29.5, 23.0, 6.0, "Flatten + concat", "spatial_shapes; level_start_index", "decoder", title_size=7.4, body_size=5.7)
    box(ax, 73.0, 20.5, 23.0, 6.0, "Query selection", "top-300 queries; anchors; denoise=100", "decoder", title_size=7.4, body_size=5.6)
    box(ax, 73.0, 10.5, 23.0, 7.0, "6 × decoder layer",
        f"self-attn; deformable cross-attn\n{points}; FFN", "decoder", title_size=7.4, body_size=5.7)
    box(ax, 73.0, 2.8, 23.0, 5.0, "Heads", "class Linear; box MLP → logits / boxes", "decoder", title_size=7.4, body_size=5.6)
    arrow(ax, 84.5, 38.5, 84.5, 35.5)
    arrow(ax, 84.5, 29.5, 84.5, 26.5)
    arrow(ax, 84.5, 20.5, 84.5, 17.5)
    arrow(ax, 84.5, 10.5, 84.5, 7.8)


def add_panel_detailbranch(ax):
    panel(ax, 1.5, 52, 53, 39, "DetailBranch (C2 → D3 → D4)", title_size=11.5)
    cube(ax, 3, 80, 6.0, 5.0, 1.2, "C2", "256×H/4×W/4", "c2", label_size=7.8, shape_size=6.0)
    box(ax, 10.5, 80.0, 8.0, 4.8, "1×1\n256→64", "", "detail", title_size=6.4)
    cube(ax, 20.0, 80, 6.0, 5.0, 1.2, "E4", "64×H/4×W/4", "d3", label_size=7.8, shape_size=6.0)
    box(ax, 28.5, 80.0, 10.0, 4.8, "2× DW-sep", "", "detail", title_size=6.8)
    cube(ax, 40.0, 80, 6.0, 5.0, 1.2, "D3", "64×H/8×W/8", "d3", label_size=7.8, shape_size=6.0)
    box(ax, 29.0, 66.0, 10.0, 4.8, "Conv3×3\nstride 2", "", "detail", title_size=6.2)
    cube(ax, 40.0, 65.0, 6.0, 5.0, 1.2, "D4", "64×H/16×W/16", "d4", label_size=7.8, shape_size=6.0)
    arrow(ax, 9.2, 82.4, 10.5, 82.4)
    arrow(ax, 18.5, 82.4, 20.0, 82.4)
    arrow(ax, 26.2, 82.4, 28.5, 82.4)
    arrow(ax, 38.5, 82.4, 40.0, 82.4)
    arrow(ax, 43.0, 79.8, 37.0, 71.0, label="D3", label_offset=(1.0, 0.3), label_size=6.0, rad=-0.1)
    arrow(ax, 39.0, 68.4, 40.0, 68.4)
    ax.text(4, 59.0, "C2: 1×1 256→64 + 2×DW-sep + 2×Conv3×3 s2", fontsize=7.0, color=MUTED)
    ax.text(4, 55.2, "D3 is used by P3* in P3S-A; D4 is used for P4 DetailFusion.", fontsize=6.8, color=MUTED)


def add_panel_detailfusion(ax):
    panel(ax, 1.5, 52, 53, 39, "P4 DetailFusion (A)", title_size=11.5)
    cube(ax, 4, 78, 6.0, 5.0, 1.2, "P4", "256×H/16×W/16", "p4", label_size=7.6, shape_size=5.8)
    cube(ax, 4, 62, 6.0, 5.0, 1.2, "D4", "64×H/16×W/16", "d4", label_size=7.6, shape_size=5.8)
    box(ax, 15.0, 78.0, 11.0, 4.8, "local", "CSPRep-2", "detail", title_size=7.0, body_size=5.8)
    box(ax, 15.0, 62.0, 8.0, 4.8, "1×1", "64→256", "proj", title_size=6.2, body_size=5.6)
    box(ax, 27.0, 58.5, 13.0, 9.5, "MiTA + FFN", "Q=P4, KV=[D4h,P4]\ncompress + route + LSE", "mita", title_size=6.6, body_size=5.1)
    box(ax, 42.5, 67.0, 6.5, 4.8, "Gate", "γ1", "proj", title_size=6.5, body_size=6.0)
    cube(ax, 45.0, 53.5, 6.0, 5.0, 1.2, "P4a", "256×H/16×W/16", "p4", label_size=7.0, shape_size=5.5)
    arrow(ax, 10.2, 80.4, 15.0, 80.4)
    arrow(ax, 10.2, 64.4, 15.0, 64.4)
    arrow(ax, 10.2, 79.0, 15.0, 65.0, label="P4", label_offset=(-1.0, 0.8), label_size=5.8, rad=0.1)
    arrow(ax, 23.0, 64.4, 27.0, 62.0)
    arrow(ax, 23.0, 80.4, 27.0, 66.0, label="P4", label_offset=(-1.3, 0.7), label_size=5.8, rad=-0.1)
    arrow(ax, 26.0, 80.4, 44.0, 70.0, rad=-0.05)
    arrow(ax, 40.0, 64.0, 44.0, 67.5)
    arrow(ax, 49.0, 67.0, 48.0, 58.5, label="P4a", label_offset=(1.3, 0.4), label_size=5.8)
    ax.text(4, 55.0, "γ1 init=0; local branch plus gated global MiTA.", fontsize=6.8, color=MUTED)


def add_panel_p3star(ax):
    panel(ax, 1.5, 52, 53, 39, "P3* (P3S-A, design)", title_size=11.5)
    cube(ax, 4, 78, 6.0, 5.0, 1.2, "D3", "64×H/8×W/8", "d3", label_size=7.8, shape_size=5.8)
    cube(ax, 4, 62, 6.0, 5.0, 1.2, "P4b", "256×H/16×W/16", "p4", label_size=7.4, shape_size=5.8)
    box(ax, 15.0, 78.0, 11.0, 4.8, "local", "Conv3×3 64→256", "detail", title_size=7.0, body_size=5.4)
    box(ax, 15.0, 62.0, 7.0, 4.8, "1×1", "64→256", "proj", title_size=6.2, body_size=5.4)
    box(ax, 27.0, 58.5, 13.0, 9.5, "MiTA + FFN", "Q=D3p, KV=[D3p,P4b]\nper-level pool (8,5), K=32", "mita", title_size=6.4, body_size=5.0)
    box(ax, 42.5, 67.0, 6.5, 4.8, "Gate", "γ3", "proj", title_size=6.5, body_size=6.0)
    cube(ax, 45.0, 53.5, 6.0, 5.0, 1.2, "P3*", "256×H/8×W/8", "p3star", label_size=7.0, shape_size=5.5)
    arrow(ax, 10.2, 80.4, 15.0, 80.4)
    arrow(ax, 10.2, 64.4, 15.0, 64.4)
    arrow(ax, 10.2, 79.0, 15.0, 65.0, label="P4b", label_offset=(-1.5, 0.8), label_size=5.6, rad=0.1)
    arrow(ax, 23.0, 64.4, 27.0, 62.0)
    arrow(ax, 23.0, 80.4, 27.0, 66.0, label="D3", label_offset=(-1.0, 0.7), label_size=5.8, rad=-0.1)
    arrow(ax, 26.0, 80.4, 44.0, 70.0, rad=-0.05)
    arrow(ax, 40.0, 64.0, 44.0, 67.5)
    arrow(ax, 49.0, 67.0, 48.0, 58.5, label="P3*", label_offset=(1.3, 0.4), label_size=5.8)
    ax.text(4, 55.0, "P3* is decoder memory only; γ3 init=0.", fontsize=6.8, color=MUTED)


def add_main_flow_2level(ax, detail=False, mita=False, p3star=False):
    panel(ax, 1.5, 1.5, 67, 47, "P3-free CCFM flow (feature maps and tensor sizes)", title_size=11.5)
    y5, y4 = 36, 23
    cube(ax, 3, y5, 5.2, 4.8, 1.1, "C5", "2048×H/32×W/32", "p5", label_size=7.4, shape_size=5.8)
    cube(ax, 3, y4, 5.2, 4.8, 1.1, "C4", "1024×H/16×W/16", "p4", label_size=7.4, shape_size=5.8)
    # projections
    box(ax, 10.5, y5, 5.0, 4.8, "1×1", "", "proj", title_size=7.4)
    box(ax, 10.5, y4, 5.0, 4.8, "1×1", "", "proj", title_size=7.4)
    arrow(ax, 8.2, y5 + 2.4, 10.5, y5 + 2.4)
    arrow(ax, 8.2, y4 + 2.4, 10.5, y4 + 2.4)
    cube(ax, 17.0, y5, 5.2, 4.8, 1.1, "P5", "256×H/32×W/32", "p5", label_size=7.4, shape_size=5.8)
    cube(ax, 17.0, y4, 5.2, 4.8, 1.1, "P4", "256×H/16×W/16", "p4", label_size=7.4, shape_size=5.8)
    arrow(ax, 15.5, y5 + 2.4, 17.0, y5 + 2.4)
    arrow(ax, 15.5, y4 + 2.4, 17.0, y4 + 2.4)
    # P5 AIFI + lateral
    box(ax, 25.0, y5, 7.0, 4.8, "AIFI", "1 layer", "aifi", title_size=7.2, body_size=5.8)
    cube(ax, 35.0, y5, 5.2, 4.8, 1.1, "P5_lat", "256×H/32×W/32", "p5", label_size=6.2, shape_size=5.8)
    arrow(ax, 22.2, y5 + 2.4, 25.0, y5 + 2.4)
    arrow(ax, 32.0, y5 + 2.4, 35.0, y5 + 2.4, label="lateral 1×1", label_offset=(0, 1.3), label_size=5.5)
    # FPN / PAN
    box(ax, 44.0, 21.0, 11.5, 11.0, "FPN", "top-down\nCSPRep-3", "module", title_size=7.6, body_size=6.0)
    box(ax, 44.0, 4.0, 11.5, 11.0, "PAN", "bottom-up\nCSPRep-3", "module", title_size=7.6, body_size=6.0)
    # optional detail branch / P4 detail fusion
    if detail:
        cube(ax, 3, 8, 5.2, 4.8, 1.1, "C2", "256×H/4×W/4", "c2", label_size=7.2, shape_size=5.6)
        box(ax, 10.5, 7.0, 12.0, 5.2, "DetailBranch", "C2→D3→D4", "detail", title_size=6.4, body_size=5.2)
        cube(ax, 24.5, 8, 5.2, 4.8, 1.1, "D4", "64×H/16×W/16", "d4", label_size=7.0, shape_size=5.6)
        arrow(ax, 8.2, 10.4, 10.5, 10.4)
        arrow(ax, 22.5, 10.4, 24.5, 10.4)
        box(ax, 29.0, 17.0, 11.0, 7.0, "P4 DetailFusion", "local + MiTA" if mita else "local CSPRep-2",
            "mita" if mita else "detail", title_size=6.2, body_size=5.5)
        arrow(ax, 22.2, y4 + 2.4, 29.0, 21.0, label="P4", label_offset=(-0.7, 1.0), label_size=5.8)
        arrow(ax, 27.2, 8.0, 32.0, 17.0, label="D4", label_offset=(1.0, 0.6), label_size=5.8, rad=-0.1)
        arrow(ax, 40.0, 20.5, 44.0, 26.5, label="P4a", label_offset=(0, 1.2), label_size=5.8)
    else:
        arrow(ax, 22.2, y4 + 2.4, 44.0, 26.0, label="P4", label_offset=(1.0, 1.0), label_size=5.8)
    # P5_lat to FPN / PAN
    arrow(ax, 39.0, y5, 44.0, 29.0, label="P5_lat", label_offset=(-0.7, 0.8), label_size=5.7, rad=0.05)
    arrow(ax, 39.0, y5 + 0.7, 44.0, 74.0 - 64.0, label="P5_lat", label_offset=(1.0, 1.0), label_size=5.7, rad=0.12)
    # FPN to PAN
    arrow(ax, 55.5, 21.0, 55.5, 15.0, label="P4b", label_offset=(1.0, 0.0), label_size=5.8)
    # outputs
    cube(ax, 58.5, 27.0, 5.2, 4.8, 1.1, "P4b", "256×H/16×W/16", "p4", label_size=6.2, shape_size=5.6)
    cube(ax, 58.5, 12.0, 5.2, 4.8, 1.1, "P5b", "256×H/32×W/32", "p5", label_size=6.2, shape_size=5.6)
    arrow(ax, 55.5, 31.0, 58.5, 29.4)
    arrow(ax, 55.5, 9.0, 58.5, 14.4)
    if p3star:
        box(ax, 29.0, 1.8, 11.0, 4.2, "P3*", "D3 & P4b", "p3star", title_size=6.4, body_size=5.2)
        cube(ax, 58.5, 1.9, 5.2, 4.8, 1.1, "P3*", "256×H/8×W/8", "p3star", label_size=6.2, shape_size=5.5)
        arrow(ax, 40.0, 3.9, 58.5, 4.3, label="P3*", label_offset=(0, 1.2), label_size=5.6)
        arrow(ax, 40.0, 19.0, 40.0, 6.1, label="P4b", label_offset=(1.2, 0.0), label_size=5.6)
    ax.text(2.8, 2.4 if not p3star else 1.0,
            "P5/P4 256 ch; C5/C4 2048/1024 ch; C2 256 ch; D3/D4 64 ch. Outputs feed the decoder.",
            fontsize=6.2, color=MUTED) if not p3star else None


def build_vc3():
    fig, ax = canvas("RT-DETRv2-R50 (V-C3) 详细结构",
                     "H=W=640；3D 方块按 C×H×W 标注；P5/P4/P3 为 256 通道；C5/C4/C3 为 2048/1024/512 通道。")
    add_panel_csprep(ax)
    add_panel_aifi(ax)
    add_main_flow(ax, levels=3)
    add_decoder(ax)
    out = os.path.join(OUT, "ref_vc3.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(out)


def build_b0():
    fig, ax = canvas("P3F-B0 详细结构", "P3-free；保留 P4/P5 与 P5 AIFI；2-level decoder；H=W=640。")
    add_panel_csprep(ax)
    add_panel_aifi(ax)
    add_main_flow_2level(ax, detail=False)
    add_decoder(ax, levels=2, memory="P4b 1600 + P5b 400 = 2000 × 256")
    out = os.path.join(OUT, "ref_b0.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(out)


def build_b1():
    fig, ax = canvas("P3F-B1 详细结构", "P3-free + C2 DetailBranch + P4 局部 DetailFusion；2-level decoder；H=W=640。")
    add_panel_detailbranch(ax)
    add_panel_aifi(ax)
    add_main_flow_2level(ax, detail=True, mita=False)
    add_decoder(ax, levels=2, memory="P4b 1600 + P5b 400 = 2000 × 256")
    out = os.path.join(OUT, "ref_b1.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(out)


def build_a():
    fig, ax = canvas("P3F-A 详细结构", "P3-free + P4 DetailFusion（local + MiTA）；2-level decoder；H=W=640。")
    add_panel_detailfusion(ax)
    add_panel_aifi(ax)
    add_main_flow_2level(ax, detail=True, mita=True)
    add_decoder(ax, levels=2, memory="P4b 1600 + P5b 400 = 2000 × 256")
    out = os.path.join(OUT, "ref_a.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(out)


def build_p3sa():
    fig, ax = canvas("P3S-A 详细结构（设计稿）", "P3-free + P4 DetailFusion + P3*（D3/P4b 重建）；3-level decoder；H=W=640。")
    add_panel_p3star(ax)
    add_panel_aifi(ax)
    add_main_flow_2level(ax, detail=True, mita=True, p3star=True)
    add_decoder(ax, levels=3, memory="P3* 6400 + P4b 1600 + P5b 400 = 8400 × 256")
    out = os.path.join(OUT, "ref_p3sa.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(out)


def build_mita():
    fig, ax = canvas("MiTA core 详细结构",
                     "Mixture-of-Top-k Attention：router pooling、compression、routing 与 log-sum-exp 融合；A 与 P3* 共用同一套算子。")
    # 1. inputs / router pooling
    panel(ax, 1.5, 52, 49, 39, "1. Inputs & per-level router pooling", title_size=11.5)
    cube(ax, 4, 82, 6.0, 5.0, 1.2, "P4", "256×H/16×W/16", "p4", label_size=7.2, shape_size=5.7)
    cube(ax, 4, 69, 6.0, 5.0, 1.2, "D4h", "256×H/16×W/16", "p4", label_size=7.0, shape_size=5.7)
    cube(ax, 4, 56, 6.0, 5.0, 1.2, "D3p", "256×H/8×W/8", "p3", label_size=7.0, shape_size=5.7)
    # pools and router
    box(ax, 14.0, 76.0, 16.0, 8.5, "per-level avg pool",
        "A: 5×5 + 5×5 → M=50\nP3*: 8×8 + 5×5 → M=89", "mita", title_size=6.4, body_size=5.2)
    box(ax, 34.0, 75.0, 11.0, 9.5, "router R", "M × 256\nhead split → 8×M×32", "mita", title_size=6.4, body_size=5.4)
    arrow(ax, 10.2, 84.5, 14.0, 81.0)
    arrow(ax, 10.2, 71.5, 14.0, 78.0)
    arrow(ax, 10.2, 58.5, 14.0, 78.5)
    arrow(ax, 30.0, 80.0, 34.0, 80.0, label="R", label_offset=(0, 1.2), label_size=5.8)

    # 2. projections
    panel(ax, 52, 52, 46.5, 39, "2. Projections & head split", title_size=11.5)
    box(ax, 55.0, 78.0, 11.0, 7.0, "Q linear", "256→256", "mita", title_size=7.2, body_size=6.0)
    box(ax, 55.0, 66.0, 11.0, 7.0, "K linear", "256→256", "mita", title_size=7.2, body_size=6.0)
    box(ax, 55.0, 54.0, 11.0, 7.0, "V linear", "256→256", "mita", title_size=7.2, body_size=6.0)
    box(ax, 72.0, 78.0, 21.0, 7.0, "Q [B, 8, Nq, 32]", "A: 1600; P3*: 6400", "white", title_size=7.2, body_size=5.8)
    box(ax, 72.0, 66.0, 21.0, 7.0, "K [B, 8, Nk, 32]", "A: 3200; P3*: 8000", "white", title_size=7.2, body_size=5.8)
    box(ax, 72.0, 54.0, 21.0, 7.0, "V [B, 8, Nk, 32]", "same as K", "white", title_size=7.2, body_size=5.8)
    arrow(ax, 66.0, 81.5, 72.0, 81.5)
    arrow(ax, 66.0, 69.5, 72.0, 69.5)
    arrow(ax, 66.0, 57.5, 72.0, 57.5)

    # 3. compression branch
    panel(ax, 1.5, 1.5, 47.0, 47.0, "3. Compression branch", title_size=11.5)
    box(ax, 4.0, 36.0, 25.0, 8.0, "router_key", "R·K^T·scale\n[B,8,M,Nk]", "mita", title_size=7.4, body_size=5.8)
    box(ax, 4.0, 24.0, 17.0, 7.0, "agent_attn", "softmax(router_key)\n[B,8,M,Nk]", "white", title_size=6.6, body_size=5.4)
    box(ax, 25.0, 24.0, 17.0, 7.0, "agent_value", "agent_attn·V\n[B,8,M,32]", "white", title_size=6.6, body_size=5.4)
    box(ax, 4.0, 12.0, 15.0, 6.0, "gate", "Q·R^T·scale\n[B,8,Nq,M]", "white", title_size=6.6, body_size=5.3)
    box(ax, 23.0, 12.0, 22.0, 7.0, "out_c / lse_c", "softmax(gate)·agent_value\nlogsumexp(gate, dim=M)", "mita", title_size=6.4, body_size=5.1)
    arrow(ax, 16.5, 36.0, 16.5, 31.0)
    arrow(ax, 21.0, 27.5, 25.0, 27.5)
    arrow(ax, 11.5, 24.0, 11.5, 18.0)
    arrow(ax, 19.0, 15.0, 23.0, 15.5)
    arrow(ax, 34.0, 24.0, 34.0, 19.0)
    ax.text(4, 6.0, "Compression: query attends to M router summaries, not to all Nk keys.\nComplexity: O(Nq·M + M·Nk + Nk·d).", fontsize=6.2, color=MUTED)

    # 4. routing + LSE fusion
    panel(ax, 50, 1.5, 48.5, 47.0, "4. Routing branch & LSE fusion", title_size=11.5)
    box(ax, 53.0, 37.0, 20.0, 8.0, "top-k per router", "topk(router_key, K) → K_top,V_top\n[B,8,M,K,32]", "mita", title_size=7.0, body_size=5.4)
    box(ax, 76.0, 37.0, 20.0, 8.0, "query → expert", "argmax(Q·R^T) → K_r,V_r\n[B,8,Nq,K,32]", "white", title_size=6.6, body_size=5.3)
    box(ax, 53.0, 24.0, 43.0, 8.0, "routing attention", "logits_r = Q·K_r^T·scale; out_r = softmax(logits_r)·V_r; lse_r = logsumexp(logits_r)",
        "mita", title_size=7.0, body_size=5.2)
    box(ax, 53.0, 12.0, 43.0, 7.0, "LSE fusion", "lse = logaddexp(lse_c, lse_r); w_c=exp(lse_c-lse); w_r=exp(lse_r-lse)\nout = w_c·out_c + w_r·out_r → [B,8,Nq,32]", "mita", title_size=7.0, body_size=5.1)
    box(ax, 53.0, 2.8, 43.0, 5.5, "out_proj", "merge heads → [B,Nq,256]; Linear 256→256; then FFN + γ gate", "white", title_size=7.0, body_size=5.2)
    arrow(ax, 63.0, 37.0, 63.0, 32.0)
    arrow(ax, 86.0, 37.0, 86.0, 32.0)
    arrow(ax, 63.0, 24.0, 63.0, 19.0)
    arrow(ax, 86.0, 24.0, 86.0, 19.0)
    arrow(ax, 63.0, 12.0, 63.0, 8.3)
    ax.text(53.0, 31.0, "A: K=16; P3*: K=32. Compression and routing outputs are fused exactly by LSE.",
            fontsize=6.0, color=MUTED)
    out = os.path.join(OUT, "ref_mita.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    build_vc3()
    build_b0()
    build_b1()
    build_a()
    build_p3sa()
    build_mita()
