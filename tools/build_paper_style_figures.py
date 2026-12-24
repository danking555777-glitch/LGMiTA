"""Clean, paper-style architecture figures for the P3-free model family."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figs_paper")
os.makedirs(OUT, exist_ok=True)

plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "backbone": ("#EAF1FB", "#5B7C99"),
    "proj": ("#F8F8F8", "#7F7F7F"),
    "aifi": ("#FCE4D6", "#C55A11"),
    "ccfm": ("#E2EFDA", "#548235"),
    "detail": ("#FFF2CC", "#BF9000"),
    "mita": ("#E4DFEC", "#7030A0"),
    "decoder": ("#DDEBF7", "#2E75B6"),
    "p3star": ("#F8CBAD", "#C55A11"),
    "ink": "#1F1F1F",
}


def new_canvas():
    fig, ax = plt.subplots(figsize=(15, 8.5), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig, ax


def box(ax, x, y, w, h, title, body="", kind="proj", title_size=12.0, body_size=9.8,
        dashed=False, title_weight="bold"):
    fill, edge = COLORS[kind]
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.8",
        linewidth=1.15, edgecolor=edge, facecolor=fill,
        linestyle=(0, (4, 2)) if dashed else "-",
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 1.05, title, ha="center", va="top",
            fontsize=title_size, fontweight=title_weight, color=COLORS["ink"], zorder=4)
    if body:
        ax.text(x + w / 2, y + (h - 2.1) / 2 - 0.15, body, ha="center", va="center",
                fontsize=body_size, color=COLORS["ink"], linespacing=1.18, zorder=4)


def arrow(ax, x1, y1, x2, y2, label=None, rad=0.0, color="#555555", lw=1.15,
          label_size=8.8, label_offset=(0, 0), label_bbox=True, ls="-"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10,
        linewidth=lw, color=color, connectionstyle=f"arc3,rad={rad}",
        shrinkA=1.5, shrinkB=1.5, zorder=1,
        linestyle=ls,
    ))
    if label:
        mx, my = (x1 + x2) / 2 + label_offset[0], (y1 + y2) / 2 + label_offset[1]
        kw = {}
        if label_bbox:
            kw["bbox"] = dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92)
        ax.text(mx, my, label, ha="center", va="center", fontsize=label_size,
                color="#444444", zorder=5, **kw)


def model_label(ax, text):
    ax.text(2, 97.2, text, ha="left", va="top", fontsize=11.5, color="#666666", zorder=6)


def draw_backbone(ax, labels, y=8, h=82):
    box(ax, 2, y, 11, h, "PResNet-50", "\n".join(labels), "backbone", title_size=12.0, body_size=10.2)


def backbone_edges(ax, detail=False, p3=False):
    arrow(ax, 13, 81.5, 18, 81.5)
    arrow(ax, 13, 54.5, 18, 54.5)
    if p3:
        arrow(ax, 13, 25.5, 18, 25.5)
    if detail:
        arrow(ax, 13, 14, 16, 14, label="C2", label_offset=(-2.7, 2.1), label_size=8.3)


def draw_p5_branch(ax, y=76, aifi=True):
    box(ax, 18, y, 10, 11, "1×1", "P5\n2048→256", "proj", body_size=9.0)
    if aifi:
        box(ax, 32, y, 14, 11, "AIFI", "1 layer\n8 heads", "aifi", body_size=9.6)
    box(ax, 50, y, 11, 11, "1×1", "P5_lat", "proj", body_size=9.4)
    arrow(ax, 28, y + 5.5, 32, y + 5.5)
    arrow(ax, 46, y + 5.5, 50, y + 5.5)


def draw_p4_proj(ax, y=49):
    box(ax, 18, y, 10, 11, "1×1", "P4\n1024→256", "proj", body_size=9.0)


def draw_p3_proj(ax):
    box(ax, 18, 20, 10, 11, "1×1", "P3\n512→256", "proj", body_size=9.0)


def draw_decoder(ax, y, h, levels):
    box(ax, 86, y, 13, h, "Decoder", f"6 layers\n{levels} levels", "decoder", body_size=9.8)


def draw_ccfm(ax, y=41, h=22, levels="2 levels"):
    box(ax, 64, y, 18, h, "CCFM", f"FPN + PAN\nCSPRep-3\n{levels}", "ccfm", body_size=9.8)


def draw_detail_branch(ax, p3star=False):
    body = "C2 → D3 (s8)\n→ D4 (s16)" if p3star else "C2 → D4 (s16)\nDW-sep ×2"
    box(ax, 16, 6, 22, 15, "DetailBranch", body, "detail", body_size=9.2)


def draw_detail_fusion(ax, mita=False):
    body = "local CSPRep-2\nMiTA: Q=P4, KV=[D4h,P4]" if mita else "local CSPRep-2\n(P4, D4)"
    box(ax, 37, 33, 23, 18, "DetailFusion", body, "mita" if mita else "detail", body_size=8.9)


def draw_p3star(ax):
    box(ax, 54, 6, 23, 15, "P3*", "local Conv3×3\nMiTA: Q=D3p, KV=[D3p,P4b]",
        "p3star", body_size=8.7)
    arrow(ax, 38, 12, 54, 12, label="D3", label_offset=(0, 1.5), label_size=8.3)


def draw_encoder_edges(ax, p3star=False, mita=False, y_ccfm=41, h_ccfm=22, dec_y=40, dec_h=26):
    # P4 to detail fusion / CCFM
    if mita:
        arrow(ax, 28, 54.5, 37, 46, label="P4", label_offset=(-1.0, 1.2))
        arrow(ax, 38, 20, 43, 33, label="D4", label_offset=(1.4, 0.3))
        arrow(ax, 60, 42, 64, 49, label="P4a", label_offset=(0.0, 1.6))
    else:
        arrow(ax, 28, 54.5, 64, 54.5, label="P4", label_offset=(0, 1.4))
    # P5_lat to CCFM
    arrow(ax, 61, 80, 67, y_ccfm + h_ccfm, label="P5_lat", label_offset=(1.0, 1.2))
    # CCFM to decoder
    if p3star:
        arrow(ax, 82, 55, 86, 54, label="P4b", label_offset=(0.8, 1.3))
        arrow(ax, 82, 64, 86, 63, label="P5b", label_offset=(0.8, 1.3))
        # P4b branches down to P3*
        arrow(ax, 73, 41, 67, 21, label="P4b", label_offset=(-1.5, 1.8))
        # P3* to decoder
        arrow(ax, 77, 13, 86, dec_y + 8, label="P3*", label_offset=(0.8, 1.2))
    else:
        arrow(ax, 82, 49, 86, 49, label="P4b", label_offset=(0.8, 1.3))
        arrow(ax, 82, 58, 86, 58, label="P5b", label_offset=(0.8, 1.3))


def figure_vc3():
    fig, ax = new_canvas()
    model_label(ax, "V-C3  (original RT-DETRv2-R50 baseline)")
    draw_backbone(ax, ["C3 s8", "C4 s16", "C5 s32"])
    backbone_edges(ax, p3=True)
    draw_p5_branch(ax)
    draw_p4_proj(ax)
    draw_p3_proj(ax)
    # P3/P4 to CCFM
    arrow(ax, 28, 54.5, 64, 58, label="P4", label_offset=(0, 1.4))
    arrow(ax, 28, 25.5, 64, 38, label="P3", label_offset=(0, 1.4))
    arrow(ax, 61, 80, 68, 62, label="P5_lat", label_offset=(1.0, 1.2))
    box(ax, 64, 32, 18, 30, "CCFM", "FPN + PAN\nCSPRep-3\n3 levels", "ccfm", body_size=9.8)
    draw_decoder(ax, 30, 42, 3)
    arrow(ax, 82, 39, 86, 39, label="P3", label_offset=(0, 1.4))
    arrow(ax, 82, 50, 86, 50, label="P4", label_offset=(0, 1.4))
    arrow(ax, 82, 61, 86, 61, label="P5", label_offset=(0, 1.4))
    fig.savefig(os.path.join(OUT, "paper_vc3.png"), dpi=300, facecolor="white")
    plt.close(fig)


def figure_b0():
    fig, ax = new_canvas()
    model_label(ax, "B0  (P3-free, 2-level)")
    draw_backbone(ax, ["C4 s16", "C5 s32"], y=35, h=52)
    backbone_edges(ax)
    draw_p5_branch(ax)
    draw_p4_proj(ax)
    # P4 direct to CCFM
    arrow(ax, 28, 54.5, 64, 54.5, label="P4", label_offset=(0, 1.4))
    arrow(ax, 61, 80, 66, 63, label="P5_lat", label_offset=(1.0, 1.2))
    draw_ccfm(ax, levels="2 levels")
    draw_decoder(ax, 40, 26, 2)
    arrow(ax, 82, 49, 86, 49, label="P4b", label_offset=(0.8, 1.3))
    arrow(ax, 82, 58, 86, 58, label="P5b", label_offset=(0.8, 1.3))
    fig.savefig(os.path.join(OUT, "paper_b0.png"), dpi=300, facecolor="white")
    plt.close(fig)


def figure_b1():
    fig, ax = new_canvas()
    model_label(ax, "B1  (C2 detail branch + local P4 fusion)")
    draw_backbone(ax, ["C2 s4", "C4 s16", "C5 s32"])
    backbone_edges(ax, detail=True)
    draw_p5_branch(ax)
    draw_p4_proj(ax)
    draw_detail_branch(ax)
    draw_detail_fusion(ax, mita=False)
    draw_ccfm(ax)
    draw_decoder(ax, 40, 26, 2)
    # re-use edges but the local fusion output is P4a
    arrow(ax, 28, 54.5, 37, 46, label="P4", label_offset=(-1.0, 1.2))
    arrow(ax, 38, 20, 43, 33, label="D4", label_offset=(1.4, 0.3))
    arrow(ax, 60, 42, 64, 49, label="P4a", label_offset=(0.0, 1.6))
    arrow(ax, 61, 80, 67, 63, label="P5_lat", label_offset=(1.2, 1.2))
    arrow(ax, 82, 49, 86, 49, label="P4b", label_offset=(0.8, 1.3))
    arrow(ax, 82, 58, 86, 58, label="P5b", label_offset=(0.8, 1.3))
    fig.savefig(os.path.join(OUT, "paper_b1.png"), dpi=300, facecolor="white")
    plt.close(fig)


def figure_a():
    fig, ax = new_canvas()
    model_label(ax, "A  (P4 DetailFusion with MiTA)")
    draw_backbone(ax, ["C2 s4", "C4 s16", "C5 s32"])
    backbone_edges(ax, detail=True)
    draw_p5_branch(ax)
    draw_p4_proj(ax)
    draw_detail_branch(ax)
    draw_detail_fusion(ax, mita=True)
    draw_ccfm(ax)
    draw_decoder(ax, 40, 26, 2)
    draw_encoder_edges(ax, p3star=False, mita=True)
    fig.savefig(os.path.join(OUT, "paper_a.png"), dpi=300, facecolor="white")
    plt.close(fig)


def figure_p3sa():
    fig, ax = new_canvas()
    model_label(ax, "P3S-A  (P3* reconstructed from C2/D3)")
    draw_backbone(ax, ["C2 s4", "C4 s16", "C5 s32"])
    backbone_edges(ax, detail=True)
    draw_p5_branch(ax)
    draw_p4_proj(ax)
    draw_detail_branch(ax, p3star=True)
    draw_detail_fusion(ax, mita=True)
    draw_ccfm(ax)
    draw_p3star(ax)
    draw_decoder(ax, 24, 42, 3)
    draw_encoder_edges(ax, p3star=True, mita=True)
    # add backbone edges not drawn by draw_encoder_edges? it draws P5/P4; C2 label is in detail branch helper.
    fig.savefig(os.path.join(OUT, "paper_p3sa.png"), dpi=300, facecolor="white")
    plt.close(fig)


def figure_detail():
    fig, ax = new_canvas()
    ax.text(2, 96, "(a) P4 DetailFusion  (A / P3S-A)", ha="left", va="top",
            fontsize=13, fontweight="bold", color="#444444")
    ax.text(52, 96, "(b) P3*  (P3S-A, design)", ha="left", va="top",
            fontsize=13, fontweight="bold", color="#444444")

    # Panel (a)
    box(ax, 2, 68, 10, 12, "P4", "256×40×40", "proj", body_size=8.4)
    box(ax, 2, 32, 10, 12, "D4", "64×40×40", "detail", body_size=8.4)
    box(ax, 15, 68, 17, 12, "local", "CSPRep-2\nconcat(P4,D4)", "detail", body_size=8.6)
    box(ax, 15, 34, 17, 16, "global", "MiTA + FFN\nQ=P4, KV=[D4h,P4]\nD4h=1×1(D4)", "mita", body_size=8.0)
    box(ax, 35, 51, 7, 12, "Gate", "γ1", "proj", title_size=10, body_size=10)
    # output label without an extra large box
    ax.text(47, 57, "P4a", ha="center", va="center", fontsize=11, fontweight="bold", color="#222222")
    arrow(ax, 12, 74, 15, 74)
    arrow(ax, 12, 38, 15, 70, rad=-0.12)
    arrow(ax, 12, 71, 15, 45, rad=0.12)
    arrow(ax, 12, 38, 15, 40)
    arrow(ax, 32, 74, 35, 58, rad=-0.1)
    arrow(ax, 32, 44, 35, 54, rad=0.1)
    arrow(ax, 42, 57, 46.5, 57)
    ax.text(2.5, 25, "Note: D4h = 1×1 64→256; local normally works on concat(P4,D4).",
            ha="left", va="top", fontsize=8.0, color="#666666")

    # Panel (b)
    box(ax, 52, 68, 10, 12, "D3", "64×80×80", "detail", body_size=8.4)
    box(ax, 52, 32, 10, 12, "P4b", "256×40×40", "proj", body_size=8.4)
    box(ax, 65, 68, 17, 12, "local", "Conv3×3\nD3→256", "detail", body_size=8.4)
    box(ax, 65, 34, 17, 16, "global", "MiTA + FFN\nQ=D3p, KV=[D3p,P4b]\nD3p=1×1(D3)", "mita", body_size=8.0)
    box(ax, 85, 51, 7, 12, "Gate", "γ3", "proj", title_size=10, body_size=10)
    ax.text(96, 57, "P3*", ha="center", va="center", fontsize=11, fontweight="bold", color="#222222")
    arrow(ax, 62, 74, 65, 74)
    arrow(ax, 62, 38, 65, 70, rad=-0.10)
    arrow(ax, 62, 71, 65, 45, rad=0.10)
    arrow(ax, 62, 38, 65, 40)
    arrow(ax, 82, 74, 85, 58, rad=-0.1)
    arrow(ax, 82, 44, 85, 54, rad=0.1)
    arrow(ax, 92, 57, 93.8, 57)
    ax.text(52.5, 25, "Note: P3* is used only as decoder memory; no bottom-up write-back to P4.",
            ha="left", va="top", fontsize=8.0, color="#666666")
    fig.savefig(os.path.join(OUT, "paper_detail.png"), dpi=300, facecolor="white")
    plt.close(fig)


def crop_white(path, margin=55):
    from pathlib import Path
    from PIL import Image, ImageChops
    p = Path(path)
    img = Image.open(p).convert("RGB")
    bg = Image.new("RGB", img.size, (255, 255, 255))
    bbox = ImageChops.difference(img, bg).getbbox()
    if not bbox:
        return
    left, top, right, bottom = bbox
    left = max(0, left - margin)
    top = max(0, top - margin)
    right = min(img.width, right + margin)
    bottom = min(img.height, bottom + margin)
    img.crop((left, top, right, bottom)).save(p.with_name(p.stem + "_crop.png"), dpi=(300, 300))


if __name__ == "__main__":
    figure_vc3()
    figure_b0()
    figure_b1()
    figure_a()
    figure_p3sa()
    figure_detail()
    for name in ("paper_vc3", "paper_b0", "paper_b1", "paper_a", "paper_p3sa", "paper_detail"):
        crop_white(os.path.join(OUT, name + ".png"))
    print("saved to", OUT)
