"""Build a landscape Word document with detailed P3-free structure flowcharts."""
from __future__ import annotations

import os

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "docs", "figs")
OUT = os.path.join(ROOT, "docs", "P3-Free_HR-LGMiTA_模型结构逐步流程图详解.docx")

BODY_LATIN = "Calibri"
BODY_CJK = "SimSun"
HEAD_CJK = "Microsoft YaHei"
MONO = "Consolas"
ACCENT = RGBColor(0x1B, 0x4F, 0x72)
MUTED = RGBColor(0x59, 0x59, 0x59)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x22, 0x22, 0x22)


def set_cjk(run, cjk_font=BODY_CJK):
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), cjk_font)
    if run.font.name is None:
        run.font.name = BODY_LATIN


def patch_style(style, latin, cjk, size=None, color=None, bold=None):
    style.font.name = latin
    if size is not None:
        style.font.size = Pt(size)
    if color is not None:
        style.font.color.rgb = color
    if bold is not None:
        style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), cjk)


def setup_document():
    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Cm(29.7)
    section.page_height = Cm(21.0)
    section.top_margin = Cm(0.85)
    section.bottom_margin = Cm(0.85)
    section.left_margin = Cm(1.15)
    section.right_margin = Cm(1.15)

    normal = doc.styles["Normal"]
    patch_style(normal, BODY_LATIN, BODY_CJK, size=10.5, color=DARK)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.22
    for level, size in ((1, 17), (2, 13.5), (3, 11.5)):
        patch_style(doc.styles[f"Heading {level}"], BODY_LATIN, HEAD_CJK,
                    size=size, color=ACCENT, bold=True)

    header = section.header.paragraphs[0]
    header.text = "MiTA_AIFI  |  P3-Free HR-LGMiTA 模型结构逐步流程图详解"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in header.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = MUTED
        run.font.name = BODY_LATIN
        set_cjk(run)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("P3-Free HR-LGMiTA  |  2026-12-17  |  ")
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED
    set_cjk(run)
    _add_page_field(footer)
    return doc


def _add_page_field(paragraph):
    run = paragraph.add_run()
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(sep)
    run._r.append(end)


def para(doc, text="", size=10.5, bold=False, italic=False, color=None,
         align=None, before=0, after=5, style=None):
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color
    set_cjk(run)
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    return p


def bullet(doc, text, label=None, size=10.0):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Cm(0.75)
    p.paragraph_format.space_after = Pt(2)
    if label:
        r0 = p.add_run(label)
        r0.bold = True
        r0.font.size = Pt(size)
        set_cjk(r0)
    run = p.add_run(text)
    run.font.size = Pt(size)
    set_cjk(run)
    return p


def shade_cell(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = tcpr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tcpr.append(shd)
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)


def cell_margins(cell, top=55, start=75, bottom=55, end=75):
    tcpr = cell._tc.get_or_add_tcPr()
    tcmar = tcpr.find(qn("w:tcMar"))
    if tcmar is None:
        tcmar = OxmlElement("w:tcMar")
        tcpr.append(tcmar)
    for tag, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        el = tcmar.find(qn(f"w:{tag}"))
        if el is None:
            el = OxmlElement(f"w:{tag}")
            tcmar.append(el)
        el.set(qn("w:w"), str(value))
        el.set(qn("w:type"), "dxa")


def add_table(doc, headers, rows, widths, font_size=8.0, header_fill="1B4F72"):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell_margins(cell)
        shade_cell(cell, header_fill)
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(header)
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = WHITE
        set_cjk(run)
    for row_idx, row in enumerate(rows):
        cells = table.add_row().cells
        for col_idx, value in enumerate(row):
            cell = cells[col_idx]
            cell_margins(cell)
            if row_idx % 2 == 1:
                shade_cell(cell, "EEF4F8")
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if col_idx in (0, 1, 2) else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(str(value))
            run.font.size = Pt(font_size)
            set_cjk(run)
    for row in table.rows:
        for i, cell in enumerate(row.cells):
            cell.width = Cm(widths[i])
        trpr = row._tr.get_or_add_trPr()
        cant = trpr.find(qn("w:cantSplit"))
        if cant is None:
            cant = OxmlElement("w:cantSplit")
            trpr.append(cant)
        cant.set(qn("w:val"), "true")
    trpr = table.rows[0]._tr.get_or_add_trPr()
    if trpr.find(qn("w:tblHeader")) is None:
        h = OxmlElement("w:tblHeader")
        h.set(qn("w:val"), "true")
        trpr.append(h)
    return table


def caption(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(8.5)
    run.font.color.rgb = MUTED
    set_cjk(run)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(5)


def picture(doc, name, width_cm=24.0):
    path = os.path.join(FIGS, name)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.0
    run = p.add_run()
    run.add_picture(path, width=Cm(width_cm))
    return p


def step_table(doc, title, rows):
    add_table(
        doc,
        ["步骤", "操作 / 模块", "输入 → 输出（640 输入，batch=B）", "说明"],
        rows,
        widths=[1.0, 5.1, 10.8, 8.1],
        font_size=7.7,
    )
    caption(doc, title)


# ---------------------------------------------------------------- table data
VC3_ROWS = [
    ("01", "输入 + PResNet-50", "x [B,3,640,640] → C3 [B,512,80,80]; C4 [B,1024,40,40]; C5 [B,2048,20,20]", "backbone; P3/P4/P5 的 stride 为 8/16/32; C3 在 V-C3 中会被使用"),
    ("02", "1×1 通道投影", "C3→P3 [B,256,80,80]; C4→P4 [B,256,40,40]; C5→P5 [B,256,20,20]", "每层 1×1 Conv+BN; hidden_dim=256"),
    ("03", "AIFI(P5)", "P5 [B,256,20,20] → P5a [B,256,20,20]", "1×TransformerEncoderLayer; 8 heads; FFN1024; 2D sincos; post-norm"),
    ("04", "lateral 1×1", "P5a → P5_lat [B,256,20,20]", "lateral_convs[0]"),
    ("05", "nearest ↑2× + concat P4", "P5_lat → [B,256,40,40]; concat P4 → [B,512,40,40]", "上采样后按通道拼接"),
    ("06", "fpn_blocks[0] CSPRep-3", "concat [B,512,40,40] → P4_t [B,256,40,40]", "CSPRep-3; 2 个 1×1 分支 + 3 个 RepVGG; hidden=256"),
    ("07", "lateral 1×1", "P4_t → P4_lat [B,256,40,40]", "lateral_convs[1]; 供 P3 融合和 PAN 使用"),
    ("08", "nearest ↑2× + concat P3", "P4_lat → [B,256,80,80]; concat P3 → [B,512,80,80]", "P3 来自步骤 02"),
    ("09", "fpn_blocks[1] CSPRep-3", "concat [B,512,80,80] → P3_t [B,256,80,80]", "最终 P3 为 P3_t; 之后不再下采样"),
    ("10", "PAN downsample + concat", "Conv3×3 s2(P3_t) → [B,256,40,40]; concat P4_lat → [B,512,40,40]", "downsample_convs[0]; P4_lat 来自步骤 07"),
    ("11", "pan_blocks[0] CSPRep-3", "concat [B,512,40,40] → P4_p [B,256,40,40]", "最终 P4 为 P4_p; P4_t 不直接进 decoder"),
    ("12", "PAN downsample + concat", "Conv3×3 s2(P4_p) → [B,256,20,20]; concat P5_lat → [B,512,20,20]", "downsample_convs[1]"),
    ("13", "pan_blocks[1] CSPRep-3", "concat [B,512,20,20] → P5_p [B,256,20,20]", "最终 P5 为 P5_p"),
    ("14", "encoder outputs → flatten", "[P3_t,P4_p,P5_p] → tokens [B,8400,256]", "6400+1600+400=8400 tokens @640"),
    ("15", "decoder input_proj + query selection", "tokens → 300 queries + reference boxes", "input_proj 1×1+BN; anchors; enc_score_head topk; denoise=100"),
    ("16", "6 decoder layers + heads", "queries + memory → pred_logits [B,300,80], pred_boxes [B,300,4]", "self-attn; deformable cross-attn (3 levels, 4 pts); FFN; heads; aux"),
]

B0_ROWS = [
    ("01", "输入 + PResNet-50", "x [B,3,640,640] → C4 [B,1024,40,40]; C5 [B,2048,20,20]", "return_idx=[2,3]; C3 仍在 backbone 内计算但不使用"),
    ("02", "1×1 通道投影", "C4→P4 [B,256,40,40]; C5→P5 [B,256,20,20]", "每层 1×1 Conv+BN"),
    ("03", "AIFI(P5)", "P5 [B,256,20,20] → P5a [B,256,20,20]", "1×TransformerEncoderLayer; 8 heads; FFN1024; 2D sincos; post-norm"),
    ("04", "lateral 1×1", "P5a → P5_lat [B,256,20,20]", "lateral_convs[0]"),
    ("05", "nearest ↑2× + concat P4", "P5_lat → [B,256,40,40]; concat P4 → [B,512,40,40]", "无 P3"),
    ("06", "fpn_blocks[0] CSPRep-3", "concat [B,512,40,40] → P4_t [B,256,40,40]", "最终 P4 = P4_t"),
    ("07", "PAN downsample + concat", "Conv3×3 s2(P4_t) → [B,256,20,20]; concat P5_lat → [B,512,20,20]", "downsample_convs[0]"),
    ("08", "pan_blocks[0] CSPRep-3", "concat [B,512,20,20] → P5_p [B,256,20,20]", "最终 P5 = P5_p"),
    ("09", "encoder outputs → flatten", "[P4_t,P5_p] → tokens [B,2000,256]", "1600+400=2000 tokens @640"),
    ("10", "decoder input_proj + query selection", "tokens → 300 queries + reference boxes", "2 levels; anchors; denoise=100"),
    ("11", "6 decoder layers", "queries + memory → 6 layer outputs", "self-attn; deformable cross-attn (2 levels, 4 pts); FFN"),
    ("12", "heads", "layer outputs → pred_logits [B,300,80], pred_boxes [B,300,4]", "class Linear; box MLP; sigmoid"),
]

B1_ROWS = [
    ("01", "输入 + PResNet-50", "x [B,3,640,640] → C2 [B,256,160,160]; C4 [B,1024,40,40]; C5 [B,2048,20,20]", "return_idx=[0,2,3]; C3 仍在 backbone 内计算但不使用"),
    ("02", "1×1 通道投影", "C4→P4 [B,256,40,40]; C5→P5 [B,256,20,20]", "C2 走 DetailBranch"),
    ("03", "AIFI(P5) + lateral", "P5 → P5a → P5_lat [B,256,20,20]", "AIFI 1 层 8-head; FFN1024; lateral 1×1"),
    ("04", "DetailBranch: stem + 局部块", "C2 → E4 [B,64,160,160]", "1×1 256→64+BN+SiLU; 2×[DW3×3+BN+SiLU; PW1×1+BN+SiLU]"),
    ("05", "DetailBranch: 下采样", "E4 → D3 [B,64,80,80] → D4 [B,64,40,40]", "两次 Conv3×3 s2; D3 是中间张量，B1 只使用 D4"),
    ("06", "P4 local fusion", "concat(P4,D4) → [B,320,40,40] → P4^a [B,256,40,40]", "CSPRep-2; local only; no gamma branch"),
    ("07", "top-down fusion", "P5_lat ↑2× + P4^a → [B,512,40,40] → P4^b [B,256,40,40]", "fpn_blocks[0] CSPRep-3"),
    ("08", "PAN bottom-up fusion", "down(P4^b) + P5_lat → [B,512,20,20] → P5^b [B,256,20,20]", "pan_blocks[0] CSPRep-3"),
    ("09", "encoder outputs → flatten", "[P4^b,P5^b] → tokens [B,2000,256]", "1600+400=2000 tokens @640"),
    ("10", "decoder input_proj + query selection", "tokens → 300 queries + reference boxes", "2 levels; anchors; denoise=100"),
    ("11", "6 decoder layers", "queries + memory → 6 layer outputs", "self-attn; deformable cross-attn (2 levels, 4 pts); FFN"),
    ("12", "heads", "layer outputs → pred_logits [B,300,80], pred_boxes [B,300,4]", "class Linear; box MLP; sigmoid"),
]

A_ROWS = [
    ("01", "输入 + PResNet-50", "x [B,3,640,640] → C2 [B,256,160,160]; C4 [B,1024,40,40]; C5 [B,2048,20,20]", "return_idx=[0,2,3]"),
    ("02", "1×1 通道投影", "C4→P4 [B,256,40,40]; C5→P5 [B,256,20,20]", "C2 走 DetailBranch"),
    ("03", "AIFI(P5) + lateral", "P5 → P5a → P5_lat [B,256,20,20]", "AIFI 1 层 8-head; FFN1024; lateral 1×1"),
    ("04", "DetailBranch: stem + 局部块", "C2 → E4 [B,64,160,160]", "1×1 256→64+BN+SiLU; 2×[DW3×3+BN+SiLU; PW1×1+BN+SiLU]"),
    ("05", "DetailBranch: 下采样", "E4 → D3 [B,64,80,80] → D4 [B,64,40,40]", "D3 是中间张量；A 只使用 D4"),
    ("06", "P4 local branch", "concat(P4,D4) → [B,320,40,40] → local [B,256,40,40]", "CSPRep-2"),
    ("07", "P4 global: tokens + embeddings", "D4→1×1 64→256 → D4h [B,256,40,40]; Q=P4 [B,1600,256]; KV=[D4h,P4] [B,3200,256]", "level embed (D4=0, P4=1); 2D sincos; q/k/v projections after norm"),
    ("08", "P4 MiTA global", "Q/KV → out [B,256,40,40]", "router pooling 5×5/level = 50 landmarks; topk16; compression+routing; LSE"),
    ("09", "FFN + gate → P4^a", "global + FFN(LayerNorm(global)); P4^a = local + γ1·0.1·global", "γ1 init=0; global branch output is not zero-initialized; FFN 1024"),
    ("10", "top-down fusion", "P5_lat ↑2× + P4^a → [B,512,40,40] → P4^b [B,256,40,40]", "fpn_blocks[0] CSPRep-3"),
    ("11", "PAN bottom-up fusion", "down(P4^b) + P5_lat → [B,512,20,20] → P5^b [B,256,20,20]", "pan_blocks[0] CSPRep-3"),
    ("12", "encoder outputs → flatten", "[P4^b,P5^b] → tokens [B,2000,256]", "1600+400=2000 tokens @640"),
    ("13", "decoder input_proj + query selection", "tokens → 300 queries + reference boxes", "2 levels; anchors; denoise=100"),
    ("14", "6 decoder layers", "queries + memory → 6 layer outputs", "self-attn; deformable cross-attn (2 levels, 4 pts); FFN"),
    ("15", "heads", "layer outputs → pred_logits [B,300,80], pred_boxes [B,300,4]", "class Linear; box MLP; sigmoid"),
]

P3SA_ROWS = [
    ("01", "输入 + PResNet-50", "x [B,3,640,640] → C2 [B,256,160,160]; C4 [B,1024,40,40]; C5 [B,2048,20,20]", "return_idx=[0,2,3]"),
    ("02", "1×1 通道投影", "C4→P4 [B,256,40,40]; C5→P5 [B,256,20,20]", "C2 走 DetailBranch"),
    ("03", "AIFI(P5) + lateral", "P5 → P5a → P5_lat [B,256,20,20]", "AIFI 1 层 8-head; FFN1024; lateral 1×1"),
    ("04", "DetailBranch: stem + 局部块", "C2 → E4 [B,64,160,160]", "1×1 256→64+BN+SiLU; 2×[DW3×3+BN+SiLU; PW1×1+BN+SiLU]"),
    ("05", "DetailBranch: 下采样", "E4 → D3 [B,64,80,80] → D4 [B,64,40,40]", "D3/D4 均被 P3S-A 使用"),
    ("06", "P4 local branch", "concat(P4,D4) → [B,320,40,40] → local [B,256,40,40]", "CSPRep-2"),
    ("07", "P4 global: tokens + embeddings", "D4→D4h; Q=P4 [B,1600,256]; KV=[D4h,P4] [B,3200,256]", "level embed (D4=0, P4=1); 2D sincos"),
    ("08", "P4 MiTA global", "Q/KV → out [B,256,40,40]", "router pooling 5×5/level = 50; topk16; FFN1024"),
    ("09", "P4 gate + CCFM top-down", "P4^a = local + γ1·0.1·global; P5_lat↑ + P4^a → P4^b [B,256,40,40]", "fpn_blocks[0] CSPRep-3"),
    ("10", "PAN bottom-up fusion", "down(P4^b) + P5_lat → P5^b [B,256,20,20]", "pan_blocks[0] CSPRep-3"),
    ("11", "P3* local + projection", "D3 → D3p [B,256,80,80]; D3 → local3 [B,256,80,80]", "D3p:1×1 64→256; local3:Conv3×3 64→256+BN+SiLU"),
    ("12", "P3* MiTA global", "Q=D3p [B,6400,256]; KV=[D3p,P4^b] [B,8000,256] → out [B,256,80,80]", "level embed (D3=0,P4=1)+2D sincos; per-level pool (D3=8,P4=5)=89 landmarks; topk32; FFN512"),
    ("13", "P3* gate", "P3* = local3 + γ3·s3·global3 → P3* [B,256,80,80]", "γ3 init=0; P3* 只作为 decoder memory，不写回 P4"),
    ("14", "decoder memory + flatten", "[P3*,P4^b,P5^b] → [B,8400,256]", "6400+1600+400=8400 tokens @640"),
    ("15", "decoder input_proj + query selection", "tokens → 300 queries + reference boxes", "3 levels; anchors (3 levels); denoise=100"),
    ("16", "6 decoder layers", "queries + memory → 6 layer outputs", "self-attn; deformable cross-attn (3 levels, 4 pts); FFN"),
    ("17", "heads", "layer outputs → pred_logits [B,300,80], pred_boxes [B,300,4]", "class Linear; box MLP; sigmoid"),
]


def build():
    doc = setup_document()

    # Cover
    for _ in range(2):
        doc.add_paragraph()
    para(doc, "MiTA_AIFI 研究项目", size=13, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
    para(doc, "P3-Free HR-LGMiTA", size=32, bold=True, color=ACCENT, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    para(doc, "模型结构逐步流程图详解", size=25, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=20)
    para(doc, "原版 V-C3  ·  B0  ·  B1  ·  A  ·  P3S-A  ·  MiTA / AIFI / CSPRep / DetailBranch / Decoder 内部展开",
         size=12, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, after=28)
    para(doc, "本版把每一个操作、每一个关键张量和每一步连接都画进流程图；步骤编号与后面的步骤表一一对应。",
         size=10, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, after=16)
    para(doc, "版本：v1.0（2026-12-17）  |  P3S-A、A+LG、B1+LG、A-C2 为设计/扩展变体，尚未训练",
         size=9.5, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
    doc.add_page_break()

    # Reading guide
    doc.add_heading("阅读说明与图例", level=1)
    para(doc, "所有主图使用统一格式：每个方框是一个编号步骤；方框标题是模块/操作，框内 in/out 行给出输入和输出张量；"
              "箭头按 01→02→03… 的蛇形顺序连接。编号与紧随其后的步骤表一致。复合模块再在后面单独展开。", size=10)
    para(doc, "图中形状默认对应 640×640 输入、单张图像（batch=B）。B 为 batch，C 为通道，H/W 为特征高宽，"
              "N 为 token 数，s 为 stride，M 为 landmark 数，K 为 top-k 数。", size=10)
    add_table(
        doc,
        ["颜色", "含义", "典型模块"],
        [
            ("蓝色", "Backbone / 输入", "PResNet-50、输入 x"),
            ("浅蓝", "Decoder", "RTDETRTransformerv2、6 decoder layers"),
            ("绿色", "CNN 模块", "DetailBranch、CSPRep、fpn/pan blocks"),
            ("橙色", "AIFI", "1×TransformerEncoderLayer（P5）"),
            ("紫色", "MiTA", "DetailFusion 的 global 分支、P3* 的 global 分支、旧 LG-MiTA"),
            ("灰色/黄色", "基础操作 / 输出", "concat、Conv、输出 encoder memory / 预测结果"),
        ],
        widths=[2.1, 4.5, 18.5],
        font_size=9.0,
    )
    caption(doc, "表 0  图中颜色与模块含义")
    para(doc, "关键约定：", bold=True, before=4, after=2)
    bullet(doc, "“↑2×”指最近邻上采样 2 倍；“↓”或“Conv3×3 s2”指 stride-2 下采样；“concat”指按通道拼接。", label="操作：")
    bullet(doc, "CSPRep-N 指 N 个 RepVGG bottleneck；AIFI 是 1 层 vanilla Transformer encoder layer；MiTA 的详细计算在第 6.4 节。", label="模块：")
    bullet(doc, "V-C3 中 P3_t、P4_p、P5_p 才是最终 encoder outputs；B0/B1/A 中 P4_t 或 P4^b、P5_p/P5^b 是最终输出；P3S-A 中 P3* 是额外 memory。", label="最终输出：")

    # helper for model section
    def model_section(heading, summary, image, table_caption, rows, image_width=24.0):
        h = doc.add_heading(heading, level=1)
        h.paragraph_format.page_break_before = True
        picture(doc, image, image_width)
        h2 = doc.add_heading(heading + "：逐步说明", level=2)
        h2.paragraph_format.page_break_before = True
        para(doc, summary, size=10.0, after=4)
        step_table(doc, table_caption, rows)

    model_section(
        "1. 原版 RT-DETRv2-R50（V-C3）",
        "原版为 3-level encoder/decoder：P3/P4/P5 都进入 decoder；AIFI 只作用于 P5；"
        "CCFM 的跨尺度融合全部是 CSPRep-3。注意 P4_t 需要先经过 lateral 1×1 变成 P4_lat，才能送入 PAN；"
        "最终 P4 是 P4_p，不是 P4_t。",
        "flow_vc3.png",
        "表 1  V-C3 逐步说明",
        VC3_ROWS,
    )
    model_section(
        "2. P3F-B0（只删除 P3）",
        "B0 只保留 P4/P5，decoder 改为 2 levels。P5 仍经过 AIFI；P4/P5 的 CCFM 只留下一次 top-down 和一次 bottom-up。"
        "C3 仍在 backbone 内部计算（C4/C5 依赖它），但不作为 encoder 输出。",
        "flow_b0.png",
        "表 2  B0 逐步说明",
        B0_ROWS,
    )
    model_section(
        "3. P3F-B1（C2 细节支路 + P4 局部融合）",
        "B1 从 backbone 取出 C2，用 DetailBranch 得到 D4；P4 上做 CSPRep-2 局部融合；P4/P5 的 CCFM 与 B0 相同。"
        "B1 的 DetailBranch 会产生 D3，但 B1 只使用 D4。",
        "flow_b1.png",
        "表 3  B1 逐步说明",
        B1_ROWS,
    )
    model_section(
        "4. P3F-A（B1 + P4 DetailFusion 的 MiTA）",
        "A 在 B1 的 P4 局部融合上加入 MiTA global：D4 先 1×1 投影到 256，Q=P4，KV=[D4h,P4]；"
        "MiTA 输出 reshape 后接 FFN，再乘 γ1·0.1 加到 local 上。P4/P5 CCFM 和 decoder 仍与 B1 相同。",
        "flow_a.png",
        "表 4  A 逐步说明",
        A_ROWS,
    )
    model_section(
        "5. P3S-A（用 C2/D3 重建 stride-8 P3*，设计稿）",
        "P3S-A 在 A 基础上增加 P3*：D3 用作 Query，D3 与最终 P4^b 用作 KV，生成 stride-8 的第三个 decoder memory。"
        "P3* 只进入 decoder，不向 P4 做 bottom-up；decoder 恢复为 3 levels。P3* 尚未实现。",
        "flow_p3sa.png",
        "表 5  P3S-A 逐步说明",
        P3SA_ROWS,
        image_width=22.5,
    )

    # ---------------- internals
    h6 = doc.add_heading("6. 公共模块内部展开", level=1)
    h6.paragraph_format.page_break_before = True
    para(doc, "前面的主图把复合模块画成一个步骤；本节把 AIFI、CSPRep、DetailBranch、MiTA core、Decoder 和可选的旧 LG-MiTA 内部再展开。", size=10)

    internals = [
        ("6.1 AIFI（1 层 TransformerEncoderLayer）", "P5 上的全局自注意力；P5 tokens 数为 400（640 输入）。AIFI 只在 P5 上使用；"
         "Q/K 加 2D sincos 位置编码，V 不加；仓库实现为 post-norm。", "flow_aifi.png", "图 6  AIFI 内部。"),
        ("6.2 CSPRep（CSP + RepVGG）", "两个 1×1 投影分支，主分支通过 N 个 RepVGG block，再与旁路相加；输出前有可选的 1×1 conv（本模型中为 Identity）。"
         "CCFM 用 CSPRep-3（N=3，输入 512）；DetailFusion local 用 CSPRep-2（N=2，输入 320）。", "flow_csprep.png", "图 7  CSPRep 内部。"),
        ("6.3 DetailBranch（C2 → D3/D4）", "C2 先 1×1 降到 64 通道，再做 2 个 depthwise-separable 局部块，最后两次 stride-2 卷积。"
         "B1/A 只取 D4；P3S-A 同时取 D3 和 D4。", "flow_detail.png", "图 8  DetailBranch 内部。"),
        ("6.4 MiTA core（compression + routing + LSE）", "A 的 P4 DetailFusion: Nq=1600,Nk=3200,M=50,K=16；P3*: Nq=6400,Nk=8000,M=89,K=32。"
         "R 是由 KV memory 池化得到的 router；compression 与 routing 输出通过 log-sum-exp 精确融合。", "flow_mita.png", "图 9  MiTA core 内部。"),
        ("6.5 Decoder（RTDETRTransformerv2）", "A/B0/B1 为 2 levels；V-C3/P3S-A 为 3 levels。input_proj 对每层做 1×1+BN；"
         "query selection 取 300 个 query；denoise 100；每个 decoder layer 含 query self-attn、deformable cross-attn 和 FFN。", "flow_decoder.png", "图 10  Decoder 内部。"),
        ("6.6 旧 LG-MiTA 扩展（可选）", "旧 LG-MiTA 是 CCFM fpn_blocks[0] 的 P5→P4 全局分支。A+LG 会有两个 MiTA（P4 DetailFusion 和 fpn）；"
         "B1+LG 只有一个。该分支不在 A/P3S-A 的默认结构中。", "flow_lg.png", "图 11  旧 LG-MiTA 内部。"),
    ]
    for idx, (title, body, img, _cap) in enumerate(internals):
        hi = doc.add_heading(title, level=2)
        hi.paragraph_format.page_break_before = (idx != 0)
        para(doc, body, size=10.0, after=4)
        picture(doc, img, 26.0)

    # ---------------- summary
    h7 = doc.add_heading("7. 模型结构差异速查", level=1)
    h7.paragraph_format.page_break_before = True
    add_table(
        doc,
        ["模型", "P3 来源", "Decoder levels", "额外结构", "关键差异 / 定位"],
        [
            ("V-C3", "C3 + CCFM", "3", "无", "原版；P3 贵但细节充分"),
            ("B0", "删除", "2", "无", "只删 P3 的对照"),
            ("B1", "删除", "2", "C2→D4；P4 局部 CSPRep-2", "局部细节补回"),
            ("A", "删除", "2", "P4 DetailFusion MiTA (D4,P4)", "当前主线"),
            ("P3S-A", "C2→D3 MiTA 重建", "3", "P3* local+MiTA", "小目标候选；尚未实现"),
            ("A+LG / B1+LG", "删除", "2", "fpn_blocks[0] 旧 LG-MiTA", "P5→P4 注意力扩展"),
        ],
        widths=[3.0, 4.2, 2.4, 7.8, 8.2],
        font_size=9.0,
    )
    caption(doc, "表 6  各模型结构速查")
    para(doc, "关键结论：B0→B1 只增加 C2 细节支路和 P4 局部融合；B1→A 只增加 P4 DetailFusion 的 MiTA；"
              "A→P3S-A 增加 P3* 并把 decoder 恢复为 3 levels。A+LG/B1+LG 是可选扩展，不与当前 A 混为一谈。", size=10)
    para(doc, "最重要的工程细节：", bold=True, before=6, after=2)
    bullet(doc, "V-C3 的 P4_lat（不是 P4_t）进入 PAN；最终 P4 是 P4_p。", label="V-C3：")
    bullet(doc, "A 的 local 用原始 D4；global 用 D4 的 1×1 投影 D4h；gamma 初始 0，但 global 输出不零初始化，梯度可学。", label="A：")
    bullet(doc, "P3* 只作 decoder memory；C3 仍在 backbone 计算；D3 是 DetailBranch 中间输出，P3* 的 Q/KV 都来自 D3p 与 P4^b。", label="P3S-A：")
    bullet(doc, "旧 LG-MiTA 的 local 输入是 upsample(P5_lat)+P4；global 的 Q=P4、KV=[P5_lat,P4]；它有自己独立的 gamma。", label="LG：")

    # Appendix
    ha = doc.add_heading("附录：参数与代码对应", level=1)
    ha.paragraph_format.page_break_before = True
    para(doc, "本文件中的流程图为结构说明；实际实现以仓库为准：", size=10)
    bullet(doc, "src/zoo/rtdetr/p3free.py：HybridEncoderP3Free、DetailBranch、DetailFusionBlock", label="实现：")
    bullet(doc, "src/zoo/rtdetr/mita_self_attention.py：MiTACrossAttention、_pool_tokens、_mita_core", label="MiTA：")
    bullet(doc, "src/zoo/rtdetr/mita_fusion.py：LGMiTAFusionBlock（旧 LG-MiTA）", label="LG-MiTA：")
    bullet(doc, "configs/rtdetrv2/include/rtdetrv2_r50vd_p3free.yml：P3-free 配置基础", label="配置：")
    bullet(doc, "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_b0/b1/a_36e_anneal.yml：B0/B1/A", label="模型配置：")
    bullet(doc, "P3S-A 为设计稿，尚未在代码中实现；步骤表中的 P3* 参数（pool=(8,5), topk=32, FFN=512）为建议初值。", label="注意：")

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
