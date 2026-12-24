"""Build the P3-Free HR-LGMiTA model-comparison DOCX.

The document compares the original RT-DETRv2-R50 baseline (V-C3), the current
P3-free family (B0/B1/A), the planned P3* reconstruction model (P3S-A), and the
optional LG-MiTA / capacity variants.
"""
from __future__ import annotations

import os

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "P3-Free_HR-LGMiTA_模型结构对比与改进分析.docx")

BODY_LATIN = "Calibri"
BODY_CJK = "SimSun"
HEAD_CJK = "Microsoft YaHei"
MONO = "Consolas"

ACCENT = RGBColor(0x1B, 0x4F, 0x72)
MUTED = RGBColor(0x59, 0x59, 0x59)
DARK = RGBColor(0x22, 0x22, 0x22)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xA9, 0x32, 0x25)
GREEN = RGBColor(0x1B, 0x6B, 0x4A)


# ---------------------------------------------------------------- formatting
def set_cjk(run, cjk_font=BODY_CJK):
    run.font.name = BODY_LATIN if run.font.name in (None, "", BODY_LATIN) else run.font.name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), cjk_font)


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
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)

    normal = doc.styles["Normal"]
    patch_style(normal, BODY_LATIN, BODY_CJK, size=10.5, color=DARK)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.25

    for level, size in ((1, 15), (2, 12.5), (3, 11)):
        patch_style(doc.styles[f"Heading {level}"], BODY_LATIN, HEAD_CJK,
                    size=size, color=ACCENT, bold=True)

    for style_name in ("List Bullet", "List Number"):
        style = doc.styles[style_name]
        patch_style(style, BODY_LATIN, BODY_CJK, size=10.5, color=DARK)

    # Header / footer
    header = section.header.paragraphs[0]
    header.text = "MiTA_AIFI  |  P3-Free HR-LGMiTA 模型结构对比与改进分析"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in header.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = MUTED
        run.font.name = BODY_LATIN
        rpr = run._element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        rfonts.set(qn("w:eastAsia"), BODY_CJK)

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
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def para(doc, text="", size=10.5, bold=False, italic=False, color=None,
         align=None, before=0, after=5, style=None, keep_with_next=False):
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
    p.paragraph_format.keep_with_next = keep_with_next
    return p


def labeled_para(doc, label, text, size=10.5, after=4, label_color=None):
    p = doc.add_paragraph()
    r1 = p.add_run(label)
    r1.bold = True
    r1.font.size = Pt(size)
    if label_color is not None:
        r1.font.color.rgb = label_color
    set_cjk(r1)
    r2 = p.add_run(text)
    r2.font.size = Pt(size)
    set_cjk(r2)
    p.paragraph_format.space_after = Pt(after)
    return p


def bullet(doc, text, label=None, level=0, size=10.5):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Cm(0.75 + 0.55 * level)
    p.paragraph_format.space_after = Pt(2)
    if label:
        r0 = p.add_run(label)
        r0.bold = True
        r0.font.size = Pt(size)
        set_cjk(r0)
    r = p.add_run(text)
    r.font.size = Pt(size)
    set_cjk(r)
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


def set_cell_margins(cell, top=60, start=80, bottom=60, end=80):
    tc = cell._tc
    tcpr = tc.get_or_add_tcPr()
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


def add_table(doc, headers, rows, widths, font_size=8.8, header_fill="1B4F72",
              align_left_first=True):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for i, header_text in enumerate(headers):
        cell = table.rows[0].cells[i]
        set_cell_margins(cell)
        shade_cell(cell, header_fill)
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(str(header_text))
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = WHITE
        set_cjk(run)
    for row_idx, row_data in enumerate(rows):
        cells = table.add_row().cells
        for col_idx, value in enumerate(row_data):
            cell = cells[col_idx]
            set_cell_margins(cell)
            if row_idx % 2 == 1:
                shade_cell(cell, "EEF4F8")
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (col_idx == 0 and align_left_first) else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(value))
            run.font.size = Pt(font_size)
            set_cjk(run)
    for row in table.rows:
        for i, cell in enumerate(row.cells):
            cell.width = Cm(widths[i])
    # Prevent table rows from splitting across pages.
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = tr_pr.find(qn("w:cantSplit"))
        if cant_split is None:
            cant_split = OxmlElement("w:cantSplit")
            tr_pr.append(cant_split)
        cant_split.set(qn("w:val"), "true")
    # Repeat header row after page breaks.
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    return table


def code_block(doc, text, font_size=7.4, width_cm=16.5):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    cell = table.rows[0].cells[0]
    cell.width = Cm(width_cm)
    set_cell_margins(cell, top=70, start=100, bottom=70, end=100)
    shade_cell(cell, "F4F6F8")
    cell.text = ""
    first = True
    for line in text.splitlines():
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        first = False
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        run = p.add_run(line if line else " ")
        run.font.name = MONO
        run.font.size = Pt(font_size)
        rpr = run._element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        rfonts.set(qn("w:ascii"), MONO)
        rfonts.set(qn("w:hAnsi"), MONO)
        rfonts.set(qn("w:eastAsia"), BODY_CJK)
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
    p.paragraph_format.space_after = Pt(9)


def note_box(doc, title, text, fill="EAF2F8", title_color=ACCENT):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    cell = table.rows[0].cells[0]
    cell.width = Cm(16.5)
    set_cell_margins(cell, top=100, start=140, bottom=100, end=140)
    shade_cell(cell, fill)
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(title)
    r.bold = True
    r.font.size = Pt(9.2)
    r.font.color.rgb = title_color
    set_cjk(r)
    p2 = cell.add_paragraph()
    p2.paragraph_format.space_after = Pt(0)
    r2 = p2.add_run(text)
    r2.font.size = Pt(9.2)
    set_cjk(r2)


# ---------------------------------------------------------------- document
def build():
    doc = setup_document()

    # ---------- cover
    for _ in range(5):
        doc.add_paragraph()
    para(doc, "MiTA_AIFI 研究项目", size=12, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, after=10)
    para(doc, "P3-Free HR-LGMiTA", size=30, bold=True, color=ACCENT, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
    para(doc, "模型结构对比与改进分析", size=22, bold=True, color=DARK, align=WD_ALIGN_PARAGRAPH.CENTER, after=18)
    para(doc, "RT-DETRv2-R50 原版 · B0 · B1 · A · P3S-A · LG-MiTA 扩展", size=12,
         color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, after=30)
    info_rows = [
        ("文档版本", "v1.0（2026-12-17）"),
        ("定位", "内部讨论稿 / 结构对比与实验选型参考"),
        ("当前进度", "Phase 0 完成；Phase 1（B0/B1/A 16ep pilot）运行中"),
        ("说明", "P3S-A、A+LG、B1+LG、A-C2 为设计/扩展变体，尚未训练；本文不含其精度结论"),
    ]
    info = doc.add_table(rows=0, cols=2)
    info.style = "Table Grid"
    info.alignment = WD_TABLE_ALIGNMENT.CENTER
    info.autofit = False
    for k, v in info_rows:
        cells = info.add_row().cells
        cells[0].width = Cm(3.6)
        cells[1].width = Cm(12.0)
        set_cell_margins(cells[0])
        set_cell_margins(cells[1])
        p0 = cells[0].paragraphs[0]
        r0 = p0.add_run(k)
        r0.bold = True
        r0.font.size = Pt(9)
        r0.font.color.rgb = ACCENT
        set_cjk(r0)
        p1 = cells[1].paragraphs[0]
        r1 = p1.add_run(v)
        r1.font.size = Pt(9)
        set_cjk(r1)
    doc.add_page_break()

    # ---------- summary / contents
    doc.add_heading("摘要与阅读说明", level=1)
    para(doc, "本报告对比原版 RT-DETRv2-R50（本文以 V-C3 指代）与当前 P3-free HR-LGMiTA 的各模型变体，"
              "重点回答两个问题：各模型相对原版改了什么、这些改动的收益和代价是什么。")
    para(doc, "当前已经实现并有 Phase 0 数据的是 B0、B1、A；P3S-A（用 C2 重建 P3*）和 LG-MiTA / 容量扩展是"
              "后续设计变体，尚无训练结果，文中会明确标注。")
    note_box(doc, "阅读提醒",
             "Phase 0 的 latency/GMACs 为单次测量，GMACs 仅统计 Conv2d/Linear，不包含注意力 matmul；"
             "这些数字用于结构比较，不作为最终效率结论。最终效率需在 GPU 空闲、无竞争环境下重复测量。")
    para(doc, "目录：1 范围与状态；2 原版 V-C3；3 B0；4 B1；5 A；6 P3S-A；7 landmark 与扩展；"
              "8 对比总表；9 改进/优势/劣势；10 选型建议。", size=9.5, color=MUTED, before=4, after=10)

    # ---------- 1 scope
    doc.add_heading("1. 模型范围与当前状态", level=1)
    add_table(
        doc,
        ["模型", "状态", "作用"],
        [
            ("V-C3", "已实现 / 作为基线", "原版 RT-DETRv2-R50，3-level P3/P4/P5"),
            ("P3F-B0", "已实现 / Phase 1 运行中", "删除 P3，测删 P3 的代价"),
            ("P3F-B1", "已实现 / 排队", "B0 + C2 细节支路 + P4 局部融合"),
            ("P3F-A", "已实现 / 排队", "B1 + P4 DetailFusion 的 MiTA global"),
            ("P3S-A", "设计稿，未实现", "A + 用 C2/D3 重建 stride-8 P3*"),
            ("A+LG / B1+LG / A-C2", "设计稿，未实现", "旧 LG-MiTA 的 P5→P4 注意力扩展及容量对照"),
        ],
        widths=[3.0, 4.6, 8.9],
        font_size=8.8,
    )
    para(doc, "当前 Phase 1 正在运行 B0/B1/A 的 16ep pilot；旧线 V-LG2_gs10 已补完（45.95），"
              "不再继续 solidify/anneal。本文的模型结构以仓库当前实现和 v2 计划为准。", size=9.8, after=8)

    # ---------- 2 V-C3
    doc.add_heading("2. 原版 RT-DETRv2-R50（V-C3）", level=1)
    para(doc, "原版是 3-level encoder + 3-level decoder。AIFI 只作用于 P5，CCFM 的跨尺度融合全部由 CNN CSPRep-3 完成。")
    code_block(
        doc,
        "Input x\n"
        "  +- PResNet-50\n"
        "       +- C3 (s8)  --1x1--> P3 --+\n"
        "       +- C4 (s16) --1x1--> P4 --+-- CCFM top-down:   P5 -> P4 -> P3\n"
        "       +- C5 (s32) --1x1--> P5 --+        bottom-up:   P3 -> P4 -> P5\n"
        "                             |\n"
        "                             +-- P5: AIFI (1 layer, 8 heads, FFN 1024)\n"
        "Decoder: 3 levels [P3, P4, P5], 6 layers, 300 queries, deformable cross-attn",
                )
    caption(doc, "图 1  原版 RT-DETRv2-R50 encoder/decoder 高层结构")
    bullet(doc, "AIFI 只在 P5 上做 1 层 8-head vanilla self-attention + FFN 1024。", label="全局交互：")
    bullet(doc, "P5→P4→P3 是 top-down；P3→P4→P5 是 bottom-up；每个融合块为 CSPRep-3（2 个 1×1 分支 + 3 个 RepVGG block）。", label="CCFM：")
    bullet(doc, "P3（stride-8）的 decoder memory 在 640 下为 6400 tokens；P4 为 1600；P5 为 400。", label="Token：")
    labeled_para(doc, "优势：", "P3 提供细粒度 memory，小目标检测基础好；结构经过充分验证，训练稳定。", label_color=GREEN)
    labeled_para(doc, "劣势：", "P3 的 CSPRep-3 在 80×80 分辨率上开销较大；decoder memory 大；高分辨率更贵；跨尺度融合是静态 CNN。",
                 label_color=RED)

    # ---------- 3 B0
    doc.add_heading("3. B0：只删除 P3 的 P3-free 基线", level=1)
    para(doc, "B0 保留 P4/P5，删除 C3/P3、P3 输入投影、P3 的 CCFM 融合以及 decoder 的 P3 level。")
    code_block(
        doc,
        "PResNet-50 (return C4, C5 only)\n"
        "  C4 --1x1--> P4 --------------------+\n"
        "  C5 --1x1--> P5 -- AIFI -- lateral -- P5_lat --+\n"
        "                                                  +-- fpn_blocks[0]: CSPRep-3(P5_up + P4) -> P4'\n"
        "                                                  +-- pan_blocks[0]: CSPRep-3(P4'_down + P5_lat) -> P5'\n"
        "Decoder: 2 levels [P4', P5']",
    )
    caption(doc, "图 2  P3F-B0 结构")
    bullet(doc, "删除 P3 及其 CCFM 融合；decoder 改为 2 levels。", label="修改：")
    bullet(doc, "参数从约 42.9M 降到 37.4M；640 GMACs 约 67.95→43.87；640 b8 latency 约 105.6→75.4 ms。", label="收益：")
    bullet(doc, "失去 stride-8 decoder memory；小目标 AP_S 有下降风险；没有 C2 细节支路。", label="代价：")
    labeled_para(doc, "定位：", "测“删 P3 的代价”的对照基线，不是最终模型。")

    # ---------- 4 B1
    doc.add_heading("4. B1：B0 + C2 细节支路 + P4 局部融合", level=1)
    para(doc, "B1 从 backbone 中额外取出 C2（stride-4），用轻量 DetailBranch 降到 stride-16 的 D4，并在 P4 上做局部 CSPRep 融合。")
    code_block(
        doc,
        "PResNet-50 (return C2, C4, C5)\n"
        "  C2 (s4, 256ch) -> DetailBranch:\n"
        "       1x1 256->64 + 2x DW-sep + 2x Conv3x3 s2 -> D4 (s16, 64ch)\n"
        "  C4 -> 1x1 -> P4 ;  C5 -> 1x1 -> P5 -> AIFI -> lateral -> P5_lat\n"
        "  P4'  = CSPRep-2(concat(P4, D4))          # local only, no MiTA\n"
        "  P4'' = CSPRep-3(upsample(P5_lat) + P4')\n"
        "  P5'' = CSPRep-3(downsample(P4'') + P5_lat)\n"
        "Decoder: 2 levels [P4'', P5'']",
    )
    caption(doc, "图 3  P3F-B1 结构")
    bullet(doc, "新增 C2 返回、DetailBranch 和 P4 的局部 DetailFusion；AIFI 与 P4/P5 CCFM 不变。", label="修改：")
    bullet(doc, "局部 3×3 CSPRep 保留小目标边缘/纹理；参数只比 B0 多约 1.6M，整体仍比原版轻。", label="收益：")
    bullet(doc, "P4 仍为 stride 16，decoder 仍无 stride-8 memory；无注意力全局上下文；D4 已被下采样 4×。", label="代价：")

    # ---------- 5 A
    doc.add_heading("5. A（P3F-A）：B1 + P4 DetailFusion 的 MiTA 跨尺度检索", level=1)
    para(doc, "A 在 B1 的局部 DetailFusion 上加入 MiTA cross-attention：Query 为 P4，KV 为 D4 和 P4；"
              "这是当前已实现的主线模型。")
    code_block(
        doc,
        "P4 DetailFusion (A):\n"
        "  local  = CSPRep-2(concat(P4, D4))\n"
        "  D4h    = 1x1(D4) 64->256\n"
        "  global = FFN(MiTA_cross(Q=P4, KV=[D4h, P4]))\n"
        "           routers: 5x5 per level -> 50 landmarks, topk=16\n"
        "           compression + routing, LSE fusion\n"
        "  P4^a   = local + gamma1 * 0.1 * global        (gamma1 init = 0)\n"
        "  P4^b   = CSPRep-3(upsample(P5_lat) + P4^a)\n"
        "  P5^b   = CSPRep-3(downsample(P4^b) + P5_lat)\n"
        "Decoder: 2 levels [P4^b, P5^b]",
    )
    caption(doc, "图 4  P3F-A 结构（当前主线）")
    bullet(doc, "在 B1 上新增 D4→256 投影、MiTA global、FFN 和可学习门控 gamma1；其余不变。", label="修改：")
    bullet(doc, "按内容从 C2 细节中检索；MiTA 近似线性复杂度；仍保持 P3-free 的效率优势；"
                "局部支路在 gamma1=0 时仍工作、MiTA 梯度可学。", label="收益：")
    bullet(doc, "无 stride-8 decoder memory；landmark p=5 覆盖 128px，对 <32px 目标偏粗；"
                "hard top-1 routing 可能漏掉极小目标；MiTA 可能与局部分支冗余。", label="代价/风险：")
    note_box(doc, "当前主线判断",
             "如果 A 的 AP_S 能保持非劣（相对 V-C3），并且效率（latency / memory / s/it）仍显著更优，"
             "A 可以作为“P3-free 高效检测器”的主模型；若 AP_S 明显下降，应尽快进入 P3S-A 分支。")

    # ---------- 6 P3S-A
    doc.add_heading("6. P3S-A：用 C2 重建 stride-8 P3*（设计稿）", level=1)
    para(doc, "P3S-A 在 A 的基础上增加 P3*：它不用原 C3，而是用 C2 产生的 D3（stride-8）作为 Query，"
              "以 D3 和 P4^b 为 KV，生成 stride-8 的第三个 decoder memory。")
    code_block(
        doc,
        "PResNet-50 (return C2, C4, C5)\n"
        "  C2 -> DetailBranch:  D3 (s8, 64ch)  and  D4 (s16, 64ch)\n"
        "  P4 detail fusion same as A -> P4^a\n"
        "  P4^b = CSPRep-3(upsample(P5_lat) + P4^a)\n"
        "  P5^b = CSPRep-3(downsample(P4^b) + P5_lat)\n"
        "\n"
        "  P3* = local3 + gamma3 * s3 * global3\n"
        "    D3p     = 1x1(D3) 64->256\n"
        "    local3  = Conv3x3(D3 -> 256)\n"
        "    global3 = FFN(MiTA_cross(Q=D3p, KV=[D3p, P4^b]))\n"
        "              per-level pool (D3=8, P4=5), topk=32, FFN=512\n"
        "  Decoder: 3 levels [P3*, P4^b, P5^b]",
    )
    caption(doc, "图 5  P3S-A 结构（P3* 为未实现的设计分支）")
    bullet(doc, "DetailBranch 暴露 D3；新增 P3* 的 local+MiTA；decoder 从 2 levels 恢复为 3 levels。", label="修改：")
    bullet(doc, "恢复 stride-8 memory；P3* 用 C2 细节和 P4 语义构造；理论上比原 C3/P3 CCFM 便宜；"
                "可通过 per-level pool / topk / local window 优化小目标。", label="收益：")
    bullet(doc, "decoder memory 回到约 8400 tokens；C3 仍在 backbone 中计算（C4/C5 依赖它）；"
                "D3 的语义弱于原 C3；6400 query / 8000 KV 的 MiTA 成本需实测；尚未实现。", label="代价/风险：")

    # ---------- 7 landmark + extensions
    doc.add_page_break()
    doc.add_heading("7. Landmark 粒度优化与旧 LG-MiTA 扩展", level=1)
    para(doc, "当前 MiTA 的 landmark 数由 pool_size p 决定：每层 p² 个，两个 level 共 2p²；"
              "覆盖的物理区域约为“输入分辨率 / p”。")
    add_table(
        doc,
        ["p", "landmark/level", "两层总数", "640 覆盖", "1280 覆盖"],
        [
            ("5（当前）", "25", "50", "128 px", "256 px"),
            ("8", "64", "128", "80 px", "160 px"),
            ("10", "100", "200", "64 px", "128 px"),
            ("16", "256", "512", "40 px", "80 px"),
            ("20", "400", "800", "32 px", "64 px"),
        ],
        widths=[2.2, 3.2, 2.5, 3.0, 3.0],
        font_size=8.8,
    )
    caption(doc, "表 1  pool_size 与 landmark 覆盖范围；router 成本随 p² 增长")
    bullet(doc, "P3* 的 D3 层用更细 pool（例如 8），P4 层保持 5；topk 16→32。", label="建议：")
    bullet(doc, "增加局部窗口分支（3×3/5×5），让每个 D3 query 直接访问邻域 token；"
                "这比把 p 拉到 20 更便宜。", label="局部窗口：")
    bullet(doc, "p≥8 时实现 landmark/query chunking；P3S-A 的 6400 query、8000 KV 的内存需要控制。", label="内存：")

    para(doc, "旧 LG-MiTA 是原 V-LG2 在 CCFM fpn_blocks[0] 的 P5→P4 全局分支："
              "local=CSPRep(upsample(P5_lat)+P4)，global=MiTA(Q=P4,KV=[P5_lat,P4])，gamma 门控。"
              "扩展时需注意 A+LG 会同时拥有 P4 DetailFusion MiTA 与 fpn_blocks[0] MiTA 两个注意力分支。")
    add_table(
        doc,
        ["扩展变体", "结构要点", "主要目的 / 风险"],
        [
            ("A+LG-L2 / L3", "A + fpn_blocks[0]=旧 LG-MiTA，local CSPRep-2/3", "旧 P5→P4 分支是否额外有用；两个 MiTA 可能冗余"),
            ("B1+LG-L2", "B1 + fpn_blocks[0]=旧 LG-MiTA，local CSPRep-2", "只有一个 MiTA；作为更简洁的对照"),
            ("A-C2", "A + fpn_blocks[0]=CSPRep-2，无 MiTA", "A+LG-L2 的容量对照，避免把容量当注意力收益"),
        ],
        widths=[3.2, 7.5, 5.8],
        font_size=8.6,
    )
    caption(doc, "表 2  旧 LG-MiTA / 容量扩展变体")

    # ---------- 8 comparison table
    doc.add_page_break()
    doc.add_heading("8. 结构对比总表", level=1)
    add_table(
        doc,
        ["模型", "P3 来源", "decoder levels", "细节支路", "P4 融合", "额外注意力", "decoder memory @640"],
        [
            ("V-C3", "C3 + CCFM", "3", "无", "无", "P5 AIFI (1层)", "8400"),
            ("B0", "删除", "2", "无", "无", "P5 AIFI", "2000"),
            ("B1", "删除", "2", "C2→D4", "局部 CSPRep-2", "P5 AIFI", "2000"),
            ("A", "删除", "2", "C2→D4", "局部+MiTA(D4,P4)", "P5 AIFI", "2000"),
            ("P3S-A", "C2→D3，MiTA 重建", "3", "C2→D3/D4", "同 A", "P5 AIFI + P3* MiTA", "8400"),
            ("A+LG", "删除", "2", "C2→D4", "局部+MiTA；fpn 旧 LG-MiTA", "P5 AIFI + P5→P4 MiTA", "2000"),
            ("B1+LG", "删除", "2", "C2→D4", "局部；fpn 旧 LG-MiTA", "P5 AIFI + P5→P4 MiTA", "2000"),
        ],
        widths=[1.8, 2.8, 1.2, 2.1, 3.1, 3.1, 2.4],
        font_size=7.9,
    )
    caption(doc, "表 3  各模型的结构对比；token 数为 640 输入下的估算，P3S-A 尚未实现")

    doc.add_heading("8.1 Phase 0 实测数据", level=2)
    add_table(
        doc,
        ["模型", "参数", "Conv/Linear GMACs @640", "640 b8 latency", "1280 b1 latency"],
        [
            ("V-C3", "42.891M", "67.95", "105.60 ms", "51.97 ms"),
            ("B0", "37.425M", "43.87", "75.43 ms", "42.40 ms"),
            ("B1", "39.003M", "47.18", "81.57 ms", "46.32 ms"),
            ("A", "39.810M", "48.67", "87.44 ms", "46.98 ms"),
            ("P3S-A", "未测", "未测", "未测", "未测"),
        ],
        widths=[3.0, 3.2, 4.0, 3.2, 3.2],
        font_size=8.8,
    )
    caption(doc, "表 4  Phase 0 profile；GPU 空闲、eval 单次测量；GMACs 不含注意力 matmul")
    para(doc, "解读：B0 的节省最大；B1/A 增加细节/注意力后仍比 V-C3 轻；P3S-A 尚未测量，"
              "其 decoder memory 恢复到 V-C3 水平，需要重新评估效率优势。", size=9.8, after=8)

    # ---------- 9 pros/cons
    doc.add_page_break()
    doc.add_heading("9. 各模型改进了什么、优势与劣势", level=1)
    add_table(
        doc,
        ["模型", "相对原版的关键改进", "主要优势", "主要劣势 / 风险", "定位"],
        [
            ("V-C3", "—（基准）", "P3 细节充分、结构验证充分", "P3 贵、decoder memory 大、静态 CNN 融合", "强基线"),
            ("B0", "删 P3、decoder 2-level", "参数/计算/显存大幅下降", "无 stride-8 memory，APS 风险最大", "效率对照"),
            ("B1", "加 C2→D4、P4 局部融合", "低成本补细节，仍高效", "细节到 stride-16；无全局注意力", "局部细节基线"),
            ("A", "加 P4 MiTA（D4,P4）", "内容自适应检索，效率仍优于原版", "仍无 stride-8 memory；landmark 偏粗；可能冗余", "当前主线"),
            ("P3S-A", "加 C2→D3 的 P3* 重建", "恢复 stride-8 memory；可调粒度", "decoder 回到 3-level；成本/语义不确定；未实现", "小目标候选"),
            ("A+LG / B1+LG", "加旧 P5→P4 LG-MiTA", "补 P5 全局注意力", "两个 MiTA 可能冗余；参数/延迟增加", "扩展/消融"),
        ],
        widths=[1.8, 4.2, 4.0, 4.6, 1.6],
        font_size=7.9,
    )
    caption(doc, "表 5  各模型的关键改动与取舍")
    bullet(doc, "B0→B1 的唯一主要差别是 C2 细节支路 + P4 局部融合；B1→A 的唯一主要差别是 P4 的 MiTA global。"
                "这使得因果链比较干净。", label="对照逻辑：")
    bullet(doc, "A 与 P3S-A 的差别同时包含“P3* 模块”和“decoder 从 2-level 变 3-level”，"
                "严格归因时需要先把 A 的效率/精度结果与 V-C3 对齐，再单独看 P3*。", label="归因注意：")
    bullet(doc, "B1/A 增加了参数，A+LG/P3S-A 又增加分支；需要容量对照（A-C2）和多 seed，"
                "避免把参数/容量效应误认为结构收益。", label="容量：")

    # ---------- 10 selection
    doc.add_heading("10. 选型建议与结论", level=1)
    add_table(
        doc,
        ["目标", "推荐模型", "理由"],
        [
            ("最大效率 / 结构最简单", "B0、B1", "无 P3；B1 仅增加轻量细节支路"),
            ("当前 P3-free 主线", "A", "在可接受效率下增加内容自适应检索；先看 AP_S 是否非劣"),
            ("小目标优先", "P3S-A + landmark / local window", "恢复 stride-8 memory，直接补小目标定位"),
            ("验证旧 LG-MiTA", "A+LG-L2、B1+LG-L2、A-C2", "区分 P5 全局注意力贡献与容量效应"),
            ("最终论文模型", "先看 A 的 Phase 2/3；若 AP_S 不足再转 P3S-A", "用数据决定，不预先堆叠分支"),
        ],
        widths=[4.0, 5.6, 6.9],
        font_size=8.7,
    )
    caption(doc, "表 6  不同目标下的模型选择建议")
    note_box(doc, "一句话总结",
             "原版 V-C3 用 P3 的 stride-8 memory 和 CNN CCFM 保细节，但代价高；B0 删 P3 降本，B1 用 C2 局部细节补，"
             "A 用 P4 MiTA 做内容检索；P3S-A 用 C2/MiTA 重建 stride-8 P3*，最直接补回小目标能力，但 decoder 成本回归；"
             "A+LG 是 P5→P4 注意力分支的可选扩展。")

    # ---------- appendix
    doc.add_heading("附录：相关文件与数据来源", level=1)
    para(doc, "本文中的结构、参数和 Phase 0 数据来自以下仓库文件；完整实验计划与判定标准见 v2 计划报告。", size=10)
    bullet(doc, "src/zoo/rtdetr/p3free.py：HybridEncoderP3Free、DetailBranch、DetailFusionBlock", label="实现：")
    bullet(doc, "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_b0/b1/a_36e_anneal.yml：B0/B1/A 配置", label="配置：")
    bullet(doc, "tools/profile_p3free.py、tools/count_macs_p3free.py：Phase 0 profile 与 GMACs", label="工具：")
    bullet(doc, "docs/plan_p3free_hrlgmita_v2.md：完整实验计划、预算、统计与风险", label="计划：")
    bullet(doc, "docs/p3free_three_models.md：三个模型的完整 ASCII 结构图", label="结构：")

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
