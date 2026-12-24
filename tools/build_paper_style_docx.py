"""Build a clean, paper-style figure document for the P3-free model family."""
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
FIGS = os.path.join(ROOT, "docs", "figs_paper")
OUT = os.path.join(ROOT, "docs", "P3-Free_HR-LGMiTA_论文风格结构图.docx")

BODY_LATIN = "Times New Roman"
BODY_CJK = "SimSun"
HEAD_CJK = "Microsoft YaHei"
INK = RGBColor(0x1F, 0x1F, 0x1F)
MUTED = RGBColor(0x66, 0x66, 0x66)
ACCENT = RGBColor(0x1F, 0x38, 0x64)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_cjk(run, cjk=BODY_CJK):
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), cjk)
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


def add_page_field(paragraph):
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


def setup_document():
    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Cm(29.7)
    section.page_height = Cm(21.0)
    section.top_margin = Cm(0.9)
    section.bottom_margin = Cm(0.85)
    section.left_margin = Cm(1.0)
    section.right_margin = Cm(1.0)
    section.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    patch_style(normal, BODY_LATIN, BODY_CJK, size=10.5, color=INK)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.2

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("P3-Free HR-LGMiTA  |  architecture figures  |  ")
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED
    set_cjk(run)
    add_page_field(footer)

    return doc


def para(doc, text="", size=10.5, bold=False, color=None, align=None,
         before=0, after=4, line_spacing=1.2):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color
    set_cjk(run)
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = line_spacing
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


def cell_margins(cell, top=65, start=90, bottom=65, end=90):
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


def table(doc, headers, rows, widths, font_size=8.8, first_col_left=True):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, header in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell_margins(cell)
        shade_cell(cell, "1F3864")
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(header))
        r.bold = True
        r.font.size = Pt(font_size)
        r.font.color.rgb = WHITE
        set_cjk(r)
    for row_index, row in enumerate(rows):
        cells = t.add_row().cells
        for col_index, value in enumerate(row):
            cell = cells[col_index]
            cell_margins(cell)
            if row_index % 2 == 1:
                shade_cell(cell, "F4F6F9")
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (col_index == 0 and first_col_left) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(value))
            r.font.size = Pt(font_size)
            set_cjk(r)
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            cell.width = Cm(widths[i])
        trpr = row._tr.get_or_add_trPr()
        cant = trpr.find(qn("w:cantSplit"))
        if cant is None:
            cant = OxmlElement("w:cantSplit")
            trpr.append(cant)
        cant.set(qn("w:val"), "true")
    return t


def color_legend(doc):
    rows = [
        ("Backbone / 1×1", "PResNet-50、1×1 投影", "EAF1FB"),
        ("AIFI", "P5 的 1 层 Transformer encoder layer", "FCE4D6"),
        ("CNN / CCFM", "CSPRep、FPN/PAN、DetailBranch 局部块", "E2EFDA"),
        ("Detail / local", "DetailBranch、P4 local fusion", "FFF2CC"),
        ("MiTA / global", "P4 DetailFusion 的 MiTA、P3* 的 MiTA", "E4DFEC"),
        ("P3*", "P3S-A 的 stride-8 decoder memory", "F8CBAD"),
        ("Decoder", "RTDETRTransformerv2", "DDEBF7"),
    ]
    t = doc.add_table(rows=1, cols=3)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    headers = ["颜色", "含义", "典型模块"]
    for i, header in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(header)
        r.bold = True
        r.font.size = Pt(9)
        set_cjk(r)
    for name, meaning, fill in rows:
        cells = t.add_row().cells
        shade_cell(cells[0], fill)
        cells[0].text = ""
        p0 = cells[0].paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r0 = p0.add_run(name)
        r0.font.size = Pt(8.5)
        set_cjk(r0)
        cells[1].text = meaning
        cells[2].text = name
        for p in (cells[1].paragraphs[0], cells[2].paragraphs[0]):
            for r in p.runs:
                r.font.size = Pt(8.6)
                set_cjk(r)
    widths = [6.0, 10.0, 8.0]
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            cell.width = Cm(widths[i])
    return t


def add_figure(doc, image, caption_text, width_cm=27.2):
    doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(os.path.join(FIGS, image), width=Cm(width_cm))
    c = doc.add_paragraph()
    c.paragraph_format.space_before = Pt(1)
    c.paragraph_format.space_after = Pt(0)
    parts = caption_text.split("  ", 1)
    if len(parts) == 2:
        number, rest = parts
        r1 = c.add_run(number)
        r1.bold = True
        r1.font.size = Pt(9.5)
        r1.font.color.rgb = INK
        set_cjk(r1)
        r2 = c.add_run("  " + rest)
        r2.font.size = Pt(9.5)
        r2.font.color.rgb = INK
        set_cjk(r2)
    else:
        r1 = c.add_run(caption_text)
        r1.font.size = Pt(9.5)
        r1.font.color.rgb = INK
        set_cjk(r1)


def build():
    doc = setup_document()

    # ---------- cover
    for _ in range(4):
        doc.add_paragraph()
    p = para(doc, "P3-Free HR-LGMiTA", size=34, bold=True, color=ACCENT,
             align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
    p = para(doc, "Architecture Figures", size=23, color=INK,
             align=WD_ALIGN_PARAGRAPH.CENTER, after=22)
    para(doc, "B0  ·  B1  ·  A  ·  P3S-A   vs.   RT-DETRv2-R50 (V-C3)",
         size=13, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, after=28)
    para(doc, "Paper-style block diagrams for the small-object detection study",
         size=11, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, after=6)
    para(doc, "MiTA_AIFI  |  2026-12-17  |  draft",
         size=9.5, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)

    # ---------- legend / overview
    doc.add_page_break()
    h = doc.add_heading("图例与模型差异", level=1)
    for run in h.runs:
        run.font.color.rgb = ACCENT
        run.font.size = Pt(18)
        set_cjk(run, HEAD_CJK)
    para(doc, "All figures use the same visual language; only the changes relative to the previous model are shown in each panel. "
              "The shared backbone, P5 AIFI, and CCFM blocks are kept fixed.", size=10, color=MUTED, after=8)
    para(doc, "颜色", size=10, bold=True, after=3)
    # custom 3-column color legend: header + rows
    t = doc.add_table(rows=1, cols=2)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, header in enumerate(["颜色", "含义"]):
        cell = t.rows[0].cells[i]
        cell_margins(cell)
        shade_cell(cell, "1F3864")
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(header)
        r.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = WHITE
        set_cjk(r)
    legend_rows = [
        ("Backbone / 1×1", "PResNet-50、1×1 投影", "EAF1FB"),
        ("AIFI", "P5 上的 1 层 Transformer encoder layer", "FCE4D6"),
        ("CNN / CCFM", "CSPRep、FPN/PAN、DetailBranch 局部块", "E2EFDA"),
        ("Detail / local", "C2 DetailBranch、P4 local fusion", "FFF2CC"),
        ("MiTA / global", "P4 DetailFusion 的 MiTA、P3* 的 MiTA", "E4DFEC"),
        ("P3*", "P3S-A 的 stride-8 decoder memory", "F8CBAD"),
        ("Decoder", "RTDETRTransformerv2", "DDEBF7"),
    ]
    for name, meaning, fill in legend_rows:
        cells = t.add_row().cells
        shade_cell(cells[0], fill)
        vals = [name, meaning]
        for i, val in enumerate(vals):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i == 0 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(val)
            r.font.size = Pt(8.7)
            set_cjk(r)
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            cell.width = Cm([8.0, 16.0][i])
    caption = para(doc, "注：图中模块仅作结构示意；P3/P4/P5 为 256 通道，D3/D4 为 64 通道；P5 的 AIFI 在所有模型中都保留。",
                   size=8.5, color=MUTED, before=3, after=10)

    para(doc, "模型差异速览", size=10, bold=True, after=3)
    diff_rows = [
        ("V-C3", "C3 + CCFM", "—", "—", "3 levels [P3,P4,P5]"),
        ("B0", "removed", "—", "—", "2 levels [P4,P5]"),
        ("B1", "removed", "C2 → D4", "local CSPRep-2", "2 levels"),
        ("A", "removed", "C2 → D4", "local + MiTA", "2 levels"),
        ("P3S-A", "C2/D3, MiTA", "C2 → D3/D4", "local + MiTA", "3 levels [P3*,P4,P5]"),
    ]
    table(doc, ["Model", "P3 source", "Detail branch", "P4 DetailFusion", "Decoder"],
          diff_rows, widths=[2.4, 4.6, 4.0, 4.4, 5.0], font_size=8.7)
    para(doc, "阅读顺序：V-C3 → B0（删 P3）→ B1（加 C2 细节）→ A（加 MiTA）→ P3S-A（用 MiTA 重建 P3*）。"
              "P3S-A 是设计稿，尚未训练。", size=9.3, color=MUTED, before=5, after=4)

    # ---------- figures
    add_figure(doc, "paper_vc3_crop.png",
               "图 1  V-C3 baseline：原版 RT-DETRv2-R50。P5 使用 AIFI；CCFM 由 CNN CSPRep-3 完成 "
               "P5→P4→P3 top-down 和 P3→P4→P5 bottom-up；decoder 使用 3 个 level。")
    add_figure(doc, "paper_b0_crop.png",
               "图 2  B0：删除 P3 及其 decoder level，只保留 P4/P5 两条路径；P5 的 AIFI 和 2-level CCFM 不变。")
    add_figure(doc, "paper_b1_crop.png",
               "图 3  B1：加入 C2 DetailBranch（D4，stride 16）和 P4 局部 DetailFusion（CSPRep-2）；decoder 仍为 2 levels。")
    add_figure(doc, "paper_a_crop.png",
               "图 4  A：在 P4 DetailFusion 中加入 MiTA（Q=P4，KV=[D4h,P4]）；局部 CSPRep-2 保留；decoder 仍为 2 levels。")
    add_figure(doc, "paper_p3sa_crop.png",
               "图 5  P3S-A（设计稿）：用 C2 的 D3 作为 Query，D3 和最终 P4^b 作为 KV，重建 P3*；P3* 只进入 decoder，"
               "decoder 恢复为 3 levels。")
    add_figure(doc, "paper_detail_crop.png",
               "图 6  Detail zoom：（a）A 的 P4 DetailFusion；（b）P3S-A 的 P3*。γ 为可学习门控（初始值 0）。",
               width_cm=26.5)

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
