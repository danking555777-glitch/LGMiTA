"""Build an A3 landscape Word deck of reference-style detailed architecture sheets."""
from __future__ import annotations

import os

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "docs", "figs_reference")
OUT = os.path.join(ROOT, "docs", "P3-Free_HR-LGMiTA_参考风格详细结构图.docx")

INK = RGBColor(0x1F, 0x1F, 0x1F)
MUTED = RGBColor(0x66, 0x66, 0x66)
ACCENT = RGBColor(0x1F, 0x38, 0x64)


def set_cjk(run, cjk="SimSun"):
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), cjk)


def patch(style, latin, cjk, size=None, color=None):
    style.font.name = latin
    if size:
        style.font.size = Pt(size)
    if color:
        style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), cjk)


def field(paragraph):
    run = paragraph.add_run()
    run.font.size = Pt(9)
    run.font.color.rgb = MUTED
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin")
    i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = " PAGE "
    s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate")
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end")
    run._r.append(b); run._r.append(i); run._r.append(s); run._r.append(e)


def para(doc, text="", size=11, bold=False, color=None, align=None, before=0, after=4):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(size)
    if color is not None:
        r.font.color.rgb = color
    set_cjk(r)
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    return p


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width = Cm(42.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.0)
    sec.bottom_margin = Cm(0.9)
    sec.left_margin = Cm(1.0)
    sec.right_margin = Cm(1.0)
    sec.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    patch(normal, "Times New Roman", "SimSun", 11, INK)
    normal.paragraph_format.line_spacing = 1.2
    normal.paragraph_format.space_after = Pt(4)

    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = footer.add_run("P3-Free HR-LGMiTA  |  reference-style detailed sheets  |  ")
    fr.font.size = Pt(9)
    fr.font.color.rgb = MUTED
    set_cjk(fr)
    field(footer)

    # Cover
    for _ in range(4):
        doc.add_paragraph()
    para(doc, "P3-Free HR-LGMiTA", size=34, bold=True, color=ACCENT, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
    para(doc, "参考风格详细结构图", size=24, color=INK, align=WD_ALIGN_PARAGRAPH.CENTER, after=18)
    para(doc, "V-C3  ·  B0  ·  B1  ·  A  ·  P3S-A  ·  MiTA core", size=14, color=MUTED,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=30)
    para(doc, "3D feature-map cubes with C×H×W labels; detailed module panels and full data flow.",
         size=11, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
    para(doc, "MiTA_AIFI  |  2026-12-17  |  draft", size=10, color=MUTED,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=0)

    figures = [
        ("ref_vc3.png",
         "图 1  V-C3（原版 RT-DETRv2-R50）详细结构。Backbone、P5 AIFI、CSPRep/RepBlock、CCFM 的 P5→P4→P3 / P3→P4→P5 流、"
         "以及 3-level decoder 全部给出 C×H×W 形状。"),
        ("ref_b0.png",
         "图 2  B0：删除 P3 及其 decoder level；保留 P5 AIFI、2-level CCFM 与 2-level decoder。"),
        ("ref_b1.png",
         "图 3  B1：在 B0 基础上加入 C2 DetailBranch（D3/D4 为中间特征）和 P4 局部 DetailFusion。"),
        ("ref_a.png",
         "图 4  A：P4 DetailFusion 增加 MiTA（Q=P4，KV=[D4h,P4]）；P4/P5 的 CCFM 与 decoder 仍为 2-level。"),
        ("ref_p3sa.png",
         "图 5  P3S-A（设计稿）：用 D3 生成 P3*，并保留 P4 DetailFusion；P3* 只进入 decoder，decoder 为 3-level。"),
        ("ref_mita.png",
         "图 6  MiTA core：Q/K/V 投影、per-level router pooling、compression、routing 与 LSE 精确融合；"
         "给出 A 与 P3* 两套配置的 Nq/Nk/M/K。"),
    ]

    for image, caption_text in figures:
        doc.add_page_break()
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.0
        p.add_run().add_picture(os.path.join(FIGS, image), width=Cm(40.0))
        c = doc.add_paragraph()
        c.paragraph_format.space_before = Pt(2)
        c.paragraph_format.space_after = Pt(0)
        r = c.add_run(caption_text)
        r.font.size = Pt(10)
        r.font.color.rgb = INK
        set_cjk(r)

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
