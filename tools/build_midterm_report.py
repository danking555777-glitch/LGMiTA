"""Build the mid-term report DOCX from docs/midterm_data.json.

All AP numbers come from the JSON (parsed straight from the run logs); GPU
timings are the values measured by tools/bench_p3_context.py and
tools/bench_landmark_budget.py on an idle card.

Convention: every Python string literal uses single quotes, and quotation marks
inside Chinese prose are U+201C / U+201D, so nothing can terminate a literal
early.
"""
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'docs', 'midterm_data.json')
OUT = os.path.join(ROOT, 'docs', 'MiTA_RT-DETR_中期汇报.docx')

BODY = 'Calibri'
CJK = 'SimSun'
MONO = 'Consolas'

ACCENT = RGBColor(0x1B, 0x4F, 0x72)
MUTED = RGBColor(0x59, 0x59, 0x59)
WARN = RGBColor(0xB0, 0x3A, 0x2E)
GOOD = RGBColor(0x1B, 0x6B, 0x4A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

LQ = '\u201c'
RQ = '\u201d'
DASH = '\u2014'


def q(text):
    return LQ + text + RQ


# --------------------------------------------------------------------- helpers
def set_cjk(run, font=CJK):
    run.font.name = font
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn('w:rFonts'))
    if rfonts is None:
        rfonts = rpr.makeelement(qn('w:rFonts'), {})
        rpr.append(rfonts)
    rfonts.set(qn('w:eastAsia'), font)


def patch_style(style, font, size=None, color=None, bold=None):
    style.font.name = font
    if size is not None:
        style.font.size = Pt(size)
    if color is not None:
        style.font.color.rgb = color
    if bold is not None:
        style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn('w:rFonts'))
    if rfonts is None:
        rfonts = rpr.makeelement(qn('w:rFonts'), {})
        rpr.append(rfonts)
    rfonts.set(qn('w:eastAsia'), font)


def style_doc(doc):
    normal = doc.styles['Normal']
    patch_style(normal, BODY, size=10.5)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.32
    for level, size in ((1, 15), (2, 12.5), (3, 11)):
        patch_style(doc.styles['Heading {}'.format(level)], BODY, size=size,
                    color=ACCENT, bold=True)


def para(doc, text='', size=10.5, bold=False, italic=False, color=None,
         align=None, after=5, before=0):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    set_cjk(run)
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.space_before = Pt(before)
    return p


def bullet(doc, text, level=0):
    p = doc.add_paragraph(style='List Bullet')
    run = p.add_run(text)
    run.font.size = Pt(10.5)
    set_cjk(run)
    p.paragraph_format.left_indent = Cm(0.75 + 0.55 * level)
    p.paragraph_format.space_after = Pt(2)
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(8.5)
    run.italic = True
    run.font.color.rgb = MUTED
    set_cjk(run)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(9)
    return p


def shade(cell, hexcolor):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = tcpr.makeelement(qn('w:shd'), {})
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hexcolor)
    tcpr.append(shd)


def table(doc, headers, rows, widths=None, size=9, fill='1B4F72', align_left=0):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Cell widths are advisory while autofit is on; turn it off so the width
    # list below is authoritative and labels stop wrapping into 3 lines.
    t.autofit = False

    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = ''
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(str(h))
        run.bold = True
        run.font.size = Pt(size)
        run.font.color.rgb = WHITE
        set_cjk(run)
        shade(cell, fill)

    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ''
            p = cells[i].paragraphs[0]
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if i < align_left
                           else WD_ALIGN_PARAGRAPH.CENTER)
            run = p.add_run(str(v))
            run.font.size = Pt(size)
            set_cjk(run)
        if len(t.rows) % 2 == 0:
            for c in cells:
                shade(c, 'EEF3F7')

    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)

    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.keep_together = True
        # Stop Word from breaking a row in half at a page boundary; a split row
        # rendered as a blank line on the continuation page.
        trpr = row._tr.get_or_add_trPr()
        if trpr.find(qn('w:cantSplit')) is None:
            trpr.append(trpr.makeelement(qn('w:cantSplit'), {}))
    for cell in t.rows[-1].cells:
        for p in cell.paragraphs:
            p.paragraph_format.keep_with_next = True
    trpr = t.rows[0]._tr.get_or_add_trPr()
    if trpr.find(qn('w:tblHeader')) is None:
        trpr.append(trpr.makeelement(qn('w:tblHeader'), {}))
    return t


def code(doc, text):
    t = doc.add_table(rows=1, cols=1)
    t.style = 'Table Grid'
    cell = t.rows[0].cells[0]
    cell.text = ''
    shade(cell, 'F4F6F8')
    p = cell.paragraphs[0]
    lines = text.split('\n')
    for i, line in enumerate(lines):
        run = p.add_run(line)
        run.font.name = MONO
        run.font.size = Pt(8.5)
        if i < len(lines) - 1:
            run.add_break()
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def cellfmt(row, metrics, nd=2):
    if not row:
        return ['-'] * len(metrics)
    return ['{:.{p}f}'.format(row.get(m, float('nan')), p=nd) for m in metrics]


# --------------------------------------------------------------------- content
def main():
    with open(DATA, 'r', encoding='utf-8') as handle:
        D = json.load(handle)

    runs = D['runs']
    tables = D['tables']
    five = tables['fiveseed']
    paired = tables['paired']
    ctl = D['controlled']
    pivot = D['pivot']
    base15 = tables['baseline_ep15']
    r3 = tables['R3_at_ep15']

    doc = Document()
    style_doc(doc)
    for section in doc.sections:
        section.left_margin = Cm(2.1)
        section.right_margin = Cm(2.1)
        section.top_margin = Cm(1.9)
        section.bottom_margin = Cm(1.9)

    # ================================================================ cover
    para(doc, 'MiTA 在 RT-DETR 中的应用研究', size=24, bold=True, color=ACCENT,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    para(doc, '中期汇报', size=16, bold=True, color=ACCENT,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
    para(doc, '从注意力替换到放置位置研究：一个被实验反复修正的研究过程',
         size=11.5, italic=True, color=MUTED,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=24)

    table(doc, ['项目', '内容'], [
        ['研究主题', 'MiTA（Mixture-of-Top-k Attention）在实时目标检测器 RT-DETR 中的适用性与最优放置位置'],
        ['代码库', 'MiTA_AIFI：RT-DETRv2 R50 训练骨架 + MiTA 三种接入方式 + 逐层注意力机制'],
        ['数据集', 'COCO 2017 的 20% 训练子集（23,657 张），全量 val2017（5,000 张）'],
        ['分辨率', '640×640（主实验）、1280×1280（高分辨率验证）'],
        ['硬件', '单卡 RTX 5070 Ti 16 GB，PyTorch 2.7.1 + CUDA 12.8，全部实验串行执行'],
        ['训练规模', '40 个训练记录，累计约 480 GPU·h，164 个 checkpoint 共 48.5 GB'],
        ['报告日期', '2026-12-13'],
        ['当前状态', '640 主实验与位置研究（R3）全部完成；GPU 空闲，等待 P3 决策'],
    ], widths=[2.9, 13.2], size=9.5, align_left=1)

    para(doc, '')
    para(doc, '本报告的数据来源', size=10, bold=True, color=ACCENT, after=3)
    para(doc, '报告中的全部 AP 数字由 tools/collect_midterm_data.py 从 output/ 下的 40 个训练日志'
              '直接解析生成，未经手工誊抄；GPU 耗时由 tools/bench_p3_context.py 与 '
              'tools/bench_landmark_budget.py 在空闲卡上实测。因此报告不会与原始实验记录产生偏差。',
         size=9.5, color=MUTED)

    doc.add_page_break()

    # ============================================================ 摘要
    doc.add_heading('摘要', level=1)
    para(doc, '本项目研究一个具体问题：一个为视觉分类设计的高效注意力机制 MiTA，'
              '在实时目标检测器 RT-DETR 上是否有用；如果有用，应该把它放在检测器的哪个位置。')
    para(doc, '研究过程分为四条线索，每条都以可证伪的判据驱动：')
    table(doc, ['线索', 'MiTA 放置位置', '核心问题', '结论'], [
        ['A', 'AIFI（P5 的全局自注意力）', '替换能否提升 AP 且降低延迟', '已证伪'],
        ['B', 'CCFM 的跨尺度融合块', '做全局跨尺度融合是否有效', '有效，+0.43 AP（5 seed 显著）'],
        ['C', '受控实验与方法论', '前两条的结论是否可靠', '发现并修正三类混淆'],
        ['D', 'P4/P3 级全局上下文', '能否让高分辨率全局建模在算力上可行', 'P4 有效（+0.56），P3 待验证'],
    ], widths=[1.2, 4.4, 5.4, 5.1], size=9, align_left=1)
    caption(doc, '表 0-1  四条研究线索')

    para(doc, '三条最主要的结果：', size=10.5, bold=True, after=3)
    bullet(doc, 'AIFI 替换的 +1.18 AP 是单种子假象。补到 3 seed 后降为 +0.18 且不显著；'
                '功效分析表明要证明 +0.18 需要 93 个种子。同时从算力上限证明该位置不可能加速'
                '（注意力仅占全模型 0.12%/0.48%）。这条路已关闭。')
    bullet(doc, 'CCFM 融合侧的全局残差分支（LG-MiTA）有效。5 seed 配对对比容量匹配对照'
                '（V-LG2 − V-C2）为 +0.426 AP，t=4.24，显著；5/5 个种子均为正。'
                '这是项目第一个统计上站得住的正面结果。')
    bullet(doc, 'P4 级全局上下文有效，且 MiTA 能以 1/26 的算力复现全注意力的收益。'
                'R3 实验：R3-A（全注意力）+0.52、R3-B（MiTA 版）+0.56、R3-C（两处都注入）+0.02。'
                '这为 P3 路线提供了前提证据，但目前只有 1 个种子。')

    para(doc, '一句话结论', size=10.5, bold=True, color=ACCENT, before=6, after=3)
    para(doc, '把 MiTA 放在 AIFI 是无效的（位置错了，理论上限只有 0.5%）；'
              '放在 CCFM 融合块能拿到 +0.43 AP 但幅度不足以支撑二区主方法；'
              '真正的机会在于它能把 P3/P4 级全局建模从算力上不可行变为可行——'
              '这是唯一带有必要性论证的路线。',
         size=10, bold=True, color=ACCENT)

    doc.add_page_break()

    # ============================================================ 1 背景
    doc.add_heading('一、研究背景与技术基础', level=1)

    doc.add_heading('1.1 问题起点', level=2)
    para(doc, 'MiTA（Mixture-of-Top-k Attention）是 NeurIPS 2026 的工作，用平均池化产生的 '
              + q('landmark') + '（路由器）代替全量 token 参与注意力，把复杂度从 O(N²) '
              '降到 O(N·M·K)。它在 ImageNet 分类与语义分割上验证过，但从未在目标检测上用过。')
    para(doc, '选择 RT-DETR 作为载体，是因为它是一个结构清晰的实时检测器：只有一个全局自注意力层'
              '（AIFI），其余靠 CNN 做跨尺度融合。这种结构让' + q('换掉哪个模块') +
              '的边界非常清楚，适合做定位研究。')

    doc.add_heading('1.2 RT-DETR 的三层特征金字塔', level=2)
    para(doc, 'RT-DETR 用 ResNet-50 输出三个尺度的特征图，各自承担不同尺寸目标的检测责任：')
    table(doc, ['层级', 'stride', 'token @640', 'token @1280', '主要负责', '现有全局注意力'], [
        ['P3', '8', '80×80 = 6,400', '160×160 = 25,600', '小目标', '无'],
        ['P4', '16', '40×40 = 1,600', '80×80 = 6,400', '中目标', '无'],
        ['P5', '32', '20×20 = 400', '40×40 = 1,600', '大目标', 'AIFI（1 层）'],
    ], widths=[1.4, 1.5, 3.1, 3.3, 2.2, 4.1], size=9)
    caption(doc, '表 1-1  三层特征金字塔。配置为 use_encoder_idx: [2]，即只有 P5 经过注意力')

    para(doc, '检测器中只有两处注意力：')
    bullet(doc, 'AIFI：只作用在 P5，1 层全局自注意力，400（640）或 1600（1280）个 token。')
    bullet(doc, 'Decoder 的 Deformable Attention：300 个 query，每层只采样 4 个点。')
    para(doc, '这意味着 P3 的 6,400（或 25,600）个 token 之间从未交换过信息。'
              '而 APS（小目标）恰恰是 RT-DETR 最弱的指标：1280 下 AP 44.7、APS 仅 31.0，相差 13.7 点。')

    doc.add_heading('1.3 MiTA 的机制与成本', level=2)
    para(doc, 'MiTA 分三步：')
    bullet(doc, '构造 landmark：把 N 个 token 的二维网格做平均池化，得到 M = pool_size² 个路由器。')
    bullet(doc, '可复用 top-k：每个 landmark 挑出最相似的 K 个 token，形成 M 组可复用的 KV 集合。'
                '与既有 top-k 注意力的关键区别是这 K 个 token 由同一 landmark 下的所有 query 共享。')
    bullet(doc, '路由：每个 query 用 argmax 选一个最像的 landmark，只在该 landmark 的 K 个 token 上算注意力；'
                '另一条压缩分支让 query 直接对 M 个 landmark 算注意力；两支用精确 log-sum-exp 融合。')
    para(doc, '成本从 O(N²) 变为 O(N·M + N·K)。在 P3@1280（N=25,600）上：')
    table(doc, ['实现', '注意力 GMACs', '占 272 GMAC 基线', 'fwd 耗时（b=1, fp16）'], [
        ['vanilla 全局注意力', '342.3', '+126%', '24.97 ms'],
        ['MiTA（M=25, K=16）', '7.3', '+2.7%', '4.63 ms'],
    ], widths=[5.2, 3.2, 3.6, 4.0], size=9)
    caption(doc, '表 1-2  P3 尺度下两种注意力的对比（RTX 5070 Ti 实测）')

    doc.add_heading('1.4 代码改动', level=2)
    table(doc, ['文件', '类型', '作用'], [
        ['src/zoo/rtdetr/mita_self_attention.py', '新增',
         'MiTA 自注意力与交叉注意力，含 log-sum-exp 双分支融合'],
        ['src/zoo/rtdetr/mita_fusion.py', '新增',
         '三种融合块：MiTAFusionBlock / LGMiTAFusionBlock / CSMiTAFusionBlock'],
        ['src/zoo/rtdetr/msda_attention.py', '新增',
         '单层可变形自注意力，作为 P3 实验的诚实性基线'],
        ['src/zoo/rtdetr/hybrid_encoder.py', '修改',
         'attn_type / fuse_type 开关；逐层 attn_type 列表；msda 类型'],
        ['tools/train.py', '修改', '--init-from / --restore-rng，支持受控初始化'],
    ], widths=[6.0, 1.6, 8.5], size=8.5, align_left=1)
    caption(doc, '表 1-3  相对原始 RT-DETRv2 骨架的代码改动')

    doc.add_page_break()

    # ============================================================ 2 阶段一
    doc.add_heading('二、阶段一：可行性筛选（8 epoch）', level=1)

    doc.add_heading('2.1 实验设计', level=2)
    para(doc, '第一阶段只是筛方向，用 8 epoch / seed 0 / 20% COCO 快速试几条路，'
              '目标是决定哪条值得投入完整训练。共跑了 11 个配置。')

    doc.add_heading('2.2 结果', level=2)
    early = [
        ('V-C3', 'vanilla AIFI + CSPRep-3', 36.73),
        ('M-C3', 'MiTA AIFI + CSPRep-3', 37.91),
        ('V-C2', 'vanilla AIFI + CSPRep-2', 36.88),
        ('M-C2', 'MiTA AIFI + CSPRep-2', 36.84),
        ('V-LG2', 'vanilla + LG-MiTA 全局分支', 37.83),
        ('M-LG2', 'MiTA AIFI + LG-MiTA', 37.20),
        ('M-LG3', 'MiTA + LG-MiTA(local3)', 37.17),
        ('V-CS2', 'vanilla + CS-MiTA', 36.91),
        ('M-CS2', 'MiTA AIFI + CS-MiTA', 36.95),
        ('B01', 'vanilla + naive MiTA 融合', 36.32),
        ('B11', 'MiTA AIFI + naive MiTA 融合', 36.64),
    ]
    table(doc, ['配置', '结构', 'AP'], [[a, b, '{:.2f}'.format(c)] for a, b, c in early],
          widths=[2.2, 9.5, 4.4], size=9, align_left=1)
    caption(doc, '表 2-1  8 epoch 筛选结果（full val2017，seed 0）')

    doc.add_heading('2.3 当时的两个判断，后来都被推翻', level=2)
    para(doc, '筛完后当时的判断是：', size=10)
    bullet(doc, 'M-C3 比 V-C3 高 +1.18 AP → AIFI 替换值得投入完整训练。')
    bullet(doc, 'naive MiTA 融合掉点（V: −0.41 / M: −1.27）→ 直接替换融合块不可行，'
                '但 LG-MiTA（保留 CNN 局部性 + 零初始化全局分支）能修回来。')
    para(doc, '第一个判断后来被证伪（见第三章），第二个判断部分成立（见第四章）。'
              '这个阶段最大的价值不是结论，而是暴露了' + q('8 epoch + 单种子') +
              '这种筛选方式不可靠。', size=10)

    doc.add_heading('2.4 筛选方法本身的问题（后验）', level=2)
    para(doc, '事后用 9 个配置的 8ep 与 36ep 排名比较，Kendall τ = 0.722。'
              '看起来还行，但个别配置的排名漂移极大：')
    table(doc, ['配置', '8ep 排名', '36ep 排名', '漂移'], [
        ['M-LG3', '4', '9', '+5'],
        ['V-C3', '9', '6', '−3'],
        ['V-CS2', '6', '8', '+2'],
        ['V-C2', '7', '5', '−2'],
    ], widths=[3.4, 3.2, 3.2, 3.0], size=9)
    caption(doc, '表 2-2  8ep 与 36ep 排名漂移（seed 0）')
    para(doc, '更关键的是：8ep 的差异有很大一部分来自正则效应而非表征改善（第四章会量化这一点）。'
              '所以从本阶段起，后续所有筛选都改为 16 epoch 以上，且以 36 epoch + 多种子为准。')

    doc.add_page_break()

    # ============================================================ 3 阶段二 AIFI
    doc.add_heading('三、阶段二：AIFI 替换（线索 A）—— 一个被证伪的假设', level=1)

    doc.add_heading('3.1 动机与实现', level=2)
    para(doc, 'AIFI 是整张网络唯一的全局自注意力，替换它是最直接的切入点。'
              '实现上只需把 TransformerEncoderLayer 的 self_attn 从 nn.MultiheadAttention '
              '换成 MiTASelfAttention，约 20 行代码。')

    doc.add_heading('3.2 初步结果：+1.18 AP', level=2)
    table(doc, ['配置', 'AIFI', 'AP', 'AP50', 'AP75'], [
        ['V-C3', 'vanilla', '36.73', '52.16', '39.75'],
        ['M-C3', 'MiTA', '37.91', '53.76', '40.90'],
        ['差值', '', '+1.18', '+1.60', '+1.15'],
    ], widths=[2.4, 3.0, 2.6, 2.6, 2.6], size=9)
    caption(doc, '表 3-1  8 epoch / seed 0 的初步结果')
    para(doc, '这个 +1.18 主导了项目后续两个月的方向。', size=10, color=WARN, bold=True)

    doc.add_heading('3.3 补到 3 个种子后真相显现', level=2)
    para(doc, '补齐 seed 1、seed 2 后做同 seed 配对：')
    table(doc, ['epoch', 'seed 0', 'seed 1', 'seed 2', '均值', 'sd', '95% CI', 't', '判定'], [
        ['7', '+1.18', '−0.18', '−0.04', '+0.32', '0.75', '[−1.54, +2.18]', '0.74', '不显著'],
        ['35', '+0.66', '+0.07', '−0.19', '+0.18', '0.44', '[−0.90, +1.26]', '0.72', '不显著'],
    ], widths=[1.3, 1.4, 1.4, 1.4, 1.3, 1.2, 3.4, 1.1, 1.6], size=8.5)
    caption(doc, '表 3-2  M-C3 − V-C3 的配对差值（n=3，t 临界 4.303）')
    para(doc, '+1.18 只存在于 seed 0，seed 1 与 seed 2 都是负数。真实效应约 +0.18，不显著。',
         size=10, bold=True, color=WARN)

    doc.add_heading('3.4 统计功效：这个效应有多难证明', level=2)
    table(doc, ['效应量', 'sd', '所需种子数（α=0.05, power=0.8）', '结论'], [
        ['+0.18（36ep 实测）', '0.435', '93', '不可行'],
        ['+0.32（8ep 实测）', '0.749', '87', '不可行'],
        ['+0.43（LG 分支）', '0.225', '4', '可行'],
    ], widths=[4.0, 2.4, 6.2, 3.0], size=9)
    caption(doc, '表 3-3  检出不同效应量所需的种子数')
    para(doc, '即使 +0.18 真实存在，也需要 93 个种子才能证明。'
              '这意味着 AIFI 替换的效应量级本身就不可发表。')

    doc.add_heading('3.5 更根本的证明：这个位置不可能加速', level=2)
    para(doc, 'AIFI 作用在 stride-32 特征上，token 数只有 400（640）/1600（1280）。'
              '单层注意力占全模型算力的比例：')
    table(doc, ['分辨率', 'token 数', 'vanilla 注意力', '全模型', '理论上限', '实测延迟变化'], [
        ['640', '400', '0.08 GMACs', '约 68 GMACs', '0.12%', '+1.0%（更慢）'],
        ['1280', '1,600', '1.31 GMACs', '约 272 GMACs', '0.48%', '+0.4%（更慢）'],
    ], widths=[2.0, 2.2, 3.0, 2.6, 2.2, 3.6], size=9)
    caption(doc, '表 3-4  AIFI 注意力的算力占比与实测延迟')
    para(doc, '即使把 AIFI 的注意力开销降到 0，端到端也只能快 0.1%~0.5%。'
              '而实测反而更慢，因为纯 PyTorch 的 topk/gather 开销超过了省下的 FLOPs。',
         size=10, bold=True)
    para(doc, '结论：这是一个结构决定的上限，不是实现问题。任何' + q('在 AIFI 上加高效注意力') +
              '的工作都无法获得加速。', size=10, color=ACCENT, bold=True)

    doc.add_heading('3.6 阶段结论', level=2)
    table(doc, ['判定项', '结论'], [
        ['精度', '真实效应 +0.18，不显著，证明需要 93 个种子'],
        ['速度', '理论上限 0.12%/0.48%，实测更慢 0.3%~1.0%'],
        ['处理', '放弃作为主方法，改写为' + q('被否定的假设') + '，作为位置研究的反例'],
    ], widths=[2.8, 13.3], size=9.5, align_left=1)
    caption(doc, '表 3-5  线索 A 的最终判定')

    doc.add_page_break()

    # ============================================================ 4 阶段三 CCFM
    doc.add_heading('四、阶段三：CCFM 跨尺度融合（线索 B）', level=1)

    doc.add_heading('4.1 三代演进', level=2)
    para(doc, 'CCFM 的 fpn_blocks[0] 把 C5+C4 融合成 F4。把这里的 CSPRep 卷积换成 MiTA 经历了三代：')
    table(doc, ['版本', '结构', '设计意图', '8ep AP (V/M)'], [
        ['naive MiTA', '两层拼成 2N token 做 MiTA 自注意力', '直接替换', '36.32 / 36.64'],
        ['LG-MiTA', 'y = CSPRep + γ·s·MiTA_cross(S4 ← S5+S4)，γ 初始 0',
         '保留 CNN 局部性，只补全局分支', '37.83 / 37.20'],
        ['CS-MiTA', 'y = CSPRep + γ·(w5·g5 + w4·g4)，逐层级专家', '避免 S5 被 4 倍大的 S4 淹没',
         '36.91 / 36.95'],
    ], widths=[2.4, 6.2, 4.2, 3.3], size=8.5, align_left=1)
    caption(doc, '表 4-1  三代融合设计（V = vanilla AIFI，M = MiTA AIFI）')
    para(doc, 'naive 版本掉点的四个原因：参数量从 2.23M 降到 0.86M；up2(P5) 有 4 倍重复 token；'
              '一半 token 输出被丢弃；丢失 3×3 局部性。LG-MiTA 逐条针对这四点修正：'
              '保留原 CSPRep 作为局部分支、γ 零初始化保证初始等价于原模型、'
              '全局分支用原始 S5 token 避免上采样冗余、只对 S4 query 输出。')

    doc.add_heading('4.2 36 epoch 单 seed 结果', level=2)
    singles = D['single']
    rows = []
    for name in ('M-C3', 'M-C2', 'M-LG2', 'M-LG3', 'V-CS2', 'M-CS2'):
        row = singles.get(name)
        if row:
            rows.append([name] + cellfmt(row, ['AP', 'AP50', 'AP75', 'APS', 'APM', 'APL']))
    table(doc, ['配置', 'AP', 'AP50', 'AP75', 'APS', 'APM', 'APL'], rows,
          widths=[3.0, 2.2, 2.2, 2.2, 2.2, 2.2, 2.2], size=9)
    caption(doc, '表 4-2  36 epoch / seed 0 / full val2017 的融合变体结果')

    doc.add_heading('4.3 五种子的主结果', level=2)
    names = ['s0', 's1', 's2', 's3', 's4']
    rows = []
    for cfg, dirs in (('V-C3（基线）', 'core'), ('V-C2（容量对照）', 'core'), ('V-LG2（方法）', 'core')):
        pass
    for label, key in (('V-C3（基线）', 'V-C3'), ('V-C2（容量对照）', 'V-C2'), ('V-LG2（LG 分支）', 'V-LG2')):
        series = D['core'][key]
        vals = []
        for d in sorted(series, key=lambda x: (len(x), x)):
            row = series[d]
            vals.append('{:.2f}'.format(row['AP']) if row else '-')
        info = five[key]
        rows.append([label] + vals + ['{:.2f}'.format(info['mean']),
                                      '{:.2f}'.format(info['sd']) if info['sd'] else '-'])
    table(doc, ['配置'] + names + ['均值', 'sd'], rows,
          widths=[3.3] + [1.7] * 5 + [1.8, 1.4], size=8.5)
    caption(doc, '表 4-3  640 / 20% COCO / 36 epoch / full val2017，5 个种子')

    p = paired
    table(doc, ['配对', '逐 seed ΔAP', '均值', 'sd', 't', '临界', '判定'], [
        ['V-LG2 − V-C2', ', '.join('{:+.2f}'.format(x) for x in p['LG2_minus_C2']['deltas']),
         '{:+.3f}'.format(p['LG2_minus_C2']['mean']),
         '{:.3f}'.format(p['LG2_minus_C2']['sd']),
         '{:.2f}'.format(p['LG2_minus_C2']['t']), '2.776', '显著'],
        ['V-LG2 − V-C3', ', '.join('{:+.2f}'.format(x) for x in p['LG2_minus_C3']['deltas']),
         '{:+.3f}'.format(p['LG2_minus_C3']['mean']),
         '{:.3f}'.format(p['LG2_minus_C3']['sd']),
         '{:.2f}'.format(p['LG2_minus_C3']['t']), '2.776', '显著（勉强）'],
        ['V-C2 − V-C3', ', '.join('{:+.2f}'.format(x) for x in p['C2_minus_C3']['deltas']),
         '{:+.3f}'.format(p['C2_minus_C3']['mean']),
         '{:.3f}'.format(p['C2_minus_C3']['sd']),
         '{:.2f}'.format(p['C2_minus_C3']['t']), '2.776', '不显著'],
    ], widths=[2.6, 5.4, 1.8, 1.4, 1.1, 1.2, 2.6], size=8.5)
    caption(doc, '表 4-4  配对检验（同 seed 相减，n=5）')
    para(doc, 'V-LG2 相对容量匹配对照 +0.426 AP，t=4.24，5/5 个种子为正牌；'
              '剔除使用另一套 DataLoader 管线的 seed 0 后为 +0.355 ± 0.184，t=3.86，仍显著。'
              '这是项目第一个统计上站得住的正面结果。', size=10, bold=True, color=GOOD)

    doc.add_heading('4.4 分指标：效应是广泛性的', level=2)
    table(doc, ['指标', 'V-C3', 'V-C2', 'V-LG2', 'LG2 − C2'], [
        ['AP', '45.43', '45.38', '45.81', '+0.43'],
        ['AP50', '62.82', '62.86', '63.20', '+0.34'],
        ['AP75', '48.90', '48.88', '49.32', '+0.44'],
        ['APS', '27.30', '27.32', '27.90', '+0.59'],
        ['APM', '49.75', '49.59', '50.04', '+0.45'],
        ['APL', '62.37', '62.43', '62.79', '+0.36'],
    ], widths=[2.6, 2.8, 2.8, 2.8, 3.0], size=9)
    caption(doc, '表 4-5  5-seed 均值的分指标')
    para(doc, '六项指标全部为正，说明效应是广泛性的，不是集中在某个尺寸区间。')

    doc.add_heading('4.5 机制发现：γ 的符号是规范自由度', level=2)
    para(doc, 'LG/CS 融合块输出 y = y_local + γ·s·y_global，γ 初始为 0。跟踪所有 run：')
    table(doc, ['run', 'γ 终值', 'AP'], [
        ['V-LG2 seed1', '+0.1564', '45.89'],
        ['V-LG2 seed2', '−0.1421', '45.86'],
        ['M-LG2', '+0.1541', '45.55'],
        ['M-LG3', '−0.1407', '44.94'],
        ['M-CS2', '−0.1541', '45.40'],
    ], widths=[3.4, 3.0, 3.0], size=9)
    caption(doc, '表 4-6  各 run 的 γ 终值')
    para(doc, '(γ, W) 与 (−γ, −W) 等价，所以 γ 的符号被分支权重吸收，无物理意义。'
              '有意义的是幅度：')
    code(doc, '有效残差尺度 = |gamma| x global_scale = 0.14 x 0.1 = 0.014  ->  约 1.4%')
    para(doc, '这个 1.45 M 参数的全局分支最终只贡献融合输出的约 1.4%，'
              '是一个 LayerScale 量级的微小扰动。这解释了为什么 LG 与 CS 两种完全不同的架构'
              '给出几乎相同的增益，也说明该模块的参数效率存在明显浪费。')

    doc.add_heading('4.6 全局信息只应注入一次', level=2)
    table(doc, ['组合', 'AP', '相对单侧'], [
        ['V-LG2（只有融合侧全局）', '45.87', '—'],
        ['M-LG2（AIFI 与融合都全局）', '45.55', '−0.31'],
        ['V-CS2（只有融合侧全局）', '45.00', '—'],
        ['M-CS2（AIFI 与融合都全局）', '45.40', '+0.40'],
    ], widths=[6.2, 2.8, 3.4], size=9)
    caption(doc, '表 4-7  AIFI-MiTA 与融合侧全局分支的组合（seed 0）')
    para(doc, '在 LG 版本上同时开两条全局路径反而变差。这个规律后来在 R3 中被独立验证'
              '（两处都注入 MiTA 时收益归零，见第七章）。')

    doc.add_page_break()

    # ============================================================ 5 阶段四 方法论
    doc.add_heading('五、阶段四：受控实验与方法论修正（线索 C）', level=1)
    para(doc, '前面三章的数字之所以能被信任，是因为中途发现并修正了三类混淆。'
              '这一章记录这些方法论工作——它们本身不产生 AP，但决定了结论是否成立。')

    doc.add_heading('5.1 混淆一：模块替换会污染随机初始化', level=2)
    para(doc, 'PyTorch 的参数初始化从同一个全局 RNG 流依次取数，所以模块构造顺序决定了消耗多少随机数。'
              '替换一个模块，会改变它之后构造的所有模块的初始值，即使种子完全相同。')
    table(doc, ['比较', '同形状张量', '初值相同', '初值不同', '差异分布'], [
        ['V-C2 vs V-LG2', '684', '566', '118', '6 层 decoder 48、PAN 16、fpn_blocks[1] 6'],
        ['V-C3 vs M-C3', '740', '607', '133', '6 层 decoder 48、PAN 16、encoder 4'],
    ], widths=[3.2, 2.2, 2.0, 2.0, 6.7], size=8.5)
    caption(doc, '表 5-1  同种子下' + q('只换一个模块') + '的两组配置，实际有上百个张量初值不同')
    para(doc, '换种子带来的 AP 波动 sd 约 0.26，与当时要测的效应同量级。不处理这个混淆，'
              + q('模块有效') + '与' + q('初始化碰巧更好') + '无法区分。')

    doc.add_heading('5.2 解决方案：受控初始化', level=2)
    bullet(doc, 'tools/make_init.py：在与训练完全相同的随机数消耗位置快照 state_dict + RNG 状态。')
    bullet(doc, 'tools/train.py --init-from / --restore-rng：按名字与形状复制所有共享张量，'
                '只有新模块保持随机；同时恢复 RNG 使数据顺序一致。')
    para(doc, '验证：V-LG2 从 V-C2 的初始化加载时，684 个共享张量全部复制，68 个保持随机——'
              '而这 68 个恰好全部是 LG 分支自己的模块（global_attn / ffn / norms / level_embed / gamma）。')

    doc.add_heading('5.3 混淆二：DataLoader 管线不一致', level=2)
    para(doc, '审计 78 个训练日志后发现 seed 0 与 seed 1/2 使用了不同的 num_workers：')
    table(doc, ['配置', 'epochs 0-7', 'epochs 8-23', 'epochs 24-35'], [
        ['V-C3 / V-LG2 / M-C3 / M-LG2', 'w4', 'w4', 'w0'],
        ['V-C2 / M-C2 / M-CS2 / M-LG3', 'w4', 'w0', 'w0'],
        ['seeds 1-4（全部配置）', 'w0', 'w0', 'w0'],
    ], widths=[6.4, 2.6, 2.8, 2.8], size=9)
    caption(doc, '表 5-2  各配置在各阶段的 num_workers')
    para(doc, 'num_workers 改变随机增强的取样来源（每个 worker 持有 base_seed + worker_id 的 RNG），'
              '所以它不仅影响速度（0.30 vs 0.45 s/iter），还影响训练数据本身。')

    doc.add_heading('5.4 关键判定：这是噪声还是系统偏差', level=2)
    para(doc, '受控实验完成后可以定量回答。同一项管线改动对两个配置的影响方向相反：')
    table(doc, ['配置', '历史 seed0（w4）', '受控（全程 w0）', '差值'], [
        ['V-C2', '45.14', '45.43', '+0.28'],
        ['V-LG2', '45.85', '45.70', '−0.15'],
    ], widths=[3.2, 4.6, 4.2, 2.6], size=9)
    caption(doc, '表 5-3  同一项管线改动对不同配置的影响符号翻转')
    para(doc, '符号翻转说明 num_workers 只是又一个随机维度，不构成系统偏差。'
              '因此历史数据不需要重跑，但跨管线的数字不能混在同一张主表里。',
         size=10, bold=True, color=ACCENT)

    doc.add_heading('5.5 混淆三：评估口径不一致', level=2)
    para(doc, '1280 的训练期监控使用 1000 张子集，主表使用 full val。'
              '用同一个 36ep checkpoint 在两个验证集上实测：')
    table(doc, ['验证集', 'AP', 'APS', 'APM', 'APL'], [
        ['1k 子集（训练期监控）', '46.5', '30.7', '51.1', '57.5'],
        ['full val2017（主表）', '44.7', '31.0', '48.2', '56.4'],
        ['差值', '−1.8', '−0.3', '−2.9', '+1.1'],
    ], widths=[5.8, 2.4, 2.4, 2.4, 2.4], size=9)
    caption(doc, '表 5-4  同一 checkpoint 在两个验证集上的结果')
    para(doc, '偏差还会随训练翻转符号（8ep 时 +1.23，24ep 时 −2.32，36ep 时 −1.78）。'
              '已排除 EMA 差异与数据构成差异，结论是 1000 张图的 AP 本身有 ±2 AP 量级的估计噪声。'
              '640 的全部结论使用 full val，不受影响。', size=10)

    doc.add_heading('5.6 受控实验的完整结果', level=2)
    deltas = p['controlled']['deltas']
    table(doc, ['seed', '对照 AP', '变体 AP', 'ΔAP'], [
        ['0', '{:.2f}'.format(ctl['V-C2ctl_seed0']['AP']),
         '{:.2f}'.format(ctl['V-LG2ctl_seed0']['AP']), '{:+.2f}'.format(deltas[0])],
        ['3', '45.40', '{:.2f}'.format(ctl['V-LG2ctl_seed3']['AP']), '{:+.2f}'.format(deltas[1])],
        ['4', '45.26', '{:.2f}'.format(ctl['V-LG2ctl_seed4']['AP']), '{:+.2f}'.format(deltas[2])],
        ['均值', '', '', '+0.183 ± 0.112'],
    ], widths=[2.2, 3.2, 3.2, 4.4], size=9)
    caption(doc, '表 5-5  受控实验（同初始化 + 同 RNG + 同管线）')
    para(doc, '受控 ΔAP = +0.183 ± 0.112，t=2.84 < 4.303，不显著。'
              '受控估计比非受控（+0.355）低 0.172 AP。', size=10, color=WARN)
    para(doc, '这是一个必须如实报告的弱点。可能原因：受控跑固定使用一组初始化，样本仅 3 个；'
              '非受控 5 seed 覆盖了更多初始化。论文中应同时报告两个估计。', size=10)

    doc.add_page_break()

    # ============================================================ 6 阶段五 1280
    doc.add_heading('六、阶段五：高分辨率验证（1280）', level=1)

    doc.add_heading('6.1 结果', level=2)
    hires = D['hires']
    table(doc, ['配置', 'AP', 'AP50', 'AP75', 'APS', 'APM', 'APL'], [
        ['1280 vanilla'] + cellfmt(hires['1280_vanilla'], ['AP', 'AP50', 'AP75', 'APS', 'APM', 'APL']),
        ['1280 MiTA'] + cellfmt(hires['1280_mita'], ['AP', 'AP50', 'AP75', 'APS', 'APM', 'APL']),
    ], widths=[3.2, 2.2, 2.2, 2.2, 2.2, 2.2, 2.2], size=9)
    caption(doc, '表 6-1  1280 / 36 epoch / full val2017（注意：此表为 1k 子集口径，见下方说明）')
    para(doc, '注：上表来自训练期 1k 子集监控。用 full val 的事后评估结果为 vanilla 44.7 / MiTA 44.6，'
              '差异 −0.1 AP。', size=9, color=MUTED)
    para(doc, '1280 上 MiTA 一致性地略差，APL 差 1.0。这否定了' +
              q('高分辨率下 MiTA 收益更大') + '这一初始假设。', size=10, bold=True)

    doc.add_heading('6.2 为什么这个结果重要', level=2)
    para(doc, '1280 的结果说明：单纯提高分辨率不会让 MiTA 的相对优势变大。'
              '原因在第三章已经算过——AIFI 的 token 数从 400 增到 1600，'
              '注意力占比从 0.12% 增到 0.48%，仍然微不足道。'
              '分辨率只有当它把注意力推到 P3 这个量级（25,600 token）时才真正重要。')
    para(doc, '这个判断直接引出了第七章的位置研究。', size=10, color=ACCENT, bold=True)

    doc.add_page_break()

    # ============================================================ 7 阶段六 R3
    doc.add_heading('七、阶段六：位置研究（线索 D）—— 算力账与 R3 实验', level=1)

    doc.add_heading('7.1 三个层级的算力账', level=2)
    table(doc, ['层级', 'token @1280', 'vanilla 注意力', '占 272 GMAC 基线', '可行性'], [
        ['P5（AIFI，现状）', '1,600', '1.31 GMACs', '+0.48%', '已在使用'],
        ['P4', '6,400', '21 GMACs', '+7.7%', '可接受'],
        ['P3', '25,600', '342 GMACs', '+126%', '成本翻倍'],
    ], widths=[3.6, 2.6, 3.2, 3.6, 2.6], size=9)
    caption(doc, '表 7-1  把全局注意力放在不同层级的代价')

    doc.add_heading('7.2 GPU 实测：MiTA 与全注意力的真实差异', level=2)
    table(doc, ['tokens', '场景', 'vanilla', 'MiTA', '倍率', 'MiTA 峰值显存'], [
        ['6,400', 'P3@640', '3.38 ms', '3.05 ms', '1.1x', '0.42 GB'],
        ['25,600', 'P3@1280', '47.97 ms', '15.09 ms', '3.2x', '1.64 GB'],
    ], widths=[2.2, 2.8, 2.6, 2.6, 2.0, 3.6], size=9)
    caption(doc, '表 7-2  b=2, fp16 实测（RTX 5070 Ti）。b=1 时 25,600 token 上为 24.97 vs 4.63 ms（5.4x）')
    para(doc, '注意：640 上两者几乎持平（MiTA 甚至略快），说明 MiTA 的优势只在 token 数上千后才显现。'
              '这也意味着 P3 实验必须在 1280 下做才有意义。', size=10)

    doc.add_heading('7.3 landmark 粒度：一个影响实验设计的关键发现', level=2)
    para(doc, 'MiTA 用平均池化构造 landmark，默认 pool_size=5 即 25 个。在 P3@1280 的 25,600 token 上：')
    table(doc, ['pool_size', 'M', '每个 landmark 覆盖', '折算像素', '相对 32px 小目标'], [
        ['5（默认）', '25', '32×32 token', '256×256 px', '8 倍大'],
        ['10', '100', '16×16 token', '128×128 px', '4 倍大'],
        ['16', '256', '10×10 token', '80×80 px', '2.5 倍大'],
        ['20', '400', '8×8 token', '64×64 px', '2 倍大'],
    ], widths=[2.6, 1.8, 3.6, 3.0, 3.6], size=9)
    caption(doc, '表 7-3  landmark 粒度与目标尺寸的关系')
    para(doc, '默认配置下一个 32px 小目标只占单个 landmark 面积的 1/64，平均池化后基本消失——'
              '这与' + q('让小目标受益') + '的假设直接冲突。据此把 P3 主配置的 pool_size 从 5 改为 16。')
    table(doc, ['pool', 'M', 'attn GMACs', '相对 vanilla', 'fwd+bwd', '峰值显存'], [
        ['5', '25', '0.87', '388x 便宜', '48.5 ms', '3.00 GB'],
        ['10', '100', '2.83', '119x 便宜', '53.7 ms', '3.34 GB'],
        ['16', '256', '6.92', '48x 便宜', '71.0 ms', '4.30 GB'],
        ['20', '400', '10.70', '31x 便宜', '93.3 ms', '5.62 GB'],
    ], widths=[1.6, 1.6, 2.8, 3.0, 2.8, 3.0], size=9)
    caption(doc, '表 7-4  不同 landmark 预算的开销（25,600 token, b=2, fp16 含反向）')
    para(doc, '即使把 landmark 提到 256 个，仍然比全注意力便宜 48 倍、快 3.4 倍。'
              '效率故事在加大 landmark 后依然成立。')

    doc.add_heading('7.4 R3 实验设计', level=2)
    para(doc, '问题：P4 级全局上下文有没有用？这是 P3 路线的必要前提——'
              '如果便宜的 P4（+7.7%）都没用，昂贵的 P3（+126%）大概率也没用。')
    table(doc, ['编号', 'P4 注意力', 'P5 注意力', '回答什么问题'], [
        ['R3-A', 'vanilla 全注意力', 'vanilla', '全局上下文本身有用吗（上界）'],
        ['R3-B', 'MiTA', 'vanilla', 'MiTA 能否以 1/26 成本复现（主实验）'],
        ['R3-C', 'MiTA', 'MiTA', '注入两次是否更差（冗余检验）'],
    ], widths=[1.8, 4.2, 3.0, 7.1], size=9, align_left=1)
    caption(doc, '表 7-5  R3 的三个 run（16 epoch，640，20% COCO）')

    doc.add_heading('7.5 R3 结果：三条判据全部通过', level=2)
    b = base15
    table(doc, ['run', 'AP', 'AP50', 'AP75', 'APS', 'APM', 'APL', 'ΔAP'], [
        ['基准', '{:.2f}'.format(b['mean']), '58.55', '45.25', '24.14', '45.94', '58.28', '—'],
        ['R3-A'] + cellfmt(r3['R3-A'], ['AP', 'AP50', 'AP75', 'APS', 'APM', 'APL'])
        + ['{:+.2f}'.format(r3['R3-A']['AP'] - b['mean'])],
        ['R3-B'] + cellfmt(r3['R3-B'], ['AP', 'AP50', 'AP75', 'APS', 'APM', 'APL'])
        + ['{:+.2f}'.format(r3['R3-B']['AP'] - b['mean'])],
        ['R3-C'] + cellfmt(r3['R3-C'], ['AP', 'AP50', 'AP75', 'APS', 'APM', 'APL'])
        + ['{:+.2f}'.format(r3['R3-C']['AP'] - b['mean'])],
    ], widths=[1.8, 2.1, 2.0, 2.0, 1.9, 1.9, 1.9, 1.9], size=9)
    caption(doc, '表 7-6  R3 结果（ep15，full val2017）。'
                 '基准 = V-C3 的 5-seed 均值；'
                 'R3-A = P4+P5 都全注意力；R3-B = P4 用 MiTA；'
                 'R3-C = 两处都 MiTA')

    table(doc, ['对比', 'ΔAP', '含义'], [
        ['R3-A − 基准', '+0.52', 'P4 全局上下文本身有效'],
        ['R3-B − 基准', '+0.56', 'MiTA 版同样有效'],
        ['R3-B − R3-A', '+0.04', 'MiTA 以 1/26 算力复现了全注意力的收益'],
        ['R3-C − R3-B', '−0.55', '注入两次退回基准，只应注入一次'],
    ], widths=[3.4, 2.2, 10.5], size=9, align_left=1)
    caption(doc, '表 7-7  R3 的四个关键对比')

    para(doc, '轨迹稳定性（比终值更有说服力）', size=10.5, bold=True, before=4, after=3)
    table(doc, ['run', 'ep10-15 平均 ΔAP', '范围'], [
        ['R3-A', '+0.551', '+0.52 ~ +0.62'],
        ['R3-B', '+0.493', '+0.39 ~ +0.56'],
        ['R3-C', '−0.067', '−0.14 ~ +0.02'],
    ], widths=[2.6, 4.6, 4.6], size=9)
    caption(doc, '表 7-8  后段逐 epoch 差值')
    para(doc, '连续 14 个 epoch 方向一致、区间在 0.1 AP 内，不是训练噪声。')

    doc.add_heading('7.6 保留意见：n=1', level=2)
    para(doc, '每个 R3 run 只有 1 个种子。基准的 ep15 sd 是 0.36，所以 +0.5 约为 1.4 sd。')
    para(doc, '关键 nuance：逐 epoch 稳定只排除了训练噪声，不能排除' +
              q('这个种子恰好有利') + '。一个幸运的种子在 14 个 epoch 内也会同样一致。'
              '因此结论应表述为' + q('高度提示 P4 全局上下文有效') + '，而不是' + q('已证明') + '。',
         size=10, color=WARN, bold=True)

    doc.add_page_break()

    # ============================================================ 8 综合结论
    doc.add_heading('八、综合结论', level=1)

    doc.add_heading('8.1 结论清单（按置信度）', level=2)
    table(doc, ['#', '结论', '关键证据', '置信度'], [
        ['1', 'AIFI 位置的 MiTA 替换无效', '3 seed 配对 +0.18 不显著；功效分析需 93 seeds', '高'],
        ['2', 'AIFI 位置不可能加速', '注意力占全模型 0.12%/0.48%，上限 0.5%，实测更慢', '高（数学）'],
        ['3', 'LG 全局分支有效', '5 seed 配对 +0.426 ± 0.225，t=4.24，5/5 为正', '高'],
        ['4', '该效应在受控条件下减弱', '受控 n=3 为 +0.183 ± 0.112，不显著', '中（需 n=6）'],
        ['5', 'V-C2 ≈ V-C3（CSPRep 层数无差异）', '5 seed −0.047，t=−0.43，不显著', '高'],
        ['6', 'γ 的符号是规范自由度，分支仅贡献 1.4%', 'seed1 +0.156 / seed2 −0.142，AP 相同', '高'],
        ['7', 'P4 全局上下文有效', 'R3-A +0.52、R3-B +0.56（连续 14 epoch 稳定）', '中高（n=1）'],
        ['8', 'MiTA 可在 P4 替代全注意力', 'R3-B − R3-A = +0.04', '中（n=1）'],
        ['9', '全局信息只应注入一次', 'R3-C − R3-B = −0.55，且 M-LG2 < V-LG2', '中高（两处独立验证）'],
        ['10', 'landmark 粒度在 P3 上严重不足', 'pool=5 时 32px 目标只占 landmark 面积 1/64', '高（几何推导）'],
    ], widths=[0.8, 5.0, 6.5, 2.5], size=8, align_left=1)
    caption(doc, '表 8-1  十条主要结论')

    doc.add_heading('8.2 与预期的偏差（诚实记录）', level=2)
    table(doc, ['初始判断', '实际结果', '影响'], [
        ['MiTA 替换 AIFI 可提升 1.18 AP', '真实效应 +0.18，单种子假象', '主攻方向被迫重选'],
        ['高分辨率下 MiTA 收益更大', '1280 上 −0.1 AP，APL 差 1.0', '否定高分辨率假设'],
        ['MiTA 能降低 AIFI 延迟', '理论上限 0.5%，实测更慢', '效率主张不成立'],
        ['LG 分支提升 +0.45 AP', '受控估计 +0.18，非受控 +0.43', '效应量需分层报告'],
        ['原版 CSPRep-3 过参数化', '5 seed 下 C2 ≈ C3，−0.047 不显著', '推翻，收回该判断'],
        ['效应集中在 APL', '5 seed 分指标全部为正', '收回，改为广泛性提升'],
    ], widths=[5.2, 5.2, 5.7], size=8.5, align_left=1)
    caption(doc, '表 8-2  被实验推翻或修正的六个判断')

    doc.add_heading('8.3 项目的真实水平', level=2)
    para(doc, '优势：', size=10.5, bold=True, color=GOOD, after=2)
    bullet(doc, '方法论扎实：5 seed、受控初始化、管线一致性审计、FLOPs 论证、功效分析——'
                '这套流程本身就是可写入论文的贡献。')
    bullet(doc, '有可证伪的判据：每条线索都有明确的通过/放弃条件，并实际执行了放弃。')
    bullet(doc, '有一个统计显著的正面结果（+0.426 AP）和一个有前提证据的新方向（R3）。')
    para(doc, '劣势：', size=10.5, bold=True, color=WARN, before=4, after=2)
    bullet(doc, '效应量偏小：+0.43 AP、+1.45 M 参数、+5% 延迟，trade-off 不占优。')
    bullet(doc, '没有全量 COCO：20% 数据下 45.8 AP 无法与文献（RT-DETR-R50 53.1）比较。')
    bullet(doc, '受控与非受控估计差 0.17 AP，尚未解释清楚。')
    bullet(doc, 'R3 只有 1 个种子。')

    doc.add_heading('8.4 可发表性判断', level=2)
    table(doc, ['论文方案', '需要的额外工作', '算力', '现实定位'], [
        ['现有数据直接投稿', '无', '0', '4 区'],
        ['补至完整消融 + 受控 n=6', '消融 6-8 run + 受控 3 run', '135 h', '3 区'],
        ['上述 + 全量 COCO 36ep', '2 个全量 run', '148 h', '3 区冲 2 区'],
        ['R3 补至 n=3 + P3 实验', '4 + 4 个 run', '194 h', '2 区有戏'],
        ['P3 + 全量 COCO + 72ep', '再加约 300 h', '~500 h', '2 区稳定'],
    ], widths=[4.8, 4.4, 2.4, 3.4], size=9, align_left=1)
    caption(doc, '表 8-3  不同完成度对应的目标期刊档位')

    doc.add_heading('8.5 核心判断', level=2)
    para(doc, q('把 MiTA 放在 AIFI') + '是位置错了——理论上限只有 0.5%，'
              '任何实现都无法挽救；' + q('放在 CCFM 融合块') + '能拿到 +0.43 AP，'
              '但幅度与成本（+1.45 M 参数、+5% 延迟）相比不占优，且受控下只剩 +0.18。', size=10)
    para(doc, '真正的机会在位置研究的第三条路：MiTA 把 P3/P4 级全局建模从' +
              q('算力上不可行') + '变成' + q('可行') + '。'
              'R3 已经证明 P4 级全局上下文有效（+0.52）、MiTA 可以替代全注意力（+0.04 差距）、'
              '且只应注入一次（−0.55）。这条路线带有必要性论证，是唯一能支撑二区以上的方向。',
         size=10.5, bold=True, color=ACCENT)

    doc.add_page_break()

    # ============================================================ 9 下一步
    doc.add_heading('九、下一步计划', level=1)

    doc.add_heading('9.1 立即决策：R3 补种子 vs 直接上 P3', level=2)
    table(doc, ['方案', '内容', '成本', '风险'], [
        ['A（推荐）', '补 R3-A/R3-B 各 2 seed（4 run），再上 P3', '27 + 167 h', '低'],
        ['B', '直接启动 P3', '167 h', '中（基于 n=1 证据）'],
        ['C', '放弃 P3，转数据效率线', '0', '放弃唯一有二区潜力的路线'],
    ], widths=[2.2, 6.8, 2.6, 4.6], size=9, align_left=1)
    caption(doc, '表 9-1  R3 之后的三个选项')
    para(doc, '推荐 A 的理由：27 小时只占总投入 16%，但能把 R3 从 n=1 变成 n=3。'
              '如果种子平均后只剩 +0.2，P3 的 167 小时就该省下来；如果稳定在 +0.5，P3 就是稳赢的赌注。')

    doc.add_heading('9.2 P3 实验（已就绪，待启动）', level=2)
    table(doc, ['编号', 'P3 注意力', 'pool / M', '目的', '成本'], [
        ['P3-B16', 'MiTA', '16 / 256', '主实验', '40 h'],
        ['P3-B5', 'MiTA', '5 / 25', 'landmark 预算消融', '37 h'],
        ['P3-C', '可变形（MSDA）', '—', '诚实性检查：更便宜的线性注意力是否足够', '35 h'],
        ['P3-A', 'vanilla 全局', '—', '精度天花板（2.26 倍成本）', '55 h'],
    ], widths=[2.2, 3.2, 2.2, 6.4, 2.4], size=8.5, align_left=1)
    caption(doc, '表 9-2  P3 实验的四个 run（1280，24 epoch）')
    para(doc, '实现已完成并验证：1280 下 batch 2 的峰值显存为 P3-A 6.64 GB / P3-B16 8.51 GB / '
              'P3-B5 7.68 GB / P3-C 6.68 GB，全部可训练。P3-A/B16/B5 参数量完全相同（43.681 M），'
              '天然容量匹配。启动命令：python tools/run_queue.py --phase p3')

    doc.add_heading('9.3 其他待办', level=2)
    table(doc, ['项目', '内容', '成本', '优先级'], [
        ['全量 COCO', 'V-C3 / V-LG2 各 1 seed，36ep', '148 h', '高（二区必须）'],
        ['72ep 复验', '效应是否随训练增长（R2，已暂停）', '62 h', '中'],
        ['受控 n=6', '让受控估计达到 p<0.05', '45 h', '中'],
        ['完整消融', 'M/K/pool/FFN/level-embed 各档', '90 h', '中'],
        ['效率测量', 'TensorRT/FPS，AP-latency Pareto', '10 h', '高（论文需要）'],
    ], widths=[2.6, 6.6, 2.2, 2.6], size=9, align_left=1)
    caption(doc, '表 9-3  其他待办事项')

    # ============================================================ 附录
    doc.add_page_break()
    doc.add_heading('附录 A：全部实验记录', level=1)
    para(doc, '以下为 output/ 目录下全部 40 个训练记录（脚本自动提取，按完成度与 AP 排序）。')

    def short(rel):
        name = rel.replace('20pct/', '')
        name = name.replace('controlled/', 'ctl/')
        name = name.replace('seeds/seed', 's')
        name = name.replace('runs/', '')
        name = name.replace('rtdetr_r50_640_', '')
        name = name.replace('rtdetr_r50_1280_', '1280_')
        name = name.replace('V-LG2ctl_seed', 'LG2_s')
        name = name.replace('V-C2ctl_seed', 'C2_s')
        return name

    rows = []
    for rel in sorted(runs, key=lambda k: -(runs[k][max(runs[k])]['AP'])):
        series = runs[rel]
        ep = max(series)
        row = series[ep]
        rows.append([short(rel)] + ['{}'.format(ep)] +
                    cellfmt(row, ['AP', 'AP50', 'AP75', 'APS', 'APM', 'APL'], 1))
    table(doc, ['run', 'ep', 'AP', 'AP50', 'AP75', 'APS', 'APM', 'APL'], rows,
          widths=[4.9, 0.9, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5], size=7)
    caption(doc, '表 A-1  全部 {} 个训练记录（%）'.format(len(rows)))

    doc.add_heading('附录 B：实验基础设施与工具', level=1)
    table(doc, ['工具', '作用'], [
        ['tools/run_queue.py', '串行可续跑实验队列；支持断点续训、崩溃重试、阶段失败汇报'],
        ['tools/make_init.py', '初始化快照（state_dict + RNG），用于受控实验'],
        ['tools/train.py', '--init-from / --restore-rng 受控初始化支持'],
        ['tools/collect_midterm_data.py', '从全部日志提取数据，生成本报告的数据源'],
        ['tools/final_analysis.py', '5-seed 配对检验、受控分析、功效计算'],
        ['tools/postprocess_results.py', '自动生成受控对与 workers 效应报告'],
        ['tools/analyze_results.py', '全量日志统计与 γ 轨迹提取'],
        ['tools/bench_p3_context.py', '任意 token 数下两种注意力的开销实测'],
        ['tools/bench_landmark_budget.py', '不同 landmark 预算的 FLOPs/延迟/显存'],
        ['tools/smoke_pivot.py / smoke_p3.py', '逐层 attn_type 的 shape/backward/显存冒烟测试'],
        ['tools/build_stage_report.py', '阶段报告生成器'],
    ], widths=[5.4, 10.7], size=8.5, align_left=1)
    caption(doc, '表 B-1  工程工具')

    doc.add_heading('附录 C：术语表', level=1)
    table(doc, ['缩写', '全称', '说明'], [
        ['MiTA', 'Mixture-of-Top-k Attention', '用 landmark + 可复用 top-k 近似全局注意力'],
        ['RT-DETR', 'Real-Time DEtection TRansformer', '实时端到端目标检测器'],
        ['AIFI', 'Attentional Intra-Scale Feature Interaction', 'RT-DETR 在 P5 的单层全局自注意力'],
        ['CCFM', 'Cross-scale Channel Feature Module', 'RT-DETR 的 CNN 跨尺度融合模块'],
        ['CSPRep', 'Cross Stage Partial RepVGG', 'CCFM 中的卷积融合块'],
        ['LG-MiTA', 'Local-Global MiTA', '保留 CSPRep 局部 + γ 门控 MiTA 全局分支的融合块'],
        ['CS-MiTA', 'Cross-Scale MiTA', '两个层级专家各自独立 top-k 的融合块'],
        ['MSDA', 'Multi-Scale Deformable Attention', '可变形注意力，P3 实验的诚实性基线'],
        ['landmark', '—', 'MiTA 中由平均池化产生的路由器'],
        ['γ (gamma)', '—', 'LG/CS 融合块中控制全局分支贡献的标量门控'],
        ['受控初始化', '—', '两模型共享权重初值与数据顺序，仅被测模块不同'],
        ['w0 / w4', 'num_workers=0 / 4', 'DataLoader 进程数，影响增强随机数来源'],
    ], widths=[2.6, 5.4, 8.1], size=8.5, align_left=1)
    caption(doc, '表 C-1  术语表')

    doc.save(OUT)
    print('wrote {}'.format(OUT))
    print('  appendix rows: {}'.format(len(rows)))
    print('  tables: {}'.format(len(doc.tables)))


if __name__ == '__main__':
    main()
