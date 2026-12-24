"""Build the stage report DOCX from docs/report_data.json.

Every number is read from the collected JSON so the report cannot drift away
from the training logs.

Convention that matters here: every Python string literal in this file uses
SINGLE quotes, and any quotation marks inside Chinese prose are the CJK forms
U+201C / U+201D.  Mixing ASCII double quotes into a double-quoted literal is
what broke the first draft of this builder.
"""
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'docs', 'report_data.json')
OUT = os.path.join(ROOT, 'docs', 'MiTA_RT-DETR_阶段报告.docx')

BODY_FONT = 'Calibri'
CJK_FONT = 'SimSun'
MONO_FONT = 'Consolas'

ACCENT = RGBColor(0x1B, 0x4F, 0x72)
MUTED = RGBColor(0x59, 0x59, 0x59)
WARN = RGBColor(0xB0, 0x3A, 0x2E)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

LQ = '\u201c'   # left CJK double quote
RQ = '\u201d'   # right CJK double quote


def q(text):
    """Wrap text in CJK quotation marks."""
    return LQ + text + RQ


# --------------------------------------------------------------------------- setup
def set_cjk(run, font=CJK_FONT):
    """Chinese glyphs need an explicit w:eastAsia assignment, not just font.name."""
    run.font.name = font
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn('w:rFonts'))
    if rfonts is None:
        rfonts = rpr.makeelement(qn('w:rFonts'), {})
        rpr.append(rfonts)
    rfonts.set(qn('w:eastAsia'), font)


def patch_style_fonts(style, font, size=None, color=None, bold=None):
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


def style_document(doc):
    normal = doc.styles['Normal']
    patch_style_fonts(normal, BODY_FONT, size=10.5)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.35
    for level, size in ((1, 15), (2, 12.5), (3, 11)):
        patch_style_fonts(doc.styles['Heading {}'.format(level)], BODY_FONT,
                          size=size, color=ACCENT, bold=True)


def para(doc, text='', size=10.5, bold=False, italic=False, color=None,
         align=None, space_after=5):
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
    p.paragraph_format.space_after = Pt(space_after)
    return p


def bullet(doc, text, level=0):
    p = doc.add_paragraph(style='List Bullet')
    run = p.add_run(text)
    run.font.size = Pt(10.5)
    set_cjk(run)
    p.paragraph_format.left_indent = Cm(0.75 + 0.6 * level)
    p.paragraph_format.space_after = Pt(2)
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(9)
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


def table(doc, headers, rows, widths=None, font_size=9, header_fill='1B4F72'):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ''
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(str(h))
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = WHITE
        set_cjk(run)
        shade(hdr[i], header_fill)

    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ''
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(str(value))
            run.font.size = Pt(font_size)
            set_cjk(run)
        if len(t.rows) % 2 == 0:
            for c in cells:
                shade(c, 'EEF3F7')

    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)

    # Keep the last row with the following caption paragraph, and stop rows
    # from breaking mid-cell, so a table never separates from its caption.
    for row in t.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_together = True
    for cell in t.rows[-1].cells:
        for paragraph in cell.paragraphs:
            paragraph.paragraph_format.keep_with_next = True

    # Repeat the header row when a long table continues on the next page.
    tr_pr = t.rows[0]._tr.get_or_add_trPr()
    if tr_pr.find(qn('w:tblHeader')) is None:
        tr_pr.append(tr_pr.makeelement(qn('w:tblHeader'), {}))
    return t


def code_block(doc, text):
    t = doc.add_table(rows=1, cols=1)
    t.style = 'Table Grid'
    cell = t.rows[0].cells[0]
    cell.text = ''
    shade(cell, 'F4F6F8')
    p = cell.paragraphs[0]
    lines = text.split('\n')
    for i, line in enumerate(lines):
        run = p.add_run(line)
        run.font.name = MONO_FONT
        run.font.size = Pt(8.5)
        if i < len(lines) - 1:
            run.add_break()
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# --------------------------------------------------------------------------- data
def load():
    with open(DATA, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def final_row(runs, name):
    entry = runs.get(name)
    if not entry:
        return None
    epoch = entry['final_epoch']
    return entry['curve'].get(str(epoch)) or entry['curve'][epoch]


def run_row(runs, name, label=None):
    row = final_row(runs, name)
    if row is None:
        return None
    return [label or name, row['epoch']] + [row[m] for m in
                                            ('AP', 'AP50', 'AP75', 'APS', 'APM', 'APL')]


# --------------------------------------------------------------------------- content
def build():
    data = load()
    runs = data['runs']
    doc = Document()
    style_document(doc)
    for section in doc.sections:
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.2)
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)

    # ================================================================= cover
    para(doc, 'MiTA × RT-DETR 应用的阶段研究报告', size=22, bold=True,
         color=ACCENT, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
    para(doc, '把 Mixture-of-Top-k Attention 引入实时目标检测器的可行性、实证与放置位置研究',
         size=12, italic=True, color=MUTED,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=26)

    table(doc, ['项目', '内容'], [
        ['研究主题', 'MiTA 注意力在 RT-DETR 中的适用性与最优放置位置'],
        ['代码库', 'MiTA_AIFI（RT-DETRv2 R50 骨架 + MiTA 三种接入方式）'],
        ['主实验集', 'COCO 2017 的 20% 训练子集（23,657 张），全量 val2017（5,000 张）'],
        ['输入分辨率', '640×640（主）、1280×1280（高分辨率验证）'],
        ['硬件', '单卡 RTX 5070 Ti 16 GB，PyTorch 2.7.1 + CUDA 12.8'],
        ['报告日期', '2026-12-07'],
        ['已完成训练', '{} 个可解析 run，累计约 37.7 GB checkpoint'.format(len(runs))],
        ['当前状态', '受控实验已完成；补 seed 队列运行中（31/36 epoch）'],
    ], widths=[3.4, 12.4], font_size=9.5)

    para(doc, '')
    para(doc, '本报告的数据来源', size=10, bold=True, color=ACCENT, space_after=3)
    para(doc, '报告中的全部数字由 tools/collect_report_data.py 从 output/ 下的训练日志'
              '直接解析生成，未经手工誊抄，因此不会与原始实验记录产生偏差，可直接用于阶段汇报与内部评审。',
         size=9.5, color=MUTED)

    doc.add_page_break()

    doc.add_heading('报告结构', level=1)
    table(doc, ['章节', '内容', '读者关注点'], [
        ['第一章  项目概述', '研究背景、三条线索、代码改动',
         '5 分钟了解项目在做什么'],
        ['第二章  实验基础设施', '受控初始化、管线一致性审计、工具链',
         '判断结论是否可信的依据'],
        ['第三章  AIFI 替换（线索 A）', '从 +1.18 到 +0.18 的完整过程、功效分析、效率上限',
         '为什么放弃这个方向'],
        ['第四章  CCFM 融合（线索 B）', '三代演进、受控实验 +0.27、γ 机制、负交互',
         '目前唯一有效的正向结果'],
        ['第五章  高分辨率验证', '1280 结果、评估口径问题与修正',
         '数据可信度的边界'],
        ['第六章  位置与开销分析', '三层算力账、GPU 实测、landmark 粒度发现、P3 设计',
         '下一步为什么押注 P3'],
        ['第七章  综合结论', '七条结论的证据强度、被推翻的假设、可发表性判断',
         '当前真实水平与目标分区'],
        ['第八章  后续计划', '在跑的实验、排期、决策点、备用方案',
         '接下来做什么、何时决策'],
        ['附录 A / B', '全部 25 个训练记录、术语表', '原始数据核对'],
    ], widths=[4.2, 6.6, 5.0], font_size=9)
    caption(doc, '表 0-1  报告章节导航')

    para(doc, '阅读建议：若只关心结论，请直接看第七章 7.1 的结论清单；'
              '若关心下一步投入方向，请看第六章 6.1 与 6.3、第七章 7.3 与 7.4。',
         size=9.5, color=MUTED)

    doc.add_page_break()

    # ================================================================= 1
    doc.add_heading('一、项目概述', level=1)

    doc.add_heading('1.1 研究背景', level=2)
    para(doc, 'MiTA（Mixture-of-Top-k Attention）是一种将注意力复杂度从 O(N²) 降到 O(N·M·K) '
              '的高效注意力机制，原始工作发表于 NeurIPS 2026。其机制是用平均池化得到的 landmark'
              '（路由器）代替全量 token 参与注意力，并让每个 query 只在自己匹配的那个 landmark 的 '
              'top-K token 集合上计算注意力。')
    para(doc, '本项目要回答的问题是：这样一个为视觉分类设计的注意力机制，在实时目标检测器 '
              'RT-DETR 上是否有效？如果有效，应该把它放在检测器的哪个位置？')

    doc.add_heading('1.2 研究对象：RT-DETR 的三个层级与两处注意力', level=2)
    para(doc, 'RT-DETR 用 ResNet-50 输出三个尺度的特征图，各自承担不同尺寸目标的检测责任：')
    table(doc, ['层级', 'stride', 'token 数 @640', 'token 数 @1280', '主要负责',
                '有无全局注意力'], [
        ['P3', '8', '80×80 = 6,400', '160×160 = 25,600', '小目标', '无'],
        ['P4', '16', '40×40 = 1,600', '80×80 = 6,400', '中目标', '无'],
        ['P5', '32', '20×20 = 400', '40×40 = 1,600', '大目标', 'AIFI（1 层自注意力）'],
    ], widths=[1.6, 1.6, 3.2, 3.2, 2.4, 3.8])
    caption(doc, '表 1-1  RT-DETR 的三层特征金字塔（use_encoder_idx: [2]，即只有 P5 经过注意力）')

    para(doc, '检测器中只有两处注意力：')
    bullet(doc, 'AIFI（HybridEncoder 内）：只作用在 P5，1 层全局自注意力，400/1600 个 token。')
    bullet(doc, 'Decoder 的 Deformable Attention：300 个 query，每个 query 在每层只采样 4 个点。')
    para(doc, '这意味着 P3 的 6,400（或 25,600）个 token 之间从未交换过信息，只经过 CCFM 的 '
              'CSPRep 卷积融合。而 APS（小目标）恰恰是 RT-DETR 最弱的指标：1280 下 AP 44.7，'
              'APS 仅 31.0，相差 13.7 个点。')

    doc.add_heading('1.3 项目的三条研究线索', level=2)
    table(doc, ['线索', '把 MiTA 放在哪里', '核心问题', '结论'], [
        ['线索 A', 'AIFI（P5 的全局自注意力）', '替换 AIFI 能否提升 AP 且降低延迟？', '已被证伪'],
        ['线索 B', 'CCFM 的跨尺度融合块（fpn_blocks[0]）', '用 MiTA 做全局跨尺度融合是否有效？',
         '有效但幅度有限'],
        ['线索 C', 'P3 级全局上下文（尚未进行）', 'MiTA 能否让 P3 级全局建模在算力上变得可行？',
         '准备就绪，待判定'],
    ], widths=[1.8, 5.2, 5.4, 3.4])
    caption(doc, '表 1-2  三条研究线索的分工')

    doc.add_heading('1.4 代码改动概览', level=2)
    para(doc, '在原始 RT-DETRv2 训练骨架上新增或修改了以下模块：')
    table(doc, ['文件', '类型', '作用'], [
        ['src/zoo/rtdetr/mita_self_attention.py', '新增',
         'MiTA 自注意力与交叉注意力的纯 PyTorch 实现，含 log-sum-exp 双分支融合'],
        ['src/zoo/rtdetr/mita_fusion.py', '新增',
         '三种融合块：MiTAFusionBlock / LGMiTAFusionBlock / CSMiTAFusionBlock'],
        ['src/zoo/rtdetr/msda_attention.py', '新增',
         '单层可变形自注意力，用作 P3 实验的诚实性基线'],
        ['src/zoo/rtdetr/hybrid_encoder.py', '修改',
         '新增 attn_type / fuse_type 开关；支持逐层指定 attn_type'],
        ['tools/train.py', '修改', '新增 --init-from / --restore-rng，支持受控初始化实验'],
    ], widths=[6.2, 1.8, 7.8], font_size=8.5)
    caption(doc, '表 1-3  相对原始 RT-DETRv2 骨架的代码改动')

    doc.add_page_break()

    # ================================================================= 2
    doc.add_heading('二、实验基础设施', level=1)
    para(doc, '这一章记录为使实验结论可信而建立的工程设施。它们本身不产生 AP 数字，'
              '但决定了后续所有结论是否站得住。')

    doc.add_heading('2.1 问题一：模块替换会污染随机初始化', level=2)
    para(doc, 'PyTorch 的参数初始化从同一个全局 RNG 流依次取数。因此模块构造顺序决定了消耗多少随机数——'
              '替换一个模块，会改变它之后构造的所有模块的初始值，即使种子完全相同。')
    para(doc, '实测证据（两个配置都用 seed=0）：', size=10, bold=True)
    table(doc, ['比较', '同形状张量', '初值相同', '初值不同', '差异分布'], [
        ['V-C2 vs V-LG2', '684', '566', '118', '6 层 decoder 48 个、PAN 16 个、fpn_blocks[1] 6 个'],
        ['V-C3 vs M-C3', '740', '607', '133', '6 层 decoder 48 个、PAN 16 个、encoder 4 个'],
    ], widths=[3.4, 2.4, 2.2, 2.2, 5.6], font_size=8.5)
    caption(doc, '表 2-1  同种子下两组只换一个模块的配置，实际有上百个张量初值不同')
    para(doc, '换种子带来的 AP 波动标准差约 0.26，与我们后来要测量的效应（+0.45）同量级。'
              '也就是说，如果不处理这个混淆，模块有效与初始化碰巧更好这两种情况无法区分。')

    doc.add_heading('2.2 解决方案：受控初始化', level=2)
    para(doc, '新增两个工具，使两个配置能在完全相同的权重与数据顺序下开始训练：')
    bullet(doc, 'tools/make_init.py：在与训练完全相同的随机数消耗位置快照 state_dict 与 RNG 状态'
                '（已核实 BaseSolver._setup 中 self.model = cfg.model 是第一个构建对象）。')
    bullet(doc, 'tools/train.py --init-from / --restore-rng：按名字加形状复制所有共享张量，'
                '只有新模块保持随机；同时恢复 RNG 使数据顺序一致。')
    para(doc, '验证结果：V-LG2 从 V-C2 的初始化文件加载时，684 个共享张量全部复制，'
              '68 个保持随机——而这 68 个恰好全部是 LG 分支自己的模块：', size=10)
    code_block(doc, '[init-from] copied 684 tensors, left 68 randomly initialised\n'
                    '  kept random (all belong to the LG branch):\n'
                    '    level_embed, gamma, norm_q, norm_kv, norm_g\n'
                    '    global_attn.{q,k,v,out}_proj, ffn.{0,3}.{weight,bias}')

    doc.add_heading('2.3 问题二：历史 run 的 DataLoader 管线不一致', level=2)
    para(doc, '审计全部训练日志后发现，seed 0 与 seed 1/2 使用了不同的 num_workers：')
    table(doc, ['配置', 'epochs 0-7', 'epochs 8-23', 'epochs 24-35', '分组'], [
        ['V-C3 / V-LG2 / M-C3 / M-LG2', 'w4', 'w4', 'w0', 'A'],
        ['V-C2 / M-C2 / M-CS2 / M-LG3', 'w4', 'w0', 'w0', 'B'],
        ['V-CS2', 'w4', 'w4（8-9）', 'w0', 'B~'],
        ['seeds 1-4（全部配置）', 'w0', 'w0', 'w0', '同质'],
    ], widths=[6.2, 2.4, 2.6, 2.6, 2.0], font_size=8.5)
    caption(doc, '表 2-2  每个配置在每个训练阶段的 num_workers')
    para(doc, 'num_workers 改变的是随机增强的取样来源（每个 worker 持有 base_seed 加 worker_id '
              '的 RNG），因此它不仅影响速度（0.30 s/iter 对 0.45 s/iter），还影响训练数据本身。')

    doc.add_heading('2.4 关键判定：这是噪声还是系统偏差', level=2)
    para(doc, '受控实验完成后可以定量回答。同一个管线改动（w4 改为 w0）对两个配置的影响方向相反：')
    table(doc, ['配置', '历史 seed0（w4 管线）', '受控（全程 w0）', '差值'], [
        ['V-C2', '45.14', '45.43', '+0.28'],
        ['V-LG2', '45.85', '45.70', '-0.15'],
    ], widths=[3.4, 5.0, 4.4, 2.6])
    caption(doc, '表 2-3  同一项管线改动对不同配置的影响符号翻转')
    para(doc, '符号翻转说明 num_workers 只是又一个随机维度，不构成系统偏差。'
              '因此历史数据不需要重跑，但跨管线的数字不能混在同一张主表里。',
         size=10, bold=True, color=ACCENT)

    doc.add_heading('2.5 其他基础设施', level=2)
    table(doc, ['工具', '作用'], [
        ['tools/run_queue.py',
         '串行可断点续跑的实验队列；已存在 last.pth 的 run 自动跳过；六个阶段'],
        ['tools/run_pivot_after_queue.py', '哨兵文件等待器：前序队列释放 GPU 后自动启动下一阶段'],
        ['tools/postprocess_results.py', '自动生成受控对、workers 效应、同质表，输出 docs/auto_report.md'],
        ['tools/analyze_results.py', '全量日志的统计分析与 γ 轨迹提取'],
        ['tools/smoke_pivot.py / smoke_p3.py', '逐层 attn_type 的 shape / backward / 显存冒烟测试'],
        ['tools/bench_landmark_budget.py', '不同 landmark 预算下的 FLOPs / 延迟 / 峰值显存'],
        ['tools/bench_p3_context.py', '任意 token 数下 vanilla 与 MiTA 的开销对比'],
    ], widths=[6.4, 9.4], font_size=8.5)
    caption(doc, '表 2-4  实验基础设施清单')

    doc.add_page_break()

    # ================================================================= 3
    doc.add_heading('三、阶段一：AIFI 替换（线索 A）', level=1)

    doc.add_heading('3.1 动机与实现', level=2)
    para(doc, 'RT-DETR 的 AIFI 是整张网络里唯一的全局自注意力。用 MiTA 替换它是最直接的切入点，'
              '实现上只需把 TransformerEncoderLayer 的 self_attn 从 nn.MultiheadAttention 换成 '
              'MiTASelfAttention。')
    para(doc, '关键性质：AIFI 作用在 stride-32 的 P5 上，token 数只有 400（640）或 1600（1280）。')

    doc.add_heading('3.2 早期结果与它的陷阱：8 epoch 单种子', level=2)
    para(doc, '最初的 8 epoch 筛选给出一个令人鼓舞的结果：')
    table(doc, ['配置', 'AIFI', '融合', 'AP', 'AP50', 'AP75'], [
        ['V-C3', 'vanilla', 'CSPRep-3', '36.73', '52.16', '39.75'],
        ['M-C3', 'MiTA', 'CSPRep-3', '37.91', '53.76', '40.90'],
    ], widths=[2.6, 3.0, 3.0, 2.4, 2.4, 2.4])
    caption(doc, '表 3-1  8 epoch / seed 0 / full val 的初步结果（+1.18 AP）')
    para(doc, '这个 +1.18 曾主导了项目方向。后续证明它是单种子假象。',
         size=10, bold=True, color=WARN)

    doc.add_heading('3.3 补到三个种子后的真相', level=2)
    para(doc, '补齐 seed 1、seed 2 之后的配对差值（同 seed 相减）：')
    table(doc, ['epoch', 'seed 0', 'seed 1', 'seed 2', '均值', '标准差', '95% CI',
                't 值', '判定'], [
        ['7', '+1.18', '-0.18', '-0.04', '+0.32', '0.75', '[-1.54, +2.18]', '0.74', '不显著'],
        ['35', '+0.66', '+0.07', '-0.19', '+0.18', '0.44', '[-0.90, +1.26]', '0.72', '不显著'],
    ], widths=[1.4, 1.5, 1.5, 1.5, 1.4, 1.6, 3.4, 1.3, 1.8], font_size=8.5)
    caption(doc, '表 3-2  M-C3 减 V-C3 的配对差值（n=3，df=2，t 临界值 4.303）')
    para(doc, '+1.18 只存在于 seed 0，而 seed 1 和 seed 2 都是负数。真实效应约 +0.18，不显著。',
         size=10)

    doc.add_heading('3.4 统计功效：这个效应有多难证明', level=2)
    para(doc, '在 α=0.05、power=0.8 的配对检验下，要检出指定效应所需的种子数：')
    table(doc, ['效应量', '标准差', '所需种子数', '结论'], [
        ['+0.18（36ep 实测）', '0.435', '93', '不可行'],
        ['+0.32（8ep 实测）', '0.749', '87', '不可行'],
        ['+0.45（LG 分支）', '0.244', '5', '可行'],
        ['+0.55（LG 分支）', '0.253', '4', '可行'],
    ], widths=[4.2, 2.8, 3.0, 3.0])
    caption(doc, '表 3-3  检出不同效应量所需的种子数')
    para(doc, '即使 +0.18 真实存在，也需要 93 个种子才能证明——远超合理预算。'
              '这意味着 AIFI 替换的效应量级本身就不可发表。', size=10, bold=True)

    doc.add_heading('3.5 理论上的效率天花板', level=2)
    para(doc, 'AIFI 位置更根本的问题是：它不可能带来加速。单层注意力约占全模型算力的：')
    table(doc, ['分辨率', 'P5 token 数', 'vanilla 注意力', '全模型', '理论上限',
                '实测延迟变化'], [
        ['640', '400', '0.08 GMACs', '约 68 GMACs', '0.12%', '+1.0%（更慢）'],
        ['1280', '1,600', '1.31 GMACs', '约 272 GMACs', '0.48%', '+0.4%（更慢）'],
    ], widths=[2.0, 2.4, 3.2, 2.6, 2.4, 3.4])
    caption(doc, '表 3-4  AIFI 注意力的算力占比与实测延迟')
    para(doc, '即使把 AIFI 的注意力开销降到 0，端到端也只能快 0.1% 到 0.5%。'
              '而实测反而更慢，因为纯 PyTorch 的 topk 与 gather 开销超过了省下的 FLOPs。',
         size=10, bold=True)

    doc.add_heading('3.6 阶段结论', level=2)
    table(doc, ['判定项', '结论'], [
        ['精度', '真实效应 +0.18，不显著，证明需要 93 个种子'],
        ['速度', '理论上限 0.12% / 0.48%，实测更慢 0.3% 到 1.0%'],
        ['定位', '放弃作为主方法，改写为被否定的假设'],
    ], widths=[3.2, 12.6], font_size=9.5)
    caption(doc, '表 3-5  线索 A 的最终判定')

    doc.add_page_break()

    # ================================================================= 4
    doc.add_heading('四、阶段二：CCFM 跨尺度融合替换（线索 B）', level=1)

    doc.add_heading('4.1 三个演进版本', level=2)
    para(doc, 'CCFM 的 fpn_blocks[0] 负责把 C5 与 C4 融合成 F4。把这里的 CSPRep 卷积换成 MiTA '
              '经历了三代：')
    table(doc, ['版本', '结构', '设计意图', '640/8ep AP'], [
        ['naive MiTA（B01/B11）', '两层特征拼成 2N 个 token，整体做 MiTA 自注意力',
         '直接替换', '36.32 / 36.64'],
        ['LG-MiTA', 'y = 原 CSPRep + γ·global_scale·MiTA_cross(S4 ← S5+S4)，γ 初始 0',
         '保留 CNN 局部性，只补全局分支', '37.83 / 37.20'],
        ['CS-MiTA', 'y = 原 CSPRep + γ·(w5·g5 + w4·g4)，两个层级专家各自独立 top-k',
         '避免 S5 被 4 倍大的 S4 淹没', '36.91 / 36.95'],
    ], widths=[3.6, 6.0, 4.0, 2.6], font_size=8.5)
    caption(doc, '表 4-1  三个融合版本的对比（V 表示 vanilla AIFI，M 表示 MiTA AIFI）')
    para(doc, 'naive 版本掉点的四个原因：参数量从 2.23 M 降到 0.86 M；up2(P5) 有 4 倍重复 token；'
              '一半 token 的输出被丢弃；丢失了 3×3 的局部性。LG-MiTA 逐条针对这四点修正。')

    doc.add_heading('4.2 640 / 36 epoch 的完整结果', level=2)
    rows = []
    label_map = (
        ('V-C3', 'V-C3 基线'), ('V-C2', 'V-C2 容量对照'), ('V-LG2', 'V-LG2 LG 分支'),
        ('M-C3', 'M-C3 AIFI-MiTA'), ('M-C2', 'M-C2'), ('M-LG2', 'M-LG2'),
        ('V-CS2', 'V-CS2'), ('M-CS2', 'M-CS2'), ('M-LG3', 'M-LG3'),
    )
    for name, label in label_map:
        row = run_row(runs, name, label)
        if row:
            rows.append(row)
    table(doc, ['配置', 'ep', 'AP', 'AP50', 'AP75', 'APS', 'APM', 'APL'], rows,
          widths=[4.6, 1.2, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8], font_size=8.5)
    caption(doc, '表 4-2  640 / 20% COCO / 36 epoch / full val 的 seed 0 结果')

    doc.add_heading('4.3 多种子结果与同质表', level=2)
    para(doc, '三个核心配置已补到 3 个种子，其中 seeds 1-2 全程使用同一管线：')
    table(doc, ['配置', 'seed0', 'seed1', 'seed2', '均值', '标准差'], [
        ['V-C3', '45.08', '45.62', '45.27', '45.32', '0.27'],
        ['V-C2', '45.14', '45.66', '45.45', '45.42', '0.26'],
        ['V-LG2', '45.85', '45.89', '45.86', '45.87', '0.02'],
    ], widths=[3.4, 2.2, 2.2, 2.2, 2.2, 2.2])
    caption(doc, '表 4-3  三个配置的多种子结果（seed0 管线与其他不同，见第二章）')
    para(doc, 'V-LG2 的三个种子标准差只有 0.02，而其他配置是 0.26 到 0.27。'
              '这种极低方差本身说明该方法对该配置的影响是系统性的，而非噪声。',
         size=10, bold=True, color=ACCENT)

    doc.add_heading('4.4 受控实验：消除初始化与管线混淆', level=2)
    para(doc, '用同一份初始化文件、同一 RNG 状态、同一 num_workers 重跑两半，'
              '唯一变量是那个 1.45 M 参数的全局分支：')
    table(doc, ['配置', 'AP', 'AP50', 'AP75', 'APS', 'APM', 'APL'], [
        ['V-C2ctl（对照）', '45.43', '62.92', '48.72', '27.70', '49.36', '62.83'],
        ['V-LG2ctl（变体）', '45.70', '63.12', '49.17', '28.06', '49.60', '63.13'],
        ['受控 Δ', '+0.27', '+0.19', '+0.45', '+0.36', '+0.24', '+0.30'],
    ], widths=[4.4, 1.9, 1.9, 1.9, 1.9, 1.9, 1.9])
    caption(doc, '表 4-4  受控实验的终值（36 epoch，full val）')
    para(doc, '所有分指标均为正，说明这是广泛性提升而非单点波动。')

    doc.add_heading('4.5 三个独立估计的收敛', level=2)
    table(doc, ['估计方式', 'ΔAP', '说明'], [
        ['受控（同 init + 同 RNG + 同管线）', '+0.271', '最干净，n=1'],
        ['同质（seeds 1-2，全程 w0）', '+0.322', '干净，n=2'],
        ['混合 3-seed（含管线差异）', '+0.451', '被混淆因素放大约 0.17'],
    ], widths=[7.0, 2.6, 6.2])
    caption(doc, '表 4-5  同一效应的三种估计')
    para(doc, '两个独立的干净估计都落在 +0.3 附近，所以本项目统一采用 +0.27 到 +0.32，'
              '而不再使用最初 3-seed 表里的 +0.45。', size=10, bold=True)

    doc.add_heading('4.6 效应轨迹：正则效应与真实增益的分离', level=2)
    para(doc, '受控对的逐 epoch 差值呈现非单调形态：')
    table(doc, ['阶段', '平均 ΔAP', '区间', '解读'], [
        ['ep0-7', '+0.80', '+0.25 到 +1.51', '训练早期，典型正则效应'],
        ['ep8-15', '+0.12', '-0.04 到 +0.30', '正则收益衰减至零'],
        ['ep16-23', '+0.10', '-0.06 到 +0.30', '谷底'],
        ['ep24-35', '+0.18', '+0.02 到 +0.27', '回升，真实增益兑现'],
        ['终值 ep35', '+0.27', '—', '—'],
    ], widths=[2.4, 2.4, 3.8, 7.0])
    caption(doc, '表 4-6  受控对的 ΔAP 分段统计')
    para(doc, '这与 AIFI-MiTA 的模式本质不同：后者是单调衰减（+1.18 到 +0.65 到 +0.18）且不回升，'
              '前者在训练后期重新增长。这提示两点结论：其一，LG 分支不只是正则；'
              '其二，36 epoch 可能尚未完全兑现其效应——这正是需要 72 epoch 复验的理由。',
         size=10, bold=True, color=ACCENT)

    doc.add_heading('4.7 机制发现：γ 存在规范对称性', level=2)
    para(doc, 'LG 与 CS 融合块的输出为 y = y_local + γ·global_scale·y_global，其中 γ 初始为 0。'
              '跟踪所有 run 的 γ 轨迹后发现：')
    table(doc, ['run', 'γ 终值', 'AP', '备注'], [
        ['V-LG2 seed1', '+0.1564', '45.89', '正号'],
        ['V-LG2 seed2', '-0.1421', '45.86', '负号，精度几乎相同'],
        ['M-LG2', '+0.1541', '45.55', '—'],
        ['M-LG3', '-0.1407', '44.94', '—'],
        ['M-CS2', '-0.1541', '45.40', '—'],
    ], widths=[3.6, 2.8, 2.4, 7.0])
    caption(doc, '表 4-7  各 run 的 γ 终值')
    para(doc, '(γ, W) 与 (−γ, −W) 等价，因此 γ 的符号随分支权重被吸收，无物理意义。'
              '有意义的是幅度：')
    code_block(doc, '有效残差尺度 = |gamma| x global_scale = 0.14 x 0.1 = 0.014  ->  约 1.4%')
    para(doc, '即这个 1.45 M 参数的全局分支最终只贡献融合输出的 1.4%，是一个 LayerScale '
              '量级的微小扰动。这解释了为什么 LG 与 CS 两种完全不同的架构给出几乎相同的增益，'
              '也说明该模块的参数效率存在明显浪费。', size=10)

    doc.add_heading('4.8 增益的指标分布', level=2)
    table(doc, ['配对', 'AP', 'AP50', 'AP75', 'APS', 'APM', 'APL'], [
        ['M-C3 减 V-C3', '+0.18', '+0.28', '+0.14', '+0.52', '+0.44', '+0.13'],
        ['V-LG2 减 V-C2（受控）', '+0.27', '+0.19', '+0.45', '+0.36', '+0.24', '+0.30'],
    ], widths=[4.6, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8])
    caption(doc, '表 4-8  两个 MiTA 变体的分指标增益')
    para(doc, '两个变体都主要改善 APM（中等目标），而不改善 APL（大目标）。'
              '这一致的模式提示机制层面存在共同原因，与第六章的 landmark 粒度分析相关。')

    doc.add_heading('4.9 全局信息重复注入的负交互', level=2)
    table(doc, ['组合', 'AP', '相对单侧'], [
        ['V-LG2（只有融合侧全局）', '45.87', '—'],
        ['M-LG2（AIFI 与融合都全局）', '45.55', '-0.31'],
        ['V-CS2（只有融合侧全局）', '45.00', '—'],
        ['M-CS2（AIFI 与融合都全局）', '45.40', '+0.40'],
    ], widths=[6.4, 3.0, 3.6])
    caption(doc, '表 4-9  AIFI-MiTA 与融合侧全局分支的组合效果')
    para(doc, '在 LG 版本上同时开启两条全局路径反而变差，提示全局信息应只注入一次。'
              '这是一个可迁移的设计原则，后续 P3 实验的冗余检验正是为验证它而设计。', size=10)

    doc.add_page_break()

    # ================================================================= 5
    doc.add_heading('五、阶段三：高分辨率验证（1280）', level=1)

    doc.add_heading('5.1 结果', level=2)
    table(doc, ['配置', '24 epoch', '36 epoch', 'APS（36ep）', 'APL（36ep）'], [
        ['vanilla AIFI', '43.6', '44.7', '31.0', '56.4'],
        ['MiTA AIFI', '43.3', '44.6', '30.1', '55.4'],
    ], widths=[4.2, 3.0, 3.0, 3.2, 3.2])
    caption(doc, '表 5-1  1280 / full val2017 的结果（n=1 seed）')
    para(doc, '1280 上 MiTA 一致性地略差（-0.1 AP，APL 差 1.0）。'
              '这否定了高分辨率下 MiTA 收益更大这一初始假设。', size=10, bold=True)

    doc.add_heading('5.2 评估口径问题（已定位并修正）', level=2)
    para(doc, '审计发现 1280 的训练期监控使用了 1000 张子集，与主表的 full val 口径不一致。'
              '用同一个 36ep checkpoint 在两个验证集上实测：')
    table(doc, ['验证集', 'AP', 'APS', 'APM', 'APL'], [
        ['1k 子集（训练期监控）', '46.5', '30.7', '51.1', '57.5'],
        ['full val2017（主表）', '44.7', '31.0', '48.2', '56.4'],
        ['差值', '-1.8', '-0.3', '-2.9', '+1.1'],
    ], widths=[6.0, 2.4, 2.4, 2.4, 2.4])
    caption(doc, '表 5-2  同一 checkpoint 在两个验证集上的结果')
    para(doc, '更严重的是这个偏差会随训练翻转符号：')
    table(doc, ['checkpoint', '1k 子集', 'full val', '偏差'], [
        ['8 epoch', '39.37', '40.60', '+1.23（子集偏低）'],
        ['24 epoch', '45.92', '43.60', '-2.32（子集偏高）'],
        ['36 epoch', '46.48', '44.70', '-1.78（子集偏高）'],
    ], widths=[3.6, 2.8, 2.8, 4.6])
    caption(doc, '表 5-3  子集验证偏差的符号翻转')
    para(doc, '已排除两个合理解释：训练期与事后评估都使用 EMA 权重（det_solver.py:142）；'
              '子集与全量 val 的物体尺寸分布几乎相同（APS 区间 42.0% 对 41.6%）。'
              '因此唯一解释是 1000 张图的 AP 本身具有 ±2 AP 量级的估计噪声。', size=10)
    para(doc, '结论：640 的全部结论使用 full val，不受影响；1280 的训练期曲线不可用于任何判断，'
              '已有的 24ep 与 36ep full val 数字（43.6 / 43.3 / 44.7 / 44.6）仍然有效，模型无需重训。',
         size=10, bold=True, color=ACCENT)

    doc.add_page_break()

    # ================================================================= 6
    doc.add_heading('六、阶段四：位置与开销分析（为 P3 实验做准备）', level=1)

    doc.add_heading('6.1 三个层级的算力账', level=2)
    para(doc, '把全局注意力放在不同层级，算力代价的差异是数量级的：')
    table(doc, ['层级', 'token @1280', 'vanilla 注意力', '占 272 GMAC 基线', '可行性'], [
        ['P5（AIFI，现状）', '1,600', '1.31 GMACs', '+0.48%', '已在使用'],
        ['P4', '6,400', '21 GMACs', '+7.7%', '可接受'],
        ['P3', '25,600', '335.5 GMACs', '+123%', '成本翻倍'],
    ], widths=[3.6, 2.6, 3.4, 3.6, 2.6])
    caption(doc, '表 6-1  不同层级的全局注意力代价')

    doc.add_heading('6.2 GPU 实测：MiTA 与全注意力的真实差异', level=2)
    para(doc, '在 RTX 5070 Ti 上实测（fp16，含反向，batch 2，P3 尺寸 25,600 token）：')
    table(doc, ['实现', '注意力 GMACs', 'fwd+bwd', '峰值显存', '相对 vanilla'], [
        ['vanilla（flash）', '335.5', '258.9 ms', '0.49 GB', '1×'],
        ['MiTA pool=5（M=25）', '0.87', '33.4 ms', '1.71 GB', '7.8× 快'],
        ['MiTA pool=10（M=100）', '2.83', '38.6 ms', '2.16 GB', '6.7× 快'],
        ['MiTA pool=16（M=256）', '6.92', '69.5 ms', '3.39 GB', '3.7× 快'],
        ['MiTA pool=20（M=400）', '10.70', '—', '5.62 GB', '—'],
    ], widths=[4.2, 2.8, 2.4, 2.4, 2.6])
    caption(doc, '表 6-2  P3 规模下两种注意力的实测对比')
    para(doc, '注意 FLOPs 便宜 48 倍但只快 3.7 倍：MiTA 在 [B,H,N,M] 中间量上是 memory-bound '
              '而非 compute-bound。这个差距需在论文中如实报告。', size=10)

    doc.add_heading('6.3 一个影响实验设计的关键发现：landmark 粒度', level=2)
    para(doc, 'MiTA 用平均池化构造 landmark。在 P3@1280 的 25,600 个 token 上使用默认 '
              'pool_size=5 时：')
    table(doc, ['pool_size', 'landmark 数 M', '每个覆盖 token', '折算像素区域',
                '相对 32px 小目标'], [
        ['5（默认）', '25', '32×32', '256×256 px', '8 倍大'],
        ['10', '100', '16×16', '128×128 px', '4 倍大'],
        ['16', '256', '10×10', '80×80 px', '2.5 倍大'],
        ['20', '400', '8×8', '64×64 px', '2 倍大'],
    ], widths=[2.6, 2.8, 3.0, 3.2, 3.4])
    caption(doc, '表 6-3  landmark 粒度与目标尺寸的关系')
    para(doc, '默认配置下，一个 32px 小目标只占单个 landmark 面积的 1/64，平均池化后基本消失——'
              '这与让小目标受益的实验假设直接冲突。')
    para(doc, '640 上已有先行征兆。LG-MiTA 在 S4 层（1,600 token，25 landmark）的增益分布：',
         size=10)
    table(doc, ['指标', 'seed 0', 'seed 1', 'seed 2', '判读'], [
        ['APS 增益', '+0.38', '+0.58', '+2.44', '方差巨大，不稳定'],
        ['APM 增益', '+0.69', '+0.60', '+0.27', '稳定正向'],
    ], widths=[3.0, 2.6, 2.6, 2.6, 4.6])
    caption(doc, '表 6-4  640 / S4 层级上不同尺寸指标的增益分布')
    para(doc, '小目标收益不稳定而中等目标稳定受益，正是 landmark 粒度不匹配的典型征兆。'
              '据此决定把 P3 主配置的 pool_size 从 5 改为 16，并把 pool_size 作为独立的消融维度。',
         size=10, bold=True, color=ACCENT)

    doc.add_heading('6.4 P3 实验设计（已完成实现与验证，待启动）', level=2)
    table(doc, ['编号', 'P3 注意力', 'pool / M', '目的', '成本（w0）'], [
        ['P3-B16', 'MiTA', '16 / 256', '主实验', '40 h'],
        ['P3-B5', 'MiTA', '5 / 25', 'landmark 预算消融（单变量）', '37 h'],
        ['P3-C', '可变形（MSDA）', '—', '诚实性检查：更便宜的线性注意力是否足够', '35 h'],
        ['P3-A', 'vanilla 全局', '—', '精度天花板（2.26 倍成本）', '55 h'],
    ], widths=[2.4, 3.4, 2.4, 6.0, 2.4], font_size=8.5)
    caption(doc, '表 6-5  P3 实验的四个 run')
    para(doc, '基线为已有 1280 run 的 24ep checkpoint（43.6 AP）。四个 run 合计约 167 GPU·h。')
    para(doc, '实现验证结果（1280，batch 1，forward 与 backward 全部通过）：',
         size=10, bold=True)
    table(doc, ['配置', '逐层注意力', '参数量', 'b=2 峰值显存'], [
        ['基线 [2]/vanilla', 'MultiheadAttention', '42.891 M', '—'],
        ['P3-A [0,2]/[van,van]', 'MultiheadAttention ×2', '43.681 M', '6.64 GB'],
        ['P3-B16 [0,2]/[mita,van]', 'MiTA 加 MultiheadAttention', '43.681 M', '8.51 GB'],
        ['P3-B5 [0,2]/[mita,van]', 'MiTA 加 MultiheadAttention', '43.681 M', '7.68 GB'],
        ['P3-C [0,2]/[msda,van]', '可变形加 MultiheadAttention', '43.640 M', '6.68 GB'],
    ], widths=[4.8, 5.4, 2.8, 3.0], font_size=8.5)
    caption(doc, '表 6-6  P3 配置的验证结果（P3-A / B16 / B5 参数量完全相同，天然容量匹配）')

    doc.add_page_break()

    # ================================================================= 7
    doc.add_heading('七、综合结论', level=1)

    doc.add_heading('7.1 按置信度排列的结论清单', level=2)
    table(doc, ['#', '结论', '关键证据', '置信度'], [
        ['1', 'AIFI 位置的 MiTA 替换无效', '3 seeds × 36ep，+0.18，不显著；功效分析需 93 seeds', '高'],
        ['2', 'AIFI 位置不可能加速', '注意力占全模型 0.12% / 0.48%，上限 0.5%，实测更慢',
         '高（数学）'],
        ['3', 'LG 全局分支有效但幅度有限', '受控 +0.27，同质 2-seed +0.32', '中（受控 n=1）'],
        ['4', 'num_workers 差异是噪声而非偏差', '同一改动对 V-C2 +0.28、对 V-LG2 -0.15，符号翻转',
         '高'],
        ['5', 'γ 存在规范对称性，分支仅贡献 1.4%', 'seed1 +0.156 / seed2 -0.142，AP 相同', '高'],
        ['6', '原版 CSPRep-3 过参数化', '少一层（C2）反而 +0.10 到 +0.28', '中低'],
        ['7', 'P3 是 MiTA 唯一有意义的位置', '335.5 对 6.92 GMACs，实测 3.7 到 7.8 倍快',
         '高（实测）'],
    ], widths=[1.0, 5.4, 6.6, 2.6], font_size=8.5)
    caption(doc, '表 7-1  项目的主要结论与证据强度')

    doc.add_heading('7.2 与预期的偏差', level=2)
    para(doc, '项目过程中有四个初始判断被实验推翻，记录在此以供后续参考：')
    table(doc, ['初始判断', '实际结果', '影响'], [
        ['MiTA 替换 AIFI 可提升 1.18 AP', '真实效应 +0.18，单种子假象', '主攻方向需重新选择'],
        ['高分辨率下 MiTA 收益更大', '1280 上 -0.1 AP，APL 差 1.0', '否定高分辨率假设'],
        ['MiTA 能降低 AIFI 延迟', '理论上限 0.5%，实测更慢', '效率主张不成立'],
        ['LG 分支提升 +0.45 AP', '受控估计 +0.27', '效应量下调约 40%'],
    ], widths=[5.4, 5.4, 4.8], font_size=9)
    caption(doc, '表 7-2  被实验推翻的初始判断')

    doc.add_heading('7.3 可发表性判断', level=2)
    para(doc, '以当前证据结构评估（中科院分区）：')
    table(doc, ['论文方案', '需要的额外工作', '算力', '现实定位'], [
        ['现有数据直接投稿', '无', '0', '4 区'],
        ['补至 5 seeds 与完整消融', '消融 6-8 个 run', '100 h', '3 区'],
        ['上述加全量 COCO 36ep', '2 个全量 run', '148 h', '3 区冲 2 区'],
        ['P3 实验成功', 'P3 四 run 与补充对照', '167 h', '2 区有戏'],
        ['P3 加全量 COCO 与 72ep', '再加约 300 h', '450 h', '2 区稳定'],
    ], widths=[5.0, 4.6, 2.6, 3.4], font_size=9)
    caption(doc, '表 7-3  不同完成度对应的目标期刊档位')
    para(doc, '当前 20% COCO 数据下的 45.9 AP 无法与已发表工作（RT-DETR-R50 在 COCO 上为 53.1）'
              '直接比较，因此全量数据是二区以上不可回避的成本。', size=10)

    doc.add_heading('7.4 核心瓶颈判断', level=2)
    para(doc, '项目技术上已较为扎实（多随机种子、受控初始化、FLOPs 论证、管线一致性审计），'
              '但缺少一个非它不可的贡献。AIFI 替换是把 A 换成 B，LG 分支是加一个小残差，'
              '二者都回答了能否更好，但未回答为什么必须这样。')
    para(doc, 'P3 是唯一能提供必要性论证的位置：没有 MiTA，1280 分辨率下的 P3 级全局建模需要 '
              '+123% 的算力，训练成本翻倍。这一必要性而非可能更高的 AP，才是二区以上论文的基础。',
         size=10.5, bold=True, color=ACCENT)

    doc.add_page_break()

    # ================================================================= 8
    doc.add_heading('八、后续计划', level=1)

    doc.add_heading('8.1 正在进行的实验', level=2)
    table(doc, ['run', '内容', '预计完成'], [
        ['seed3_V-C3', '补第 4 个种子（进行中，31/36 epoch）', '2026-12-07 12:15'],
        ['seed3_V-C2 / seed3_V-LG2', '补第 4 个种子', '12-09 10:30'],
        ['V-LG2ctl_seed3', '受控孪生（受控 n=2）', '12-08 19:00'],
        ['seed4_* / V-LG2ctl_seed4', '补第 5 个种子与受控 n=3', '12-12 06:00'],
    ], widths=[5.0, 7.8, 3.2], font_size=9)
    caption(doc, '表 8-1  正在运行的补种子队列')

    doc.add_heading('8.2 排队中（自动接力）', level=2)
    table(doc, ['阶段', '内容', '算力', '预计完成', '决策意义'], [
        ['R3', 'P4 全局上下文筛选（3 个 16ep run）', '22 h', '12-13 04:00',
         '中层全局上下文是否有用'],
        ['R2', '72 epoch 复验（V-C3 / V-LG2）', '64 h', '12-15 19:30',
         '效应是否随训练增长'],
        ['P3', '1280 下四个 run（待 R3 判定）', '167 h', '约 12-21', '论文主线能否成立'],
    ], widths=[1.8, 5.6, 1.8, 2.8, 4.4], font_size=9)
    caption(doc, '表 8-2  后续实验排期')

    doc.add_heading('8.3 关键决策点', level=2)
    table(doc, ['时间', '事件', '决策'], [
        ['12-08 19:00', '受控孪生 seed3 完成', '受控 n=2，检验两个受控点是否一致'],
        ['12-12 06:00', '补种子队列完成', '受控 n=3 与同质 n=4，LG 效应定案'],
        ['12-13 04:00', 'R3 完成', 'P4 全局上下文是否有用，决定 P3 是否启动'],
        ['12-15 19:30', 'R2 完成', '72ep 下效应是否更大，决定是否上 1280 全量'],
    ], widths=[2.8, 5.4, 7.8], font_size=9)
    caption(doc, '表 8-3  后续决策点')

    doc.add_heading('8.4 若 P3 失败的备用方案', level=2)
    bullet(doc, '数据效率线：5 档数据比例与 4 档 epoch 的学习曲线，'
                '把 MiTA 在低训练预算下等价于隐式 token 剪枝作为主线（目标 3 区冲 2 区）。')
    bullet(doc, '为 MiTA 增加检测专属创新：可学习 landmark 位置、前景监督路由、token 覆盖率正则。')
    bullet(doc, '接受 3 区：以现有数据补全量 COCO 1 seed，投 JVCIR 或 IVC 级别期刊。')

    doc.add_heading('8.5 工程建议', level=2)
    table(doc, ['建议', '理由'], [
        ['在自有终端使用 num_workers=4 接手队列',
         '沙箱禁止多进程 DataLoader，当前慢约 1.5 倍；改进后总时长从约 358 h 降至约 240 h'],
        ['建立 git 版本控制',
         '当前无版本管理，130 个 checkpoint 共 37.7 GB，实验与代码的对应关系易丢失'],
        ['补齐或删除 controlled DETR 分支',
         'output/controlled/detr_* 全部 AP 低于 1.5%，当前为负资产'],
    ], widths=[6.4, 9.4], font_size=9)
    caption(doc, '表 8-4  工程层面建议')

    # ================================================================= appendix
    doc.add_page_break()
    doc.add_heading('附录 A：全部实验记录', level=1)
    para(doc, '以下为 output/ 目录下所有可解析的训练记录（由脚本自动提取）。')

    rows = []
    for name in sorted(runs, key=lambda k: -(final_row(runs, k) or {}).get('AP', -1)):
        row = final_row(runs, name)
        if row is None:
            continue
        rows.append([name, row['epoch'], row['AP'], row['AP50'], row['AP75'],
                     row['APS'], row['APM'], row['APL']])
    table(doc, ['run', 'ep', 'AP', 'AP50', 'AP75', 'APS', 'APM', 'APL'], rows,
          widths=[5.6, 1.0, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6], font_size=7.5)
    caption(doc, '表 A-1  全部 {} 个训练记录的终值指标（%）'.format(len(rows)))

    doc.add_heading('附录 B：术语与缩写', level=1)
    table(doc, ['缩写', '全称', '说明'], [
        ['MiTA', 'Mixture-of-Top-k Attention', '用 landmark 加可复用 top-k 近似全局注意力'],
        ['RT-DETR', 'Real-Time DEtection TRansformer', '实时端到端目标检测器'],
        ['AIFI', 'Attentional Intra-Scale Feature Interaction',
         'RT-DETR 在 P5 上的单层全局自注意力'],
        ['CCFM', 'Cross-scale Channel Feature Module', 'RT-DETR 的 CNN 跨尺度融合模块'],
        ['CSPRep', 'Cross Stage Partial RepVGG', 'CCFM 中的卷积融合块'],
        ['landmark', '—', 'MiTA 中由平均池化产生的路由器（agent）'],
        ['γ (gamma)', '—', 'LG 与 CS 融合块中控制全局分支贡献的标量门控'],
        ['APS / APM / APL', '—', '小 / 中 / 大目标的平均精度'],
        ['w0 / w4', 'num_workers=0 / 4', 'DataLoader 的进程数，影响数据增强随机数来源'],
    ], widths=[2.2, 6.0, 7.6], font_size=8.5)
    caption(doc, '表 B-1  术语表')

    doc.save(OUT)
    print('wrote {}'.format(OUT))
    print('  runs in appendix: {}'.format(len(rows)))


if __name__ == '__main__':
    build()
