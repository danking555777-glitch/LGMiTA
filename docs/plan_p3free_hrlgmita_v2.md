# P3-Free HR-LGMiTA 小目标检测实验计划报告（v2）

> 日期：2026-12-17
> 状态：当前 Phase 1 正在运行；本报告整合 P3-free 三个模型、P3\* 注意力重建、landmark 粒度优化和旧 LG-MiTA 扩展。
> 关联文档：
> - [P3-Free HR-LGMiTA 实验计划（v1）](plan_p3free_hrlgmita.md)
> - [三个新模型的结构与对比](p3free_three_models.md)
> - [双会话协调说明](COORDINATION.md)
> - 代码：[p3free.py](../src/zoo/rtdetr/p3free.py)、[mita_fusion.py](../src/zoo/rtdetr/mita_fusion.py)、[mita_self_attention.py](../src/zoo/rtdetr/mita_self_attention.py)

---

## 0. 执行摘要

### 0.1 当前主线

当前正在执行的是 **P3-free 2-level 模型链**：

```text
V-C3（原版 P3/P4/P5）
   │  删 P3
   ▼
B0（P4/P5，无细节支路）
   │  加 C2 细节 + P4 局部融合
   ▼
B1（C2→D4，P4 局部 CSPRep-2）
   │  加 MiTA 跨尺度检索
   ▼
A（P3F-A：C2→D4 + P4 DetailFusion + MiTA）
```

当前 Phase 1 正在跑 B0 → B1 → A 的 16ep pilot；Phase 0 的模型实现、smoke test、profile 已完成。旧线 `V-LG2_gs10` 已补完（45.95），旧队列不再继续。

### 0.2 新增研究分支

本报告新增两条分支：

1. **P3\* 重建分支（P3S-A）**：
   去掉原 C3/P3，用 C2 细节支路生成 D3，再通过 MiTA 生成 stride-8 的 P3\*，作为 decoder 的第三个 memory，重新获得 stride-8 的细粒度定位能力。
2. **landmark 粒度优化分支**：
   当前 MiTA 的 `pool_size=5` 意味着每个 landmark 覆盖 128×128 px（640 输入），对小目标过粗。计划引入 per-level pool size、top-k 增大和局部窗口分支。

### 0.3 目标与主张

**主目标（小目标版）**：

> 在相同 backbone（R50）、相同输入、相同训练配方下，最终模型相对 RT-DETRv2-R50 的 **AP_S 提升 ≥0.5 且统计上可信**，同时 AP 不明显下降，效率不差或更优。

**辅助目标**：

- 如果 AP_S 不能显著提升，则退而求其次，形成“AP_S 非劣、效率显著更优”的 P3-free 检测器故事；
- 如果 P3S-A 能显著提升 AP_S，则主故事转为“用 MiTA 从 C2 重建 P3\* 的小目标检测结构”；
- 如果 A 与 P3S-A 都失败，则保留原 P3，并把结果写成 P3 删除/注意力替代的负结果分析，而不是强行宣称击败原版。

### 0.4 最重要的三个执行建议

1. **不要中断当前 B0/B1/A 的 Phase 1**；P3\* 和 LG 扩展等新代码在独立分支实现，之后按门控启动。
2. **统计上不要把 n=3 当作能证明 AP_S +0.5 的样本量**：
   现有 V-C3 5-seed AP_S ≈ 27.30 ± 0.37（总体 std；样本 std ≈0.41），n=3 对 +0.5 的功效不足。Phase 3 先 n=3 只是 interim，若要宣称显著，应按实际配对 sd 扩到 n≈5–8。
3. **启动 P3\* 或 LG 扩展前，先更新自动 Gate 2 到小目标标准**。当前 [run_p3free_pipeline.py](../tools/run_p3free_pipeline.py) 的 Gate 2 是 `APS ≥ V-C3 APS −1.0`，与本报告建议的 `AP_S ≥ V-C3 AP_S −0.3` 不一致。

---

## 1. 研究问题与假设

### 1.1 研究问题

| 编号 | 问题 | 比较 |
|---|---|---|
| Q1 | 删除 P3 的代价是多少？ | V-C3 vs B0 |
| Q2 | C2 细节支路的局部融合能否补回细节？ | B0 vs B1 |
| Q3 | P4 上的 MiTA 跨尺度检索是否有额外收益？ | B1 vs A |
| Q4 | 能不能用 C2 注意力重建 P3\*，以更低成本恢复 stride-8 memory？ | A vs P3S-A vs V-C3 |
| Q5 | landmark 粒度、top-k、局部窗口如何影响极小目标？ | P3S-A 的 p/K/window 消融 |
| Q6 | 旧 LG-MiTA 的 P5→P4 分支是否仍有价值？ | A vs A+LG / B1+LG / 容量对照 |
| Q7 | 高分辨率下 P3-free 和 P3\* 的收益是否更大？ | 640 vs 1280 |

### 1.2 假设

- **H1（P3 删除代价）**：删 P3 会显著降低 decoder memory 和计算量，但可能降低 APS。
- **H2（局部细节）**：C2→D4 的局部融合能补回一部分 P3 的细节。
- **H3（P4 MiTA）**：P4 从 D4/P4 检索细节比只有局部融合更有效。
- **H4（P3\* 重建）**：用 D3 作为 query、D3+P4 作为 KV 的 P3\* 可以在较低 encoder 成本下恢复 stride-8 的细粒度 memory，使 APS 不低于、甚至高于原 P3。
- **H5（粒度）**：降低 landmark 物理覆盖、增加 top-k、加局部窗口可以改善极小目标；但收益随成本递增，存在最优点。
- **H6（LG 扩展）**：旧 LG-MiTA 的 P5→P4 分支在 P3-free/P3\* 结构下可能提供额外全局上下文，也可能与 P4 的 MiTA 冗余。

### 1.3 论文定位的优先级

1. **首选**：P3S-A（或 A）的 AP_S 达到目标且效率仍优于原版 → 小目标 + 效率双主张。
2. **次选**：AP_S 非劣、效率显著更优 → 高效 P3-free/P3\* 检测器。
3. **保底**：AP_S 无提升或下降 → 负结果/结构分析，保留原 P3，不硬造方法。

---

## 2. 现有基础与成本分解

### 2.1 原版 P3 的成本由三部分组成

```text
Backbone C3 计算
   + encoder 的 C3 1×1 投影与 P3 CCFM 融合
   + decoder 的 stride-8 memory 投影/访存
```

删 P3 直接省掉后两部分的一部分，但：

- **C3 仍在 PResNet 内部计算**，因为 C4/C5 依赖它；删 P3 不等于白拿掉 C3 的全部算力；
- 若用 P3\* 恢复 stride-8 decoder memory，decoder 的 token 数会回到 3-level 水平；
- 所以 P3\* 不是“没有 P3 成本”，而是“用便宜的注意力重建替代贵的 C3/P3 CCFM”。

### 2.2 Phase 0 数据

| run | params | Conv/Linear GMACs @640 | 640 b8 latency | 1280 b1 latency |
|---|---:|---:|---:|---:|
| V-C3 | 42.891M | 67.95 | 105.60 ms | 51.97 ms |
| P3F-B0 | 37.425M | 43.87 | 75.43 ms | 42.40 ms |
| P3F-B1 | 39.003M | 47.18 | 81.57 ms | 46.32 ms |
| P3F-A | 39.810M | 48.67 | 87.44 ms | 46.98 ms |

> 这些是 Phase 0 的单次测量；GMACs 只统计 Conv2d/Linear，不含注意力 matmul；最终效率结论需要 GPU 空闲环境下的重复测量。

结论：

- 仅删 P3 就有明显效率和参数优势；
- C2 细节 + MiTA 的代价小于 P3 删除收益；
- 但 **A 的 2-level decoder 减少了 6400 个 stride-8 token**。如果加 P3\*，A 的效率优势会缩水；P3S-A 是否仍优于 V-C3 需要实测。

### 2.3 当前状态（截至 2026-12-17 12:23）

- Phase 0：完成；
- Phase 1：B0 从 checkpoint 续跑，处于 epoch 6/16 左右；
- B0/B1/A 的 16ep pilot 通过 waiter 自动执行，pilot 后会进入 `run_p3free_pipeline.py`；
- `V-C3_anneal36` 基线已安排进 confirm；旧线 `V-LG2_gs10` 补完，旧线不再跑 solidify/anneal；
- 新分支（P3\*、landmark、LG 扩展）尚未实现/启动。

---

## 3. 模型结构

### 3.1 模型族

| 代号 | P3 来源 | decoder levels | 细节支路 | P4 MiTA | P3\* MiTA |
|---|---|---:|---|---|---|
| V-C3 | C3 + CCFM | 3 | 无 | 无 | 无 |
| B0 | 删除 | 2 | 无 | 无 | 无 |
| B1 | 删除 | 2 | C2→D4，局部 | 无 | 无 |
| A（当前主线） | 删除 | 2 | C2→D4 | 有 | 无 |
| **P3S-A（新分支）** | **C2→D3，MiTA 重建** | **3** | 同 A | 有 | **有** |
| A+LG（扩展） | 删除 | 2 | C2→D4 | 有 | 无（增加 fpn_blocks[0] 的 P5 MiTA） |
| B1+LG（扩展） | 删除 | 2 | C2→D4，局部 | 无 | 无（只有 fpn_blocks[0] P5 MiTA） |

### 3.2 B0 / B1 / A 概述

```text
B0:
  C4→P4; C5→P5→AIFI→lateral;
  P4' = CSPRep-3(P5↑ + P4)
  P5' = CSPRep-3(P4'↓ + P5_lat)
  decoder: [P4', P5']

B1:
  C2→DetailBranch→D4(64ch, s16)
  P4' = CSPRep-2(concat(P4, D4))       # 局部，无 MiTA
  P4'' = CSPRep-3(P5↑ + P4')
  P5'' = CSPRep-3(P4''↓ + P5_lat)
  decoder: [P4'', P5'']

A:
  P4' = CSPRep-2(concat(P4,D4)) + γ1·0.1·FFN(MiTA(Q=P4, KV=[D4h,P4]))
  P4'' = CSPRep-3(P5↑ + P4')
  P5'' = CSPRep-3(P4''↓ + P5_lat)
  decoder: [P4'', P5'']
```

### 3.3 P3S-A：完整结构

```text
输入 x
 │
PResNet-50（return C2, C4, C5）
 │
 ├─ C2 [B,256,160,160] @640
 │   │
 │   ▼
 │  DetailBranch:
 │    stem 1×1 256→64 → 2×DW-sep 局部块
 │    → D3 [B,64,80,80]     (stride 8)
 │    → D4 [B,64,40,40]     (stride 16)
 │
 ├─ C4 → 1×1 → P4 [B,256,40,40]
 ├─ C5 → 1×1 → P5 [B,256,20,20]
 │                  → AIFI (1× vanilla, 8 heads)
 │                  → lateral 1×1 → P5_lat
 │
 ├── P4 细节融合（A 的 DetailFusion）────────────────────────┐
 │   local  = CSPRep-2(concat(P4,D4))                         │
 │   global = FFN(MiTA_cross(Q=P4, KV=[D4h,P4]))              │
 │   P4^a   = local + γ1 · 0.1 · global      (γ1 init=0)      │
 │                                                            │
 │   P4^b = CSPRep-3(P5↑ + P4^a)                              │
 │   P5^b = CSPRep-3(P4^b↓ + P5_lat)                          │
 └────────────────────────────────────────────────────────────┘
 │
 ├── P3* 重建模块（新增）─────────────────────────────────────┐
 │   D3 → 1×1 64→256 → D3p                                     │
 │   local3 = Conv3×3(D3 → 256) + BN + SiLU                    │
 │   global3 = FFN(MiTA_cross(                                 │
 │                Q = D3p tokens (80×80, 6400 @640),           │
 │                KV = [D3p tokens, P4^b tokens],              │
 │                level embedding + 2D sincos,                │
 │                per-level router pooling, top-k, LSE))       │
 │   P3* = local3 + γ3 · s3 · global3       (γ3 init=0)        │
 └─────────────────────────────────────────────────────────────┘
 │
 ▼
decoder memory = [P3*, P4^b, P5^b]
RTDETRTransformerv2: 3 levels, strides [8,16,32], num_points [4,4,4]
```

**P3\* 第一版设计固定项：**

```text
Query:        D3p (stride 8, 6400 tokens @640)
KV:           [D3p, P4^b] (8000 tokens @640)
Local:        3×3 Conv 64→256（轻量）
Global:       MiTA_cross + FFN
Level scheme: D3 = level 0, P4^b = level 1
Router:       per-level pool sizes；初始建议 (D3=8, P4=5)
Top-k:        32（初始）；p5/16 作为对照
FFN:          512（初始）；1024 作为消融
Gate:         γ3 init 0, global_scale=0.1
Decoder:      [P3*, P4^b, P5^b]，3 levels；P3* 暂不向 P4 做 bottom-up 回写
```

> 第一版 P3\* 只用 D3 做 query，KV 用 D3+P4^b；P4^b 已经融合了 P5 的全局信息，因此不再把 P5 放进 P3\* 的 KV，控制成本。
> P3\* 不替代 P4 的细节融合；两者分工：P4 负责语义+细节检索，P3\* 负责 decoder 的 stride-8 memory。

### 3.4 Landmark 粒度和局部窗口

当前实现：

```text
pool_size = p  → 每个 level 有 p×p 个 landmark
两层总 landmark 数 = 2p²
单个 landmark 覆盖物理区域 ≈ 输入分辨率 / p
```

| p | landmark/level | 两层合计 | 640 覆盖 | 1280 覆盖 |
|---:|---:|---:|---:|---:|
| 5 | 25 | 50 | 128 px | 256 px |
| 8 | 64 | 128 | 80 px | 160 px |
| 10 | 100 | 200 | 64 px | 128 px |
| 16 | 256 | 512 | 40 px | 80 px |
| 20 | 400 | 800 | 32 px | 64 px |

结论：

- p=5 的 128px 覆盖对 <32px 小目标确实过粗；
- p=8/10 是中等成本方案；
- p=20 虽然覆盖 32px，但 M=800，`[B,H,M,N]` 的 router 中间量会很大，当前 `MiTACrossAttention` 没有 landmark chunking，不建议直接使用；
- p=8 时建议先实现 landmark chunking / query chunking，控制显存；
- 增加 `topk`（16→32）比大幅增加 p 更便宜；
- 推荐 **P3\* 初始 per-level pool=(8,5)**：D3 更细、P4 保持粗粒度；`p5` 作为基线对照；
- **局部窗口分支**作为更强的小目标方案：
  ```text
  P3* = local_conv(D3) + γ_win · local_window_attn(D3) + γ_global · MiTA_global
  ```
  局部窗口 (3×3/5×5) 让每个 D3 query 直接访问邻域 token，避免“router 没有选中极小目标”的问题；成本 Q×w²，远低于把 M 增到几百。

### 3.5 旧 LG-MiTA 扩展

旧 LG-MiTA 是 CCFM `fpn_blocks[0]` 的替换：

```text
P4'' = LGMiTAFusionBlock(P5_lateral, P4')
       local  = CSPRep(concat(upsample(P5_lateral), P4'))
       global = MiTA_cross(Q=P4', KV=[P5_lateral, P4'])
       output = local + γ · s · global
```

新模型中如果把它加回 `fpn_blocks[0]`：

- **A+LG-L2/L3**：A + P5→P4 LG-MiTA，local CSPRep-2/3；
- **B1+LG-L2**：B1 的 P4 细节仍为局部，fpn 用 P5→P4 LG-MiTA，只有一个 MiTA；
- **A-C2**：A + `fpn_blocks[0]=CSPRep-2`、无 MiTA，作为 A+LG-L2 的容量对照；
- 第一版 P3S-A **不叠加**旧 LG-MiTA，避免三个注意力分支同时出现。

---

## 4. 训练与评估协议

### 4.1 固定模型参数

**P3F-A / 当前主线：**

```text
Backbone: PResNet-50, return_idx=[0,2,3]
P5 AIFI: 1 layer vanilla Transformer, 8 heads, FFN 1024, GELU
detail_dim=64, detail_depth=2, detail_local_blocks=2
detail_ffn=1024, detail_pool_size=5, detail_topk=16
detail_global_scale=0.1, detail_gamma_init=0
P3: removed
fpn_blocks[0]=pan_blocks[0]=CSPRep-3
decoder: 6 layers, 300 queries, num_levels=2, num_points=[4,4], denoising=100
```

**P3S-A / P3\* 分支默认初始值：**

```text
P4 DetailFusion: 与 A 一致（pool=5, topk=16, FFN=1024）
P3* local: 3×3 Conv 64→256 + BN + SiLU
P3* global: MiTA_cross, Q=D3p, KV=[D3p,P4^b]
P3* per-level pool=(D3=8, P4=5)
P3* topk=32
P3* FFN=512
P3* global_scale=0.1, gamma_init=0
decoder: 3 levels, feat_channels=[256,256,256], feat_strides=[8,16,32],
          num_points=[4,4,4]
```

**P3\* 的对照/消融默认：**

- p5/16（与原 MiTA 一致）；
- p8/32（推荐小目标初始）；
- p10/32；
- local-window 版本；
- P3S-local（没有 MiTA）；
- P3S-noP4（KV 只用 D3p，不含 P4^b）。

> 主模型参数在实验开始前固定，不允许按验证集结果对每个 seed 单独调参。P3\* 的 p/K 只在专门消融中改变。

### 4.2 训练配方

| 项目 | 640 开发/筛选 | 1280 小目标验证 | full COCO 最终 |
|---|---|---|---|
| epochs | 36 annealed（milestones [24,32]） | 24/36 annealed | 72 annealed |
| batch | 8 | 2（OOM：batch1 + accumulate2） | 同左 |
| optimizer | AdamW lr=1e-4，backbone 1e-5，wd=1e-4，clip=0.1 | 同左 | 同左 |
| warmup | 2000 iters | 同左 | 同左 |
| AMP/EMA | 打开，EMA decay 0.9999 | 同左 | 同左 |
| dataloader | workers=0（复现优先） | 同左 | 同左 |
| seeds | 0/1/2（最终按功效扩） | 0/1/2 | 0/1/2 或按功效 |
| TTA | 禁止 | 禁止 | 禁止 |
| 数据 | 20% COCO 筛选；full COCO 最终 | 20%/full COCO | full COCO |
| 验证 | full val2017 | full val2017 | full val2017，最终可补 test-dev |

**公平原则：**

1. 同 backbone、同输入分辨率、同 epoch 数、同 augmentation、同评估代码；
2. 主结论用 full val2017，20% COCO 只用于筛选；
3. 所有模型使用相同训练调度；
4. 不允许 TTA 或为 ours 单独提高分辨率；
5. 每次只改一个变量；主模型参数预先固定。

---

## 5. 评价指标与统计方案

### 5.1 指标

**主指标**：AP_S（COCO small，面积 <32²）。

**辅助指标**：AP、AP50、AP75、AP_M、AP_L、AR_S、AP_tiny（<16²，若实现自定义 COCO eval）。

**效率**：params、Conv/Linear GMACs（注意不含注意力 matmul）、端到端 latency（b1/b8@640，b1/b2@1280）、peak memory、训练 s/it。

**诊断**：γ1/γ3、w5/w4（若有）、路由覆盖率、局部窗口贡献可解释性（可选可视化）。

### 5.2 现有噪声基线

现有 V-C3 5-seed 的 full-val AP_S：

```text
26.63, 27.64, 27.42, 27.59, 27.23
mean = 27.30
总体 sd ≈ 0.37；样本 sd ≈ 0.41
```

历史“同配置同 seed 重复 sd≈0.31”是 **AP** 的 16ep 重复噪声，不能直接当 AP_S 的 seed 间噪声使用。

### 5.3 样本量

- 目标 ΔAP_S = +0.5 时，若 σ≈0.37，n≈15.7(0.37/0.5)²≈8.6；
- 若 σ≈0.41，n≈10.6；
- n=3 时 df=2，双尾 t 临界值 4.303；Δ=0.5/σ=0.37 的配对 t 约 2.3，通常达不到显著；
- 因此：
  - **n=3 只作为 interim/定向复验**，不足以单独支撑“AP_S 显著提升”；
  - 最终宣称“显著”前，按实测配对差值 sd 扩到 n≈5–8；
  - 若预算只能 n=3，则措辞降级为“正向趋势/非劣”，不能写“显著”。

### 5.4 统计方法

- 主分析：配对种子差异（A vs V-C3；P3S-A vs V-C3/A）；
- 配对 t + 置换检验，报告均值、sd、95% CI、p 值；
- 主指标 AP_S 预先注册；其他指标为次要/探索性；
- 多模型/多消融会引入多重比较，主表只保留预注册的对比，其他标注探索性；
- 先报告效应量和 CI，再讨论 p 值；
- 如果目标是“非劣”，预先定义非劣界（例如 AP_S ≥ V-C3 AP_S −0.3）并做等价/非劣检验，不要事后移动界值。

---

## 6. 基线与对照

### 6.1 内部对照（同代码、同协议）

| 代号 | 结构 | 目的 |
|---|---|---|
| V-C3 | 原版 RT-DETRv2-R50，3 levels | 主基线 |
| B0 | 只删 P3，2 levels | Q1 |
| B1 | B0 + C2 细节 + P4 局部 | Q2 |
| A | B1 + P4 MiTA | Q3 / 当前主线 |
| **P3S-A** | A + P3*（D3 查询 + D3/P4 KV） | Q4 |
| P3S-local | P3* 只保留 local，无 MiTA | P3* 中 MiTA 的贡献 |
| P3S-noP4 | P3* MiTA 的 KV 只含 D3p | P4 语义的贡献 |
| P3S-A-p8 / p10 | P3* landmark 粒度消融 | Q5 |
| P3S-A-win | P3* 加局部窗口 | Q5 |
| A-C2 | A + fpn_blocks[0]=CSPRep-2，无 MiTA | A+LG 的容量对照 |
| A+LG-L2/L3 | A + fpn_blocks[0]=旧 LG-MiTA，local CSPRep-2/3 | Q6 |
| B1+LG-L2 | B1 + fpn_blocks[0]=旧 LG-MiTA | 单 MiTA 版本 |

### 6.2 外部基线

- RT-DETRv2-R50：同协议就是内部 V-C3；
- DINO-R50、Deformable DETR-R50、DAB/DN-DETR 等：
  - 若同协议重训，才可作为强比较；
  - 否则只作文献参考，必须注明 epoch/input/backbone/数据差异；
  - 本计划核心预算只覆盖 RT-DETRv2 同协议比较，不假设能公平击败或重训所有这些模型。
- 外部小目标数据集（AI-TOD/VisDrone 等）可选，但需数据和同协议基线，不建议在主线未定时投入。

---

## 7. 分阶段实验

### Phase 0：实现与 smoke（已完成）

- `HybridEncoderP3Free`、`DetailBranch`、`DetailFusionBlock`；
- B0/B1/A smoke test 通过；
- A 的 gamma 初始 0、梯度非零；
- profile 数据见第 2.2 节。

**本报告新增实现项（P3\*/landmark/LG 分支）：**

| 代码任务 | 说明 |
|---|---|
| DetailBranch 输出 D3 | 从现有 downsample 中间取出 stride-8 特征，不额外增加大分支 |
| P3StarBlock | local + MiTA + FFN + γ3；Q=D3p，KV=[D3p,P4^b] |
| HybridEncoderP3Free.use_p3star | 输出 [P3*, P4^b, P5^b] 或 [P4^b,P5^b] |
| decoder 3-level 配置 | `num_levels=3`, `feat_channels=[256,256,256]`, `feat_strides=[8,16,32]` |
| per-level pool_size | 支持 `p3star_pool_sizes=[p_d3,p_p4]` |
| landmark chunking | p≥8 时控制 `[B,H,M,N]` 内存 |
| local window | P3* 的可选局部窗口分支 |
| fpn_fuse_type | 支持 `fpn_blocks[0]` 替换为 LG-MiTA |
| AP_tiny/AR_S | 自定义 COCO eval（若使用） |

### Phase 1：16ep pilot（正在执行）

- 640 / 20% COCO / 16ep 非退火前缀 / seed 0；
- B0 → B1 → A；
- Gate 1（粗筛）：
  - A ep15 AP ≥ V-C3 ep15 AP −0.3；
  - A ep15 AP ≥ B0 ep15 AP −0.2；
- Phase 1 只作粗筛，不能写论文结论；AP_S 只监控，不作最终判定。

### Phase 2：36ep annealed 确认

- 640 / 20% COCO / 36ep annealed / seed 0；
- V-C3、B0、A；
- Gate 2（**小目标版，建议统一）**：

```text
AP      ≥ V-C3 AP      − 0.2
AP_S    ≥ V-C3 AP_S    − 0.3      # 非劣界
效率：latency / memory / s/it 至少一项改善 ≥10%
        或 AP ≥ V-C3 AP + 0.3
```

- 停止/回退规则：
  - AP_S 下降 >0.5 或 AP 下降 >0.5 → 停止主线，转 P3\* 或保留 P3；
  - AP_S 下降 0.3–0.5 → 处于边缘；不直接进入 seeds，先判断是 P3 删除还是 P4 MiTA 的问题；优先启动 P3\* 分支；
  - AP_S 不低于 −0.3 且效率改善 → 进入 Phase 3。
- **当前自动 pipeline 需要先改 Gate 2**：目前是 `APS ≥ V-C3 APS −1.0`，应改为本节的 `AP_S ≥ V-C3 AP_S −0.3` 并记录 AP_S 的绝对值和差值。
- 单 seed 的 AP_S 噪声大，Gate 2 仅作“是否继续”的粗略判断；不要用它宣称统计显著。

### Phase 3：A vs V-C3 的 seeds

- A seeds 1/2 + V-C3 anneal seeds 1/2（36ep annealed）；
- 先 n=3，按配对 AP_S 检验；如果 Δ≈+0.5 但 CI 宽，扩到 n=5–8（需额外 runs）；
- 目标：
  - AP_S 提升 ≥+0.5 且显著（或按非劣/效率降级）；
  - AP 不下降 >0.2；
  - 效率改善保持；
- 若结果 ΔAP_S≈+0.2：只能写“趋势/非劣”，不能写“击败”；
- 若 P3-free A 的 AP_S 明显低于 V-C3，则**暂停 Phase 3 的扩展，优先进入 Phase 4A 的 P3\* 分支**。

### Phase 4A：P3\* 重建分支

**启动条件：** Phase 2/3 显示 A 的 AP_S 不足，或资源允许且想测试小目标增强。

1. 实现 P3StarBlock，smoke + profile；
2. 16ep pilot：
   - P3S-A（主）
   - P3S-local（无 MiTA）
   - 可选 P3S-noP4（KV 只用 D3p）
   - 对照 V-C3、A；
3. 如果 P3S-A 的 AP_S 比 A 至少 +0.3 且不低于 V-C3 −0.3，进入 36ep annealed；
4. 36ep：
   - P3S-A、V-C3、A（A 可复用 Phase 2）；
   - 必要时补 P3S-local 以归因；
5. 统计：先 n=3，必要时按 AP_S 功效扩到 n=5–8；
6. 目标：
   - P3S-A 的 AP_S > A，且至少达到或超过 V-C3；
   - AP 不明显下降；
   - 效率仍优于/不劣于 V-C3（若接近 V-C3，需明确“精度换效率”或“精度优先”定位）。

**成本：** 实现/基线约 2h；16ep 2–3×7=14–21h；36ep 2–3×15.7=31–47h；seeds 视结果再加。

### Phase 4B：landmark / 局部窗口

**先确定 P3S-A 是否有前景；只在 P3\* 方向有信号时做。**

| 变体 | P3* pool (D3,P4) | topk | 目的 |
|---|---|---:|---|
| P3S-A-p5 | (5,5) | 16 | 与当前 MiTA 对齐的基线 |
| P3S-A-p8 | (8,5) | 32 | **优先**，中等成本 |
| P3S-A-p10 | (10,5) | 32 | 更细粒度；看显存/收益 |
| P3S-A-p8-win | (8,5) + local window | 32 | 局部窗口是否更有效 |
| P3S-A-p5-win | (5,5) + local window | 16 | 不增加 landmark、只加局部窗口 |

同步考虑 A 自身的 P4 DetailFusion：

- `detail_pool_size=5→8`、`detail_topk=16→32`；
- 因为 P4 detail fusion 也受 p5=128px 覆盖限制；不能只调 P3*。

**门控：**

- p8/p10 相对 p5 的 AP_S 提升 ≥0.3 且显存/训练时间可接受 → 进入 36ep；
- 若 p8 有收益、p10 收益递减 → 取 p8；
- 若 p8/p10 无收益，但 local window 有收益 → 用 local window 版本；
- p≥8 时必须实现 landmark chunking / 分块，确保 640 batch8、1280 batch2 不 OOM；
- 若 p10/p16 的显存代价过高，不允许用降低 batch/改变有效 batch 作为唯一手段，要同时调整训练配方或降低目标。

### Phase 4C：旧 LG-MiTA 扩展与容量对照

仅在 A/P3S-A 主线通过后，按资源执行：

- A+LG-L2、A+LG-L3、B1+LG-L2、A-C2；
- 先 16ep pilot，Gate：
  - A+LG-L2 vs A-C2：AP_S 与 AP 都有提升 → P5 MiTA 有额外价值；
  - A+LG-L2 ≈ B1+LG-L2 → 两个 MiTA 冗余，优先单 MiTA；
  - A+LG 无增益 → 不加；
- 如果 A 自身失败而 P3S-A 成为主线，把 LG-MiTA 作为 P3S-A 的进一步扩展，不要同时叠加三个 MiTA。

### Phase 4D：其他消融

优先级从高到低：

1. `detail_dim=96` vs 64；
2. `detail_depth=1` vs 2；
3. P3* FFN 512 vs 1024；
4. P3* 输出宽度 256 vs 64（若想进一步省 decoder memory）；
5. P5 AIFI vanilla vs 去掉（确认全局上下文是否必要）；
6. P3* 是否向 P4 做 bottom-up 回写（原 CCFM 的 P3→P4 路径）；
7. 旧 LG-MiTA 与 P3* 的组合（最后才考虑）。

### Phase 5：1280 小目标验证

- 先 profile C2 在 1280 的显存/吞吐（102,400 个 stride-4 token；detail_dim=64）；
- 运行：
  - A 与 V-C3：1280 / 24ep annealed / seed0；
  - 若 P3S-A 是主线：P3S-A 同协议；
- 注意 P3* 的 p 在 1280 下覆盖会变粗（固定 p=8 时 80px→160px）；需要单独配置:
  - 初始可用 (D3=10, P4=5) 或 (D3=12, P4=5)，根据显存；
  - 不能直接把 640 配置当作 1280 最终配置。
- 目标：AP_S 不劣/更好，效率保持；如果 1280 结果好，可以把论文主故事转为“高分辨率小目标中的 P3-free/P3*”。

### Phase 6：full COCO 与外部基线

只有在 640/P3* 和 1280 结果通过后：

- full COCO 640、72ep annealed A/V-C3（以及 P3S-A 如选为主）；
- 外部 DINO/Deformable 等：仅在算力和代码允许时同协议重训，否则仅作文献参考；
- 统计分析与消融表；
- 报告 AP_S 主表、AP 辅助表、效率表。

---

## 8. 决策树

```text
Phase 1 pilot（B0/B1/A）
  ├─ A 达到 Gate 1 → 进入 Phase 2
  └─ A 明显低于基线 → 先查实现、γ、梯度，不急着加新模块

Phase 2（V-C3/B0/A, 36ep seed0）
  ├─ AP 接近基线 && AP_S ≥ V-C3 AP_S −0.3 && 效率改善
  │     → Phase 3 seeds（A vs V-C3）
  ├─ AP_S 下降 0.3–0.5 或边缘
  │     → 不扩展 seeds；启动 Phase 4A P3*
  └─ AP/AP_S 下降 >0.5
        → 停止主线；回退原 P3 或 P3* 研究

Phase 3（A vs V-C3, n≥3）
  ├─ ΔAP_S 明显正向（目标 +0.5）→ 进 P3* 可选扩展 / 1280
  ├─ 仅效率改善、AP_S 非劣 → 效率型论文；P3* 仍可做小目标增强
  └─ AP_S 不升/下降 → P3* 作为主候选；否则保留原 P3

Phase 4A（P3*）
  ├─ P3S-A AP_S > A 且 ≥V-C3 −0.3，效率可接受 → 主线升级 / 36ep + seeds
  ├─ 仅 P3S-local 有增益 → MiTA 在 P3* 无效，保留 local
  └─ 无增益 → 不开 P3*/local window，回到 A 或原 P3

Phase 4B（landmark）
  ├─ p8/p10 有 AP_S 增益且显存可接受 → 采用并 36ep
  ├─ 只有 local window 有增益 → local window
  └─ 无增益 → p5/16，不再加 landmark

Phase 4C（LG）
  ├─ A+LG vs A-C2 有增益 → 补 36ep；否则不加
  └─ 两个 MiTA 冗余 → 选 B1+LG（单 MiTA）

Phase 5 1280
  ├─ AP_S 不劣/更好、效率可接受 → 高分辨率故事
  └─ OOM/无收益 → 以 640 为主，报告限制

Phase 6 full COCO / 外部基线（只在结果足够强时）
```

---

## 9. 预算

### 9.1 当前主线（B0/B1/A）

| 阶段 | 内容 | GPU·h |
|---|---|---:|
| Phase 0 | 实现/smoke/profile | 1–2 |
| Phase 1 | B0/B1/A 16ep | 3×7 = 21 |
| Phase 2 | V-C3/B0/A 36ep annealed | 3×15.7 ≈47 |
| Phase 3 | A seeds1/2 + V-C3 seeds1/2 | 4×15.7 ≈63 |
| **小计** | 到 n=3 | **约 132–133** |

如果以 AP_S +0.5 显著为目标，n=3 不足；n=5 需要额外 **4 个 36ep run ≈63h**，n=7 再 +63h。必须在 Phase 3 前按实测 sd 确定最终样本量。

### 9.2 P3\* 分支

| 项目 | 估算 |
|---|---:|
| P3* 实现/smoke/profile | 2–4 |
| 16ep pilot（P3S-A + P3S-local，必要时 noP4） | 2–3×7 = 14–21 |
| 36ep annealed（P3S-A + 对照） | 2–3×15.7 = 31–47 |
| P3* seeds（如成为主线，n=3） | 4×15.7 ≈63 |
| landmark 消融（p8/p10/win） | 3–4×16ep ≈21–28 |
| **小计** | **约 131–163** |

### 9.3 LG 与容量

| 项目 | 估算 |
|---|---:|
| LG/容量 16ep pilot（4 个变体） | 4×7 = 28 |
| 36ep 确认（2 个） | 2×15.7 ≈31 |
| **小计** | **约 59** |

### 9.4 高分辨率与 full COCO

| 项目 | 估算 |
|---|---:|
| 1280 / 24ep A + V-C3 | 2×35 = 70 |
| 1280 P3S-A（若主线） | +35 |
| full COCO 640 / 72ep A + V-C3 | 约 2×150 = 300 |
| full COCO P3S-A（若主线） | +150 |
| 外部 DINO/Deformable 等 | 未计入；可能很高 |

### 9.5 务实优先级

- **先做当前 Phase 1–3**，不要抢跑 P3*；目前 B0 正在跑；
- **P3\* 是 A 失败时的第一备选，也是小目标故事的主要增强**；资源不足时不要同时做 LG + P3* + landmark 大矩阵；
- **lg 扩展和 1280 是第二阶段**；full COCO 需要单独预算；
- 外部基线重训不在核心预算内，不应作为短期内“击败 DINO”的承诺。

---

## 10. 风险与缓解

| 风险 | 早期信号 | 缓解 |
|---|---|---|
| 删 P3 导致 AP_S 下降 | Phase 2 AP_S 掉 >0.3 | P3*、局部窗口、保留 P3 |
| P3* 还不如原 P3 | P3S-A AP_S ≈ A 或低于 V-C3 | P3* local window、P3*→P4 回写、保留原 P3 |
| landmark 太粗 | p5 覆盖 128px，AP_S 不升 | p8/p10、topk32、local window；per-level pool |
| landmark 增大导致 OOM/慢 | p≥8 训练显存升高 | landmark/query chunking、p8 优先、不要 p20 |
| 多个 MiTA 冗余 | A+LG 无增益、A≈B1 | 只保留一个 MiTA；B1+LG 单分支 |
| 效率优势被 P3* 吃掉 | P3S-A latency≈V-C3 | profile 后再定故事：精度优先或效率优先 |
| 样本量不足 | n=3 CI 很宽 | n=5–8 或降级为趋势/非劣 |
| AP 与 AP_S 冲突 | AP 不掉但 APS 掉 | 主指标 AP_S，辅助 AP；不能只报 AP |
| 外部比较不公平 | 文献 800/72ep vs 当前 640/36 | 同协议重训；否则只列参考 |
| 20% COCO 筛选偏差 | 20% 排名与 full COCO 不一致 | 最终必须 full COCO；20% 只筛 |
| 训练不稳定/γ 不学习 | γ 长期 0 | 检查梯度；保留 local 路径；调整初始化 |
| 代码/配置不一致 | pipeline Gate 与报告不符 | Phase 2 前更新 Gate 2；记录在协调文档 |

---

## 11. 实现与运行检查清单

### 立即（Phase 1 结束前）

- [ ] 让 B0/B1/A pilot 跑完；
- [ ] 更新 `run_p3free_pipeline.py` 的 Gate 2：加入 `AP_S ≥ V-C3 AP_S −0.3`，记录 AP_S 差值；
- [ ] 确认 Phase 2 基线 V-C3 anneal36 在 confirm 中；
- [ ] 准备 Phase 2 的输出/日志读取，不要只盯 AP。

### Phase 2 通过后

- [ ] 更新并预注册 Phase 3 样本量（按 AP_S 配对 sd）；
- [ ] 如 A 的 AP_S 不合格，优先启动 P3* 而不是直接扩 seeds；
- [ ] 实现 P3StarBlock、DetailBranch 的 D3 输出、decoder 3-level；
- [ ] P3* smoke test：640 batch2/8、1280 batch1，检查梯度、γ3、显存；
- [ ] landmark chunking 与 per-level pool sizes。

### P3\* 进入 36ep 前

- [ ] 完成 p5/p8/p10 与 local window 的 16ep 初筛；
- [ ] profile 640/1280 的 params、GMACs、latency、peak memory；
- [ ] 决定是否加旧 LG-MiTA（必须先有 A-C2 容量对照）；
- [ ] 检查 P3* 是否只作 decoder memory，避免同时改动 P4/P5 因果链。

### 论文前

- [ ] full val2017 最终结果；
- [ ] 多 seed 配对统计；
- [ ] 外部基线同协议或只作参考；
- [ ] 预注册主指标/统计方案；
- [ ] 记录所有失败/负结果。

---

## 12. 结论

1. **当前主线**仍是 B0/B1/A：先回答“删 P3 的代价、C2 局部细节、P4 MiTA”这三个因果问题。
2. **P3\* 成本**：它能恢复 stride-8 decoder memory，解决 A 的小目标短板，但不能消除 backbone C3 计算，也会把 640 下 decoder memory 从 2000 token 恢复到 8400 token；因此效率优势会比 A 缩小，必须实测后再定位故事。
3. **P3\* 的合理初始设计**：D3→MiTA（Q=D3，KV=[D3,P4^b]），轻量 local 支路 + MiTA + γ3 门控；per-level pool 初始 `(8,5)`、topk 32；P3\* 只作 decoder memory，暂不回写 P4。
4. **landmark 粒度**：p5 覆盖 128px，对 <32px 小目标确实过粗；建议先 p8/5、topk32，再加 local window；不要直接用 p20；p≥8 需考虑内存/分块。
5. **统计**：AP_S 的噪声约 0.37–0.41；n=3 不足以证明 +0.5 显著；至少 n=5–8 或把结论降级为非劣/趋势。
6. **旧 LG-MiTA**：作为多 MiTA 扩展，后用 A-C2 / B1+LG 做归因；不要一开始就与 P3\* 同时叠加。
7. **实验预算**：当前 Phase 1–3 约 132h；P3\* 分支约 131–163h；1280 和 full COCO 另计。单卡下要分阶段、按 gate 决策，不要同时开全部。

**一句总结：** 先用当前 B0/B1/A 得到“P3-free 是否成立”的答案；如果 A 的 AP_S 不够，就转向 **P3S-A（C2→MiTA 重建 P3\*）+ landmark/局部窗口优化**；只有在这条路也验证有效后，才值得投入 1280、full COCO 和外部强基线。所有结论都以 AP_S 为主、完整统计和效率实测为准，不以单 seed 或单一 AP 结论。
