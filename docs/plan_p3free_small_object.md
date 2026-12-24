# P3-Free HR-LGMiTA 小目标检测完整实验设计

> 版本：v1（2026-12-17，侧会话设计稿）
> 目标：在 **去掉 P3** 的 P3-free 结构上，以 **小目标检测指标 AP_S 为核心**，验证能否超过原版 RT-DETRv2 以及主流 DETR 模型。
> 当前进度：Phase 0 的模型实现、smoke test、Phase 0 profile 已完成；Phase 1 的 B0 已启动，等待 B0/B1/A 的 16ep pilot 结果。
> 本文件是新的完整设计，不代表当前正在运行的 Phase 1–3 的结果；当前正在运行的队列不要中途改动。

---

## 1. 结论先行

我建议的主线不是“继续加模块”，而是以当前三个模型加一个旧 LG-MiTA 扩展实验，形成一个完整的可证伪实验链：

1. **B0**：只删 P3，测“P3 去掉的代价”；
2. **B1**：加入 C2 细节支路 + P4 局部融合，测“局部细节能否补回”；
3. **A**：在 B1 上加入 P4 的 MiTA 跨尺度检索，测“注意力检索能否补回/提升”；
4. **A+LG / B1+LG**（扩展）：测旧 LG-MiTA 的 P5→P4 分支是否还有额外价值；
5. **A+LG/CSPRep 容量对照**：排除“只是参数变多”。

**核心固定主参数：**

```text
P3F-A（主模型）
  detail_dim           = 64
  detail_depth         = 2
  detail_local_blocks  = 2
  detail_ffn           = 1024
  detail_pool_size     = 5
  detail_topk          = 16
  detail_global_scale  = 0.1
  detail_gamma_init    = 0.0
  detail_use_mita      = True
  P5 AIFI              = 1 层 vanilla Transformer encoder，8 heads
  fpn_blocks[0]        = CSPRep-3（暂时不改）
  pan_blocks[0]        = CSPRep-3
  decoder              = 6 层，300 queries，2 levels，num_points=[4,4]
```

**一句话目标：** 在相同 backbone（R50）、相同输入（640/1280）、相同训练配方下，P3F-A 的 **AP_S 相对 RT-DETRv2-R50 提升 ≥0.5（显著）**，同时 AP 不下降、效率优于原版。

---

## 2. 研究假设

### H1：C2 细节支路可以补回一部分 P3 的细节作用

P3 的价值主要是 decoder 的 stride-8 细粒度 memory；C2 是比 P3 更细的 stride-4 特征。若 P4 用 MiTA 从 C2 中检索细节，原则上可以弥补部分 P3 被删除导致的细节损失。

### H2：P4 上的 MiTA 比单独的局部融合更有效

B1 只做局部 CSPRep 融合，A 增加 MiTA 全局检索；如果 A > B1，说明跨尺度注意力检索有额外价值；如果 A ≈ B1，说明局部融合已足够，MiTA 可能只增加参数和延迟。

### H3：效率收益超过新增支路的代价

B0 删 P3 省掉 P3 的 CCFM 和 decoder memory；B1/A 加回 C2 细节和 MiTA 后，模型仍然应比原版更便宜：Phase 0 的初步数据显示 A 的 Conv/Linear GMACs 为 48.67（原版 67.95），640 batch8 latency 约 87.4 ms（原版约 105.6 ms）。

### H4（目标）：小目标 AP_S 能超过原版和可比主流 DETR

核心检验不是单纯 AP，而是：

- **AP_S**（以及 AP_tiny，若实现自定义 COCO eval）；
- AP、AP75、AP_M、AP_L 作为辅助；
- 同一套数据、输入分辨率、backbone、epoch schedule 下的公平比较。

---

## 3. 固定参数与训练配方

### 3.1 模型固定参数

主模型为 **P3F-A**；除非在“消融实验”里，否则不要在 seed 之间调参。

| 项目 | 固定值 | 理由 |
|---|---:|---|
| Backbone | PResNet-50，`return_idx=[0,2,3]` | C2 给细节，C4/C5 给 P4/P5；C3/P3 不用 |
| P3 | 删除 | 本工作核心问题 |
| encoder levels | P4（1600 @640）、P5（400 @640） | 2 个 decoder level |
| P5 AIFI | 1 层 vanilla Transformer encoder，8 heads，FFN 1024，GELU | 保留全局语义；原 AIFI-MiTA 无显著增益，默认 vanilla |
| detail_dim | **64** | Phase 0 与当前 pilot 一致；低频；减少 1280 显存 |
| detail_depth | 2 | 轻量局部卷积 |
| detail_local_blocks | 2 | 与现 LG-MiTA local 支路一致 |
| detail_ffn | 1024 | 与 RT-DETR FFN 同宽 |
| detail_pool_size | 5 | 每层 25 个 landmark，两尺度共 50 |
| detail_topk | 16 | 与现有 MiTA/LG-MiTA 配置一致 |
| detail_global_scale | 0.1 | 旧 LG-MiTA 最优强度探索起点 |
| detail_gamma_init | 0.0 | 初始化不影响局部支路；γ 可学习 |
| fpn_blocks[0] | CSPRep-3（暂不换 LG-MiTA） | 先验证 A，再单独测试 LG 扩展 |
| pan_blocks[0] | CSPRep-3 | 与现有 CCFM 一致 |
| decoder | 6 层，300 queries，num_levels=2，num_points=[4,4]，denoising=100 | 与 2-level encoder 对齐 |
| 输入 | 640×640（开发）；1280×1280（小目标验证/最终） | 1280 对小目标更有利 |

### 3.2 训练固定配方

| 项目 | 640 开发/筛选 | 1280 小目标验证 | 论文最终（如资源允许） |
|---|---|---|---|
| epochs | 36 annealed（milestones [24,32]） | 24/36 annealed | 72 annealed（milestones [48,64]） |
| batch | 8 | 2（OOM 时 batch1 + accumulate2，保持有效 batch 2） | 同左，所有模型一致 |
| optimizer | AdamW, lr=1e-4（backbone 1e-5），betas=(0.9,0.999)，wd=1e-4，clip=0.1 | 同左 | 同左 |
| warmup | 2000 iters | 同左 | 同左 |
| AMP/EMA | 打开，EMA decay 0.9999，warmup 2000 | 同左 | 同左 |
| dataloader | num_workers=0（复现性优先） | 同左 | 同左 |
| seeds | 0/1/2 | 0/1/2 | 0/1/2（或按功效分析增加） |
| TTA | 禁止 | 禁止 | 禁止 |
| 数据 | 20% COCO（筛选），full COCO（最终） | 20% COCO / full COCO | full COCO |
| val | full val2017 | full val2017 | full val2017，final 可补 test-dev |

**固定原则：**

1. 主模型参数在实验开始前固定；不允许根据验证集结果对每个 seed 单独调参。
2. 只允许按“一次只变一个变量”做消融；消融结果不改变主模型，除非发现设计错误。
3. 主结论必须用 full val2017；20% COCO 只用于筛选。
4. 所有对比使用相同 backbone、输入、epoch、增强和评估代码。

---

## 4. 评价指标与公平比较

### 4.1 主指标

- **AP_S（COCO small object AP）**：第一指标；
- AP、AP50、AP75、AP_M、AP_L；
- 建议额外实现 **AP_tiny**（面积 <16²）与 **AR_S**：若 AP_S 接近饱和，细分小目标区间更能体现差异；
- 效率：params、Conv/Linear GMACs、端到端 latency（b1/b8 @640，b1/b2 @1280）、peak memory、训练 s/it；
- 稳定性：至少 n=3 的 seed，配对比较；报告均值、标准差、95% CI、配对 t/置换检验。

### 4.2 公平比较要求

- **同 backbone（R50）、同输入分辨率、同 epoch 数、同 augmentation、同评估协议**；
- 不使用测试时增强（TTA）或为 ours 单独挑选更高分辨率；
- 与文献模型比较时，必须检查文献的 input size（常见 800×1333）、epoch（通常 72ep）、backbone、是否使用额外数据；**不同设置的文献数字只能作为参考，不能直接宣称击败**；
- 若要在论文主表中声称超过 DINO / Deformable DETR 等，最低要求是：在相同 COCO split、backbone、输入分辨率、训练 epoch 下重训至少 1–2 个强基线；否则主表只对 RT-DETRv2 做同协议比较，外部文献结果放在单独的表并注明设置差异。
- 小目标数据集的可选补充：AI-TOD / VisDrone / DOTA（若数据可用）；它们小目标更多，但必须同样重训基线，否则不能公平比较。

---

## 5. 基线与对照

### 5.1 内部对照（同一代码、同一协议）

| 代号 | 结构 | 作用 |
|---|---|---|
| **V-C3** | 原版 RT-DETRv2-R50（P3/P4/P5） | 主基线 |
| **P3F-B0** | 只删 P3 | 量 Q1：删 P3 的代价 |
| **P3F-B1** | B0 + C2 细节支路 + P4 局部融合 | 量 Q2：局部细节贡献 |
| **P3F-A** | B1 + P4 DetailFusion 中 MiTA | 主模型，量 Q3 |
| **A-C2**（待补） | A + `fpn_blocks[0]=CSPRep-2`，无 MiTA | A+LG 的容量对照 |
| **A+LG-L2**（扩展） | A + `fpn_blocks[0]` 改为旧 LG-MiTA，local CSPRep-2 | 旧 P5→P4 分支是否有额外价值 |
| **B1+LG-L2**（扩展） | B1 的 detail 只有局部，fpn 用旧 LG-MiTA | 只保留一个 MiTA 的版本 |
| **P3\***（回退） | 无原 C3/P3；用 D3 生成 stride-8 注意力 P3\* | APS 掉点时使用，不作为主模型 |

### 5.2 外部主流 DETR（按资源分优先级）

1. RT-DETRv2-R50（同协议重训；直接基线）；
2. DINO-R50（强 DETR，重点比较 AP_S）；
3. Deformable DETR-R50；
4. DAB-DETR-R50 / DN-DETR-R50（若资源和代码允许）；
5. DETR-R50（原 DETR，作为历史参照）。

外部模型要么按同一协议重训，要么只列文献参考。**本设计不把“不同 epoch / 不同 input size 的数字直接相较”视为有效结论。**

---

## 6. 分阶段实验

### Phase 0（阶段 0，已完成）

- 实现 `HybridEncoderP3Free`、`DetailBranch`、`DetailFusionBlock`；
- B0/B1/A 的 smoke test 通过；A 的 γ 初始化 0 且有非零梯度；
- Phase 0 profile：B0/B1/A 的参数、GMACs、延迟和显存。

### Phase 1（阶段 1，pilot，正在/待完成）

- 640 / 20% COCO / 16ep（非退火前缀）/ seed 0；
- B0、B1、A 三 run；
- Gate 1（粗筛）：
  - A 的 ep15 AP ≥ 原版 V-C3 ep15 −0.3；
  - A 的 ep15 AP ≥ B0 −0.2。
- 注意：16ep 只用于粗筛，不作为最终结论。

### Phase 2（阶段 2，36ep 退火确认）

- 640 / 20% COCO / 36ep annealed / seed 0；
- V-C3（基线）、B0、A；
- Gate 2（建议为小目标目标收紧）：

```text
AP  ≥ V-C3 AP − 0.2
AP_S ≥ V-C3 AP_S − 0.3          # 小目标目标下建议收紧
APS 不能显著负向（配对 CI 不跨“明显下降”）
效率：latency / memory / s/it 至少一项改善 ≥10%
```

- 如果 AP_S 掉超过 0.5 或 APS 掉超过 1.0：停止主线，启用 P3\* 回退或重新考虑细节注入位置。

### Phase 3（阶段 3，种子确认）

- A 与 V-C3 各补 seed 1/2，36ep annealed；
- n=3 配对检验；
- 目标：**AP_S 提升 ≥0.5 且显著**；AP 不下降；效率改善保持；
- 如果效应只有 +0.2 左右，不能宣称“小目标击败”；只能做效率故事或继续补样本。

### Phase 4（阶段 4，扩展与消融）

在 Phase 2/3 通过后执行，优先顺序：

1. **LG-MiTA 扩展**：A+LG-L2、B1+LG-L2、A-C2（容量对照）；
2. **detail 分支参数**：detail_dim=96 vs 64、detail_depth=1 vs 2；
3. **MiTA 粒度**：pool_size=5 vs 8、topk=16 vs 32（只在 small-object 瓶颈明显时）；
4. **门控强度**：global_scale=0.1 vs 0.5；
5. **P3\* 回退**（仅 APS 不达标时）；
6. **P5 AIFI**：vanilla vs 去掉（确认全局上下文是否必要）。

每个扩展先做 16ep pilot，只有当 ΔAP_S 有方向性且效率可接受时才补 36ep annealed。

### Phase 5（阶段 5，1280 小目标验证）

- 目的：小目标检测最可能需要更高输入分辨率；验证 P3-free 在 1280 下是否仍然有效；
- 运行：A 与 V-C3 的 1280 / 24ep annealed（seed0）；如果结果好，再补 36ep 和 seeds 1/2；
- 注意：C2 在 1280 下约 102,400 token，但 detail_dim=64；先 profile 显存；
- 若 1280 的 AP_S 提升明显，主故事可改为“高分辨率小目标检测中的 P3-free 结构”。

### Phase 6（阶段 6，论文最终）

只有前面全部通过才做：

- full COCO 640、72ep annealed，A 与 V-C3；
- 1280 最终结果（视预算）；
- 外部 DETR 基线（同协议重训）；
- 统计分析与消融表；
- 报告 AP_S 主表、AP 辅助表、效率表。

---

## 7. 实验矩阵与预算

### 7.1 按阶段的最小矩阵

| 阶段 | run | 数据/分辨率 | epochs | GPU·h（估） |
|---|---|---|---:|---:|
| Phase 1 | B0/B1/A pilot | 20% COCO, 640 | 16 | 3×7=21 |
| Phase 2 | V-C3/B0/A | 20% COCO, 640 | 36 annealed | 3×15.7≈47 |
| Phase 3 | A seeds1/2 + V-C3 seeds1/2 | 20% COCO, 640 | 36 annealed | 4×15.7≈63 |
| Phase 4 | LG/capacity pilot | 20% COCO, 640 | 16 | 2–3×7≈14–21 |
| Phase 4 确认 | 胜出配置 ×2 | 20% COCO, 640 | 36 annealed | 约31 |
| Phase 5 | A + V-C3 | 20% COCO, 1280 | 24 annealed | 约2×35=70 |
| Phase 6 | A + V-C3 | full COCO, 640 | 72 annealed | 约2×150=300 |
| Phase 6 外部 | DINO/Deformable 等 | full COCO | 72 | 受外部代码/硬件限制 |

> 单个 640/36ep 约 15.7 GPU·h；1280/24ep 约 35 GPU·h；full COCO 640 36ep 约 75–80 GPU·h。  
> 上述均为串行单卡估算；外部模型和 1280 大训练需要重新实测。

### 7.2 必须执行的“小目标”最小闭环

如果只想用最少实验回答核心问题：

1. Phase 1（B0/B1/A，16ep）；
2. Phase 2（V-C3/B0/A，36ep）；
3. Phase 3（A vs V-C3 的 n=3）；
4. **Phase 5 的 1280 验证（至少 A vs V-C3，seed0）**；
5. 重点看 **AP_S**，不只看 AP。

这一步接近 200 GPU·h，约 8–9 天单卡连续训练（不含 full COCO 与外部模型）。

---

## 8. 统计与判定

### 8.1 样本量

- 复现底噪：同配置同 seed 的 16ep 重复 sd ≈0.31 AP（历史）；
- 使用配对 seed 比较；若效应 Δ=0.5、σ=0.3，按 `n ≈ 15.7(σ/Δ)²` 估算约需 6 个配对样本；
- 退火后 σ 可能下降到 0.15–0.20；若 Δ=0.5，n=3 可能足够；不能提前假设 σ 变小，需要实测；
- 因此：Phase 2/3 先用 n=3；如果置信区间太宽或效应边缘，扩到 n=5–7；不要过早声称“击败”。

### 8.2 成功/失败判据（小目标版）

**成功（可作为主线）：**

- P3F-A 相对 V-C3 的 AP_S 提升 ≥0.5，配对检验显著；
- AP 不下降超过 0.2；
- 效率至少一项改善 ≥10%（最好 latency、GMACs、params 均改善）；
- 1280 上 AP_S 亦不劣或更好（若做 1280）；
- 外部比较中，在相同协议下 AP_S 不低于最强基线；若未重训外部模型，只能做文献参考，不作强断言。

**可接受但降级：**

- AP_S 持平，但效率显著提升；可作为“高效 P3-free 检测器”故事；
- AP_S 小幅提升但未显著；需要更多 seeds 或只作为初步趋势。

**失败：**

- AP_S 明显下降（>0.5），或 AP 下降 >0.5；
- 效率没有改善且精度下降；
- 加 LG-MiTA/容量对照后发现主要收益来自参数增加而非结构。

### 8.3 统计注意

- 用 full val2017，不训练期子集；
- 同一输入/增强/评估；
- 报告 IC95%、p 值、效应量和 seed 数；
- 对 AP_S 这种小目标指标，最好同时看 AP_tiny 和 AR_S，避免单一阈值饱和。

---

## 9. 风险与缓解

| 风险 | 早期信号 | 缓解 |
|---|---|---|
| 去 P3 导致小目标下降 | APS 在 Phase 2 掉 >0.3–0.5 | 启用 P3\*；或把 D3 注入 stride-8 层；重新审视 P3 删除 |
| C2 支路在 1280 OOM | 1280 batch2 报 OOM | batch1 + accumulate2；detail_depth=1；detail_dim=64 |
| MiTA 冗余 | A ≈ B1；A+LG 无增益 | 保留 B1/A 的简单版本；不强行加第二个 MiTA |
| 容量混淆 | A 比 B0 多参数，AP 涨但效率差 | 加 A-C2、B1+LG 对照；报告 params/GMACs |
| 小目标 AP_S 噪声大 | seed 间波动大 | n≥3、full val、AP_tiny、配对种子 |
| 外部比较不公平 | 文献采用 800/72ep 或不同 backbone | 同协议重训；否则仅列参考并注明 |
| 训练不稳定/γ 不学习 | γ 长期为 0 | 检查梯度；调整初始化；不把 γ 零初始当唯一方案 |

---

## 10. 推荐执行顺序（决策树）

```text
Phase 1 pilot
  ├─ A 至少与 B0 同档、且接近基线 → 进入 Phase 2
  └─ A/B0 明显差 → 先检查实现/γ/梯度，不加新实验
Phase 2 36ep seed0
  ├─ AP 接近基线 & AP_S 不低于基线 −0.3 & 效率改善 → Phase 3
  ├─ AP 接近但 APS 下降明显 → 启动 P3* 回退，再决定
  └─ 明显下降 → 停止主线，写负结果/回退
Phase 3 n=3
  ├─ ΔAP_S ≥ +0.5 显著 → 进入扩展实验与 1280
  ├─ 仅效率改善、AP_S 持平 → 效率型论文/继续小目标优化
  └─ AP_S 不升 → 尝试 detail_dim=96 / P3* / 保留 P3
Phase 4 扩展
  ├─ A+LG 有增益 → 补 36ep 与容量对照
  ├─ A+LG 无增益 → 保留 A；旧 LG 只作为负结果
  └─ 两个 MiTA 冗余 → 选 B1+LG（单 MiTA）
Phase 5 1280
  ├─ AP_S 提升 → 高分辨率小目标主故事
  └─ 无提升/OOM → 以 640 为主，报告高分辨率限制
Phase 6 full COCO + 外部基线
```

---

## 11. 对外宣称的边界

- 当前可确认：**结构可实现、效率有潜力、三个对照合理**；
- 当前不可确认：AP_S 一定提升、一定击败 DINO/Deformable DETR；
- 论文中建议把结论分成两级：
  1. **同协议内部结论**：P3F-A 相对 RT-DETRv2-R50 的 AP_S/效率结果（强、可证）；
  2. **文献对照**：与其他 DETR 的 AP_S 对比（仅同 backbone、同输入、同 epoch 才可作为强结论；否则注明差异）。
- 如果目标是投小目标检测方向，建议补一个 **小目标数据集（如 AI-TOD）** 作为第二数据点；但必须先确认数据和基线可复现，不能只在我的模型上跑。

---

## 12. 一句话总结

**固定 `detail_dim=64`、36ep annealed 做 640 筛选、n=3 看 AP_S、1280 做小目标最终验证；先把 B0/B1/A 的因果链做实，再用 A+LG / A-C2 做旧 LG-MiTA 与容量对照。只有在同协议下 AP_S 显著超过 RT-DETRv2，并至少能对外部强基线给出公平比较，才把“击败主流 DETR”写进论文。**
