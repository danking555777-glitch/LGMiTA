# RT-DETR 结构改造（小目标适配）规划（2026-12-18 09:05）

> 用户问题：除了 LG-MiTA 和预处理模块，能否直接改 RT-DETR 本身的结构让它更适配小目标？按这个思路怎么规划？
> 本文基于当前仓库的代码结构（`PResNet return_idx=[1,2,3]`、`HybridEncoder use_encoder_idx=[2]`、
> `RTDETRTransformerv2 num_levels=3 / num_queries=300 / num_points=[4,4,4] / num_denoising=100`）
> 和已跑出的 P3-free/P3S-A 结果给出。先诊断、再单点改、逐级 Gate，不要同时改一堆。

---

## 0. 当前正在发生的事（先对齐）

| 项目 | 状态 / 结果 |
|---|---|
| P3-free 2-level 路线 | **Gate 1 失败**（ep15：B0 39.85 / B1 39.37 / A 39.51 vs V-C3 41.90）→ 停止 |
| **路线 A（P3S-A / P3\*）** | **正在跑 16ep pilot**（08:44:09 启动，`output/20pct/p3sa_pilot/P3S-A_16e`，约 16:00 完成）。思路：C2→D3 细节支路，D3 + P4 经 MiTA 重建 P3*，decoder 仍 3 levels |
| P3S-A profile | 参数 40.716M；GMACs@640 57.66；640 b8 **130.59 ms**（V-C3 94.60 ms，更慢）；编码器/decoder 推理显存 5.36 GB → **定位是精度恢复，不是效率** |
| MiTA 覆盖率诊断（CPU） | 128 图 / 383 个小目标：**base 下 59 个（15.4%）小目标在 MiTA 路由中拿到 0 个 token**；`small_recall_micro≈0.44`；2× center-zoom 后零 token 降到 18（4.7%），token 占比 0.71%→2.79%，选中精度 0.81%→3.11%，但 recall 基本不变（0.44→0.43） |
| DA-Zoom（预处理） | 已写 1 页计划（E0/E1 诊断，E2 实现，E3 训练）；尚未训练 |
| 硬件 | 单张 RTX 5070 Ti 16 GB；**当前 P3S-A 占用约 12.5 GB，不要并行起第二个训练** |

**这张诊断的含义**：小目标在 MiTA 的 landmark/top-k 路由里确实是"边缘群体"——15% 连一个 token 都拿不到；
zoom 能提高覆盖与选中精度，但**不提高总体 token recall**。所以"提高小目标 token 覆盖率"是一个
可测量、可优化的结构目标，而不只是加模块。

---

## 1. 为什么值得走结构路线（以及它的风险）

- **一区需要"方法 + 洞察"**：单纯堆模块（LG-MiTA + 预处理）容易被判 incremental；
  结构路线可以回答"**RT-DETR 为什么小目标差、改哪里才补得上**"，这本身就是贡献。
- **风险**：结构改动最容易变成"拍脑袋换 backbone/加分支"，算力开销大、失败率高；
  必须**诊断先行 + 单变量 + 等成本对照**。
- **当前证据的约束**：LG-MiTA 的增益是全面小涨（APS +0.59 / APM +0.45 / APL +0.36），
  **并非小目标专属**；所以结构路线如果主打小目标，要在 APS/AP_tiny 上重新建立证据，
  不能假设 LG-MiTA 天然改善小目标。

---

## 2. RT-DETR 的 6 个小目标结构瓶颈（诊断 → 候选改法）

| # | 瓶颈（机制） | 诊断证据 / 可测指标 | 候选结构改法 | 预期收益 | 成本/风险 |
|---|---|---|---|---|---|
| B1 | **高分辨率细节只到 P3（stride 8）**：小目标在 P3 上仅 2×2 token；C2（stride 4）没进 encoder/decoder | P3F：删 P3 后 APS −4.0；C2 细节支路未补回 | **C2→D3 细节支路 + P3\* 重建**（P3S-A，正在跑）；或 **P2 稀疏分支**（P2 只给 decoder/RoI，encoder 不做 N² 注意力） | APS/AP_tiny 提升 | 中；P2 需控制显存（640 下 P2=25600 token） |
| B2 | **全局上下文只在 P5（stride 32）**：P3/P4 只有 CCFM 局部卷积；AIFI 覆盖不到小目标层 | P4 MiTA（R3）复现定标后 +0.23 n.s.（P4 位置无效）；P3 无 AP 数据 | **LG-MiTA 放在 P3\*/P3 或 D3 细节层**（高效注意力）；或给 P3\* 加局部/跨尺度 MiTA（P3S-A 已在做） | 中；需重新验证 | 中；R3 已示警，不能只凭 16ep |
| B3 | **Query 分配偏向大/中目标**：300 个 queries，query selection 来自 encoder 分类分数 top-k；小目标 token 分数低 → 抢不到 query；DN（100 个）随机抽 GT，小目标占比不足 | 统计 300 query 中匹配小目标的比例、encoder top-k 的层分布、小目标 GT 的 query 覆盖率 | **scale-aware query selection**（按层取 top-k / 小目标 query 组）、提高 num_queries、**小目标 DN**（按面积/小目标重采样 DN query） | APS/召回提升 | 低–中；query 选择要防破坏整体匹配 |
| B4 | **Decoder 采样稀疏**：MSDeformAttn 每层每 level 仅 `num_points=4`；P3 上小目标 2×2 token，采样点容易全落空 | 统计采样点落在小目标框内的比例；增加 num_points 看 APs 变化 | **高分辨率层更多采样点**（如 `num_points=[8,8,4]` 或 `[12,4,4]`）；reference point/offset 初始化；**query-conditioned RoIAlign 精修**（后 2 层 decoder 从 D3/C2 抠特征） | APS 提升 | 低–中；RoI 精修实现量中等 |
| B5 | **监督/匹配被大目标主导**：VFL+GIOU 对每个 GT 等权；小目标数量多但单个贡献小；DETR 的 one-to-one 匹配让小目标梯度稀疏 | 按面积分组看损失/梯度占比；小目标召回/漏检分析 | **小目标 dense auxiliary head**（P3\*/P2 上 YOLO-like 辅助头，训练时用、推理可去掉）；小目标 area-weighted loss；小目标 copy-paste / mosaic | APS 提升明显 | 低–中；dense aux head 需防破坏 DETR 匹配 |
| B6 | **Backbone 下采样丢细节**：C2→C3 stride-2 卷积；anti-alias/高频不足 | 特征可视化/高频能量；C2 细节注入消融 | anti-aliased 下采样、detail stem、HRNet 式多分辨率（成本高、收益可能被 B1 覆盖） | 中 | **高**；暂列低优先 |

> 结论：**B1/B3/B5 最值得先做**（B1 正在做；B3/B5 便宜且可叠加）；B2 需谨慎（R3 前车之鉴）；
> B4 是低风险加分项；B6 最后考虑。

---

## 3. 推荐主线：一条"分辨率—路由—分配"的整合故事

**故事**：RT-DETR 看不见小目标，是因为三件事同时发生：
(1) 细节在 P2→P3 降采样中丢失；(2) 小目标 token 在 MiTA 路由/decoder 采样中挤不进去；
(3) 300 个 query 与 one-to-one 匹配被大/中目标占据。
→ 对应三个结构改造，**LG-MiTA 是"让高分辨率全局上下文可行"的使能器**，预处理（DA-Zoom）是输入级补充。

### 建议的系统（暂名 SO-RTDETR / HR-RTDETR）

1. **细节重建（B1）**：C2→D3 细节支路 + P3\* 重建（**就是 P3S-A**；用 MiTA 的 per-level pool=(8,5)）。
   - 若 P3S-A 16ep 不能恢复（见 Gate A），改走 **P2 稀疏分支 / query-conditioned D3/C2 RoI 精修**。
2. **路由覆盖（B2 的小目标化）**：在 MiTA 路由上加 **coverage / load-balance 损失**（强制 landmark
   覆盖更多 token，降低"零 token 小目标"比例）；router 池化粒度按层可调（已有 per-level pool）。
   - 目标：小目标零 token 率 15.4% → <5%；`small_recall` 0.44 → 更高；看 APS 是否随之上升。
   - 诊断工具：`tools/diagnose_mita_coverage.py`（已有）。
3. **Query/监督分配（B3+B5）**：scale-aware query selection + 小目标 DN + 小目标 dense aux head
   （辅助头只在训练用，不影响推理开销）。
4. **采样/精修（B4）**：高分辨率层 num_points ↑；可选 coarse-to-fine RoI 精修（后 2 层）。
5. **LG-MiTA**：保留在 CCFM/高分辨率层；但在新 baseline（P3S-A）之上重新验证边际增益；
   不再作为"独立卖点"，而是"高效高分辨率上下文 + 可测覆盖率机制"。
6. **预处理（DA-Zoom）**：按 `docs/exp_plan_dazoom_1page.md` 的 E0→E1→E2→E3 走；
   它和 B1/B4 都解决"分辨率"，**最终只能选一个主机制**（或明确分工：DA-Zoom 管输入级极端小目标，
   P3\*/RoI 管特征级）。若 P3S-A/coverage 已够，DA-Zoom 可降级为对照/展望。

### 与现有模块的"非堆叠"要求

- 主方法最多 **1 个核心洞察 + 2–3 个互相支撑的部件**；每个部件必须有独立消融和"去掉它就掉"的证据。
- 所有对比都要在**相同 schedule / 相同初始化控制 / 相同数据管线**下做；有复现底噪（ep15 σ≈0.31）意识。
- 如果结构改动已经把 APS 拉起来，LG-MiTA 与预处理只保留**边际增益显著**的那些。

---

## 4. 分阶段实验与 Gate（按当前单卡现实）

### Phase 0：诊断 + 现有 pilot（现在 → 1 周）

- **E0（运行中）**：P3S-A 16ep（08:44 启动，~16:00 完成）。对比 ep15：
  - V-C3 5-seed 41.90（seed0 41.51）；P3F-A 39.51（APS 20.22）；P3F-B0 39.85。
  - **Gate A**：P3S-A ep15 ≥ **41.3** 且 APS ≥ **23.0** → P3\* 重建有效，可进入 Phase 1；
    若 < 40.5 或 APS < 21.5 → P3\* 重建失败，改走"保留 P3 + P2/RoI/query 分配"路线。
- **E0b（CPU，已有结果）**：MiTA 覆盖率诊断（15.4% 零 token；zoom 降到 4.7%）。
- **E0c（CPU/可并行）**：
  - Query 分配诊断：300 queries 中匹配小目标的比例、encoder top-k 的层分布、小目标 query 覆盖率；
  - 小目标 dense-aux / DN 的可行性检查：在 V-C3 上统计小目标 GT 数、漏检与损失占比；
  - 文献核对（1–2 天）：P2 in DETR、small-object DETR、scale-aware query selection、
    coverage/load-balance loss、DA-Zoom/SAHI/QueryDet/CEASC 等，确认新意边界。
- 输出：`docs/exp_plan_arch_small_object.md`（1 页，含每个候选的 run 配置与 Gate）。

### Phase 1：单点结构改造筛选（2–4 周，~60–120 GPU·h，16ep / 640 / 20% COCO）

在 **P3S-A（若 Gate A 过）或 V-C3（若不过）** 之上，逐个加（一次只加一个，16ep，seed0）：

| 编号 | 改动 | 预期 | 关键指标 |
|---|---|---|---|
| E1 | 已有 P3S-A | 恢复 P3 的 APS | AP / APS / AP_tiny |
| E2 | **coverage-aware router loss**（MiTA 路由覆盖） | 零 token 小目标 ↓、APs ↑ | 零 token 率、small_recall、APs |
| E3 | **scale-aware query selection + 小目标 DN** | 小目标 query 覆盖 ↑、召回 ↑ | query 覆盖率、APs、AR |
| E4 | **小目标 dense aux head**（P3\* 上训练用） | 小目标梯度更密、APs ↑ | APs、收敛速度 |
| E5 | **num_points 提升 / RoI 精修** | 采样更准 | APs、延迟 |
| E6 | **DA-Zoom**（输入级，见 1 页计划） | 极端小目标召回 | APs、延迟、显存 |
| 对照 | V-C3、V-LG2、P3F-A/B0/B1、等 FLOPs 高分辨率/SAHI | — | AP、APS、延迟 |

**Gate 1**：至少 2 项改动在 ep15 上 **APS ≥ 基线 +1.0** 且整体 AP 不降；
且至少一项能做到"参数/延迟可接受"（或明确放弃效率主张）。否则回到诊断/换路线。

### Phase 2：小目标主战场 + 全量 COCO（1–3 个月）

- **小目标数据集**（选 1–2 个）：
  - VisDrone2019-DET（UAV，训练集约 6.5k 图；72ep ≈ 9 h/run，单卡可多 seed）；
  - AI-TOD（tiny，约 2 万图，与 20% COCO 同量级；72ep ≈ 26 h/run）；
  - 或 SODA-A / TinyPerson（按叙事选）。
- 36ep/72ep，3 seeds（主表至少 3 seeds）；对比 SOTA 小目标检测器/方法
  （SAHI、QueryDet、CEASC、高分辨率/超分基线、Dynamic Zoom/AdaZoom 等）。
- 全量 COCO 72ep：**只跑主配置 + 基线**（单卡 157 h/run，必须先算清预算）。
- **Gate 2**：小目标数据集 AP_tiny/APS 显著（≥3σ 或 ≥+1.0）；全量 COCO ≥ 基线 +0.5 AP
  且 APS 明显提升；效率可接受（或有清楚的 Pareto）。

### Phase 3：写作（1–2 个月）

- 目标期刊：TIP / TCSVT / TMM / PR / Information Fusion（CV 路线）；
  若走遥感/UAV 小目标：TGRS / ISPRS（需遥感数据与叙事）。
- 强调：洞察（为什么小目标差）→ 结构改造 → 诊断验证 → SOTA 对比 → 消融/效率。

**算力现实**：单卡 5070 Ti 下，一区级"全量 COCO × 多配置 × 多 seed + 小目标数据集"
约 1000+ GPU·h ≈ 40–60 天。**现实策略**：小目标数据集当主战场（单卡可跑多 seed），
全量 COCO 只保 1–2 个主配置；否则需要多卡/集群或合作。

---

## 5. 风险与红线

| 风险 | 规避 |
|---|---|
| 结构改动只是"多算"（P2/更高分辨率/更多采样点） | 必须与**等 FLOPs/等延迟**基线对比；报告延迟与显存 |
| P3S-A 过拟合/仅 16ep 假象 | 16ep 只看方向；关键改动上 36ep + 多 seed；用复现底噪判断 |
| 一次改太多，归因不清 | 一次只加一个组件；每个组件单独消融；同初始化控制 |
| LG-MiTA 在强结构 baseline 上失去显著边际 | 以"边际增益"为准；不显著就降级为对照 |
| P3\*/P2 显存爆掉 | 先做 640 b8 训练显存测试（P3S-A 已测 ~9.5 GB）；P2 只走 decoder/RoI 或稀疏 token |
| 小目标指标方差大（APS 噪声比 AP 大） | 多 seed + 区间/显著性；看 AP_tiny 与 APs 同时 |
| 全量 COCO 算力不够 | 尽早决定目标期刊/分区；准备多卡或把主表放在小目标数据集 |

---

## 6. 接下来 1 周的具体清单

1. **等 P3S-A 16ep 结果**（约 16:00），按 Gate A 决定 P3\* 是否继续。
2. **CPU（不占 GPU）**：
   - 写一页 `docs/exp_plan_arch_small_object.md`（每个候选 1 个 run + Gate）；
   - 完成 query 分配诊断（小目标 query 覆盖率、encoder top-k 层分布）；
   - 实现 **coverage-aware router loss** 的最小版本（先单测，不训练）；
   - 文献核对：P2 in DETR、small-object DETR、scale-aware query、coverage loss、DA-Zoom/SAHI/QueryDet/CEASC；
   - DA-Zoom E0/E1 诊断（按 1 页计划，CPU，只读 checkpoint）。
3. **等 GPU 空出**：按 Gate 结果排 Phase 1 的 16ep 筛选（每次 1 个改动；先 E2/E3 这类便宜的）。
4. **不要**在 P3S-A 跑完前启动第二个训练；不要在未过 Gate 前直接上全量 COCO/多 seed。

---

## 7. 一页结论

- **能走，而且比"堆模块"更有机会冲一区**，但前提是：**诊断驱动 + 单点结构改 + Gate + 小目标数据集 + 全量 COCO + 多 seed + SOTA 对比**。
- 最值得先做的结构改动：**P3\* 细节重建（进行中）→ MiTA 覆盖率/路由 → query 分配与小目标监督 → 采样/精修**；
  LG-MiTA 归位为"高效高分辨率上下文 + 可测覆盖率"；预处理（DA-Zoom）与结构分辨率二选一为主线，另一个做对照。
- 单卡算力是最大瓶颈：**一区需要 1000+ GPU·h**；若无法扩算力，建议先把目标定在 2 区/小目标数据集主表的 1 区投稿（TGRS 路线需遥感叙事）。
