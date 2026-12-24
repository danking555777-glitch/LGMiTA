# P3-Free HR-LGMiTA 实验计划

> **⏸ 协调状态（2026-12-17 10:14 更新）**：
> 旧队列已收尾：**gs05 = 45.96，gs10 = 45.95**（10:12:20 完成）。P3F 已于 10:12:51 自动恢复：
> `run_p3free_queue.py --phase pilot` 正在跑 **P3F-B0_16e（从 ep1 续跑，ep0 AP 9.26）**，
> 之后自动 B1 → A，再由 `run_p3free_pipeline.py` 接 Gate1 → confirm → Gate2 → seeds。
> **请勿手动重复启动 pilot / pipeline**；需要停止请告诉 4ba77b06（或停掉 waiter PID 28480 及其子进程）。
> 详见 `docs/COORDINATION.md`。

> 版本：v1（2026-12-16）
> 目标路径：**去掉原 P3（C3，stride 8），保留 P4/P5；用 C2（stride 4）细节支路 + P4 上的
> MiTA 跨尺度检索替代 P3 的细节作用；decoder 只使用 P4/P5 两个尺度。**
> 基线环境：640 / 20% COCO / batch 8 / AMP + EMA / workers=0，单卡 RTX 5070 Ti 16GB。

---

## 0. 假设与成功标准

### 0.1 要回答的问题

| 编号 | 问题 | 对应比较 |
|---|---|---|
| Q1 | 去掉 P3 本身会带来多大代价？ | P3F-B0 vs 原版 V-C3 |
| Q2 | C2 细节支路是否补回/提升细节？ | B1/P3F-A vs B0；看 AP、APS |
| Q3 | MiTA 跨尺度注意力是否有效？ | P3F-A vs B1（局部支路同，仅差 MiTA） |
| Q4 | 整体是否真的更省？ | 全模型 latency / peak mem / train s/it / GMACs |
| Q5 | 高分辨率下收益是否更大？ | 1280 版本（1280 下 P3 的 token 代价更大） |

### 0.2 假设

- **H1（细节）**：C2 的 stride-4 细节通过局部卷积 + MiTA 注入 P4 后，APS/APM 可达到或超过原版 P3 的水平。
- **H2（效率）**：删除 P3 的 CCFM 融合和 decoder stride-8 memory，总体算力/显存/训练时间下降；
  C2 细节支路因为通道低（建议 64/96）而不抵消收益。
- **H3（尺度）**：分辨率越高（1280），P3 的低效越明显，P3-free 的效率优势越大。
- **风险假设**：去掉 P3 后，decoder 最细 memory 从 stride 8 变成 stride 16，小目标定位可能变差；
  若如此，需要用“注意力生成的 P3\*”作为回退，而不是强行保 P3。

### 0.3 最终成功标准（不是 pilot 标准）

- 主模型 P3F-A 在 640、36ep、至少 n=3 的相同 schedule 下：
  - **AP 不低于原版 V-C3 均值 − 0.2**（非劣效），且
  - 至少一项效率指标有明显改善（建议门槛：端到端 latency 或 peak memory 下降 ≥10%，或训练 s/it 下降 ≥10%）；
  - 若 AP 能提升 ≥+0.4 则更好，可形成“精度 + 效率”故事。
- 若 AP 提升但效率没有改善，只能作为“新结构”故事，不能宣称效率；需要补容量/参数对照。
- 若 AP 下降 >0.5 或 APS 下降 >1.0，停止主路线，转 P3\* 回退或保留 P3。

---

## 1. 模型变体与实现清单

### 1.1 变体定义

| 代号 | P3 | C2 细节支路 | P4 上 MiTA | 用途 |
|---|---|---|---|---|
| **V-C3** | 有 | 无 | 无（原版 AIFI 在 P5） | 原始基线，已有 5 seed |
| **P3F-B0** | 无 | 无 | 无 | 只去掉 P3，量 Q1 的代价 |
| **P3F-B1** | 无 | D4 → P4 局部融合 | 无 | 量局部细节支路贡献 |
| **P3F-A** | 无 | D4 → P4 局部融合 | 有（KV=[D4,P4]） | 主模型 |
| **P3F-A-P3\*** | 无（原 C3 不用） | D3 生成注意力 P3\* | 有 | 仅在 APS 掉点时启用 |

### 1.2 实现前必须完成的改动

1. **Backbone**：`PResNet.return_idx` 从 `[1,2,3]` 改为 `[0,2,3]`，返回 C2/C4/C5；
   C3 内部仍会被计算（C4/C5 依赖它），但不作为 encoder 特征输出。
2. **Encoder**：`in_channels` 改为 `[1024, 2048]`，`feat_strides=[16,32]`，`use_encoder_idx=[1]`
   （P5 AIFI，P5 的 Transformer 保留）；CCFM 只保留 P4+P5 top-down 和 P4→P5 bottom-up 两个融合块。
3. **Detail Branch**：C2 → 1×1 降维（C_d=64，备选 96）→ 2 个轻量局部卷积块 → D；
   D 下采样 4× 得到 D4（stride 16），与 P4 对齐。
4. **Detail Fusion**：新增 `DetailFusionBlock`，实现
   `P4¹ = CSPRep(concat(P4,D4)) + γ₁·s₁·MiTA_cross(Q=P4, KV=[D4,P4])`；
   支持 `detail_enabled`、`use_mita_global` 开关，以便精确构造 B0/B1/A。
5. **Decoder**：`num_levels=2`，`feat_channels=[256,256]`，`feat_strides=[16,32]`；
   删除 P3 memory 和对应 `fpn_blocks`/`pan_blocks`。
6. **日志**：每个 epoch 记录 γ₁、MiTA 全局分支梯度范数、detail branch 梯度范数；
   确认 γ₁ 初始为 0 但能拿到非零梯度。
7. **兼容性**：新模型与旧 3-level checkpoint 的 encoder/decoder 不严格兼容；
   建议只加载 PResNet 预训练权重，新模块随机初始化后训练。若做 warm-start，只加载
   C4/C5、P5 AIFI、P5 相关的可匹配权重，禁止把旧 P3/decoder 权重硬塞进来。

### 1.3 训练前 smoke test（Phase 0）

- 640、batch 8 / batch 2，forward + backward 各一次，检查无报错、输出 shape；
- 1280、batch 1，forward + backward，检查显存；
- 检查 encoder 输出只有 2 个 level，decoder 正常；
- 检查 `gamma` 和 detail branch 参数梯度非零、无 NaN；
- 统计参数量、GMACs、latency、peak memory；
- 建议先跑 1 个 epoch 看训练时间是否接近预期（约 26 min/epoch 量级）。

**Phase 0 Gate**：形状、梯度、显存、训练时间全部可接受后，才允许进入 Phase 1。

---

## 2. 基线与评价指标

### 2.1 基线

- **640 pilot 基线**：现有 V-C3（非退火 36ep、5 seeds）的 **ep15 AP = 41.90 ± 0.36**。
  因为 16ep 非退火 pilot 与旧 36ep 轨迹的前 16 个 epoch 使用同一恒定学习率，可直接比较 ep15。
- **640 正式基线**：Phase 2 使用已排队的 V-C3 anneal36 seed0（当前队列在 12 月 20 日左右产出），
  以及后续 seeds 1/2（需要时补）。
- **1280 基线**：已有 24ep 结果 43.6（vanilla）/43.3（MiTA），36ep 结果 44.7/44.6（n=1）；
  若 schedule 不一致，1280 阶段需要同 schedule 的基线 run。

### 2.2 指标

- 精度：AP、AP50、AP75、**APS、APM、APL**；
- 效率：参数量、GMACs、640/1280 端到端 latency、batch 1/2 的 peak memory、训练 s/it；
- 诊断：γ₁ 轨迹、MiTA 权重/路由覆盖率（若开启可视化）、detail branch 梯度范数；
- 所有精度表使用 **full val2017**，禁止用训练期子集 val 做判断。

---

## 3. 分阶段实验

### Phase 0：实现、smoke、profile（约 1–2 GPU·h）

- 完成 1.2 的代码改动与 1.3 的检查；
- 产出：参数/GMACs/latency/显存表，确认删除 P3 后的新增 C2 支路没有把成本吃回去；
- 不产生精度结论。

**Gate 0**：smoke test 通过；640/1280 均可训练；训练时间可接受。

### Phase 1：16ep 非退火 pilot（seed 0，21 GPU·h）

运行配置（估）：
- P3F-B0：3.5–7 GPU·h
- P3F-B1：3.5–7 GPU·h
- P3F-A：3.5–7 GPU·h
- 对照：使用现有 V-C3 ep15（41.90 ± 0.36），不新跑基线

**操作**：使用与现有非退火 36ep 基线相同的优化器/LR（恒定 1e-4），跑 16ep；
每个 epoch 记录 AP 与 ε；all runs seed 0、workers=0、AMP+EMA。

**Gate 1（只做粗筛，不做最终结论）**：
- P3F-A 的 ep15 AP ≥ 41.6（基线 −0.3），且 **A ≥ B0 − 0.2**，则进入 Phase 2；
- 若 A 比基线低 0.7 以上，先检查：γ 是否一直为 0、细节支路梯度是否存在、
  P4+P5 融合是否把细节冲掉；不要直接加训练；
- 若 APS 已经出现明显下降（建议看 full-val 的 APS 趋势），提前准备 P3\* 回退。
- 注意：16ep 排名噪声大，Phase 1 只决定“是否值得进 36ep”，不写进论文。

### Phase 2：36ep 退火确认（seed 0，约 31 GPU·h）

运行：
- P3F-B0，36ep annealed（`optimizer_anneal_36e.yml`，milestones [24,32]）
- P3F-A，36ep annealed
- 对照：V-C3 anneal36 seed0（当前旧队列产出；若未产出则补跑）

**Gate 2**（在 ep35 的 full-val）：
- **A vs V-C3**：AP 不低于基线 −0.2；且满足以下至少一项：
  - AP ≥ 基线 +0.3；或
  - 端到端 latency / peak memory / 训练 s/it 至少有 10% 改善；
- **A vs B0**：A 的 AP ≥ B0，APS 不差于 B0（说明细节支路确实在工作）；
- **A vs B1**：MiTA 分支没有让 AP 明显变差（B1 若只在 Phase 1 跑过，可用趋势判断）；
- 若 A 的 AP 掉超过 0.5，或 APS 掉超过 1.0：停止，先做 P3\* 回退或检查 MiTA/局部融合。
- 若 A 的 AP 持平但效率明显改善：可定位为“高效 P3-free 变体”，继续 Phase 3 的
  AP 非劣效检验；论文故事不是“涨点”，而是“同等精度、更低代价”。
- 若 A 的 AP 明显提升而效率没有改善：检查是否只是参数增加导致，补容量对照。

### Phase 3：扩展到 n=3（seed 1/2，约 63 GPU·h）

仅在 Phase 2 通过后执行：
- P3F-A seeds 1,2（36ep annealed）
- V-C3 anneal seeds 1,2（36ep annealed；若旧队列只跑了 seed0，需要补）

**Gate 3**：
- 计算配对 ΔAP、sd、t 值与 95% CI；
- 若 ΔAP ≥ +0.35 且方向一致（至少 3/4 为正）→ 进入 1280 阶段；
- 若 ΔAP 在 +0.1~+0.35 且效率改善明确 → 可做“高效变体”论文，但精度主张降级；
- 若 ΔAP ≤ 0 → 不进入高分辨率阶段，考虑回退 P3\* 或关闭 P3-free 路线。

### Phase 4：消融（按需，Phase 2 通过后做，约 30 GPU·h）

优先级从高到低，每次只改一个变量：

| 消融 | 目的 |
|---|---|
| P3F-B1（D 局部、无 MiTA）36ep | 分离 MiTA 与局部支路的贡献；若 Phase 1 已跑，补 36ep |
| C_d=64 vs 96 | 细节支路容量/成本 |
| local blocks=1 vs 2 | P4 局部融合深度 |
| MiTA `global_scale` 0.1 vs 0.5 | 注入强度（继承此前 dose 思路） |
| P4↔P5 top-down 加门控残差 | 是否减少细节被 P5 融合冲掉 |
| P3\* 回退 | 仅在 APS 掉点时测试；decoder 恢复 3 levels |

消融以 16ep pilot 为优先，只有会写进主表的变量才补 36ep。

### Phase 5：1280 高分辨率（Phase 2/3 通过后，约 70 GPU·h）

- 先 profile 不训练：C2 在 1280 下 102,400 token，C_d=64 的特征图/显存；
- 运行 P3F-A 1280 / 24ep annealed / seed0；
- 需要时补 1280 / 24ep 的对照（同 schedule 基线）；
- 重点看：
  - 1280 的 AP 是否不低于原版 24ep 基线（43.6 / 43.3）；
  - APS 是否受益于 C2 细节支路；
  - 端到端 latency/显存是否比原版 P3 版本更低（这是该路线最大的潜在卖点）；
- 1280 若 OOM：先减 batch 到 1 + accumulate，或把 C_d 降到 64、detail blocks 降到 1；
  不要直接加更多 GPU（当前只有一个 16GB 卡）。

### Phase 6：全量 COCO（可选，后期）

- 只有 640 n=3 和 1280 均通过后才值得投入；
- 参考已有判断：二区需要全量 COCO，但先用 20% 筛选，不提前烧 150 GPU·h。

---

## 4. 预算

| 阶段 | 内容 | 估 GPU·h |
|---|---|---:|
| Phase 0 | 实现、smoke、profile | 1–2 |
| Phase 1 | 16ep pilot ×3（B0/B1/A） | 21 |
| Phase 2 | 36ep annealed ×2（B0/A） | 31 |
| **MVP 小计** | 到 Phase 2 | **53–54** |
| Phase 3 | 640 n=3 扩展（4 个新 run） | 63 |
| Phase 4 | 消融（2–4 个 36ep 等价 run） | 30–60 |
| Phase 5 | 1280 A + 同 schedule 对照（2×24ep） | 70 |
| **完整小计** | 到 1280 | **约 216–247** |
| Phase 6 | 全量 COCO | 150–240（未计入） |

> 说明：36ep 640 按 15.7 GPU·h/run 估（当前实测 15.69h/run，workers=0）；
> 16ep 按 7 GPU·h/run 估；1280 24ep 按约 35 GPU·h/run 估，C2 支路和 P3 删除后的实际值
> 需在 Phase 0/1280 profile 后修正。

---

## 5. 与当前训练队列的关系

- 当前旧路径队列（`--phase next`）约 9 个 run、126 GPU·h，预计 12-22 凌晨完成；
  其中 V-C3 anneal36 seed0 是 Phase 2 对照，不要丢。
- **Phase 0 可以在队列进行时做**：代码改动、CPU 检查；GPU 上的 smoke/profile 需要等
  当前 run 结束后的空档，或短暂停顿，避免和训练抢卡。
- 正式训练有两种选择：
  1. **不打断**：让旧队列跑完（12-22），12-23 开始 Phase 1；旧方向的 solidify/anneal
     数据也保留完整。
  2. **新路径优先**：等当前 V-LG2_gs05 完成后，通过队列停止/暂停机制停掉后续 8 个 run，
     释放 GPU 给新路径；不要直接 kill 正在跑的 run。之后如需旧方向，可从 checkpoint 恢复。
- 建议先完成代码与 smoke，再决定是否抢占 GPU；本计划不要求在训练中修改队列。
- 磁盘：当前 E: 剩余约 53 GB，`output/` 约 72 GB（checkpoint 58 GB）。新 run 开始前
  先确认每个 run 的 checkpoint 大小；只保留 last/best，必要时归档旧路径的低价值 checkpoint，
  不要删除旧基线的 last/best（Phase 2/3 还要用）。

---

## 6. 风险与回退

| 风险 | 表现 | 处理 |
|---|---|---|
| P3 删除导致小目标下降 | APS 下降 >1.0 | 启用 P3\*（注意力生成 stride-8 细节层）；或保留 P3 作对照 |
| 细节支路没学到 | γ₁ 长期为 0、梯度为 0、A≈B0 | 检查 γ/梯度；可改局部支路为主、MiTA 为辅；必要时输出不零初始化 |
| 高分辨率 OOM | 1280 batch 1 OOM | 降低 C_d、detail blocks；梯度检查点；batch=1 + accumulate |
| 计算反而更贵 | C2 支路开销抵消 P3 删除收益 | 降通道/用 depthwise；减少 detail blocks；必要时去掉 C2 支路 |
| 结论只是参数/容量效应 | A 比 V-C3 参数多很多 | 报告参数差；补 B0/B1；论文以效率或非劣效为主，不夸大 |
| 单 seed 假象 | 与既有复现底噪 0.31 同级 | Phase 1 只做粗筛；Phase 2/3 必须多 seed 或受控初始化 |
| 训练期 val 指标不可信 | 20% 子集 val 偏差 | 所有结论用 full val2017 |

---

## 7. 结果记录模板

每完成一个 run，在下面表中追加（建议同时更新 `docs/PROGRESS.md` 的当前状态）：

| run | schedule | seed | AP | APS | APM | APL | params | GMACs | latency | peak mem | s/it | γ₁ 终值 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V-C3 anneal36 | 36ep anneal | 0 | | | | | | | | | | — |
| P3F-B0 | 36ep anneal | 0 | | | | | | | | | | — |
| P3F-B1 | 36ep anneal | 0 | | | | | | | | | | — |
| P3F-A | 36ep anneal | 0 | | | | | | | | | | |
| P3F-A | 36ep anneal | 1 | | | | | | | | | | |
| P3F-A | 36ep anneal | 2 | | | | | | | | | | |
| P3F-A-P3* | 36ep anneal | 0 | | | | | | | | | | |

**决策记录**：

- Gate 1（16ep pilot）日期：______；A ep15：______；结论：______
- Gate 2（36ep seed0）日期：______；A vs V-C3 ΔAP：______；效率：______；结论：______
- Gate 3（n=3）日期：______；ΔAP：______；CI：______；结论：______
- 下一步：______

---

## 8. 执行记录

### 2026-12-17：Phase 0 完成（smoke + profile）

- 代码：新增 `src/zoo/rtdetr/p3free.py`（`DetailBranch`、`DetailFusionBlock`、
  `HybridEncoderP3Free`），在 `src/zoo/rtdetr/__init__.py` 注册；新增
  `configs/rtdetrv2/include/rtdetrv2_r50vd_p3free.yml` 以及三个 640/36ep anneal 配置：
  `..._p3f_b0_36e_anneal.yml`、`..._p3f_b1_36e_anneal.yml`、`..._p3f_a_36e_anneal.yml`。
- Smoke test：`tests/test_p3free_forward.py` 通过（B0/B1/A 640 前向+反向；
  A 1280 前向）；A 的 `gamma=0` 且有非零梯度。
- 推理 profile（`tools/profile_p3free.py`，batch1 640/1280，batch8 640，eval）：
  | run | params | 640 b1 | 640 b8 | 1280 b1 |
  |---|---:|---:|---:|---:|
  | V-C3 | 42.891M | 28.95 ms | 105.60 ms | 51.97 ms |
  | P3F-B0 | 37.425M | 21.81 ms | 75.43 ms | 42.40 ms |
  | P3F-B1 | 39.003M | 21.67 ms | 81.57 ms | 46.32 ms |
  | P3F-A | 39.810M | 18.47 ms | 87.44 ms | 46.98 ms |
  （GPU 空闲、无并行训练时的单次测量；A 的 640 b1 波动较大，以复测为准。）
- Conv/Linear GMACs（`tools/count_macs_p3free.py`，不包含注意力 matmul）：
  - 640：V-C3 67.95 → P3F-B0 43.87 → B1 47.18 → A 48.67；
  - 1280：V-C3 266.79 → P3F-A 189.79。
- 说明：旧路径队列（V-LG2_gs10 之后）已停止，GPU 转给 P3-free 实验；
  `V-C3_anneal36` 尚未产出，已加入 Phase 2（confirm）队列的基线 run。
- Phase 1 pilot 已启动（B0 → B1 → A，16ep，seed0，非退火前缀，输出
  `output/20pct/p3free_pilot/`）。
- 自动流水线：`tools/run_p3free_pipeline.py`（后台）等待 pilot 完成后按 Gate 1
  自动进入 confirm；Gate 2 通过后自动进入 seeds；决策写入
  `output/20pct/logs/p3free_pipeline_decisions.json`。旧路径队列已停止，GPU 空闲后
  已由新路径独占。
- 注意：pilot 启动时曾发现旧 `run_queue.py --phase next` 被外部重新拉起，已停止该旧队列
  及其 gs10 训练；旧路径后续需要时再单独恢复。

### 2026-12-18 04:06：Phase 1 pilot 完成，Gate 1 **未通过** → pipeline 停止

- 旧队列 gs10 于 12-17 10:12 完成（45.95）；waiter `run_p3free_after_gs10.py` 于 10:12:51
  自动启动 pilot；B0（5.77h）、B1（6.01h）、A（6.12h）依次完成，04:06:39 全部结束。
- 三个 pilot 的 ep15 结果（full val2017；对照 V-C3 5-seed ep15 = **41.90 ± 0.36**）：

  | run | 定义 | ep15 AP | AP50 | AP75 | APS | APM | APL | ΔAP vs V-C3 |
  |---|---|---:|---:|---:|---:|---:|---:|---:|
  | P3F-B0 | 只去 P3 | **39.85** | 57.13 | 42.93 | 20.10 | 44.42 | 58.31 | **−2.05** |
  | P3F-B1 | 去 P3 + C2 细节支路 | **39.37** | 56.50 | 42.35 | 20.39 | 44.12 | 56.98 | **−2.53** |
  | P3F-A | 去 P3 + 细节 + P4 MiTA | **39.51** | 56.66 | 42.61 | 20.22 | 44.22 | 56.87 | **−2.39** |
  | V-C3（5-seed 均值） | 原版 | 41.90 | 58.55 | 45.25 | 24.14 | 45.94 | 58.28 | — |

  对照单 seed：V-C3 seed0 ep15 = 41.51（B0 −1.66、B1 −2.14、A −2.00 vs seed0）。

- **Gate 1 判定**（`p3free_pipeline_decisions.json`）：
  `a_ge_baseline_minus_0.3 = false`（39.51 < 41.60）；
  `a_ge_b0_minus_0.2 = false`（39.51 < 39.65）→ **pass = false**，pipeline 在 Gate 1 停止，
  **confirm 与 seeds 未运行**。
- **读法**：
  1. 去掉 P3 的代价约 **−2.0 AP**（B0 39.85 vs 41.90），远超 Gate 1 允许的 −0.3；
     损失集中在 **APS 20.10 vs 24.14（−4.0）**，AP75 也 −2.3。
  2. C2 细节支路没有补回精度（B1 比 B0 还低 −0.48）；P4 MiTA 只比 B1 高 +0.14，
     仍比 B0 低 −0.34。也就是说，**细节支路 + P4 MiTA 没能替代 P3 的小目标信息**。
  3. 效率优势是真实的量级（GMACs 67.95→48.67，640 b8 延迟 105.6→87.4 ms，待空载复测），
     但换不回 2 AP 的精度损失，不符合"非劣"目标（允许 −0.2）。
- **结论**：P3-free HR-LGMiTA 作为主路线 **不成立**；pipeline 已按设计停止。
  是否继续（改成保留 P3 的轻量方案 / 回到旧 LG-MiTA 线 / 其他）待用户决定。
