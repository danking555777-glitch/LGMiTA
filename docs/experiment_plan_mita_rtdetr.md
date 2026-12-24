# MiTA in RT-DETR：实验设计规划

> 目标：在单卡（16 GB）条件下，系统评估 MiTA 在 RT-DETR 中的两个落点：
> 1. AIFI self-attention（已完成）
> 2. CCFM 的跨尺度融合块（本规划的增量）
>
> 约束：20% COCO 训练集，640 / 1280 输入，RT-DETR-R50，8 epoch 先筛选，24 epoch 做最终对比。

---

## 0. 已有基线与预算事实

### 0.1 已有 pilot 结果（8 epoch，seed 0，native RT-DETR recipe）

| 实验 | 分辨率 | 训练 val | AP | 说明 |
|---|---:|---|---:|---|
| `640_vanilla` | 640 | full val2017 | 36.7 | AIFI vanilla + CCFM CNN |
| `640_mita` | 640 | full val2017 | **37.9** | AIFI MiTA + CCFM CNN |
| `1280_vanilla` | 1280 | 1k 子集 | 39.4 | 训练期 val 子集 |
| `1280_mita` | 1280 | 1k 子集 | 39.5 | 训练期 val 子集 |
| `1280_vanilla` | 1280 | full val2017 | 37.4 | 训练后 full-val eval |
| `1280_mita` | 1280 | full val2017 | 37.3 | 训练后 full-val eval |

日志：`output/20pct/logs/{640,1280}_{vanilla,mita}.log`；full-val 评估：`output/20pct/logs/eval_1280_*_fullval.log`。

**解读：**
- 640 上 AIFI-MiTA 比 vanilla 高约 1.2 AP，值得继续。
- 1280 上 8 epoch 的差异在噪声内（full val 37.3 vs 37.4），不能据此判断 MiTA 无效。
- 这说明 8 epoch 只能做“筛选”，不能下最终结论。

### 0.2 时间预算（单卡，实测）

| 分辨率 | batch | iters/epoch | time/iter | 8 epoch | 24 epoch |
|---|---:|---:|---:|---:|---:|
| 640 | 8 | 2957 | ~0.30 s | ~2 h | ~6 h |
| 1280 | 2 | 11828 | ~0.30 s | ~8 h | ~24 h |

评估 full val 额外约 5–15 分钟/次。所有时间按“顺序跑、无并行”估算。

---

## 1. 研究问题与假设

### RQ1：把 `fpn_blocks[0]`（C5+C4 → F4）的 CNN 融合换成 MiTA，能否在同等或更低成本下提升 AP？

### RQ2：如果 AP 提升，是来自“全局注意力融合”，还是仅仅来自容量/参数增加？

### RQ3：MiTA 融合的收益是否随分辨率增加？640（N=3200 token）vs 1280（N=12800 token）。

### RQ4：MiTA 的哪些组件重要？landmark 数 M、top-k K、level embedding、FFN、层数。

### RQ5：块级与端到端的 latency / peak memory 代价是多少？是否存在 AP–latency Pareto 优势？

### 假设

- **H1**：640 上，CNN 融合已经很强；MiTA 融合可能与 CNN 持平或略降，除非加 FFN/level embedding。
- **H2**：1280 上，token 数增长 4 倍，全局融合更可能带来收益；但显存和时间也增长约 4 倍。
- **H3**：AIFI-MiTA 与 fusion-MiTA 可能有互补性；需要 2×2 因子实验区分主效应和交互。
- **H4**：容量匹配的 CNN 对照可能缩小差距；必须加入 `CSPRep-1block` / `CSPRep-2block` 对照，才能声称“MiTA 本身有效”。

---

## 2. 变量与控制

### 2.1 自变量

| 变量 | 取值 |
|---|---|
| AIFI | vanilla / MiTA |
| CCFM `fpn_blocks[0]` | CNN（CSPRep）/ MiTA |
| MiTA 融合变体 | attention-only / +FFN(1024) / +FFN(2048) / 2 layers |
| 分辨率 | 640 / 1280 |
| M（landmark 数） | 25 / 49 / 64 |
| K（top-k） | 16 / 32 |

### 2.2 必须保持不变的量

- 训练集：同一 20% COCO split
- 验证：640 用 full val2017；1280 训练期用 1k 子集，最终 full val2017
- 优化器：AdamW，lr 1e-4 / backbone 1e-5，wd 1e-4，clip 0.1
- batch：640 总 8；1280 总 2（OOM 时 1 + accumulate 2）
- epoch：筛选 8，最终 24
- AMP + EMA：开
- Decoder：MSDeformAttn，6 层，300 query，不改
- Loss：native RT-DETR VFL + L1 + GIoU；如果做 controlled 对照，再单独用 `DetrCriterion`
- 数据增强：与现有 20pct 配置一致
- seed：筛选 seed 0；最终主结果 seed 0/1/2

### 2.3 2×2 因子设计（640，8 epoch 筛选）

| run | AIFI | fusion | 目的 |
|---|---|---|---|
| B00 | vanilla | CNN | 纯 RT-DETR 基线（已有 `640_vanilla`） |
| B10 | MiTA | CNN | AIFI-MiTA 基线（已有 `640_mita`） |
| B01 | vanilla | MiTA | 单独看 fusion-MiTA 的作用 |
| B11 | MiTA | MiTA | 组合效果 / 交互 |

这个 2×2 是本规划的核心：**只有 B01 和 B11 都跑，才能判断 fusion-MiTA 的增益是否依赖 AIFI-MiTA。**

---

## 3. 实现规划

### 3.1 新增模块：`MiTAFusionBlock`

位置建议：`src/zoo/rtdetr/mita_fusion.py`。

输入：

```text
x_high: [B, 256, H, W]   # up2(P5)，已对齐到 S4 分辨率
x_low:  [B, 256, H, W]   # S4
```

流程：

```text
1. 各自加 2D sine position embedding
2. 各加一个可学习 level embedding（2 × 256）
3. flatten 成 N = 2HW 个 token，concat
4. 可选：Linear(256,256) 或直接使用（通道相同则不加）
5. MiTA self-attention（M landmarks，K top-k）
6. residual + LayerNorm
7. 可选 FFN(1024/2048) + residual + LayerNorm
8. 取 S4 那一半 token（或两半线性合并）→ [B, 256, H, W]
9. 输出投影零初始化，接入初期近似 identity（只保留 S4 residual）
```

关键实现点：

- `MiTASelfAttention` 目前只接受单个 `spatial_shape`（`src/zoo/rtdetr/mita_self_attention.py:179`），需要扩展为 `spatial_shapes` 列表，或对两个 level 分别调用后 concat。
- `_pool_tokens` 已支持多尺度 `spatial_shapes`（`mita_self_attention.py` 内部），但 `MiTASelfAttention.forward` 这条路径要改。
- 输出必须是 `[B, 256, H, W]`，与 `fpn_blocks[0]` 原输出完全一致；否则 `fpn_blocks[1]`、`pan_blocks` 和 decoder 的 `spatial_shapes` 会错位。
- 1280 时 N=12800，`MiTASelfAttention` 会生成 `[B,H,M,N]` 和 `[B,H,N,M]` 中间量；建议参考 `mita_attention.py` 的 landmark/query chunk 实现，避免 OOM。
- 输出零初始化 + S4 residual，保证 training 初期不破坏已收敛的 query。

### 3.2 新增配置开关

建议在 `HybridEncoder` 增加：

```yaml
HybridEncoder:
  attn_type: mita          # AIFI，已有
  fuse_type: mita          # cnn | mita，新增
  fuse_blocks: [0]         # 先只换 fpn_blocks[0]
  fuse_layers: 1
  fuse_ffn: 1024           # 0 表示 attention-only
  fuse_level_embed: true
  fuse_pool_size: 5        # M=25
  fuse_topk: 16
  fuse_residual: true
  fuse_zero_init: true
```

### 3.3 单元测试

1. **Shape test**：640/1280，batch 1/8，forward 输出 `[B,256,H,W]`。
2. **Backward test**：所有新增参数都有梯度，无 NaN。
3. **Identity test**：`fuse_zero_init=True` 时，输出接近 S4 residual；训练 1 step 后 loss 正常。
4. **Overfit test**：固定 1 个 batch，训练 50 step，loss 明显下降。
5. **Profile test**：forward / forward+backward latency、peak memory，batch 8@640、batch 2@1280。

---

## 4. 实验矩阵

### Phase 0：块级 profiling（不训练，~1–2 h）

| 编号 | 对象 | 分辨率 | 指标 |
|---|---|---|---|
| P0 | CSPRep（原 `fpn_blocks[0]`） | 640/1280 | latency, peak mem, params, GMACs |
| P1 | MiTA attention-only | 640/1280 | 同上 |
| P2 | MiTA + FFN(1024) | 640/1280 | 同上 |
| P3 | MiTA + FFN(2048) | 640/1280 | 同上 |
| P4 | 2× MiTA + FFN(1024) | 640/1280 | 同上 |

**Gate 0**：如果 P2 在 640 的 forward+backward latency > 1.5× P0，或 1280 OOM，则先优化 chunk/减少 M/K，再进入训练。

### Phase 1：640，8 epoch 筛选（新增 ~6 h + 已有 4 h）

| 编号 | 配置 | AIFI | fusion | 目的 |
|---|---|---|---|---|
| B00 | `640_vanilla_8e` | vanilla | CNN | 已有基线 |
| B10 | `640_mita_8e` | MiTA | CNN | 已有基线 |
| B01 | 新 `640_vanilla_fusion_8e` | vanilla | MiTA+FFN(1024) | 单独 fusion 效应 |
| B11 | 新 `640_mita_fusion_8e` | MiTA | MiTA+FFN(1024) | 组合效应 |
| B11a | 新 `640_mita_fusion_attn_8e` | MiTA | MiTA attention-only | 容量/效率上界 |

**Gate 1**：
- B11 的 8ep AP 不低于 B10 − 0.3，且块级 latency ≤ 1.5× P0 → 进入 24 epoch。
- 如果 B11 掉点 > 1 AP：先加 level embedding / FFN / residual，再试 M=49；不要直接放弃。

### Phase 2：640，24 epoch 最终对比（~18–24 h）

| 编号 | 配置 | 目的 |
|---|---|---|
| B00-24 | `640_vanilla_24e` | 最终基线 |
| B10-24 | `640_mita_24e` | AIFI-MiTA 最终 |
| B11-24 | `640_mita_fusion_24e` | 主方法候选 |
| B01-24 | `640_vanilla_fusion_24e`（可选） | 归因 |

主结果用 **last checkpoint**；`best.pth` 只作为诊断，避免在 full val 上选模型造成乐观偏差。

### Phase 3：1280，8 epoch 筛选（新增 ~16 h + 已有 16 h）

| 编号 | 配置 | 目的 |
|---|---|---|
| B00-1280 | 已有 | 1280 基线 |
| B10-1280 | 已有 | AIFI-MiTA 基线 |
| B11-1280 | 新 `1280_mita_fusion_8e` | 高分辨率 fusion |
| B01-1280 | 新 `1280_vanilla_fusion_8e`（可选） | 归因 |

**Gate 2**：
- B11-1280 的 full-val AP ≥ B10-1280 + 0.5，或同等 AP 下 latency 低 ≥15% → 进入 24 epoch。
- 如果 OOM：batch 1 + accumulate 2；或先降 M/K、加 chunk。

### Phase 4：1280，24 epoch 最终（~48–72 h，按预算取舍）

优先跑：

1. B10-1280-24（AIFI-MiTA 基线）
2. B11-1280-24（fusion 主方法）
3. B00-1280-24（必要时）

1280 24ep 单次约 24 h，三次约 3 天；如果预算紧，可用 12 epoch 做中间对比，并在论文中明确 schedule。

### Phase 5：消融（640，8 epoch 为主，~20–30 h）

| 消融 | 设置 | 目的 |
|---|---|---|
| A1 容量匹配 | CSPRep-0/1/2 blocks vs MiTA-attn/+FFN | 排除“只是参数变多” |
| A2 FFN | attention-only / FFN1024 / FFN2048 / 2 layers | 容量 vs 成本 |
| A3 M/K | M=25/49/64，K=16/32 | 路由宽度 |
| A4 level embedding | 开/关 | 多尺度位置信息是否重要 |
| A5 融合位置 | `fpn_blocks[0]` only / +`fpn_blocks[1]` / +`pan_blocks` | 哪一层最值得换 |
| A6 融合方式 | self-attn（concat tokens）vs cross-attn（S4 query × S5+S4 KV） | 结构选择 |
| A7 seeds | B11-24 seed 0/1/2 | 方差 |

### 容量匹配对照（非常关键）

`fpn_blocks[0]` 原始 CSPRep：**2.23M 参数，3.57 GMACs @640**。不同 MiTA 变体的容量并不相同：

| 变体 | 参数量 | 640 GMACs | 说明 |
|---|---:|---:|---|
| CSPRep-0block | 0.26M | 0.42 | 只有两个 1×1，容量对照 |
| CSPRep-1block | 0.92M | 1.47 | 接近 MiTA+FFN 参数 |
| CSPRep-2block | 1.58M | 2.52 | 接近 MiTA+FFN MACs |
| CSPRep-3block（原版） | 2.23M | 3.57 | 基线 |
| MiTA attention-only | 0.26M | 0.95 | 效率上界 |
| MiTA + FFN1024 | 0.79M | 2.63 | 推荐主候选 |
| MiTA + FFN2048 | 1.31M | 4.30 | 容量更大 |
| 2× MiTA + FFN1024 | 1.58M | 5.25 | 参数接近 CSPRep-2block |

**结论写法**：
- 如果 MiTA+FFN 赢 CSPRep-1block（参数接近），可以说“注意力融合本身有效”。
- 如果只赢 CSPRep-3block 但输给 CSPRep-2block（MACs 接近），更可能是容量/FLOPs 效应，不能过度声称。

---

## 5. 指标与判定

### 5.1 检测指标（full val2017）

- AP、AP50、AP75
- APS、APM、APL
- AR@1/10/100

### 5.2 效率指标

- 参数量
- GMACs / GFLOPs（block 级 + 端到端）
- latency：batch 1 / batch 8（640），batch 1 / batch 2（1280）
- peak GPU memory
- 训练时间 / epoch

### 5.3 收敛指标

- 每 epoch AP（640 full val；1280 子集 + 最终 full val）
- loss 分项：VFL / bbox / GIoU / aux / DN
- 是否出现 NaN、梯度爆炸、OOM

### 5.4 判定门槛

| 阶段 | 通过条件 |
|---|---|
| Gate 0 | 640 block latency ≤1.5× CSPRep；1280 不 OOM |
| Gate 1 | 8ep AP ≥ B10 − 0.3；否则先修实现/加容量 |
| Gate 2 | 24ep AP ≥ B10 + 0.5，或同 AP latency −15% |
| Gate 3 | 1280 8ep AP ≥ B10-1280 + 0.5，或同 AP latency −15% |
| 最终 | 2 seeds 均值提升 > 标准差，才可声称显著 |

---

## 6. 结果表模板

### 表 1：主结果（640/1280，24 epoch，full val）

| Method | Res | AIFI | Fusion | AP | AP50 | AP75 | APS | APM | APL | Params | GMACs | Latency | Peak Mem |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RT-DETR-R50 | 640 | vanilla | CNN | | | | | | | | | | |
| + AIFI-MiTA | 640 | MiTA | CNN | | | | | | | | | | |
| + Fusion-MiTA | 640 | MiTA | MiTA+FFN | | | | | | | | | | |
| RT-DETR-R50 | 1280 | vanilla | CNN | | | | | | | | | | |
| + AIFI-MiTA | 1280 | MiTA | CNN | | | | | | | | | | |
| + Fusion-MiTA | 1280 | MiTA | MiTA+FFN | | | | | | | | | | |

### 表 2：消融

| Ablation | AP | APS | Params | GMACs | Latency | 结论 |
|---|---:|---:|---:|---:|---:|---|
| CNN-3block（原版） | | | | | | |
| CNN-1block（参数匹配） | | | | | | |
| CNN-2block（MACs 匹配） | | | | | | |
| MiTA-attn | | | | | | |
| MiTA+FFN1024 | | | | | | |
| MiTA+FFN2048 | | | | | | |
| M=25 / 49 / 64 | | | | | | |
| K=16 / 32 | | | | | | |
| level embed on/off | | | | | | |
| fpn[0] / +fpn[1] / +pan | | | | | | |

### 图

1. 架构图：标出 AIFI-MiTA 与 fusion-MiTA。
2. AP–epoch 曲线：B00/B10/B11（640 和 1280）。
3. AP–latency Pareto：CNN-0/1/2/3 vs MiTA-attn/+FFN。
4. 可视化（可选）：landmark 分配、top-k token 位置、F4 特征响应。

---

## 7. 实施顺序（建议）

### Week 1
1. 实现 `MiTAFusionBlock` + 多尺度 `spatial_shapes` 支持。
2. 单元测试 + 1-batch overfit。
3. Phase 0 profiling。
4. 640 8ep：B01、B11、B11a。

### Week 2
1. 分析 640 8ep；决定是否进入 24ep。
2. 640 24ep：B00、B10、B11。
3. 启动 1280 8ep：B11-1280。

### Week 3
1. 1280 8ep 分析；决定是否 24ep。
2. 消融 A1–A4（容量、FFN、M/K、level embed）。
3. 结果表/图初稿。

### Week 4
1. 1280 24ep（如果通过 Gate 2）。
2. seeds 0/1/2 for B11-24。
3. 补充可视化、误差分析、论文表格。

---

## 8. 风险与应对

| 风险 | 应对 |
|---|---|
| MiTA fusion 掉点 | 加 FFN、level embedding、residual；先 M=49；检查输出零初始化 |
| MiTA fusion 更慢 | 先 profile；attention-only 版本；chunk landmark/query；降 M/K |
| 1280 OOM | batch 1 + accumulate 2；chunk；先 640 |
| 8ep 排名噪声大 | full val；2 seeds；24ep 复验 |
| full val 选 best 泄漏 | 主结果用 last；best 仅诊断 |
| 训练不稳定 | 保留原 RT-DETR recipe；不要同时改 loss/decoder/query |
| 实现 bug | shape/gradient/overfit 三件套；先 1 个 batch 过拟合 |

---

## 9. 最低可行实验集（如果时间很紧）

按优先级：

1. **P0/P1/P2 profiling**（1–2 h）
2. **640 8ep：B11 vs B10**（2 h + 已有基线）
3. **640 8ep：B01 vs B00**（2 h，归因）
4. **640 24ep：B10 vs B11**（12 h）
5. **1280 8ep：B10 vs B11**（8 h + 已有基线）
6. **容量对照：CSPRep-1block / CSPRep-2block @640 8ep**（4 h）
7. 如果 B11 在 24ep 有 ≥0.5 AP 提升，再跑 1280 24ep（24 h×2）

最低约 **30–40 GPU-hours**；完整计划约 **80–120 GPU-hours**。

---

## 10. 文件与命令

### 现有配置

- `configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml`
- `configs/rtdetrv2/20pct/rtdetr_r50_640_mita_8e.yml`
- `configs/rtdetrv2/20pct/rtdetr_r50_1280_vanilla_8e.yml`
- `configs/rtdetrv2/20pct/rtdetr_r50_1280_mita_8e.yml`
- `configs/rtdetrv2/20pct/eval/eval_640_mita_fullval.yml`
- `configs/rtdetrv2/20pct/eval/eval_1280_mita_fullval.yml`

### 需要新增

- `configs/rtdetrv2/20pct/rtdetr_r50_640_mita_fusion_8e.yml`
- `configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_fusion_8e.yml`
- `configs/rtdetrv2/20pct/rtdetr_r50_1280_mita_fusion_8e.yml`
- `configs/rtdetrv2/20pct/rtdetr_r50_640_mita_fusion_24e.yml`
- `configs/rtdetrv2/20pct/rtdetr_r50_1280_mita_fusion_24e.yml`
- `src/zoo/rtdetr/mita_fusion.py`
- `tools/profile_mita_fusion.py`

### 训练

```bash
python tools/train.py \
  -c configs/rtdetrv2/20pct/rtdetr_r50_640_mita_fusion_8e.yml \
  --seed 0 --use-amp
```

### full-val 评估

```bash
python tools/train.py \
  -c configs/rtdetrv2/20pct/eval/eval_640_mita_fullval.yml \
  --test-only -r output/20pct/rtdetr_r50_640_mita_fusion/last.pth
```

### 建议记录

每次 run 记录到 `docs/experiment_results.csv`：

```text
run_id,resolution,epochs,aifi,fusion,variant,seed,AP,AP50,AP75,APS,APM,APL,params,GMACs,latency_ms,peak_mem_GB,notes
```

---

## 11. 论文叙事建议

如果结果符合预期：

> MiTA 不仅可以替换 AIFI 的全局 self-attention，也可以作为 CCFM 的全局跨尺度融合块。640 下 CNN 融合仍有竞争力，1280 下 MiTA 的收益更明显；在同等 AP 下，MiTA 融合提供更好的 AP–latency 折中。

如果结果不符合预期（fusion 掉点/变慢）：

> 这是一个有价值的负结果：RT-DETR 的 CNN 融合在 640 已经非常高效；MiTA 的主要收益应放在 AIFI 和/或高分辨率场景。论文可以聚焦 AIFI-MiTA + 1280 效率，并把 fusion 作为消融说明“不是所有 CNN 都值得换”。

无论哪种结果，**容量匹配对照（CSPRep-0/1/2block）** 都是必须的，否则审稿人会质疑“提升只是参数变多”。
