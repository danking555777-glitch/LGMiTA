# P3-Free HR-LGMiTA：三个新模型的结构、对比与扩展实验

> 版本：2026-12-17
> 范围：B0 / B1 / A 三个新模型；旧 LG-MiTA 的 P5 分支作为扩展实验放在第 6 节。
> 对应实现：[p3free.py](../src/zoo/rtdetr/p3free.py)；旧 LG-MiTA：[mita_fusion.py](../src/zoo/rtdetr/mita_fusion.py)。
> 三个模型的共同前提：**原 P3（C3，stride 8）被删除；encoder/decoder 只保留 P4、P5 两个尺度。**

---

## 0. 和原版 V-C3 的总体关系

原版 RT-DETR V-C3 的 encoder：

```text
Backbone: C3(s8), C4(s16), C5(s32)
   │
   ├─ P3: 1×1 -> P3 ──► fpn_blocks[1](P4↑ + P3) ──► P3_fused ──► decoder level 0
   ├─ P4: 1×1 -> P4 ──► fpn_blocks[0](P5↑ + P4) ──► P4_fused ──► decoder level 1
   └─ P5: 1×1 -> P5 -> AIFI -> lateral ──────────► P5_fused ──► decoder level 2
                           ▲
                     pan_blocks[0/1] 再做一次 P3→P4→P5 的 bottom-up 融合
```

三个新模型做了同一件事：

```text
去掉：C3/P3、P3 的 1×1 投影、fpn_blocks[1]、与 P3 相关的 pan 路径、decoder 的 stride-8 memory
保留：P4、P5、P5 上的 AIFI、P4↔P5 的 CCFM 融合
新增：仅 B1 / A 新增 C2 细节支路 D，以及 P4 上的 DetailFusion 模块
decoder：从 3 levels 改成 2 levels（P4/P5）
```

---

## 1. B0：只去掉 P3 的 P3-free 基线

配置文件：`configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_b0_36e_anneal.yml`

```text
输入 x [B,3,640,640]（或 1280）
   │
PResNet-50（return_idx=[2,3]，只返回 C4、C5）
   ├─ C4 [B,1024,40,40] ──1×1 Conv+BN──► P4 [B,256,40,40]
   └─ C5 [B,2048,20,20] ──1×1 Conv+BN──► P5 [B,256,20,20]
                                            │
                                  AIFI: 1× TransformerEncoderLayer
                                  (8-head vanilla self-attn + FFN 1024,
                                   2D sincos positional embedding)
                                            │
                                      P5a [B,256,20,20]
                                            │ lateral_convs[0] (1×1)
                                            ▼
                                        P5_lat [B,256,20,20]
                                            │
                 ┌──────────────────────────┴──────────────────────┐
                 │                                                 │
                 │ upsample ×2 nearest                             │
                 ▼                                                 │
P4 ───────► concat ──► fpn_blocks[0]: CSPRep-3 ──► P4' [40,40]     │
                                                   │               │
                                                   │ downsample ×2 │
                                                   ▼               │
P5_lat ─────────────────────────────────► concat ──► pan_blocks[0]: CSPRep-3 ──► P5' [20,20]
                                                             │
                                                   encoder output = [P4', P5']
                                                             │
                                                             ▼
RTDETRTransformerv2 decoder（2 levels）:
  6 layers, 300 queries, deformable cross-attn, num_points=[4,4]
  → pred_logits [B,300,80], pred_boxes [B,300,4]
```

**相对 V-C3 修改：**

- backbone 只返回 C4/C5；
- 删除 P3 的 projection、P3 的 CCFM 融合和 P3 的 decoder memory；
- P5 上的 AIFI 保留；
- P4/P5 上的 top-down 和 bottom-up 融合仍是原来的 `CSPRep-3`；
- decoder 仅 2 levels。

**作用：** 这是 Q1 的对照——只回答“去掉 P3 要付多少代价”。

---

## 2. B1：P3-free + C2 细节支路（只做局部融合）

配置文件：`configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_b1_36e_anneal.yml`

```text
输入 x
   │
PResNet-50（return_idx=[0,2,3]，返回 C2、C4、C5）
   ├─ C2 [B,256,160,160] ─────────────────────────────────────────────┐
   │                                                                   │
   │                       ┌────────── DetailBranch ──────────┐        │
   │                       │ 1×1 Conv 256→64 + BN + SiLU      │        │
   │                       │ 2× [DW 3×3 → 1×1, BN, SiLU]      │        │
   │                       │ 2× Conv 3×3 stride-2             │        │
   │                       └──────────────────────────────────┘        │
   │                                            │                      │
   │                                           D4 [B,64,40,40]        │
   ├─ C4 [B,1024,40,40] ──1×1──► P4 [B,256,40,40]                     │
   │                                  │                               │
   │                                  ▼                               │
   │                    DetailFusion（局部，无 MiTA）                  │
   │                    local = CSPRep-2(concat(P4, D4))              │
   │                    P4^a = local                                  │
   │                                  │                               │
   └─ C5 [B,2048,20,20] ──1×1──► P5 [B,256,20,20] ──► AIFI ──► P5a   │
                                                             │       │
                                                         lateral 1×1 │
                                                             ▼       │
                                                          P5_lat     │
                                                             │       │
                                       P4^a + upsample(P5_lat) ──► fpn_blocks[0]: CSPRep-3
                                                             │
                                                             ▼
                                                         P4^b [40,40]
                                                             │
                                                             │ downsample ×2
                                                             ▼
P5_lat ────────────────────────────────────────────► concat ──► pan_blocks[0]: CSPRep-3
                                                                    │
                                                                    ▼
                                                                 P5^b [20,20]
                                                                    │
                                                         encoder output = [P4^b, P5^b]
                                                                    │
                                                          decoder（2 levels）
```

**相对 B0 修改：**

- backbone 多返回 C2；
- 新增 `DetailBranch`：C2 → D4；
- 新增 `DetailFusionBlock` 的**局部部分**：`CSPRep-2(concat(P4, D4))`；
- 其余 top-down / bottom-up / AIFI / decoder 与 B0 相同。

**作用：** 回答 Q2——C2 细节支路的局部融合本身是否有用；同时是 A 的容量 / 局部基线。

---

## 3. A：P3-free + C2 细节支路 + P4 上的 MiTA 跨尺度检索

配置文件：`configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_a_36e_anneal.yml`

```text
输入 x
   │
PResNet-50（return_idx=[0,2,3]）
   ├─ C2 [B,256,160,160] ──► DetailBranch ──► D4 [B,64,40,40]
   ├─ C4 [B,1024,40,40] ──1×1──► P4 [B,256,40,40]
   └─ C5 [B,2048,20,20] ──1×1──► P5 [B,256,20,20] ──► AIFI ──► P5a ──► lateral ──► P5_lat
                                                       │
                                                       │
   ┌───────────────────── P4 上的 DetailFusionBlock ────────────────────────┐
   │                                                                       │
   │  ┌── local 分支 ────────────────────────────────────────────────────┐ │
   │  │ local = CSPRep-2(concat(P4, D4))                                  │ │
   │  └───────────────────────────────────────────────────────────────────┘ │
   │                                                                       │
   │  ┌── MiTA global 分支 ──────────────────────────────────────────────┐ │
   │  │ D4 ──1×1──► D4h [B,256,40,40]                                    │ │
   │  │ Q = P4 tokens (1600 @640)                                        │ │
   │  │ KV = [D4h tokens, P4 tokens] (3200 @640)                         │ │
   │  │ + level embedding (D4=level0, P4=level1)                        │ │
   │  │ + 2D sincos positional encoding                                  │ │
   │  │ MiTA cross-attn:                                                │ │
   │  │   router pooling 5×5 × 2 levels = 50 landmarks                  │ │
   │  │   per landmark: compression over all KV + top-k(16) routing      │ │
   │  │   exact log-sum-exp fusion of compression/routing                │ │
   │  │ FFN(1024, GELU)                                                  │ │
   │  └───────────────────────────────────────────────────────────────────┘ │
   │                                                                       │
   │  P4^a = local + γ · 0.1 · global     （γ init = 0）                   │
   └───────────────────────────────────────────────────────────────────────┘
                                                       │
                                                       ▼
                                        P4^a [B,256,40,40]
                                                       │
                                                       ├── upsample(P5_lat) ──► fpn_blocks[0]: CSPRep-3
                                                       │
                                                       ▼
                                                   P4^b [40,40]
                                                       │
                                                       │ downsample ×2
                                                       ▼
P5_lat ────────────────────────────────────────────► concat ──► pan_blocks[0]: CSPRep-3
                                                                   │
                                                                   ▼
                                                                P5^b [20,20]
                                                                   │
                                                     encoder output = [P4^b, P5^b]
                                                                   │
                                                         decoder（2 levels）
```

**相对 B1 修改：**

- 在 `DetailFusionBlock` 中新增 MiTA global 分支；
- 新增 `D4 → 256` 的 `detail_proj`，用于把低通道细节投影到 MiTA 的 hidden width；
- MiTA：Q=P4，KV=[D4h,P4]，level embedding + 2D sincos，router pooling、top-k、compression/routing、LSE；
- 新增 FFN(1024)；
- 新增可学习标量 `γ`，初值 0，`global_scale=0.1`；
- 其他部分不变。

**作用：** 回答 Q3——MiTA 跨尺度检索是否比“只有局部细节融合”进一步带来收益；同时用注意力替代 P3 原本的细节检索作用。

---

## 4. 修改点汇总

| 模块 | V-C3（原版） | B0 | B1 | A |
|---|---|---|---|---|
| Backbone 返回 | C3,C4,C5 | C4,C5 | C2,C4,C5 | C2,C4,C5 |
| 高分辨率细节支路 | 无 | 无 | C2→D4（64ch） | C2→D4（64ch） |
| P4 细节融合 | 无 | 无 | CSPRep-2(concat(P4,D4)) | 同 B1 + MiTA global + γ 门控 |
| P3 层级 | 有 | **删除** | **删除** | **删除** |
| P3 的 CCFM 融合 | 有 | 删除 | 删除 | 删除 |
| P5 AIFI | 有 | 有 | 有 | 有 |
| P4↔P5 top-down | CSPRep-3 | CSPRep-3 | CSPRep-3（输入改为 P4^a） | CSPRep-3（输入改为 P4^a） |
| P4→P5 bottom-up | CSPRep-3 | CSPRep-3 | CSPRep-3 | CSPRep-3 |
| Decoder levels | 3（P3/P4/P5） | 2（P4/P5） | 2（P4/P5） | 2（P4/P5） |
| MiTA 位置 | AIFI 可换 MiTA（原实验） | 无 | 无 | P4 DetailFusion 内 |
| 可学习门控 | — | — | — | γ（init 0, scale 0.1） |

**关键结论：B0→B1 的唯一差别是 C2 细节支路 + P4 局部细节融合；B1→A 的唯一差别是 P4 DetailFusion 中增加 MiTA 全局分支和门控。**（B1 和 A 都沿用同样的 P4/P5 CCFM 融合，不把旧 LG-MiTA 放回 P4/P5。）

---

## 5. 已有 Phase 0 数据

来自 `tools/profile_p3free.py` 与 `tools/count_macs_p3free.py`，均为同一环境、GPU 空闲时的测量；GMACs 只统计 Conv2d/Linear，不包括注意力 matmul。

| run | params | Conv/Linear GMACs @640 | 640 b8 latency | 1280 b1 latency |
|---|---:|---:|---:|---:|
| V-C3 基线 | 42.891M | 67.95 | 105.60 ms | 51.97 ms |
| P3F-B0 | 37.425M | 43.87 | 75.43 ms | 42.40 ms |
| P3F-B1 | 39.003M | 47.18 | 81.57 ms | 46.32 ms |
| P3F-A | 39.810M | 48.67 | 87.44 ms | 46.98 ms |

> latency 单次测量有波动；这里只用于 Phase 0 相对比较，最终效率结论需在无竞争环境下复测。

观察：

- 仅删除 P3（B0）就减少约 24 GMACs（-35%）和约 28% 的 640 b8 latency；
- 加回 C2 细节局部支路（B1）后仍比原版少约 20 GMACs，params 仍更低；
- 再加 MiTA（A）总 GMACs 仍比原版低约 28%，params 低约 7%，640 b8 仍快约 17%，1280 b1 约快 10%；
- 细节/MiTA 支路带来的额外代价存在，但小于删除 P3 的收益——这是效率故事成立的基础。

---

## 6. 合理性分析

### 6.1 为什么去掉 P3 有合理性

- P3 是原版 decoder 中 token 最多的层：640 下 80×80=6400 个 token，而 P4 只有 1600、P5 只有 400。删除 P3 后 decoder memory 从 8400 降到 2000（约 -76%）。
- P3 的 CCFM 融合块（CSPRep-3）在 80×80、256 通道上很贵；Phase 0 数据显示仅删除 P3 就能省下约 24 GMACs。
- 原 P3 的细节作用可由更早的 C2（stride 4）+ 注意力检索部分替代；C2 的原始 token 数为 25,600，若直接做全注意力代价太高，所以只在 P4 上做轻量检索，而不在 C2 上做 attention。

### 6.2 为什么保留 P5

- P5 的 token 数最少（640 下 400），是便宜的全局语义来源；
- 之前实验证明 P5 上的 AIFI-MiTA **没有显著收益**，但这不等于 P5 特征本身没用；这里保留 P5 的 vanilla AIFI + CCFM 融合，避免一次删除两个尺度；
- 若以后要让 P5 与 P4 也建立注意力联系，可以在 `fpn_blocks[0]` 使用旧的 LG-MiTA，但那是扩展实验，不是当前 A 的默认结构。

### 6.3 为什么细节支路放在 C2、与 P4 融合

- C2 是主干中最接近原图的高分辨率特征（stride 4）；比原 P3 的 stride 8 更细；
- 但 C2 有 25,600 个 token（640），不能直接做全局 attention；因此先用低通道（64）和 depthwise 卷积做局部编码，再降到 P4 分辨率；
- 把细节注入 P4 而不是再造一个 P3，是为了避免重新引入 P3 的 CCFM 成本和 decoder memory；
- 代价是 P4 仍是 stride 16，decoder 没有 stride-8 memory；小目标定位是最大风险，需要 APS 验证。

### 6.4 为什么 MiTA 放在 P4，而不是 C2 或 P5

- P4 有 1600 个 token（640），Q=P4、KV=[D4,P4] 约 3200；MiTA 线性复杂度可控；
- 若把注意力放到 C2（25,600 token），中间量和显存会明显增加，且对 decoder 不一定有直接帮助；
- 若把 MiTA 放回 P5，token 少但分辨率低，只提供全局语义，无法替代 P3 的细节作用（旧 AIFI-MiTA 实验也没有显示收益）；
- 因此在 P4 上用 MiTA 做细节检索，是“细节来源在 C2、语义/查询在 P4”的折中。

### 6.5 三个变体的递进逻辑

| 比较 | 唯一主要变量 | 回答 |
|---|---|---|
| V-C3 → B0 | 去掉 P3 | 删除 P3 的精度/效率代价 |
| B0 → B1 | 加 C2 细节 + P4 局部融合 | 局部细节支路是否补回/提升 |
| B1 → A | 加 MiTA 跨尺度 global 分支 | 注意力检索是否进一步有效 |

该设计通过逐层对照保持可解释性；但需注意 B0/B1/A 参数量不同，论文要报告 params / GMACs，并区分“容量效应”与“MiTA 效应”。

### 6.6 风险

1. **APS 风险**：没有 stride-8 memory，虽然 C2 有细节但最终落在 stride-16 的 P4；如果 APS 下降 >1.0，应启用 P3* 回退（D3 生成 stride-8 的注意力层）或保留 P3。
2. **C2 分支开销**：1280 下 C2 有 102,400 个 token，虽然通道只有 64，仍需监控显存与训练速度；必要时降 detail_depth、detail_dim 或加梯度检查点。
3. **MiTA 可能冗余**：A 有 MiTA（D4→P4），如果再在 fpn_blocks[0] 加旧 LG-MiTA（P5→P4），就有两个 MiTA 分支，可能互相重叠；因此需要扩展实验而不是直接加。
4. **容量混淆**：B1/A 增加了约 1.6/2.4M 参数；必要时应加容量对照（见下）。
5. **噪声**：同配置同 seed 的历史复现底噪约 0.31 AP；pilot 只做筛选，最终结论需 36ep annealed + 多 seed 或受控初始化。

---

## 7. 新实验设计

> 当前 Phase 1–3 正在运行，**不要打断**；以下实验应在当前 pipeline 的 Gate 2 结果出来后再启动。

### 7.1 新实验 A：把旧 LG-MiTA 的 P5 分支加回 `fpn_blocks[0]`

目的：回答“在 P3-free + C2 细节融合的基础上，P5→P4 这条旧 LG-MiTA 支线是否还有额外价值？”

需要在 `HybridEncoderP3Free` 增加可选开关（默认 `cnn`，不影响当前配置）：

```text
fpn_fuse_type: cnn | lg_mita
```

当 `lg_mita`：

```text
P4^b = LGMiTAFusionBlock(P5_lateral, P4^a)
       local  = CSPRep_N(concat(upsample(P5_lateral), P4^a))
       global = MiTA_cross(Q=P4^a, KV=[P5_lateral, P4^a])
       output = local + γ · s · global
```

建议新增四个配置：

| 代号 | 结构 | 目的 |
|---|---|---|
| **A+LG-L2** | A + fpn_blocks[0]=LG-MiTA, local CSPRep-2 | 测试把旧 LG-MiTA 加回，同时保留 D4→P4 MiTA |
| **A+LG-L3** | A + fpn_blocks[0]=LG-MiTA, local CSPRep-3 | 分离“局部 block 数”与“MiTA”两个变量 |
| **A-C2** | A + fpn_blocks[0]=CSPRep-2，无 MiTA | A+LG-L2 的容量对照 |
| **B1+LG-L2** | B1 + fpn_blocks[0]=LG-MiTA, local CSPRep-2 | 只保留一个 MiTA（P5→P4），测试单注意力版本 |

**对比逻辑：**

- `A+LG-L2` vs `A-C2`：隔离“P5 MiTA 分支”的贡献；
- `A+LG-L2` vs `A+LG-L3`：隔离 local block 数量的贡献；
- `A+LG-L2` vs `B1+LG-L2`：隔离“D4→P4 的 MiTA”是否仍有额外贡献；
- `A+LG-L2` vs `A`（当前主线）：综合判断是否值得加回旧分支。

**判定建议：**

- `A+LG-L2` 相对 `A-C2` 的 AP 提升 ≥0.3，且 APS 不下降 → P5 MiTA 值得；
- `A+LG-L2` ≈ `B1+LG-L2` → D4→P4 的 MiTA 可能冗余，优先单 MiTA 版本；
- `A+LG-L2` 参数/延迟增加但 AP 没有提升 → 不加回，保留 A。

**估算：** 每个 640 / 16ep pilot 约 7 GPU·h；先跑 A+LG-L2、B1+LG-L2（+ 必要时 A-C2/A+LG-L3），约 21–28 GPU·h；若有效再补 36ep annealed（每个 15.7h）与 n=3。

### 7.2 新实验 B：容量与细节支路消融

| 实验 | 设置 | 目的 |
|---|---|---|
| detail_dim 96 vs 64 | A，其他不变 | 更宽细节支路的收益/成本 |
| detail_depth 1 vs 2 | A，其他不变 | 局部编码需要多深 |
| 去掉 detail branch（B0） | 已跑 | 隔离 C2 细节整体价值 |
| B1 vs A（已计划） | 加 MiTA | 隔离 MiTA 贡献 |
| 无 P5 AIFI / MiTA at P5 | 可选 | 确认 P5 全局语义是否必须 |
| P3* fallback | 仅 APS 掉点时 | 用注意力生成 stride-8 P3*，不恢复原 C3 |

这些消融优先用 16ep pilot 筛选；只有会影响主表的变量才补 36ep。

### 7.3 新实验 C：如果 Gate 2 通过后的 1280 验证

- 需要特别测 C2 在 1280 下的显存和吞吐（102,400 个 token，但 C_d=64）；
- 1280 / 24ep 先跑 A/同 schedule 基线；若 OOM，先降 detail_depth 或 detail_dim；
- 1280 下 P3-free 的 token 节省更大（原 decoder memory 33,600 → 新增 8,000），效率故事更强。

---

## 8. 结论

- 三个新模型构成一个清晰的递进：**B0（删 P3）→ B1（补 C2 局部细节）→ A（在 P4 用 MiTA 检索细节）**。
- 当前 Phase 0 数据支持“效率和结构可行”；精度仍取决于 Phase 1–3 的 AP/APS。
- 新实验的合理方向不是直接把旧 LG-MiTA 塞进 `fpn_blocks[0]`，而是先用 **A+LG-L2 / A-C2 / B1+LG-L2** 这组对照，回答三件事：
  1. P5 MiTA 是否有额外收益；
  2. 两个 MiTA 是否冗余；
  3. local block 数量是否是混淆变量。
- 在结果出来前保持 `fpn_blocks[0]=CNN CSPRep`，避免当前 A 的结论被新变量污染。
