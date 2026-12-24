# LG-MiTA：局部-全局融合实验计划

> 目标：在不丢 CNN 局部细节的前提下，用 MiTA 全局分支补 C5+C4 融合的全局上下文。  
> 基线：640 / 20% COCO / 8 epoch / batch 8 / seed 0 / AMP+EMA。  
> 最终目标：验证 LG-MiTA 是否能稳定超过 B00/B10，并为中科院二区论文提供主方法。

---

## 0. 模块定义

`LGMiTAFusionBlock` 只替换 CCFM 的 `fpn_blocks[0]`：

```text
y_local  = 原 CSPRep(up2(P5), S4)              # 局部 CNN，保持细节
y_global = MiTA_cross(S4, S5 + S4)             # 全局 MiTA，原始 S5 不上采样
y        = y_local + gamma * global_scale * y_global
```

关键设计：

- `gamma` 初始为 0，初始化时严格等于原 CSPRep；
- `y_global` 不零初始化，保证 `gamma` 能拿到梯度；
- 全局分支 query 是 S4，KV 是原始 S5（400 token）+ S4（1600 token），没有 4× 上采样冗余；
- 全局分支只对 S4 query 做 FFN，不浪费一半计算；
- 其余 CCFM 结构（`fpn_blocks[1]`、PAN、lateral、downsample）全部不变。

代码：

- `src/zoo/rtdetr/mita_fusion.py`：`LGMiTAFusionBlock`
- `src/zoo/rtdetr/hybrid_encoder.py`：`fuse_type: lg_mita`
- `src/zoo/rtdetr/mita_self_attention.py`：`MiTACrossAttention`（复用）

---

## 1. 已有基线与失败结果

640 / 20% COCO / 8ep / full val：

| 实验 | AIFI | fusion | AP | 结论 |
|---|---|---|---:|---|
| B00 | vanilla | CNN-3block | 36.73 | 基线 |
| B10 | MiTA | CNN-3block | **37.91** | AIFI-MiTA +1.18 |
| B01 | vanilla | naive MiTA | 36.32 | −0.41 |
| B11 | MiTA | naive MiTA | 36.64 | −1.27 vs B10 |

naive MiTA fusion 的问题：

- 2.23M 参数 → 0.86M，容量下降；
- up2(P5) 有 4× 重复 token；
- 一半 token 输出被丢弃；
- 没有局部 3×3，APS/APM 掉点。

LG-MiTA 直接针对这四点。

---

## 2. 新实验矩阵

### Phase 1：640 / 8ep 筛选（约 15 GPU-hours）

必跑：

| 编号 | 配置 | AIFI | fusion | 目的 |
|---|---|---|---|---|
| B00 | `rtdetr_r50_640_vanilla_8e.yml` | vanilla | CNN-3 | 已有基线 |
| B10 | `rtdetr_r50_640_mita_8e.yml` | MiTA | CNN-3 | 已有基线 |
| V-C2 | `rtdetr_r50_640_vanilla_cnn2_8e.yml` | vanilla | CNN-2 | 容量对照 |
| M-C2 | `rtdetr_r50_640_mita_cnn2_8e.yml` | MiTA | CNN-2 | 容量对照 |
| V-LG2 | `rtdetr_r50_640_vanilla_lgmita_8e.yml` | vanilla | LG-MiTA local2 | 主实验 |
| M-LG2 | `rtdetr_r50_640_mita_lgmita_8e.yml` | MiTA | LG-MiTA local2 | 主实验 |
| M-LG3 | `rtdetr_r50_640_mita_lgmita_local3_8e.yml` | MiTA | LG-MiTA local3 | 严格增量版 |

判定：

- V-LG2 vs V-C2：看全局分支在 vanilla 上是否有效；
- M-LG2 vs M-C2：看全局分支在 AIFI-MiTA 上是否有效；
- M-LG2 vs B10：看 LG-MiTA 是否能超过当前最佳；
- M-LG3 vs B00：严格增量版是否至少不输原版；
- 记录每一轮的 `gamma` 值。

**Gate 1**：

- M-LG2 的 8ep AP ≥ B10 − 0.3，才进入 24ep；
- 如果 γ 一直接近 0，说明全局分支没被使用，先检查初始化/梯度，不要直接加训练。

### Phase 2：640 / 24ep 复验（约 20 GPU-hours）

优先级：

| 编号 | 配置 | 目的 |
|---|---|---|
| B10-24 | AIFI-MiTA + CNN | 当前最佳基线 |
| M-LG2-24 | AIFI-MiTA + LG local2 | 主方法 |
| M-LG3-24 | AIFI-MiTA + LG local3 | 严格增量 |
| V-LG2-24 | vanilla + LG local2 | 归因（可选） |

**Gate 2**：

- M-LG2-24 相对 B10-24 ≥ +0.5 AP，或同 AP 下 latency 更低；
- 如果只是打平，但 γ 明显非零、APS/APM 不降，也可以作为“混合融合不伤精度”的证据。

### Phase 3：1280 高分辨率（8ep 先筛，约 24 GPU-hours）

| 编号 | 配置 | 目的 |
|---|---|---|
| 1280-B10 | AIFI-MiTA + CNN | 已有 8ep 基线 |
| 1280-M-LG2 | AIFI-MiTA + LG local2 | 高分辨率主实验 |

重点：

- 1280 时 S5=40×40（1600 token），S4=80×80（6400 token）；
- LG 全局分支 `Q=6400, KV=8000`，比 640 重；
- 先 profile，再决定 batch 2 还是 1 + accumulate；
- 看 AP–latency / AP–memory Pareto，而不是只看 AP。

### Phase 4：消融（640 / 8ep）

| 消融 | 设置 | 目的 |
|---|---|---|
| γ 初始化 | 0 vs 1e-4 | 验证两种门控初始化 |
| local blocks | 1 / 2 / 3 | 容量 vs 精度 |
| global FFN | 0 / 1024 / 2048 | 全局分支容量 |
| level embedding | on/off | 两尺度区分 |
| M/K | 25/49 × 16/32 | 路由宽度 |
| global branch | S5+S4 KV vs 只 S5 | 跨尺度来源 |
| gate | scalar vs per-channel | 门控粒度 |
| spatial_lambda | 0 vs 小值 | 空间先验 |
| AIFI × LG | 2×2 | 是否冗余 |

---

## 3. 指标

### 检测

- AP、AP50、AP75
- APS、APM、APL
- 每 epoch AP 曲线

### 效率

- 参数量
- 640/1280 GMACs
- 训练 s/it
- latency（batch 1/8 @640，batch 1/2 @1280）
- peak memory

### 诊断

- `gamma` 每 epoch 的值（正/负/接近 0）
- global branch 梯度范数
- 是否出现 NaN/OOM

---

## 4. 预期结果与解释

### 情况 A：M-LG2 接近或超过 B10

说明“CNN 局部 + MiTA 全局”有互补性，可以继续做 24ep 和 1280。

### 情况 B：M-LG2 接近 M-C2，但低于 B10

说明 LG-MiTA 至少不伤容量，但全局分支没有带来额外收益；  
可以作为“融合位置不需要额外全局 attention”的负结果/分析。

### 情况 C：M-LG2 明显低于 M-C2

说明全局分支本身干扰了局部融合；  
检查 γ、level embedding、路由、初始化，再决定是否继续。

### 情况 D：γ 长期接近 0

说明模型选择忽略全局分支；  
这本身是有价值的诊断：C5+C4 融合可能不需要额外全局 attention，或者 AIFI 已经提供了全局信息。

---

## 5. 运行命令

```bash
# 容量对照
python tools/train.py -c configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml --seed 0 --use-amp
python tools/train.py -c configs/rtdetrv2/20pct/rtdetr_r50_640_mita_cnn2_8e.yml    --seed 0 --use-amp

# LG-MiTA
python tools/train.py -c configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml --seed 0 --use-amp
python tools/train.py -c configs/rtdetrv2/20pct/rtdetr_r50_640_mita_lgmita_8e.yml    --seed 0 --use-amp

# 严格增量版
python tools/train.py -c configs/rtdetrv2/20pct/rtdetr_r50_640_mita_lgmita_local3_8e.yml --seed 0 --use-amp
```

监控：

```bash
tail -f output/20pct/logs/<run>.log
```

每个 epoch 的 `gamma` 需要额外打印；当前训练脚本不自动记录，建议在 `LGMiTAFusionBlock.forward` 里或用回调每 epoch 打印一次。

---

## 6. 与二区论文的关系

- 如果 M-LG2 在 640 上 ≥ B10，并 1280 Pareto 更好：可以作为主方法；
- 如果只是打平，可以作为“混合融合”消融，主方法仍是 AIFI-MiTA；
- 二区需要 full COCO 640 + 1280 子集/50% + 容量对照 + 2 seeds；
- 这篇论文的故事应该是“局部-全局、跨尺度、高分辨率效率”，而不是“MiTA 替换 CNN”。

---

## 7. 预算

| Phase | 内容 | 估算 |
|---|---|---:|
| 1 | 640 / 8ep，5 个新 run | ~15 h |
| 2 | 640 / 24ep，3 个 run | ~20 h |
| 3 | 1280 / 8ep，1–2 个 run | ~16–24 h |
| 4 | 消融 6–8 个 run | ~20 h |
| 总计 | | ~70–80 GPU-hours |

单卡约 1–2 周，取决于 1280 是否继续。
