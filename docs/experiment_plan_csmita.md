# CS-MiTA 实验计划

> CS-MiTA = Cross-Scale Mixture-of-Top-k Attention。  
> 只替换 CCFM 的 **Fusion1**（`fpn_blocks[0]`，C5+C4 → Y4），其余 CCFM 不变。

## 1. 模块定义

```text
y_local = CSPRep-2(up2(S5), S4)

Q = S4 tokens
Branch 5: KV = S5 原始 20×20 tokens     -> 25 landmarks, top-16 -> g5
Branch 4: KV = S4 40×40 tokens          -> 25 landmarks, top-16 -> g4

g = w5 * g5 + w4 * g4
g = g + FFN(LayerNorm(g))

Y4 = y_local + gamma * global_scale * g
```

初始化：

- `gamma = 0` → Y4 严格等于原 CSPRep；
- `g5/g4` 非零，gamma 能拿到梯度；
- `w5 = w4 = 0.5`，gamma 非零后 w5/w4 开始学习。

代码：

- `src/zoo/rtdetr/mita_fusion.py`: `CSMiTAFusionBlock`
- `src/zoo/rtdetr/hybrid_encoder.py`: `fuse_type: cs_mita`
- 配置：`configs/rtdetrv2/20pct/rtdetr_r50_640_{vanilla,mita}_csmita_8e.yml`

## 2. 实验目的

1. **CS-MiTA vs LG-MiTA**：per-level 专家是否比联合 top-k 更好；
2. **CS-MiTA vs 原版 CSPRep-3**：是否值得替换；
3. **CS-MiTA vs 同容量 CSPRep-2**：增益是否来自全局分支，而不是参数；
4. **AIFI-MiTA × CS-MiTA**：是否仍存在与 LG-MiTA 类似的负交互；
5. 640 / 1280 的 AP–latency Pareto。

## 3. Phase A：640 / 8ep 首轮（已启动）

| run | 配置 | 目的 |
|---|---|---|
| **V-CS2** | vanilla AIFI + CS-MiTA local2 | 新模块主实验 |
| **M-CS2** | MiTA AIFI + CS-MiTA local2 | 与 AIFI-MiTA 的组合 |

已有对照：

- V-C3：vanilla + CSPRep-3 → 36.73
- M-C3：MiTA + CSPRep-3 → 37.91
- V-C2：vanilla + CSPRep-2 → 36.88
- M-C2：MiTA + CSPRep-2 → 36.84
- V-LG2：vanilla + LG-MiTA → 37.83
- M-LG2：MiTA + LG-MiTA → 37.20

判定：

- **V-CS2 vs V-LG2**：CS 的 per-level top-k 是否带来增益；
- **V-CS2 vs V-C2**：全局分支是否有效（容量控制）；
- **V-CS2 vs V-C3**：是否超过原版；
- **M-CS2 vs M-C3/M-LG2**：与 AIFI-MiTA 是否互补。

**Gate A**：

- V-CS2 ≥ V-LG2 − 0.2，或 ≥ V-C3 + 0.5 → 进入 24ep；
- 如果 V-CS2 明显低于 V-LG2，先检查 w5/w4、level embedding、top-k 设置。

## 4. Phase B：640 / 24ep（约 16 GPU-hours）

优先：

1. V-CS2-24
2. V-LG2-24（已有 8ep，需要 24ep）
3. V-C3-24（基线）
4. M-CS2-24（可选，看组合）

## 5. Phase C：1280 / 8ep（约 16–24 GPU-hours）

- V-CS2-1280 vs V-LG2-1280 vs V-C3-1280；
- 重点看 S5/S4 独立 top-k 在高分辨率下是否更有优势；
- 报 AP、APS/APM/APL、latency、peak memory。

## 6. 消融

| 消融 | 设置 | 目的 |
|---|---|---|
| per-level vs joint | CS vs LG | 独立 top-k 是否关键 |
| w5/w4 | 0.5/0.5 vs 可学习 vs 固定 1/1 | 尺度权重 |
| 共享 vs 独立 attention 权重 | 两个 attn 独立 vs 共享 q/k/v/out | 参数/精度 |
| branch 消融 | 只用 S5 / 只用 S4 / 两个都用 | 哪个专家贡献大 |
| local blocks | 1 / 2 / 3 | 容量 |
| M/K | 25/49 × 16/32 | 路由宽度 |
| level embedding | on/off | 尺度区分 |
| gamma init | 0 vs 1e-4 | 门控初始化 |
| 1280 | 640 vs 1280 | 高分辨率收益 |

## 7. 指标

- AP、AP50、AP75、APS、APM、APL
- 参数量、GMACs、训练时间
- latency、peak memory
- gamma、w5、w4（每 epoch 打印）

## 8. 预算

| Phase | 内容 | 估算 |
|---|---|---:|
| A | V-CS2 + M-CS2，8ep | ~5.5 h |
| B | 3–4 个 24ep run | ~16 h |
| C | 2–3 个 1280 8ep | ~16–24 h |
| 消融 | 6–8 个 8ep | ~20 h |
| 合计 | | ~60–70 GPU-hours |

## 9. 风险

- 两个专家可能冗余，w5/w4 学不好；
- 多一个 attention，latency 增加；
- 8ep/单 seed 差异可能噪声；
- 如果 V-CS2 不如 V-LG2，说明 S5/S4 联合 top-k 不是瓶颈，需换方向（例如 scale-aware routing）。
