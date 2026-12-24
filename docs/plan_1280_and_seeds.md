# 1280 重跑方案 + 补 seed 计划

> 日期：2026-12-05
> 结论先行：**1280 不需要重训模型**。已有的 `last_24ep.pth` / `last.pth` 和它们的 full-val 数字（43.6/43.3 @24ep，44.7/44.6 @36ep）都是有效的。坏的只是**训练期监控指标**和**样本量（n=1）**。

---

## 1. 1280 现状盘点

### 1.1 文件与口径（已核实）

| 项目 | 状态 |
|---|---|
| `output/20pct/rtdetr_r50_1280_vanilla/last_24ep.pth` | 存在，`last_epoch=23` ✓ |
| `output/20pct/rtdetr_r50_1280_vanilla/last.pth` | 存在，`last_epoch=35` ✓ |
| `output/20pct/rtdetr_r50_1280_mita/last_24ep.pth` / `last.pth` | 存在 ✓ |
| `eval1280_*_24ep.log` 的 `resume` | 指向 `last_24ep.pth` ✓ |
| `eval1280_*_36ep.log` 的 `resume` | 指向 `last.pth` ✓ |

所以 24ep / 36ep 两组 full-val 数字（43.6/43.3 与 44.7/44.6）**来源正确、可复现**。

### 1.2 真正的问题（只有两个）

**问题 A：训练期监控用的是 1k 子集，其 AP 噪声约 ±2 AP。**

实测同一个 36ep checkpoint：

| 验证集 | AP | APS | APM | APL |
|---|---:|---:|---:|---:|
| 1k 子集 | 46.5 | 30.7 | 51.1 | 57.5 |
| full val2017 | 44.7 | 31.0 | 48.2 | 56.4 |

而且偏差会变号：8ep 时子集偏低 1.2，24ep 时偏高 2.3，36ep 时偏高 1.8。

后果：**训练期曲线不能用于任何判断**，包括当初"8ep 1280 MiTA ≈ vanilla（39.49 vs 39.37）"这个筛选结论。

**问题 B：n=1 seed。** 1280 的每个配置只跑过一次。

### 1.3 配置审计

```
所有 640 配置  -> coco20_fullval_detection  (full val2017, 5000 张)   ✓
所有 1280 配置 -> coco20_detection          (1k 子集)                ✗
```

口径在分辨率之间是**不对称**的。

---

## 2. 1280 重跑方案

### 2.1 三个层次的动作

| 层次 | 内容 | 是否需要重训 |
|---|---|---|
| L1 修正口径 | 新配置改用 full val 监控；旧子集数字标为"monitor only，不作结论" | 否 |
| L2 统一评估 | 所有 1280 数字统一 `last.pth` + full val2017，重跑评估脚本 | 否（+6 min/次） |
| L3 补样本量 | 每个配置补到 3 seeds | **是** |

### 2.2 新配置怎么设

新增 `configs/rtdetrv2/20pct/rtdetr_r50_1280_{vanilla,mita}_fullval.yml`，与现有 8e 配置的唯一差别：

```yaml
__include__: [
  '../../dataset/coco20_fullval_detection.yml',   # ← 从 coco20_detection 改这里
  '../../runtime.yml',
  '../include/dataloader_1280.yml',
  '../include/optimizer.yml',
  '../include/rtdetrv2_r50vd.yml',
]
output_dir: ./output/20pct/1280_fullval/{run}
eval_spatial_size: [1280, 1280]
use_amp: True
use_ema: True
epoches: 24            # 所有 seed 必须一致
checkpoint_freq: 100
HybridEncoder:
  attn_type: vanilla   # 或 mita
```

关键参数（**不要动**，否则与已有结果不可比）：

| 参数 | 值 | 理由 |
|---|---|---|
| 输入分辨率 | 1280×1280 | 与已有结果一致 |
| `eval_spatial_size` | `[1280, 1280]` | 位置编码 buffer 依赖它 |
| `total_batch_size` | 2 | 显存上限；改动即改变有效 batch |
| `num_workers` | 0 | 沙箱下多进程管道不可用，且已有 run 都用 0 |
| 优化器 | AdamW lr 1e-4 / backbone 1e-5 / wd 1e-4 / clip 0.1 | 原 recipe |
| EMA | 开，decay 0.9999 | 原 recipe，评估用 EMA 权重 |
| `epoches` | **所有 seed 一致**（24 或 36） | 否则 seed 间不可比 |

**成本代价**：full val 是 2500 iter × ~0.14 s ≈ 5.8 min/epoch。
- 24ep：+2.3 h（+9%）
- 36ep：+3.5 h（+9%）

这 9% 换掉一整类错误，值得。

**如果预算很紧的替代方案**：仍用 1k 子集做监控（每 epoch 只要 1.2 min），但**只在最后对 `last.pth` 做一次 full-val 评估**。因为主表用的是 last.pth + full val，监控指标不进入结论。代价是拿不到 1280 的逐 epoch 曲线（640 的曲线足够支撑论文）。

### 2.3 补 seed 的预算

单次 1280 / 20% COCO 的实测耗时：

| 设置 | 训练 | +full-val 监控 | 合计 |
|---|---:|---:|---:|
| 24 ep | 25.5 h | +2.3 h | **27.8 h** |
| 36 ep | 39.0 h | +3.5 h | **42.5 h** |

三个方案：

| 方案 | 内容 | GPU-h |
|---|---|---:|
| **A 推荐** | 24ep × 3 seeds × 2 配置，seed0 复用已有结果 → 4 个新 run | **111 h** |
| B 严格 | 36ep × 3 seeds × 2 配置 → 4 个新 run | 170 h |
| C 最省 | 24ep × 2 seeds × 2 配置 → 2 个新 run（n=2，统计力弱） | 56 h |

**建议选 A**：24ep 是 RT-DETRv2 论文 72ep 的 1/3，但我们的相对比较（vanilla vs MiTA）在固定 schedule 下仍然成立；n=3 才能做配对检验。

### 2.4 执行顺序建议

**不要现在就跑 1280。** 顺序应该是：

1. 先完成 640 的受控初始化 + 5 seeds（约 80 h）→ 确认 LG 全局分支的效应是真的
2. 如果效应成立 → 1280 才有意义（否则是在为一个不存在的效应花钱）
3. 1280 用方案 A（111 h）

总计 ≈ **191 h ≈ 8 天连续单卡**。

---

## 3. 640 补 seed 与受控初始化（已启动）

### 3.1 设计

| run | seed | 初始化 | 用途 |
|---|---|---|---|
| **V-C2ctl** | 0 | V-C2 seed0 的权重 + RNG | **对照，需重跑**（见 3.4） |
| **V-LG2ctl** | 0 | 同上 | **决定性实验**：+0.45 是否来自模块 |
| V-C3 | 3, 4 | 自身 | 补到 5 seeds（无替换，不受混淆影响） |
| V-C2 | 3, 4 | 自身 | 补到 5 seeds |
| V-LG2 | 3, 4 | 自身 | 补到 5 seeds（主表） |
| V-LG2ctl | 3, 4 | 各自的 V-C2 seed 初始化 | 每 seed 一个受控孪生 |

`V-LG2ctl` 与 `V-C2ctl` 共享**完全相同的权重初始化、数据顺序和 DataLoader 配置**，唯一变量就是那个 1.45 M 参数的全局分支。

### 3.2 受控初始化怎么实现

1. `tools/make_init.py`：在与训练完全相同的随机数消耗位置快照 `state_dict + RNG 状态`
   （已验证：`BaseSolver._setup` 里 `self.model = cfg.model` 是第一个构建对象）
2. `tools/train.py --init-from X --restore-rng`：按名字+形状复制所有共享张量，只有新模块保持随机；同时恢复 RNG 使数据顺序一致

**实测验证**（V-LG2 从 V-C2 seed0 初始化）：

```
copied 684 tensors, left 68 randomly initialised
68 个保持随机的张量全部是 LG 分支自己的：
   encoder.fpn_blocks.0.{level_embed, gamma, norm_q, norm_kv, norm_g}
   encoder.fpn_blocks.0.global_attn.{q,k,v,out}_proj
   encoder.fpn_blocks.0.ffn.{0,3}.{weight,bias}
```

### 3.3 已验证的事实

- 同种子下 V-C2 与 V-LG2 有 **118/684 个同形状张量初值不同**，包括整个 6 层 decoder（48 个张量）、PAN（16 个）、`fpn_blocks[1]`（6 个）
- V-C3 与 M-C3 有 133/740 个不同
- 换种子带来的 AP 波动 sd ≈ 0.26，与要测的 +0.45 同量级

### 3.4 新发现：第三条混淆 —— `num_workers` 不一致

从所有 log 的 cfg dump 与迭代耗时统计出来：

| 分组 | `num_workers` | time/iter | data/iter |
|---|---:|---:|---:|
| seed 0（`runs/*`，原 8ep 起点） | **4** | 0.30–0.35 s | 0.001 s |
| seed 1 / seed 2（`seeds/seed*`） | **0** | 0.43–0.48 s | 0.17 s |

`num_workers` 改变**增强随机数的来源**（worker 进程各自持有 base_seed + worker_id 的 RNG），因此不仅影响速度，还影响训练数据本身。

这带来两个后果：

1. **已有的 3-seed 表内部本身就不一致**：seed 0 与 seed 1/2 走的是不同的数据管线。这会把一部分差异混进"种子方差"里。
2. **受控对照必须整对重跑**：如果只跑 `V-LG2ctl`（workers=0）去和历史的 `V-C2`（workers=4）比，就等于引入了第三个变量。

所以受控对是 **2 个 run**，不是 1 个。

### 3.5 复现探针的结果（诚实记录）

用 `V-C2ctl` 跑 1 个 epoch 复现探针：

| | AP@ep0 |
|---|---:|
| 历史 `V-C2` seed0（workers=4） | 8.4258 |
| 受控探针（workers=0） | **8.90** |

**没有精确复现**。原因就是 3.4 的 `num_workers` 差异导致增强 RNG 不同。这**不影响受控对的有效性**（两半都走 workers=0、共享 init 与 RNG），但意味着"受控跑能逐位复现历史 run"这个说法不成立——我已经把它从文档里删掉了。

### 3.6 预算（实测修正）

单个 640 / 36ep run，workers=0：**约 26 min/epoch → 约 15.6 h/run**（探针实测 27:25/epoch）。

| run | 数量 | workers=0 | workers=4 |
|---|---:|---:|---:|
| 受控对（V-C2ctl + V-LG2ctl） | 2 | 31 h | 21 h |
| V-C3 seed3,4 | 2 | 31 h | 21 h |
| V-C2 seed3,4 | 2 | 31 h | 21 h |
| V-LG2 seed3,4 | 2 | 31 h | 21 h |
| V-LG2ctl seed3,4 | 2 | 31 h | 21 h |
| **合计** | **10** | **≈ 156 h** | **≈ 107 h** |

单 run 峰值显存 7.2–9.6 GB，可并行余量约 14 GB → **只能串行**。

启动方式（已启动）：

```bash
python tools/run_queue.py --phase all --workers 0     # 沙箱内，串行、可断点续跑
python tools/run_queue.py --phase decisive            # 只跑决定性受控对（31 h）
python tools/run_queue.py --workers 4                 # 你自己的终端里跑，快 1.5 倍
```

队列按 **decisive → seeds** 排序，所以 31 h 后就能拿到决定性答案；若结果为负可直接 kill，已完成的 run 不会重跑。

### 3.7 判定（2026-12-06 20:02 已出结果）

| `V-LG2ctl − V-C2ctl`（seed 0） | 结论 | 下一步 |
|---|---|---|
| ≥ +0.3 | 效应真实 | 继续 seeds；1280 走方案 A |
| +0.1 ~ +0.3 | 效应缩小但仍正向 | 需要 seed 3/4 的受控孪生一起看（队列已包含） |
| ≤ 0 | 效应消失，此前信号来自初始化差异 | 停止 LG 路线，转 P4/P3 或数据效率线 |

**实际结果：受控 ΔAP = +0.271 → 落在"效应缩小但仍正向"区间。**

| | AP | 说明 |
|---|---:|---|
| V-C2ctl（对照，同 init/RNG/管线） | 45.43 | |
| V-LG2ctl（变体） | 45.70 | |
| **受控 ΔAP** | **+0.271** | 分指标 AP75 +0.45、APS +0.36、APL +0.30 全为正 |
| 同质 2-seed 估计 | +0.322 | 与受控值互相印证 |
| 原混合 3-seed 值 | +0.451 | 被混淆因素放大 ~0.17 |

**轨迹特征**：ep0-7 平均 +0.80（正则效应）→ ep8-23 掉到 +0.10 → **ep24-35 回升到 +0.18**，终值 +0.27。
不是单调衰减，说明训练后期确实有价值兑现，与 AIFI-MiTA 的模式不同。

**workers 效应反证**：同一管线改动对 V-C2 是 +0.28、对 V-LG2 是 −0.15，符号翻转 → 是随机噪声而非系统偏差
→ **历史数据不需要重跑**。

**决策：不终止队列。** 继续跑 seeds 3/4（含两个受控孪生），以获得受控 n=3 与同质 n=4。
1280 的决策推迟到 12-12 全量数据出来之后。

---

## 4. 总预算汇总

| 阶段 | 内容 | GPU-h（workers=0） | GPU-h（workers=4） |
|---|---|---:|---:|
| P0 | 1-epoch 受控探针（已完成） | 0.5 | 0.5 |
| P1 | 受控对（决定性） | 31 | 21 |
| P2 | 补到 5 seeds（含受控孪生） | 125 | 86 |
| **P1+P2 小计（本次要求）** | **10 个 run** | **≈ 156** | **≈ 107** |
| P3 | 1280 方案 A（24ep × 3 seeds × 2 配置，新增 4 run） | 111 | 111 |
| P4 | 72ep 复验（V-C3, V-LG2） | 48 | 48 |
| **全程序** | | **≈ 315** | **≈ 266** |

**你这次要求范围（受控对 + 补到 5 seeds）= 约 156 GPU·h（沙箱内）/ 107 GPU·h（自己的终端）≈ 6.5 / 4.5 天连续单卡。**

