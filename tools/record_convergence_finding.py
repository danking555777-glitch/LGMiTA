"""Record the convergence / curve-parallelism methodology finding.

Finding: the LR schedule never decays (milestones [1000]), so no run in this
project is converged.  At 16e the curves gain ~0.45 AP per epoch, so a +0.5
endpoint difference is worth about one epoch of training.  Endpoint comparison
therefore mixes "faster" with "better", and the R3 verdict has to be read from
the shape of the delta curve rather than its endpoint.
"""
import io

PATH = 'docs/analysis_review.md'

BLOCK = """
---

## 2.8 收敛性检查：所有比较点都未收敛（2026-12-14 补充）

### 问题

此前所有"固定 epoch 比较"都隐含一个假设：模型在该 epoch 已经收敛。
检查后发现这个假设不成立。

学习率调度配置（`configs/rtdetrv2/include/optimizer.yml`）：

```yaml
lr_scheduler:
  type: MultiStepLR
  milestones: [1000]     # 1000 epoch 才衰减 -> 等于永不衰减
  gamma: 0.1
```

RT-DETRv2 官方 72ep 调度在 ep 57-68 衰减。本项目学习率全程恒定 1e-4，
所以曲线一直在爬坡。

### 实测

| 配置 | 末端增益 | 末端斜率 |
|---|---|---|
| V-C3 基线（36ep） | ep30→35 **+0.43**；ep33→35 **+0.13** | **+0.085 AP/epoch** |
| R3-A（16ep） | ep13→15 **+0.98** | **+0.49 AP/epoch** |
| R3-B（16ep） | ep13→15 **+0.92** | **+0.46 AP/epoch** |

**在 ep15 做比较时，曲线以 0.45 AP/epoch 上升。** 因此：

| 观测差 | 折合等效多训练 |
|---|---:|
| R3-B 的 +0.52 | **约 1.1 个 epoch** |
| R3-A 的 +0.10 | 约 0.2 个 epoch |

**16ep 的端点比较主要是在测收敛速度，不是最终高度。**

### 解决办法：曲线平行性检验

新增 `tools/curve_parallelism.py`，用三个诊断分离"更快"与"更好"：

1. **delta 斜率**：把 (变体 AP − 基线 AP) 对 epoch 回归。
   - slope ≈ 0 且 delta 稳定为正 → **平行偏移 = 真实质量增益**
   - slope < 0 → delta 缩小 = 只是训练加速
   - slope > 0 → 效应随训练增强
2. **等效加速**：基线追上变体终值需要多少 epoch。
3. **相对剩余余量**：delta 占基线该区间涨幅的比例。

### 现有数据的结果

| 配置 | delta 斜率（全程） | R² | 平均 delta | 为负的 epoch | 判定 |
|---|---:|---:|---:|---:|---|
| **R3-A**（3 seed） | **−0.0142** | 0.39 | +0.065 | 5/16 | 无效应 |
| **R3-B**（2 seed） | **+0.0296** | **0.67** | +0.270 | 2/16 | **效应随训练增强** |

R3-B 的 delta 从 ep3 的约 0 单调增长到 ep15 的 +0.52，
**方向是发散的，不是收敛的**——这反驳了"只是收敛快"的解释。
R3-A 的 delta 在 0 附近随机摆动，与无效应一致。

但要注意：delta / 基线 sd = 0.75（ep15），所以单点 +0.52 本身弱于 1 个种子标准差，
必须靠多种子与轨迹形状来支撑。

### 对结论的限制

即使 36ep 的 R3-B 保持 +0.5，也仍然不是"收敛后的高度"。要真正回答最终高度，
需要跑满 72ep 让学习率退火（2 个 run，约 60 GPU·h）。

这应作为论文中的 limitation 明确写出：**所有比较都在未收敛的训练预算下进行，
因此结论应表述为"在给定训练预算下更优"，而不是"收敛后更优"。**
"""


def main():
    text = io.open(PATH, encoding='utf-8').read()
    if '## 2.8 收敛性检查' in text:
        print('already recorded')
        return
    marker = '## 3. 两个补充分析'
    if marker not in text:
        io.open(PATH, 'a', encoding='utf-8').write(BLOCK)
        print('appended (section 3 marker not found)')
        return
    text = text.replace(marker, BLOCK.strip() + '\n\n' + marker, 1)
    io.open(PATH, 'w', encoding='utf-8').write(text)
    print('inserted section 2.8')


if __name__ == '__main__':
    main()
