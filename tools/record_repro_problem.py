"""Record the reproducibility problem found on 2026-12-15.

The 36-epoch repeat of R3-B (same config, same seed) landed 0.73 AP below the
16-epoch run at epoch 15, although the only differing cfg fields are `epoches`
and `output_dir`, and `epoches` merely bounds the training loop.  The cause is
CUDA non-determinism (cudnn.deterministic is never enabled), amplified by the
chaotic nature of training.

Consequence: a single-run difference of +-0.5 AP cannot be resolved, so the
36-epoch "no effect" reading is inconclusive rather than negative.
"""
import io

PATH = 'docs/analysis_review.md'

BLOCK = """
---

## 2.9 复现性问题：同种子同配置的两个 run 相差 0.73 AP（2026-12-15 发现）

### 发现经过

为验证 R3-B（P4=MiTA）的 +0.564 是否在 36 epoch 下持久，跑了 36 epoch 版本。
结果：

| run | epoch 设置 | ep15 AP | ep35 AP |
|---|---|---:|---:|
| R3-B（16ep） | epoches=16 | **42.46** | — |
| R3-B_36ep | epoches=36 | **41.73** | 45.38 |
| V-C3 基准 | epoches=36 | 41.90 | 45.43 |

**同配置、同 seed（0），仅总 epoch 不同，ep15 相差 0.73 AP。**

### 排除配置差异

用 `ast.literal_eval` 解析两个 run 的完整 cfg dump，逐字段比对：

```
顶层差异字段 = ['epoches', 'output_dir', 'yaml_cfg']
yaml_cfg 差异字段 = ['epoches', 'output_dir']
epoches: 16 -> 36
```

代码中 `epoches` 的全部使用点（grep 确认）：

```
_config.py:56      self.epoches : int = None
det_solver.py:31   for epoch in range(start_epcoch, args.epoches)
```

**只影响训练循环上限，不改变任何训练动力学。** 因此前 16 个 epoch 本应逐位一致。

### 根因：CUDA 非确定性

`src/misc/dist_utils.py:229`：

```python
def setup_seed(seed, deterministic=False):
    ...
    if torch.backends.cudnn.is_available() and deterministic:
        torch.backends.cudnn.deterministic = True
```

`deterministic` 默认 `False`，且 `train.py` 调用时未传该参数。因此
cuDNN 算法选择、atomic 累加等带来的微小数值差异会逐 epoch 放大：

| epoch | train_loss 相对差 |
|---|---:|
| 0 | 0.118% |
| 3 | 0.467% |
| 5 | 1.286% |

到 ep15 放大成 0.73 AP。

### 影响评估

| 结论类型 | 受影响程度 |
|---|---|
| **单 run 比较**（如 R3-B_36ep 的 −0.05） | **严重**。±0.7 的噪声下无法分辨 +0.5 的效应 |
| **多种子配对**（V-LG2 5/5 为正，R3-B 3/3 为正） | 中等。符号一致性仍有力，但效应量可能被高估 |

**具体影响**：
- 36ep 的单次结果（45.38 vs 45.43，Δ=−0.05）**不能作为"效应不持久"的证据**，
  它同样无法排除 +0.5 的效应存在。
- R3-B 三个种子 42.46/42.38/42.56（sd 0.09）过于紧密，
  与单对重复 0.73 的差距不协调 —— 需要用重复实验来定标。

### 正在做的定标实验

`--phase repro`：把 R3-B（同配置同 seed 0）再跑两遍（16ep × 2，约 13 GPU·h），
得到同一 (config, seed) 的 3 个样本，直接测出复现性标准差。

判据：

| 复现性 sd | 含义 | 后续 |
|---|---|---|
| < 0.2 | 单次比较可靠，36ep 的 −0.05 是可信的无效应 | R3-B 的 +0.56 也存疑，需重新解释 |
| 0.2 ~ 0.5 | 中等噪声，需要多种子 | 所有结论都要按 n≥3 重述 |
| > 0.5 | 单次比较完全不可用 | 必须开 `cudnn.deterministic=True` 重做关键对比 |

### 建议的长期修正

1. **关键对比开启确定性训练**：`torch.use_deterministic_algorithms(True)` +
   `cudnn.deterministic=True`。代价是速度下降，但能保证同种子逐位复现。
2. **论文中报告复现性**：给出"同种子重复"的 sd，作为效应量的下界噪声。
3. **所有 ≤0.5 AP 的主张都需要 n≥3 且符号一致**。
"""


def main():
    text = io.open(PATH, encoding='utf-8').read()
    if '## 2.9 复现性问题' in text:
        print('already recorded')
        return
    marker = '## 3. 两个补充分析'
    if marker in text:
        text = text.replace(marker, BLOCK.strip() + '\n\n' + marker, 1)
        io.open(PATH, 'w', encoding='utf-8').write(text)
        print('inserted section 2.9')
    else:
        io.open(PATH, 'a', encoding='utf-8').write(BLOCK)
        print('appended section 2.9')


if __name__ == '__main__':
    main()
