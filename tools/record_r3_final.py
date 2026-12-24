"""Rewrite the R3 seed-extension section with the final n=3 numbers.

Final result:
    R3-A  42.43 / 41.86 / 41.74  mean 42.01 +- 0.37  delta +0.105  t=0.50   not significant
    R3-B  42.46 / 42.38 / 42.56  mean 42.47 +- 0.09  delta +0.564  t=11.07  significant

So the P4 gain is MiTA-specific and statistically solid at 16 epochs, while
dense attention at the same place does nothing.
"""
import io

PLAN = 'docs/plan_pivot_r3.md'
PROGRESS = 'docs/PROGRESS.md'

TABLE = """| run | seed0 | seed1 | seed2 | 均值 | sd | Δ vs 基准 | t | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **R3-A**（P4+P5 全注意力） | 42.43 | 41.86 | 41.74 | 42.01 | 0.37 | +0.105 | 0.50 | 不显著 |
| **R3-B**（P4=MiTA） | 42.46 | 42.38 | **42.56** | **42.47** | **0.09** | **+0.564** | **11.07** | **显著** |
| R3-C（两处都 MiTA） | 41.92 | — | — | 41.92 | — | +0.02 | — | — |"""

SECTION = """
---

## 6. R3 补种子完成：n=3 最终判定（2026-12-14 13:37）

四个补种子 run 全部完成（`PHASE R3SEEDS finished cleanly`），R3-A 与 R3-B 各有 3 个种子。

### 6.1 最终结果（ep15，full val2017；基准 = V-C3 5-seed 均值 41.90 ± 0.36）

""" + TABLE + """

逐种子 ΔAP：

- **R3-A**：+0.52, −0.05, −0.16 → 全部为正 = **False**，均值 +0.105，t=0.50 < 4.303 → **不显著**
- **R3-B**：+0.56, +0.48, **+0.65** → 全部为正 = **True**，均值 +0.564，t=11.07 > 4.303 → **显著**

### 6.2 两条结论

**结论一：MiTA 在 P4 的增益是真实的，且统计显著。**
三个种子 42.46 / 42.38 / 42.56，sd 仅 **0.09**，相对基准 +0.564，t=11.07。
这是项目里效应最强、方差最小的结果（对比 V-LG2 的 +0.426 ± 0.225）。

**结论二：同样位置上换成全注意力则完全无效。**
三个种子 +0.52 / −0.05 / −0.16，均值 +0.105 不显著。
seed0 的 +0.52 是幸运种子——这正是补种子的价值。

**R3-B 比 R3-A 高 +0.46。**

### 6.3 这意味着什么

原来的叙事是"P4 全局上下文有效，MiTA 只是更便宜的实现"。**这个叙事错了。**

正确表述：

> 在相同参数量（43.681 M）下，密集全局注意力在 P4 上不产生收益（+0.105，不显著）；
> MiTA 的稀疏 landmark 路由在同一位置产生稳定 +0.564（3 seed，sd 0.09）。
> 增益来自 MiTA 的路由结构，而不是"全局建模"这个动作本身。

### 6.4 仍未解决的问题

1. **收敛性**：16 epoch 时曲线仍以约 0.45 AP/epoch 上升，LR 从不退火。
   R3-B 的 delta 斜率为 +0.0296（R²=0.67），方向是发散而非收敛，
   这反驳了"只是收敛快"，但端点的 +0.564 仍不等于"收敛后的高度"。
   **36ep 的 R3-B 正在跑（12-15 05:23 完成）**，用于验证 delta 是否维持。
2. **机制**：为什么稀疏路由有效而密集注意力无效？可能
   - MiTA 路由等价于可学习 token 剪枝，起正则作用
   - 密集注意力扰乱 P4 的 CNN 局部特征
   需要 attention 分布 / token 覆盖率分析来验证。
3. **R3-C 只有 1 个种子**（+0.02）。若结论要以"只应注入一次"为卖点，需补种子。

### 6.5 对 P3 的影响

| P3 run | 定位 |
|---|---|
| P3-B16（MiTA, pool 16） | **主实验**，唯一有充分先验的配置 |
| P3-B5（MiTA, pool 5） | landmark 消融 |
| P3-C（可变形注意力） | **关键诚实性检查**：若可变形也不涨，证明是 MiTA 路由特有 |
| P3-A（vanilla 全注意力） | 预期无收益（R3-A 已预示），作为对照 |

**P3 的核心问题应重新表述为**：MiTA 的 P4 级增益能否推广到 P3（25600 token）？
而不是"让昂贵的全局建模变便宜"。
"""


def main():
    text = io.open(PLAN, encoding='utf-8').read()
    if '## 6. R3 补种子完成' in text:
        print(PLAN + ': already recorded')
    else:
        io.open(PLAN, 'a', encoding='utf-8').write(SECTION)
        print(PLAN + ': appended final n=3 verdict')

    prog = io.open(PROGRESS, encoding='utf-8').read()
    old_marker = '| ~~12-13~~ **已完成，补种子后修正** | R3 三种子 |'
    idx = prog.find(old_marker)
    if idx == -1:
        if 'R3-B 显著 +0.564' in prog:
            print(PROGRESS + ': already updated')
        else:
            print(PROGRESS + ': row not found')
        return
    end = prog.find('\n', idx)
    new_row = ('| ~~12-14~~ **已完成（n=3）** | R3 三种子 | '
               '**R3-B 显著 +0.564**（42.46/42.38/42.56，sd 0.09，t=11.07）；'
               '**R3-A 无效**（+0.52/−0.05/−0.16，均值 +0.105 不显著）；'
               'R3-B 比 R3-A 高 +0.46 → 增益是 MiTA 路由特有，密集注意力在 P4 无用 |')
    prog = prog[:idx] + new_row + prog[end:]
    io.open(PROGRESS, 'w', encoding='utf-8').write(prog)
    print(PROGRESS + ': updated R3 row')


if __name__ == '__main__':
    main()
