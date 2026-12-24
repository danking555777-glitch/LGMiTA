"""Record the R3 seed-extension finding in the planning docs.

Quoting note: this file uses single-quoted Python literals and CJK quotation
marks U+201C/U+201D inside Chinese prose, so no literal can terminate early.
"""
import io

PLAN = 'docs/plan_pivot_r3.md'
PROGRESS = 'docs/PROGRESS.md'

LQ = '\u201c'
RQ = '\u201d'

BLOCK = """
---

## 5. R3 补种子结果（2026-12-14 10:30 更新）—— seed 0 的结论被部分推翻

R3-A 与 R3-B 各补两个种子（16 epoch，ep15 与基准比较）。基准 = V-C3 的
5-seed 在 ep15 的均值 **41.90 ± 0.36**（逐 seed 41.51 / 42.30 / 41.75 / 41.68 / 42.27）。

### 5.1 结果

| run | seed0 | seed1 | seed2 | 均值 | sd | Δ vs 基准 |
|---|---:|---:|---:|---:|---:|---:|
| **R3-A**（P4+P5 全注意力） | 42.43 | 41.86 | 41.74 | 42.01 | 0.37 | **+0.105 ± 0.367** |
| **R3-B**（P4=MiTA） | 42.46 | 42.38 | 待跑 | 42.42 | 0.06 | **+0.519 ± 0.060** |
| R3-C（两处都 MiTA） | 41.92 | — | — | 41.92 | — | +0.02 |

逐种子 ΔAP：

- **R3-A**：+0.52, −0.05, −0.16 → 全部为正 = **False**
- **R3-B**：+0.56, +0.48 → 全部为正 = **True**

### 5.2 结论修正

**原结论（基于 seed 0）**：P4 全局上下文有效（R3-A +0.52），MiTA 以 1/26 成本复现（差 +0.04）。

**修正后**：

| 主张 | 修正后状态 |
|---|---|
| P4 全局上下文本身有效 | **不成立**。全注意力三种子 +0.52 / −0.05 / −0.16，均值 +0.105 不显著 |
| MiTA 能替代全注意力 | **表述需改**。不是持平，而是 R3-B 比 R3-A 高 **+0.41** |
| MiTA 在 P4 有效 | **成立**（+0.56 / +0.48，sd 0.06） |

**增益是 MiTA 特有的，不是全局上下文这个动作本身带来的。**

全注意力的逐 epoch 轨迹更能说明：seed0 从 ep2 起稳定 +0.5；
seed1 与 seed2 从 ep4 起稳定为**负**（ep10-15 均值 −0.238 / −0.275），
到 ep15 才回到基准附近。不是噪声，是系统性无效。

### 5.3 对 P3 实验的影响（重要）

原来的 P3 设计假设"vanilla 太贵所以没人做，MiTA 让它变得可行"。现在这个前提动摇：

| P3 run | 原假设 | 修正后 |
|---|---|---|
| P3-A（vanilla 全注意力） | 精度上界 | **可能本身就不涨点**，降为参考 |
| P3-B16（MiTA, pool 16） | 主实验 | **仍为主实验**，重要性上升 |
| P3-B5（MiTA, pool 5） | landmark 消融 | 不变 |
| P3-C（可变形注意力） | 诚实性检查 | **重要性上升**：若可变形也不涨点，则证明是 MiTA 路由特有 |

**新叙事**：密集全局注意力在 P4 上无效；MiTA 的稀疏 landmark 路由在同样参数下给出稳定 +0.5。
说明有效的不是全局建模本身，而是 MiTA 的路由结构。

这比原来的"算力解锁"更反直觉，也更有意思，但需要机制解释支撑。

### 5.4 待确认

1. **R3-B seed2**（跑到 ep8，预计 12-14 13:20 完成）：若也在 +0.4 以上，n=3 均值约 +0.5 且 sd 很小。
2. **16 epoch 的局限**：AIFI-MiTA 的增益在 36 epoch 下从 +1.18 衰减到 +0.18。
   R3 只有 16 epoch，**+0.5 可能在 36 epoch 下衰减**。这是 P3 决策的最大不确定性。
3. **机制解释缺失**：为什么全注意力无效而 MiTA 有效？可能：
   - MiTA 路由等价于可学习 token 剪枝，起正则作用（与 AIFI-MiTA 早期增益同源）
   - 密集注意力扰乱 P4 的 CNN 局部特征
   需看 attention 分布 / token 覆盖率验证。

### 5.5 建议

**P3 仍值得做，但目的要改为回答"MiTA 的路由为什么有效"**，而不是"让全局建模变便宜"。

替代方案（更稳）：先做 **36ep 的 R3-B**（1 个 run，15 h）验证 +0.5 是否持久，
再决定 167 h 的 P3。这比直接上 P3 风险低得多。
"""


def main():
    text = io.open(PLAN, encoding='utf-8').read()
    if '## 5. R3 补种子结果' in text:
        print(PLAN + ': already recorded')
    else:
        io.open(PLAN, 'a', encoding='utf-8').write(BLOCK)
        print(PLAN + ': appended seed-extension finding')

    prog = io.open(PROGRESS, encoding='utf-8').read()
    if '全注意力在 P4 无效' in prog:
        print(PROGRESS + ': already updated')
        return
    marker = '| ~~12-13 04:00~~ **已完成** | R3 完成 |'
    idx = prog.find(marker)
    if idx == -1:
        print(PROGRESS + ': row not found, skipped')
        return
    end = prog.find('\n', idx)
    new_row = ('| ~~12-13~~ **已完成，补种子后修正** | R3 三种子 | '
               '**全注意力在 P4 无效**（+0.52/−0.05/−0.16，均值 +0.105）；'
               '**MiTA 在 P4 有效**（+0.56/+0.48）；注入两次更差（−0.55）→ '
               '增益是 MiTA 路由特有，非' + LQ + '全局上下文' + RQ + '本身 |')
    prog = prog[:idx] + new_row + prog[end:]
    io.open(PROGRESS, 'w', encoding='utf-8').write(prog)
    print(PROGRESS + ': updated R3 row')


if __name__ == '__main__':
    main()
