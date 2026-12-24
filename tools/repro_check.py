"""Early read on run-to-run reproducibility.

Three runs share the identical config and seed (R3-B 16ep, R3-B_36ep,
R3-B_repro1).  For the epochs all three have finished, the spread between them
is the reproducibility floor: same init, same data order, only CUDA
non-determinism differs.  That floor is the number any +-0.x AP claim has to
beat.
"""
import json
import os
import statistics as st
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def cur(rel):
    path = os.path.join("output", "20pct", rel, "log.txt")
    if not os.path.exists(path):
        return {}
    return {json.loads(l)["epoch"]: json.loads(l)["test_coco_eval_bbox"][0] * 100
            for l in open(path, encoding="utf-8") if l.strip()}


RUNS = {
    "R3-B (16ep)": "pivot/R3-B",
    "R3-B_36ep": "pivot/R3-B_36ep",
    "R3-B_repro1": "pivot/R3-B_repro1",
    "R3-B_repro2": "pivot/R3-B_repro2",
}

series = {name: cur(rel) for name, rel in RUNS.items()}
available = {n: s for n, s in series.items() if s}
print("可用 run:", ", ".join(f"{n}({len(s)}ep)" for n, s in available.items()))
print()

common = set.intersection(*[set(s) for s in available.values()]) if available else set()
common = sorted(common)
if not common:
    print("没有共同 epoch，无法比较")
    sys.exit(0)

print("=" * 74)
print("同一 (config, seed) 的多次运行，逐 epoch AP")
print("=" * 74)
names = list(available)
print(f"{'ep':>3}" + "".join(f"{n:>14}" for n in names) + f"{'极差':>9}{'sd':>8}")
for ep in common:
    vals = [available[n][ep] for n in names]
    row = f"{ep:3d}" + "".join(f"{v:14.2f}" for v in vals)
    spread = max(vals) - min(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    row += f"{spread:9.2f}{sd:8.2f}"
    print(row)

print()
print("=" * 74)
print("复现性统计（同 config 同 seed 的运行间差异）")
print("=" * 74)
last = common[-1]
vals_last = [available[n][last] for n in names]
spreads = []
for ep in common:
    vals = [available[n][ep] for n in names]
    spreads.append(max(vals) - min(vals))

print(f"  共同 epoch 范围      : {common[0]}–{last}")
print(f"  在 ep{last}（最新共同点）:")
print(f"    各 run 值         : " + ", ".join(f"{v:.2f}" for v in vals_last))
print(f"    均值 ± sd         : {st.mean(vals_last):.2f} ± {st.stdev(vals_last):.2f}"
      f"  (n={len(vals_last)})")
print(f"    极差              : {max(vals_last)-min(vals_last):.2f} AP")
print(f"  全程平均极差        : {st.mean(spreads):.2f} AP")
print(f"  全程最大极差        : {max(spreads):.2f} AP")

print()
print("=" * 74)
print("对照：这样一个复现性噪声意味着什么")
print("=" * 74)
noise = st.stdev(vals_last) if len(vals_last) > 1 else None
if noise is not None:
    for label, effect in (("R3-B 原始 +0.56（4 次重复最高值）", 0.56),
                          ("R3-B 修正 +0.23（R3-B − R3-A）", 0.23),
                          ("V-LG2 声称的 +0.426", 0.426),
                          ("AIFI-MiTA 的 +0.18", 0.18)):
        print(f"  {label:28s} / 复现性 sd {noise:.2f} = {effect/noise:.1f} sd")
    print()
    print("  经验判据：效应 > 2 sd 才值得认真对待，> 3 sd 才可宣称。")
    print("  注：R3-B 的 42.46 是 4 次重复中的最高值；计入重复后 R3-B − R3-A = +0.23 (n.s.)。")
