"""Separate a real quality gain from a training-speed gain.

The problem this solves
-----------------------
Nothing in this project has converged: the LR schedule never decays
(``milestones: [1000]``), so both the baseline and the variants are still
climbing at the epoch where they are compared.  At epoch 15 the curves gain
about 0.45 AP per epoch, which means a +0.5 AP difference is worth roughly one
epoch of extra training -- it could be "converges faster" rather than "reaches
higher".

Three diagnostics, all from curves that already exist:

1. **Delta slope.**  Regress (variant AP - baseline AP) on epoch over the
   usable range.  A slope near zero means a constant offset, i.e. a real
   quality gain.  A negative slope means the gap closes, i.e. the variant only
   converges faster.

2. **Effective epoch shift.**  For the variant's final AP, find the first epoch
   at which the baseline reaches it.  The gap between those two epochs is how
   much training the variant saves.  If the baseline never reaches it in the
   observed window, the gain is above the baseline's horizon and therefore a
   quality gain.

3. **Residual headroom.**  Compare the offset against how much AP the baseline
   still has left in the same window.  A +0.4 offset means little when the
   baseline is gaining +1.0 per 10 epochs, and a lot when it is gaining +0.1.

Usage
    python tools/curve_parallelism.py                 # R3-B 16ep vs baseline
    python tools/curve_parallelism.py --variant pivot/R3-B_36ep
"""
import argparse
import json
import os
import statistics as st
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "output", "20pct")

BASELINE_DIRS = ["runs/V-C3"] + [f"seeds/seed{k}/V-C3" for k in range(1, 5)]

VARIANTS = {
    "R3-A (P4+P5 vanilla)": ["pivot/R3-A", "pivot/R3-A_seed1", "pivot/R3-A_seed2"],
    "R3-B (P4=MiTA)": ["pivot/R3-B", "pivot/R3-B_seed1", "pivot/R3-B_seed2"],
    "R3-B_36ep (P4=MiTA)": ["pivot/R3-B_36ep"],
}


def curve(rel):
    path = os.path.join(ROOT, rel, "log.txt")
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if '"test_coco_eval_bbox"' not in line:
                continue
            record = json.loads(line)
            out[record["epoch"]] = record["test_coco_eval_bbox"][0] * 100
    return out


def mean_series(dirs):
    acc = {}
    for d in dirs:
        for ep, v in curve(d).items():
            acc.setdefault(ep, []).append(v)
    return {ep: st.mean(vs) for ep, vs in acc.items()}


def linreg(xs, ys):
    """Returns (slope, intercept, r2)."""
    n = len(xs)
    if n < 2:
        return None, None, None
    mx, my = st.mean(xs), st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None, None, None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    r2 = 1 - ss_res / ss_tot if ss_tot else None
    return slope, intercept, r2


def analyse(name, dirs, base, base_sd_at):
    var = mean_series(dirs)
    if not var:
        print(f"\n{name}: 无数据（未训练完）")
        return
    common = sorted(set(var) & set(base))
    if len(common) < 6:
        print(f"\n{name}: 可比 epoch 太少（{len(common)}）")
        return

    print()
    print("=" * 78)
    print(f"{name}   （可比 {len(common)} 个 epoch：{common[0]}–{common[-1]}）")
    print("=" * 78)

    print(f"  {'ep':>3s}{'基准':>9s}{'变体':>9s}{'delta':>9s}{'基准剩余头寸':>14s}")
    for ep in common:
        head = base[common[-1]] - base[ep]
        print(f"  {ep:3d}{base[ep]:9.2f}{var[ep]:9.2f}{var[ep]-base[ep]:+9.2f}{head:14.2f}")

    deltas = [var[e] - base[e] for e in common]
    eps = list(common)

    # --- 1. delta slope
    slope, intercept, r2 = linreg([float(e) for e in eps], deltas)
    tail = [e for e in eps if e >= eps[-1] - 5]
    tail_slope, _, _ = linreg([float(e) for e in tail],
                              [var[e] - base[e] for e in tail])

    print()
    print("  [1] delta 斜率（判定是否平行）")
    print(f"      全程 {eps[0]}–{eps[-1]}: slope={slope:+.4f} AP/epoch  R²={r2:.2f}"
          if slope is not None else "      数据不足")
    if tail_slope is not None:
        print(f"      后 5 epoch:      slope={tail_slope:+.4f} AP/epoch")
    print(f"      平均 delta = {st.mean(deltas):+.3f}  sd = {st.stdev(deltas):.3f}"
          f"  最小 {min(deltas):+.2f}  最大 {max(deltas):+.2f}")
    neg = sum(1 for d in deltas if d < 0)
    print(f"      为负的 epoch: {neg}/{len(deltas)}")

    if slope is not None:
        if abs(slope) < 0.01 and st.mean(deltas) > 0.2 and neg <= len(deltas) * 0.2:
            verdict = "平行偏移 → 真实质量增益"
        elif slope < -0.01:
            verdict = "delta 在缩小 → 只省训练时间"
        elif slope > 0.01:
            verdict = "delta 在扩大 → 效应随训练增强"
        else:
            verdict = "delta 在 0 附近 → 无效应"
        print(f"      → {verdict}")

    # --- 2. effective epoch shift
    print()
    print("  [2] 等效加速（基准追上变体终值需要多少 epoch）")
    target = var[eps[-1]]
    hit = None
    for ep in sorted(base):
        if base[ep] >= target:
            hit = ep
            break
    if hit is None:
        horizon = max(base)
        print(f"      变体终值 {target:.2f}，基准在 ep{horizon} 只有 {base[horizon]:.2f}")
        print(f"      → 基准在观测窗口内追不上，说明增益超出基准的可达范围")
    else:
        print(f"      变体在 ep{eps[-1]} 达到 {target:.2f}")
        print(f"      基准在 ep{hit} 达到同一水平")
        print(f"      → 等效节省 {eps[-1] - hit} 个 epoch"
              f"（{'变体更快' if hit > eps[-1] else '变体领先于基准的轨迹'}）")

    # --- 3. residual headroom
    print()
    print("  [3] 相对剩余余量（增益 vs 基线还没涨完的部分）")
    headroom = base[eps[-1]] - base[eps[0]]
    print(f"      基准在 {eps[0]}–{eps[-1]} 区间共涨 {headroom:+.2f} AP")
    print(f"      delta 均值 {st.mean(deltas):+.2f} = 该区间涨幅的 "
          f"{abs(st.mean(deltas))/headroom*100:.0f}%")
    sd = base_sd_at.get(eps[-1])
    if sd:
        print(f"      基线在 ep{eps[-1]} 的 seed sd = {sd:.2f}，"
              f"delta / sd = {st.mean(deltas)/sd:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default=None,
                        help="只分析指定的目录（相对 output/20pct）")
    args = parser.parse_args()

    base = mean_series(BASELINE_DIRS)
    # baseline seed sd per epoch
    acc = {}
    for d in BASELINE_DIRS:
        for ep, v in curve(d).items():
            acc.setdefault(ep, []).append(v)
    base_sd_at = {ep: st.stdev(vs) for ep, vs in acc.items() if len(vs) > 1}

    print(f"基准 = V-C3 的 {len(BASELINE_DIRS)} 个种子平均，最高 epoch {max(base)}")

    if args.variant:
        analyse(args.variant, [args.variant], base, base_sd_at)
    else:
        for name, dirs in VARIANTS.items():
            analyse(name, dirs, base, base_sd_at)

    print()
    print("=" * 78)
    print("解读口径")
    print("=" * 78)
    print("  平行（slope≈0 且 delta 稳定为正）: 变体在每个 epoch 都高出一截 → 质量增益")
    print("  收敛（slope<0）                : 变体早到但终点相同 → 只是训练加速")
    print("  发散（slope>0）                : 效应随训练增强 → 最强证据")
    print("  注意：所有曲线都未收敛（LR 从不退火），所以端点比较本身不足以定论。")


if __name__ == "__main__":
    main()
