"""Has anything actually converged? Measure the residual slope of each curve.

The question this answers: are the 16-epoch R3 comparisons measuring "final
quality" or merely "learning speed"?  If every curve is still climbing at the
epoch where we compare, then a +0.5 difference means "reaches a given AP
sooner", not "reaches a higher AP", and the whole placement verdict needs
re-reading.

Reports, for each configuration:
  * AP at a few checkpoints
  * the increment over the last 5 and 10 epochs (residual slope)
  * whether the curve is still rising
"""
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


def curve(rel):
    path = os.path.join(ROOT, rel, "log.txt")
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if '"test_coco_eval_bbox"' not in line:
                continue
            record = json.loads(line)
            out[record["epoch"]] = record["test_coco_eval_bbox"][0] * 100
    return out


def mean_curve(dirs):
    acc = {}
    for d in dirs:
        for ep, v in curve(d).items():
            acc.setdefault(ep, []).append(v)
    return {ep: st.mean(vs) for ep, vs in acc.items() if len(vs) >= 1}, \
           {ep: (len(vs), st.stdev(vs) if len(vs) > 1 else 0.0) for ep, vs in acc.items()}


def report(label, dirs, marks):
    m, info = mean_curve(dirs)
    if not m:
        print(f"{label}: 无数据")
        return
    last = max(m)
    print(f"\n{label}  (n={info[last][0]} seeds, 最高 epoch={last})")
    header = "  epoch  " + "".join(f"{e:>8d}" for e in marks if e in m) + "   末10ep增量  末5ep增量"
    print(header)
    row = "  AP     "
    for e in marks:
        row += f"{m[e]:8.2f}" if e in m else f"{'—':>8s}"
    d10 = (m[last] - m[last - 10]) if (last - 10) in m else None
    d5 = (m[last] - m[last - 5]) if (last - 5) in m else None
    row += f"{d10:12.2f}" if d10 is not None else f"{'—':>12s}"
    row += f"{d5:12.2f}" if d5 is not None else f"{'—':>12s}"
    print(row)
    # slope per epoch over the tail
    if d5 is not None:
        print(f"  末 5 epoch 平均每 epoch 增益 = {d5/5:+.3f} AP/epoch")


def main():
    base36 = ["runs/V-C3"] + [f"seeds/seed{k}/V-C3" for k in range(1, 5)]
    print("=" * 78)
    print("一、V-C3 基线（5 seed 平均，36 epoch）—— 到 ep35 收敛了吗")
    print("=" * 78)
    report("V-C3 36ep", base36, [0, 5, 10, 15, 20, 25, 30, 33, 35])

    print()
    print("=" * 78)
    print("二、R3 各配置（16 epoch 筛选，单/双种子）")
    print("=" * 78)
    report("R3-A（P4+P5 全注意力）",
           ["pivot/R3-A", "pivot/R3-A_seed1", "pivot/R3-A_seed2"],
           [0, 5, 10, 12, 13, 14, 15])
    report("R3-B（P4=MiTA）",
           ["pivot/R3-B", "pivot/R3-B_seed1"],
           [0, 5, 10, 12, 13, 14, 15])
    report("基准 V-C3（仅前 16 epoch，5 seed）",
           base36, [0, 5, 10, 12, 13, 14, 15])

    print()
    print("=" * 78)
    print("三、关键判断：16ep 的差异是收敛速度还是最终高度")
    print("=" * 78)
    b, _ = mean_curve(base36)
    a, _ = mean_curve(["pivot/R3-A", "pivot/R3-A_seed1", "pivot/R3-A_seed2"])
    r, _ = mean_curve(["pivot/R3-B", "pivot/R3-B_seed1"])

    print("\n  逐 epoch 差值（相对同 epoch 的 V-C3 均值）：")
    print(f"  {'ep':>3s}{'基准':>8s}{'R3-A':>9s}{'delta_A':>9s}{'R3-B':>9s}{'delta_B':>9s}")
    for ep in range(0, 16):
        if ep not in b:
            continue
        av = a.get(ep)
        rv = r.get(ep)
        line = f"  {ep:3d}{b[ep]:8.2f}"
        line += f"{av:9.2f}{av-b[ep]:+9.2f}" if av else f"{'—':>9s}{'—':>9s}"
        line += f"{rv:9.2f}{rv-b[ep]:+9.2f}" if rv else f"{'—':>9s}{'—':>9s}"
        print(line)

    print("\n  末段斜率对比（ep13→15）：")
    for name, series in (("基准 V-C3", b), ("R3-A", a), ("R3-B", r)):
        if 13 in series and 15 in series:
            print(f"    {name:12s} ep13={series[13]:6.2f} ep15={series[15]:6.2f} "
                  f"增益={series[15]-series[13]:+.2f}")
    print("\n  V-C3 在 ep30→35 的增益（36ep 训练仍未收敛的证据）：")
    if 30 in b and 35 in b:
        print(f"    ep30={b[30]:.2f} ep35={b[35]:.2f} 增益={b[35]-b[30]:+.2f}"
              f"  ({'仍在上升' if b[35] > b[30] else '已平'}）")
    if 33 in b and 35 in b:
        print(f"    ep33={b[33]:.2f} ep35={b[35]:.2f} 增益={b[35]-b[33]:+.2f}")


if __name__ == "__main__":
    main()
