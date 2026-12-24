"""R3 seed-extension analysis: is the +0.5 P4 gain stable across seeds?

Baseline is V-C3's 5-seed mean at epoch 15.  R3 runs are 16-epoch screens, so
epoch 15 is the comparable point.
"""
import json
import math
import os
import statistics as st
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "output", "20pct")
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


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
            values = record["test_coco_eval_bbox"]
            out[record["epoch"]] = {
                "AP": values[0] * 100, "AP50": values[1] * 100,
                "AP75": values[2] * 100, "APS": values[3] * 100,
                "APM": values[4] * 100, "APL": values[5] * 100,
            }
    return out


def ap_at(rel, epoch):
    row = curve(rel).get(epoch)
    return row["AP"] if row else None


def main():
    # baseline: V-C3, 5 seeds, epoch 15
    base_seeds = ["runs/V-C3"] + [f"seeds/seed{k}/V-C3" for k in range(1, 5)]
    base = [ap_at(d, 15) for d in base_seeds]
    base = [v for v in base if v is not None]
    bm = st.mean(base)
    print("=" * 74)
    print("基准：V-C3 在 ep15（n={}）".format(len(base)))
    print("=" * 74)
    print("  逐 seed: " + ", ".join("{:.2f}".format(v) for v in base))
    print("  均值 = {:.2f}  sd = {:.2f}".format(bm, st.stdev(base)))
    print()

    groups = {
        "R3-A（P4+P5 全注意力）": ["pivot/R3-A", "pivot/R3-A_seed1", "pivot/R3-A_seed2"],
        "R3-B（P4=MiTA）": ["pivot/R3-B", "pivot/R3-B_seed1", "pivot/R3-B_seed2"],
        "R3-C（两处都 MiTA）": ["pivot/R3-C"],
    }

    results = {}
    print("=" * 74)
    print("R3 三种子结果（ep15）")
    print("=" * 74)
    print("{:24s}{:>9s}{:>9s}{:>9s}{:>10s}{:>8s}{:>9s}".format(
        "run", "seed0", "seed1", "seed2", "均值", "sd", "Δ vs 基准"))
    for label, dirs in groups.items():
        vals = [ap_at(d, 15) for d in dirs]
        have = [v for v in vals if v is not None]
        cells = "".join("{:9.2f}".format(v) if v is not None else "{:>9s}".format("—")
                        for v in vals)
        if len(have) > 1:
            mean, sd = st.mean(have), st.stdev(have)
            print("{:24s}{}{:10.2f}{:8.2f}{:+9.2f}".format(
                label, cells, mean, sd, mean - bm))
            results[label] = have
        else:
            print("{:24s}{}{:>10s}{:>8s}{:>9s}".format(
                label, cells, "{:.2f}".format(have[0]) if have else "—", "—",
                "{:+.2f}".format(have[0] - bm) if have else "—"))
            results[label] = have

    print()
    print("=" * 74)
    print("逐种子 Δ vs 基准")
    print("=" * 74)
    for label in ("R3-A（P4+P5 全注意力）", "R3-B（P4=MiTA）"):
        vals = results.get(label, [])
        if not vals:
            continue
        deltas = [v - bm for v in vals]
        n = len(deltas)
        print("{}".format(label))
        print("  Δ: " + ", ".join("{:+.2f}".format(d) for d in deltas))
        if n > 1:
            m, sd = st.mean(deltas), st.stdev(deltas)
            t = m / (sd / math.sqrt(n)) if sd else float("inf")
            crit = T_CRIT.get(n - 1, 2.0)
            print("  均值 {:+.3f} ± {:.3f}  t={:.2f}  临界={}  → {}".format(
                m, sd, t, crit, "显著" if abs(t) > crit else "不显著"))
            print("  全部为正: {}".format(all(d > 0 for d in deltas)))
        print()

    # standalone one-sample test against the baseline mean
    print("=" * 74)
    print("单样本检验（H0: R3 均值 = 基准 {:.2f}）".format(bm))
    print("=" * 74)
    for label in ("R3-A（P4+P5 全注意力）", "R3-B（P4=MiTA）"):
        vals = results.get(label, [])
        if len(vals) < 2:
            continue
        deltas = [v - bm for v in vals]
        m, sd = st.mean(deltas), st.stdev(deltas)
        se = sd / math.sqrt(len(deltas))
        t = m / se if se else float("inf")
        print("  {:24s} Δ={:+.3f} ± {:.3f}  t={:.2f}".format(label, m, sd, t))

    # R3-B vs R3-A (does MiTA match full attention?)
    a = results.get("R3-A（P4+P5 全注意力）", [])
    b = results.get("R3-B（P4=MiTA）", [])
    if a and b:
        print()
        print("=" * 74)
        print("MiTA 能否替代全注意力")
        print("=" * 74)
        print("  R3-A 均值 = {:.2f}   R3-B 均值 = {:.2f}   差 = {:+.2f}".format(
            st.mean(a), st.mean(b), st.mean(b) - st.mean(a)))


if __name__ == "__main__":
    main()
