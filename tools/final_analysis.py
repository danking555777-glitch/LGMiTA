"""Full post-seed-queue review: final 5-seed table, paired tests, power analysis.

Every number is read from the run logs.  The point of this script is to give
one authoritative snapshot after the seed queue finished, because the headline
numbers moved three times during the campaign (+0.45 -> +0.27 -> +0.18 controlled)
and the docs have to agree with the logs.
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
METRICS = ("AP", "AP50", "AP75", "APS", "APM", "APL")

SEEDS = {
    "V-C3": ["runs/V-C3"] + [f"seeds/seed{k}/V-C3" for k in range(1, 5)],
    "V-C2": ["runs/V-C2"] + [f"seeds/seed{k}/V-C2" for k in range(1, 5)],
    "V-LG2": ["runs/V-LG2"] + [f"seeds/seed{k}/V-LG2" for k in range(1, 5)],
}

CONTROLLED = [
    (0, "controlled/V-C2ctl_seed0", "controlled/V-LG2ctl_seed0"),
    (3, "seeds/seed3/V-C2", "controlled/V-LG2ctl_seed3"),
    (4, "seeds/seed4/V-C2", "controlled/V-LG2ctl_seed4"),
]

T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}


def curve(rel):
    path = os.path.join(ROOT, rel, "log.txt")
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if "test_coco_eval_bbox" not in line:
                continue
            record = json.loads(line)
            values = record["test_coco_eval_bbox"]
            out[record["epoch"]] = {m: v * 100 for m, v in zip(METRICS, values)}
    return out


def final(rel):
    series = curve(rel)
    return series.get(35)


def paired_report(label, a_vals, b_vals):
    deltas = [a - b for a, b in zip(a_vals, b_vals) if a is not None and b is not None]
    if len(deltas) < 2:
        print(f"  {label}: 数据不足")
        return None
    mean = st.mean(deltas)
    sd = st.stdev(deltas)
    se = sd / math.sqrt(len(deltas))
    t = mean / se if se else float("inf")
    crit = T_CRIT.get(len(deltas) - 1, 2.0)
    positive = sum(1 for d in deltas if d > 0)
    print(f"  {label}")
    print(f"    逐 seed: " + ", ".join(f"{d:+.2f}" for d in deltas))
    print(f"    ΔAP = {mean:+.3f} ± {sd:.3f}  n={len(deltas)}  t={t:.2f}  临界={crit}"
          f"  → {'显著' if abs(t) > crit else '不显著'}")
    print(f"    符号检验: {positive}/{len(deltas)} 为正"
          f"（二项检验 p={sign_test_p(positive, len(deltas)):.3f}）")
    return deltas


def sign_test_p(k, n):
    """Two-sided exact binomial p-value for k successes out of n, p=0.5."""
    from math import comb
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def power(delta, sd, alpha=0.05, target_power=0.8):
    """Paired-test sample size (normal approximation)."""
    z = 1.959964 + 0.841621
    return math.ceil(2 * z ** 2 * sd ** 2 / delta ** 2)


def main():
    print("=" * 78)
    print("一、最终 5-seed 表（640 / 20% COCO / 36ep / full val2017）")
    print("=" * 78)
    values = {}
    print(f"{'配置':10s}" + "".join(f"{'s'+str(i):>8s}" for i in range(5))
          + f"{'均值':>9s}{'sd':>7s}")
    for name, dirs in SEEDS.items():
        vals = [(final(d) or {}).get("AP") for d in dirs]
        values[name] = vals
        ok = [v for v in vals if v is not None]
        print(f"{name:10s}" + "".join(f"{v:8.2f}" if v else f"{'—':>8s}" for v in vals)
              + f"{st.mean(ok):9.2f}{st.stdev(ok):7.2f}")

    print()
    print("=" * 78)
    print("二、配对检验（同 seed 相减）")
    print("=" * 78)
    results = {}
    for a, b in (("V-LG2", "V-C2"), ("V-LG2", "V-C3"), ("V-C2", "V-C3")):
        results[(a, b)] = paired_report(f"{a} - {b}", values[a], values[b])
        print()

    print("  剔除 seed0（唯一使用 num_workers=4 管线）后：")
    for a, b in (("V-LG2", "V-C2"), ("V-LG2", "V-C3")):
        sub_a = values[a][1:]
        sub_b = values[b][1:]
        d = [x - y for x, y in zip(sub_a, sub_b) if x and y]
        m, sd = st.mean(d), st.stdev(d)
        t = m / (sd / math.sqrt(len(d)))
        print(f"    {a} - {b}: {m:+.3f} ± {sd:.3f}  n={len(d)}  t={t:.2f}"
              f"  临界={T_CRIT[len(d)-1]}  → {'显著' if abs(t) > T_CRIT[len(d)-1] else '不显著'}")

    print()
    print("=" * 78)
    print("三、受控实验（同初始化 + 同 RNG + 同管线）")
    print("=" * 78)
    ctrl_deltas = []
    for seed, control_rel, variant_rel in CONTROLLED:
        a, b = final(control_rel), final(variant_rel)
        if a and b:
            d = b["AP"] - a["AP"]
            ctrl_deltas.append(d)
            print(f"  seed{seed}: 对照 {a['AP']:.2f} → 变体 {b['AP']:.2f}   Δ={d:+.2f}")
    m, sd = st.mean(ctrl_deltas), st.stdev(ctrl_deltas)
    t = m / (sd / math.sqrt(len(ctrl_deltas)))
    crit = T_CRIT[len(ctrl_deltas) - 1]
    print(f"  受控 ΔAP = {m:+.3f} ± {sd:.3f}  n={len(ctrl_deltas)}"
          f"  t={t:.2f}  临界={crit}  → {'显著' if abs(t) > crit else '不显著'}")

    print()
    print("  受控 vs 非受控（剔 seed0）:")
    unc = results[("V-LG2", "V-C2")][1:]
    print(f"    受控     : {m:+.3f} ± {sd:.3f}")
    print(f"    非受控   : {st.mean(unc):+.3f} ± {st.stdev(unc):.3f}")
    print(f"    差距     : {abs(m - st.mean(unc)):.3f} AP")

    print()
    print("=" * 78)
    print("四、统计功效：还需要多少 seed")
    print("=" * 78)
    unc_sd = st.stdev(unc)
    for label, delta, sdv in (
        ("非受控 V-LG2-V-C2（Δ=+0.355, sd=%.3f）" % unc_sd, st.mean(unc), unc_sd),
        ("受控（Δ=+0.183, sd=%.3f）" % sd, m, sd),
    ):
        print(f"  {label}: 达到 p<0.05 / power 0.8 需 n = {power(delta, sdv)} seeds")

    print()
    print("=" * 78)
    print("五、分指标：效应落在哪里")
    print("=" * 78)
    print(f"{'指标':6s}{'V-C3':>9s}{'V-C2':>9s}{'V-LG2':>9s}{'LG2-C2':>10s}")
    for metric in METRICS:
        agg = {}
        for name, dirs in SEEDS.items():
            vals = [(final(d) or {}).get(metric) for d in dirs]
            agg[name] = st.mean([v for v in vals if v is not None])
        print(f"{metric:6s}{agg['V-C3']:9.2f}{agg['V-C2']:9.2f}{agg['V-LG2']:9.2f}"
              f"{agg['V-LG2'] - agg['V-C2']:+10.2f}")


if __name__ == "__main__":
    main()
