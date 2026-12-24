"""Figure for the MiTA-on-RT-DETR evidence review.

Produces ``docs/analysis_3seed.png`` with three panels:

  (a) three-seed mean AP curves for the four configs that actually have three
      seeds, with +-1 std bands;
  (b) the paired effect of each change with its 95% confidence interval, so it
      is immediately visible which effects are distinguishable from noise;
  (c) the gamma gate trajectories, showing that the sign of gamma is a gauge
      freedom while its magnitude settles around 0.13-0.16.

Usage:
    python tools/make_review_figure.py
"""
import glob
import json
import math
import os
import re
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "analysis_3seed.png")

SEEDS = {
    "V-C3": ["runs/V-C3", "seeds/seed1/V-C3", "seeds/seed2/V-C3"],
    "M-C3": ["runs/M-C3", "seeds/seed1/M-C3", "seeds/seed2/M-C3"],
    "V-LG2": ["runs/V-LG2", "seeds/seed1/V-LG2", "seeds/seed2/V-LG2"],
    "V-C2": ["runs/V-C2", "seeds/seed1/V-C2", "seeds/seed2/V-C2"],
}
COLORS = {"V-C3": "#4C4C4C", "M-C3": "#D1495B", "V-LG2": "#1B7F79", "V-C2": "#5B8DEF"}
LABELS = {
    "V-C3": "RT-DETR baseline (vanilla AIFI + CSPRep-3)",
    "M-C3": "MiTA AIFI + CSPRep-3",
    "V-LG2": "LG-MiTA global branch + CSPRep-2  <-- best",
    "V-C2": "capacity control (vanilla AIFI + CSPRep-2)",
}


def ap_curve(path):
    """Return {epoch: AP} from a training log."""
    curve = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if '"test_coco_eval_bbox"' not in line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            values = record.get("test_coco_eval_bbox")
            if values and len(values) >= 12:
                curve[record["epoch"]] = values[0] * 100.0
    return curve


def load_seeds():
    data = {}
    for name, relations in SEEDS.items():
        curves = []
        for rel in relations:
            path = os.path.join(ROOT, "output", "20pct", rel, "log.txt")
            if os.path.exists(path):
                curves.append(ap_curve(path))
        data[name] = curves
    return data


def load_gammas():
    pattern = re.compile(r"\[gate\]\s+(\S+)gamma\s*=\s*([-0-9.]+)")
    series = {}
    for path in glob.glob(os.path.join(ROOT, "output", "20pct", "logs", "*.log")):
        stem = os.path.basename(path)
        if not any(tag in stem for tag in ("LG2", "LG3", "CS2")):
            continue
        values = []
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                match = pattern.search(line)
                if match:
                    values.append(float(match.group(2)))
        key = stem.replace(".log", "").replace("continue36_", "").replace("continue2_", "")
        if len(values) >= 5 and key not in series:
            series[key] = values
    return series


def main():
    data = load_seeds()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    fig.subplots_adjust(wspace=0.28, left=0.06, right=0.985, top=0.87, bottom=0.13)

    # ---------------- panel (a): curves ----------------
    ax = axes[0]
    for name, curves in data.items():
        if len(curves) < 3:
            continue
        epochs = sorted(set.intersection(*[set(c) for c in curves]))
        means = np.array([st.mean([c[e] for c in curves]) for e in epochs])
        stds = np.array([st.stdev([c[e] for c in curves]) for e in epochs])
        ax.plot(epochs, means, color=COLORS[name], lw=2.0, label=LABELS[name])
        ax.fill_between(epochs, means - stds, means + stds,
                        color=COLORS[name], alpha=0.16, lw=0)
    ax.set_xlabel("epoch")
    ax.set_ylabel("AP (full COCO val2017, %)")
    ax.set_title("(a) 3-seed mean$\\pm$std, 640px, 20% COCO", fontsize=11)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=7.2, loc="lower right", framealpha=0.92)
    ax.set_xlim(0, 35)

    # inset: the absolute curves overlap almost completely, so show the
    # difference against the baseline where the actual effect lives.
    base = data["V-C3"]
    base_eps = sorted(set.intersection(*[set(c) for c in base]))
    base_mean = {e: st.mean([c[e] for c in base]) for e in base_eps}
    inset = ax.inset_axes([0.13, 0.50, 0.40, 0.32])
    for name in ("M-C3", "V-LG2"):
        curves = data[name]
        eps = sorted(set.intersection(*[set(c) for c in curves], set(base_mean)))
        diffs = np.array([[c[e] - base_mean[e] for e in eps] for c in curves])
        inset.plot(eps, diffs.mean(0), color=COLORS[name], lw=1.4)
        inset.fill_between(eps, diffs.mean(0) - diffs.std(0), diffs.mean(0) + diffs.std(0),
                           color=COLORS[name], alpha=0.18, lw=0)
    inset.axhline(0, color="#222222", lw=0.8)
    inset.set_title("$\\Delta$AP vs baseline", fontsize=7.5, pad=2)
    inset.tick_params(labelsize=6, length=2)
    inset.grid(alpha=0.2, lw=0.4)

    # ---------------- panel (b): effect sizes ----------------
    ax = axes[1]
    effects = [
        ("MiTA AIFI\n(M-C3 - V-C3)", "M-C3", "V-C3"),
        ("global branch\n(V-LG2 - V-C2)", "V-LG2", "V-C2"),
        ("global branch\n(V-LG2 - V-C3)", "V-LG2", "V-C3"),
        ("drop RepVGG\n(V-C2 - V-C3)", "V-C2", "V-C3"),
    ]
    names, means, errs = [], [], []
    for label, better, base in effects:
        diffs = []
        for first, second in zip(data[better], data[base]):
            if 35 in first and 35 in second:
                diffs.append(first[35] - second[35])
        mean = st.mean(diffs)
        margin = 4.303 * st.stdev(diffs) / math.sqrt(len(diffs))
        names.append(label)
        means.append(mean)
        errs.append(margin)
    y = np.arange(len(names))[::-1]
    significant = [abs(m) > e for m, e in zip(means, errs)]
    bars = ax.barh(y, means, xerr=errs, height=0.55,
                   color=["#1B7F79" if s else "#B0B0B0" for s in significant],
                   error_kw=dict(ecolor="#333333", lw=1.2, capsize=4))
    ax.axvline(0, color="#222222", lw=1.0)
    for yi, m, e, s in zip(y, means, errs, significant):
        ax.text(m + (e if m >= 0 else -e) + (0.06 if m >= 0 else -0.06), yi,
                f"{m:+.2f}{'  *' if s else ''}", va="center",
                ha="left" if m >= 0 else "right", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("$\\Delta$ AP at epoch 35 (95% CI)")
    ax.set_title("(b) effect size vs noise\n(green = CI excludes 0)", fontsize=11)
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.set_xlim(-0.9, 1.8)

    # ---------------- panel (c): gamma ----------------
    ax = axes[2]
    series = load_gammas()
    palette = ["#1B7F79", "#D1495B", "#5B8DEF", "#E8A33D", "#8E6C8A"]
    for idx, (name, values) in enumerate(sorted(series.items())):
        ax.plot(range(len(values)), values, lw=1.7,
                color=palette[idx % len(palette)], label=name)
    ax.axhline(0, color="#222222", lw=0.9, ls="--", alpha=0.7)
    ax.set_xlabel("logged epoch")
    ax.set_ylabel("$\\gamma$ (gate on the global branch)")
    ax.set_title("(c) gate converges to $|\\gamma|\\approx0.14$,\nsign is arbitrary "
                 "($\\gamma\\cdot$scale$\\approx$1.4%)", fontsize=10.5)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=6.4, ncol=2, loc="lower right", framealpha=0.9)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=170)
    print(f"wrote {OUT}")
    print(f"panel(b) effects: " + ", ".join(f"{n.splitlines()[0]} {m:+.3f}" for n, m in zip(names, means)))


if __name__ == "__main__":
    main()
