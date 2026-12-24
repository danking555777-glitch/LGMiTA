"""Plot loss and AP curves from epoch 0 through every available epoch."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "output/experiments/extend_and_fill"

BASE = {
    "shallow0": "output/mita_exp/rtdetrv2_r50_20pct_48e/log.txt",
    "shallow1": "output/mita_exp/mita_attention_shallow1_r50_20pct_48e/log.txt",
    "shallow3": "output/mita_exp/mita_attention_shallow3_r50_20pct_48e/log.txt",
    "shallow6": "output/mita_exp/mita_attention_uniform_r50_20pct_48e/log.txt",
}
EXT = {
    ("shallow0", "0"): "output/mita_exp/rtdetrv2_r50_20pct_prior_l0/log.txt",
    ("shallow0", "10"): "output/mita_exp/rtdetrv2_r50_20pct_prior_l10/log.txt",
    ("shallow1", "0"): "output/mita_exp/mita_attention_shallow1_r50_20pct_prior_l0/log.txt",
    ("shallow1", "10"): "output/mita_exp/mita_attention_shallow1_r50_20pct_prior_l10/log.txt",
    ("shallow3", "0"): "output/mita_exp/mita_attention_shallow3_r50_20pct_prior_l0/log.txt",
    ("shallow3", "10"): "output/mita_exp/mita_attention_shallow3_r50_20pct_prior_l10/log.txt",
    ("shallow6", "0"): "output/mita_exp/mita_attention_uniform_r50_20pct_prior_l0/log.txt",
    ("shallow6", "10"): "output/mita_exp/mita_attention_uniform_r50_20pct_prior_l10/log.txt",
}

COLORS = {
    "shallow0": "#111111",
    "shallow1": "#1f77b4",
    "shallow3": "#ff7f0e",
    "shallow6": "#d62728",
}
TITLES = {
    "shallow0": "shallow0 (baseline)",
    "shallow1": "shallow1",
    "shallow3": "shallow3",
    "shallow6": "shallow6",
}


def read_log(path):
    rows = {}
    path = ROOT / path
    if not path.exists():
        return rows
    for line in path.open(encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            data = json.loads(line)
        except Exception:
            continue
        metrics = data.get("test_coco_eval_bbox")
        if not metrics:
            continue
        rows[int(data["epoch"])] = {
            "loss": data.get("train_loss"),
            "ap": metrics[0],
            "ap50": metrics[1],
            "ap75": metrics[2],
        }
    return rows


def merge_curve(model, lam):
    rows = read_log(BASE[model])
    rows.update(read_log(EXT[(model, lam)]))
    return dict(sorted(rows.items()))


def draw(metric, ylabel, title, out_name, percent=False):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)
    axes = axes.ravel()
    for ax, model in zip(axes, ("shallow0", "shallow1", "shallow3", "shallow6")):
        for lam, linestyle in (("0", "-"), ("10", "--")):
            curve = merge_curve(model, lam)
            if not curve:
                continue
            epochs = list(curve.keys())
            values = [curve[e][metric] for e in epochs]
            if metric == "ap" and percent:
                values = [v * 100.0 for v in values]
            label = f"lambda={lam}"
            if epochs[-1] < 63:
                label += f" (to ep{epochs[-1]})"
            ax.plot(
                epochs,
                values,
                linestyle=linestyle,
                color=COLORS[model],
                linewidth=2.0,
                marker="o",
                markersize=3,
                label=label,
            )
        ax.axvline(48, color="#999999", linestyle=":", linewidth=1.2)
        ax.text(48.5, 0.97, "resume", transform=ax.get_xaxis_transform(),
                color="#777777", fontsize=8, va="top")
        ax.set_title(TITLES[model], fontsize=12)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.28)
        ax.legend(fontsize=9, loc="best")
        ax.set_xlim(left=0)
        if metric == "loss":
            ax.set_ylim(16, 40)
        if percent:
            ax.set_ylim(0, 52)
    fig.suptitle(title, fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = OUT_DIR / out_name
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(out)


def write_csv():
    import csv
    out = OUT_DIR / "curves_from0.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "lambda", "epoch", "train_loss", "AP", "AP50", "AP75"])
        for model in ("shallow0", "shallow1", "shallow3", "shallow6"):
            for lam in ("0", "10"):
                for epoch, row in merge_curve(model, lam).items():
                    writer.writerow([model, lam, epoch, row["loss"], row["ap"], row["ap50"], row["ap75"]])
    print(out)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    draw("loss", "train loss", "Training loss from epoch 0", "loss_curves_from0_final.png")
    draw("ap", "AP (%)", "Validation AP from epoch 0", "ap_curves_from0_final.png", percent=True)
    write_csv()
