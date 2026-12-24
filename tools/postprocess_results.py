"""Automatic post-processing of the controlled / seed-extension runs.

Runs after the queue finishes (or on demand) and writes
``docs/auto_report.md`` with exactly the comparisons the paper needs:

  1. the controlled pair at seed 0 -- init-confounded or not
  2. the workers-pipeline effect, measured directly by comparing the
     controlled V-C2 against the historical V-C2 seed 0
  3. the homogeneous table (seeds 1-4, all num_workers=0 for all 36 epochs)
  4. the pooled 5-seed table, with the seed-0 pipeline caveat stated
  5. a verdict paragraph that says which way the LG global branch went

Only completed runs are used; everything else is listed as pending.

Usage
    python tools/postprocess_results.py
    python tools/postprocess_results.py --out docs/auto_report.md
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ["AP", "AP50", "AP75", "APS", "APM", "APL"]
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}

# num_workers schedule of every historical seed-0 run, reconstructed from the
# per-phase logs:
#   A: epochs 0-7 @4, 8-23 @4, 24-35 @0
#   B: epochs 0-7 @4, 8-23 @0, 24-35 @0
#   W: epochs 0-35 @0   (seeds 1-4, and every new run)
SEED0_GROUP = {
    "V-C3": "A", "V-LG2": "A", "M-C3": "A", "M-LG2": "A",
    "V-C2": "B", "M-C2": "B", "M-CS2": "B", "M-LG3": "B", "V-CS2": "B~",
}


def load_run(rel_dir):
    """Return ``{epoch: {metric: pct}}`` or None when the run is not finished."""
    path = os.path.join(ROOT, rel_dir, "log.txt")
    if not os.path.exists(path):
        return None
    rows = {}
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
                row = {k: v * 100.0 for k, v in zip(METRICS, values)}
                row["epoch"] = record.get("epoch")
                rows[record["epoch"]] = row
    if not rows:
        return None
    last = max(rows)
    return rows if last >= 35 else None


# run name -> relative directory.  None marks "does not exist yet".
RUNS = {
    # controlled pair (seed 0)
    "V-C2ctl": "output/20pct/controlled/V-C2ctl_seed0",
    "V-LG2ctl": "output/20pct/controlled/V-LG2ctl_seed0",
    # homogeneous seeds (all num_workers=0 for 36 epochs)
    **{f"V-C3_s{s}": f"output/20pct/seeds/seed{s}/V-C3" for s in (1, 2, 3, 4)},
    **{f"V-C2_s{s}": f"output/20pct/seeds/seed{s}/V-C2" for s in (1, 2, 3, 4)},
    **{f"V-LG2_s{s}": f"output/20pct/seeds/seed{s}/V-LG2" for s in (1, 2, 3, 4)},
    # seed 0 historical (pipeline A / B, stated in the report)
    "V-C3_s0": "output/20pct/runs/V-C3",
    "V-C2_s0": "output/20pct/runs/V-C2",
    "V-LG2_s0": "output/20pct/runs/V-LG2",
}

# Newer runs also echo their gamma in the queue log; the controlled runs reuse
# the same line format.
GAMMA_PATTERN = "[gate]"


def fmt(value, width=8, digits=2):
    return f"{value:{width}.{digits}f}"


def paired(diffs):
    n = len(diffs)
    mean = st.mean(diffs)
    sd = st.stdev(diffs) if n > 1 else float("nan")
    se = sd / (n ** 0.5) if n > 1 else float("nan")
    t = mean / se if se and se > 0 else float("nan")
    crit = T_CRIT.get(n - 1, 2.0)
    margin = crit * se if n > 1 else float("nan")
    return mean, sd, t, margin, n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(ROOT, "docs", "auto_report.md"))
    args = parser.parse_args()

    data = {}
    pending = []
    for name, rel in RUNS.items():
        rows = load_run(rel)
        if rows is None:
            pending.append(name)
        else:
            data[name] = rows

    lines = ["# 队列结果自动分析", ""]
    lines.append(f"已完成的 run：{len(data)} / {len(RUNS)}；"
                 f"待完成：{', '.join(pending) if pending else '无'}")
    lines.append("")

    # ---------------------------------------------------------------- 1. controlled
    lines.append("## 1. 受控对（seed 0，同初始化 + 同 RNG + 同 workers）")
    lines.append("")
    if "V-C2ctl" in data and "V-LG2ctl" in data:
        c2, lg = data["V-C2ctl"][35], data["V-LG2ctl"][35]
        lines.append(f"| run | AP | AP50 | AP75 | APS | APM | APL |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for tag, row in (("V-C2ctl", c2), ("V-LG2ctl", lg)):
            lines.append(f"| {tag} | " + " | ".join(fmt(row[m]) for m in METRICS) + " |")
        delta = lg["AP"] - c2["AP"]
        lines.append("")
        lines.append(f"**受控 ΔAP = {delta:+.3f}**")
        lines.append("")
        lines.append("| 受控 ΔAP | 判定 |")
        lines.append("|---|---|")
        lines.append(f"| {delta:+.3f} | "
                     + ("效应真实，保留 LG 路线" if delta >= 0.3 else
                        "效应缩小但仍正向，需结合 seed 3/4 的受控孪生" if delta > 0.1 else
                        "效应消失，此前信号来自初始化差异 → 停止 LG 路线") + " |")
    else:
        lines.append("_受控对尚未完成。_")
    lines.append("")

    # ------------------------------------------------------- 2. workers effect
    lines.append("## 2. workers 管线效应的直接估计")
    lines.append("")
    lines.append("`V-C2ctl`（全程 w0，初始化来自 V-C2 seed0）与历史 `V-C2` seed0"
                 "（epochs 0-7 @w4）的唯一差别是 DataLoader 管线与增强随机数。")
    lines.append("")
    if "V-C2ctl" in data and "V-C2_s0" in data:
        a, b = data["V-C2ctl"][35], data["V-C2_s0"][35]
        diff = a["AP"] - b["AP"]
        lines.append(f"| | AP | 差 |")
        lines.append("|---|---:|---:|")
        lines.append(f"| V-C2 历史 seed0 (w4→w0) | {b['AP']:.3f} | — |")
        lines.append(f"| V-C2ctl (全程 w0) | {a['AP']:.3f} | {diff:+.3f} |")
        lines.append("")
        lines.append(f"**workers 效应估计 = {diff:+.3f} AP**"
                     + ("（可忽略）" if abs(diff) < 0.2 else
                        "（需要注意，说明管线差异不可忽视）"))
    else:
        lines.append("_尚未完成。_")
    lines.append("")

    # -------------------------------------------------- 3. homogeneous table
    lines.append("## 3. 同质表：seeds 1-4（全部 36 epoch @ num_workers=0）")
    lines.append("")
    seeds = [1, 2, 3, 4]
    lines.append("| 配置 | " + " | ".join(f"seed{s}" for s in seeds) + " | mean | sd |")
    lines.append("|---|" + "---:|" * (len(seeds) + 2))
    for cfg in ("V-C3", "V-C2", "V-LG2"):
        values = [data.get(f"{cfg}_s{s}", {}).get(35, {}).get("AP") for s in seeds]
        have = [v for v in values if v is not None]
        cells = [f"{v:.2f}" if v is not None else "—" for v in values]
        summary = (f"{st.mean(have):.2f} | {st.stdev(have):.2f}"
                   if len(have) > 1 else "— | —")
        lines.append(f"| {cfg} | " + " | ".join(cells) + f" | {summary} |")
    lines.append("")
    for better, base, label in (("V-LG2", "V-C3", "LG 全局分支 vs 原版"),
                                ("V-LG2", "V-C2", "LG 全局分支 vs 容量匹配"),
                                ("V-C3", "V-C2", "原版 vs 容量匹配")):
        diffs = []
        for s in seeds:
            a = data.get(f"{better}_s{s}", {}).get(35)
            b = data.get(f"{base}_s{s}", {}).get(35)
            if a and b:
                diffs.append(a["AP"] - b["AP"])
        if len(diffs) < 2:
            continue
        mean, sd, t, margin, n = paired(diffs)
        lines.append(f"- **{label}**（{better} - {base}，n={n}）："
                     f"ΔAP = {mean:+.3f} ± {sd:.3f}，95%CI [{mean-margin:+.2f}, {mean+margin:+.2f}]，"
                     f"t = {t:.2f} → {'显著' if abs(t) > T_CRIT.get(n-1, 2.0) else '不显著'}")
    lines.append("")

    # ------------------------------------------------------- 4. pooled 5 seeds
    lines.append("## 4. 含 seed 0 的 5-seed 表（seed 0 管线不同，仅供参照）")
    lines.append("")
    lines.append("| 配置 | seed0 所在组 | 5-seed mean | 4-seed mean (w0) |")
    lines.append("|---|---|---:|---:|")
    for cfg in ("V-C3", "V-C2", "V-LG2"):
        allv = [data[f"{cfg}_s{s}"][35]["AP"] for s in (0, 1, 2, 3, 4)
                if f"{cfg}_s{s}" in data]
        hom = [data[f"{cfg}_s{s}"][35]["AP"] for s in (1, 2, 3, 4)
               if f"{cfg}_s{s}" in data]
        lines.append(f"| {cfg} | {SEED0_GROUP.get(cfg, '?')} | "
                     f"{st.mean(allv):.2f} (n={len(allv)}) | "
                     f"{st.mean(hom):.2f} (n={len(hom)}) |")
    lines.append("")

    report = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(report)
    print(report)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
