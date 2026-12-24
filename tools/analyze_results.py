"""Consolidated analysis of the MiTA-on-RT-DETR experiment logs.

Reads every ``output/**/log.txt`` plus the gate/gamma lines in
``output/20pct/logs/*.log`` and reports:

  1. an evidence inventory (epochs, seeds, final AP, per-metric breakdown);
  2. paired differences across the three seeds that actually exist;
  3. statistical power (how many seeds a given effect size would need);
  4. the ``gamma`` gate trajectories of every MiTA fusion variant;
  5. 8-epoch vs 36-epoch ranking consistency.

Usage:
    python tools/analyze_results.py
    python tools/analyze_results.py --json > out.json
"""
import argparse
import glob
import json
import math
import os
import re
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ["AP", "AP50", "AP75", "APS", "APM", "APL"]

# Configs that were trained for three seeds (0 already existed, 1 and 2 were
# launched later).  Everything else in the repo is a single-seed run.
THREE_SEED = {
    "V-C3": ["runs/V-C3", "seeds/seed1/V-C3", "seeds/seed2/V-C3"],
    "M-C3": ["runs/M-C3", "seeds/seed1/M-C3", "seeds/seed2/M-C3"],
    "V-LG2": ["runs/V-LG2", "seeds/seed1/V-LG2", "seeds/seed2/V-LG2"],
    "V-C2": ["runs/V-C2", "seeds/seed1/V-C2", "seeds/seed2/V-C2"],
}

# Two-tailed t critical values for small df at alpha=0.05.
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}


def parse_log(path):
    """Return ``{epoch: {metric: percent}}`` from a training log."""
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
            if not values or len(values) < 12:
                continue
            row = {name: value * 100.0 for name, value in zip(METRICS, values)}
            row["epoch"] = record.get("epoch")
            rows[record.get("epoch")] = row
    return rows


def load_all():
    """Map ``run name -> {epoch: metrics}`` for every log in output/."""
    runs = {}
    pattern = os.path.join(ROOT, "output", "**", "log.txt")
    for path in glob.glob(pattern, recursive=True):
        rel = os.path.relpath(path, os.path.join(ROOT, "output", "20pct"))
        name = rel.replace("\\", "/")[: -len("/log.txt")]
        rows = parse_log(path)
        if rows:
            runs[name] = rows
    return runs


def load_gamma():
    """Map ``log file -> {param name: [value, ...]}`` from [gate] lines."""
    pattern = re.compile(r"\[gate\]\s+(\S+)\s*=\s*([-0-9.]+)")
    found = {}
    for path in glob.glob(os.path.join(ROOT, "output", "20pct", "logs", "*.log")):
        gates = {}
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                match = pattern.search(line)
                if match:
                    gates.setdefault(match.group(1), []).append(float(match.group(2)))
        if gates:
            found[os.path.basename(path)] = gates
    return found


def fmt(value, width=7, digits=2):
    return f"{value:{width}.{digits}f}"


def section(title):
    print()
    print("=" * 104)
    print(title)
    print("=" * 104)


def evidence_inventory(runs):
    section("1. Evidence inventory (final epoch of each log)")
    header = (f"{'run':46s} {'eps':>4s} {'AP':>7s} {'AP50':>7s} "
              f"{'AP75':>7s} {'APS':>7s} {'APM':>7s} {'APL':>7s} {'best':>7s} {'@ep':>4s}")
    print(header)
    print("-" * 104)
    for name in sorted(runs):
        rows = runs[name]
        last_epoch = max(rows)
        last = rows[last_epoch]
        best_epoch = max(rows, key=lambda ep: rows[ep]["AP"])
        if last_epoch < 8:  # broken / aborted pilogs, keep them but flag
            flag = " [INCOMPLETE]"
        else:
            flag = ""
        print(f"{name:46s} {len(rows):4d} "
              + " ".join(fmt(last[name_]) if False else fmt(last[m]) for m in METRICS[:6])
              + f" {fmt(rows[best_epoch]['AP'])} {best_epoch:4d}{flag}")


def paired_report(runs):
    pairs = [
        ("M-C3", "V-C3", "AIFI-MiTA vs vanilla AIFI (same CSPRep-3 fusion)"),
        ("V-LG2", "V-C2", "LG global branch vs capacity-matched CSPRep-2 [clean ablation]"),
        ("V-LG2", "V-C3", "LG global branch vs original CSPRep-3"),
        ("V-C2", "V-C3", "cost of dropping one RepVGG block"),
    ]
    section("2. Paired differences over the three seeds (n=3, df=2, t_crit=4.303)")
    for better, base, desc in pairs:
        seeds = THREE_SEED[better]
        if not all(s in runs and s.replace(better, base) in runs for s in seeds):
            continue
        data = []
        for rel in seeds:
            data.append((runs[rel], runs[rel.replace(better, base)]))
        print(f"\n{better} - {base}   [{desc}]")
        for epoch in (7, 17, 25, 35):
            diffs = []
            for run_a, run_b in data:
                if epoch in run_a and epoch in run_b:
                    diffs.append(run_a[epoch]["AP"] - run_b[epoch]["AP"])
            if len(diffs) < 2:
                continue
            mean = st.mean(diffs)
            sd = st.stdev(diffs)
            se = sd / math.sqrt(len(diffs))
            t = mean / se if se else float("inf")
            margin = T_CRIT.get(len(diffs) - 1, 2.0) * se
            verdict = "SIGNIFICANT" if abs(t) > T_CRIT.get(len(diffs) - 1, 2.0) else "not significant"
            print(f"   ep{epoch:2d}: " + ", ".join(f"{d:+.2f}" for d in diffs)
                  + f" | mean {mean:+.3f} sd {sd:.3f}"
                  + f" | 95% CI [{mean - margin:+.2f}, {mean + margin:+.2f}]"
                  + f" | t={t:5.2f}  {verdict}")


def metric_report(runs):
    section("3. Per-metric paired differences at the final epoch")
    for better, base in (("M-C3", "V-C3"), ("V-LG2", "V-C2")):
        if not all(s in runs and s.replace(better, base) in runs for s in THREE_SEED[better]):
            continue
        print(f"\n{better} - {base}")
        for metric in METRICS:
            diffs = []
            for rel in THREE_SEED[better]:
                other = rel.replace(better, base)
                if 35 in runs[rel] and 35 in runs[other]:
                    diffs.append(runs[rel][35][metric] - runs[other][35][metric])
            mean = st.mean(diffs)
            sd = st.stdev(diffs)
            se = sd / math.sqrt(len(diffs))
            t = mean / se if se else float("inf")
            print(f"   {metric:4s}: " + ", ".join(f"{d:+6.2f}" for d in diffs)
                  + f" | mean {mean:+6.3f} sd {sd:5.3f} t={t:5.2f}")


def power_report(runs):
    section("4. Statistical power: seeds needed to detect an effect (alpha=0.05, power=0.8, paired)")
    try:
        sds = {}
        for pair in (("M-C3", "V-C3"), ("V-LG2", "V-C2")):
            diffs = []
            for rel in THREE_SEED[pair[0]]:
                other = rel.replace(pair[0], pair[1])
                diffs.append(runs[rel][35]["AP"] - runs[other][35]["AP"])
            sds[pair] = (st.mean(diffs), st.stdev(diffs))
    except (KeyError, ValueError):
        print("   (not enough seeds)")
        return
    z = 1.959964 + 0.841621
    print(f"{'effect':40s} {'delta':>7s} {'sd':>7s} {'seeds':>7s}")
    for pair, (delta, sd) in sds.items():
        label = f"{pair[0]} - {pair[1]}"
        n = math.ceil(2 * z ** 2 * sd ** 2 / delta ** 2) if delta else 0
        print(f"{label:40s} {delta:+7.3f} {sd:7.3f} {n:7d}")


def gamma_report(gates):
    section("5. gamma gate trajectories (a non-zero gate means the branch is used)")
    print(f"{'log':34s} {'param':30s} {'n':>3s} {'first':>9s} {'last':>9s} {'|last|':>8s}")
    print("-" * 104)
    for name in sorted(gates):
        for param, values in gates[name].items():
            print(f"{name:34s} {param:30s} {len(values):3d} {values[0]:9.4f} "
                  f"{values[-1]:9.4f} {abs(values[-1]):8.4f}")


def ranking_report(runs):
    """Compare the 8-epoch and 36-epoch ranking of all nine 640 configs."""
    eight = {}
    late = {}
    for name, rows in runs.items():
        # Only seed 0 lives in runs/; seeds/ and the raw 8ep dirs would
        # otherwise overwrite the same short name with a different seed.
        if not name.startswith("runs/"):
            continue
        short = name.split("/")[-1]
        if 7 in rows:
            eight[short] = rows[7]["AP"]
        if 35 in rows:
            late[short] = rows[35]["AP"]
    shared = sorted(set(eight) & set(late))
    if not shared:
        return
    section("6. 8-epoch vs 36-epoch ranking consistency (seed 0)")
    rank_eight = {k: i + 1 for i, k in enumerate(sorted(shared, key=lambda k: -eight[k]))}
    rank_late = {k: i + 1 for i, k in enumerate(sorted(shared, key=lambda k: -late[k]))}
    print(f"{'run':10s} {'8ep':>7s} {'rank':>5s} {'36ep':>7s} {'rank':>5s} {'shift':>6s}")
    for key in sorted(shared, key=lambda k: -late[k]):
        print(f"{key:10s} {eight[key]:7.2f} {rank_eight[key]:5d} "
              f"{late[key]:7.2f} {rank_late[key]:5d} {rank_late[key] - rank_eight[key]:+6d}")
    concordant = sum(
        1
        for i in range(len(shared))
        for j in range(i + 1, len(shared))
        if (rank_eight[shared[i]] - rank_eight[shared[j]])
        * (rank_late[shared[i]] - rank_late[shared[j]]) > 0
    )
    total = len(shared) * (len(shared) - 1) // 2
    print(f"\nKendall tau = {2 * concordant / (len(shared) * (len(shared) - 1)):.3f}"
          f"  (concordant {concordant}/{total})")
    print(f"8ep AP range {max(eight.values()) - min(eight.values()):.2f} | "
          f"36ep AP range {max(late.values()) - min(late.values()):.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="also dump raw rows")
    args = parser.parse_args()

    runs = load_all()
    if not runs:
        print("no logs found under output/**/log.txt", file=sys.stderr)
        return 1

    evidence_inventory(runs)
    paired_report(runs)
    metric_report(runs)
    power_report(runs)
    gamma_report(load_gamma())
    ranking_report(runs)

    if args.json:
        print()
        print(json.dumps({k: {str(e): v for e, v in rows.items()}
                          for k, rows in runs.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

