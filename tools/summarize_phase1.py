"""Summarize Phase 1 (LG-MiTA / capacity controls) results.

Usage:
    python tools/summarize_phase1.py
"""
import csv
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RUNS = [
    ("V-C3", "vanilla + CNN-3", "output/20pct/runs/V-C3", "V-C3.log"),
    ("M-C3", "MiTA + CNN-3", "output/20pct/runs/M-C3", "M-C3.log"),
    ("V-C2", "vanilla + CNN-2", "output/20pct/runs/V-C2", "V-C2.log"),
    ("M-C2", "MiTA + CNN-2", "output/20pct/runs/M-C2", "M-C2.log"),
    ("V-LG2", "vanilla + LG local2", "output/20pct/runs/V-LG2", "V-LG2.log"),
    ("M-LG2", "MiTA + LG local2", "output/20pct/runs/M-LG2", "M-LG2.log"),
    ("M-LG3", "MiTA + LG local3", "output/20pct/runs/M-LG3", "M-LG3.log"),
    ("V-CS2", "vanilla + CS-MiTA", "output/20pct/runs/V-CS2", "V-CS2.log"),
    ("M-CS2", "MiTA + CS-MiTA", "output/20pct/runs/M-CS2", "M-CS2.log"),
]

METRICS = ["AP", "AP50", "AP75", "APS", "APM", "APL"]


def read_last_epoch(out_dir):
    path = os.path.join(ROOT, out_dir, "log.txt")
    if not os.path.exists(path):
        return None
    last = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                last = json.loads(line)
            except Exception:
                pass
    return last


def read_tail(path):
    path = os.path.join(ROOT, path)
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def parse_training_time(stdout):
    m = re.findall(r"Training time (\S+)", stdout)
    return m[-1] if m else "-"


def parse_last_gamma(stdout):
    m = re.findall(r"\[gate\].*?gamma = ([-\d.]+)", stdout)
    return m[-1] if m else "-"


def main():
    rows = []
    for run_id, desc, out_dir, stdout_name in RUNS:
        last = read_last_epoch(out_dir)
        stdout = read_tail(os.path.join("output/20pct/logs", stdout_name)) if stdout_name else ""
        if last is None:
            print(f"{run_id:6s} {desc:24s}  no completed epoch yet")
            continue
        m = last.get("test_coco_eval_bbox", [None] * 12)
        row = {
            "run": run_id,
            "desc": desc,
            "epoch": last.get("epoch"),
            "AP": m[0] * 100 if m[0] is not None else None,
            "AP50": m[1] * 100 if m[1] is not None else None,
            "AP75": m[2] * 100 if m[2] is not None else None,
            "APS": m[3] * 100 if m[3] is not None else None,
            "APM": m[4] * 100 if m[4] is not None else None,
            "APL": m[5] * 100 if m[5] is not None else None,
            "params_M": round(last.get("n_parameters", 0) / 1e6, 3),
            "train_loss": round(last.get("train_loss", float("nan")), 3),
            "train_time": parse_training_time(stdout),
            "gamma": parse_last_gamma(stdout),
        }
        rows.append(row)

    if not rows:
        print("No completed runs yet.")
        return

    header = ["run", "desc", "epoch", "AP", "AP50", "AP75", "APS", "APM", "APL",
              "params_M", "train_loss", "train_time", "gamma"]
    print()
    print(f"{'run':6s} {'desc':24s} {'ep':>3s} {'AP':>6s} {'AP50':>6s} "
          f"{'AP75':>6s} {'APS':>6s} {'APM':>6s} {'APL':>6s} "
          f"{'params':>8s} {'loss':>7s} {'time':>10s} {'gamma':>12s}")
    for r in rows:
        def fmt(v, w=6, p=2):
            return f"{v:{w}.{p}f}" if isinstance(v, float) else f"{str(v):>{w}s}"
        print(f"{r['run']:6s} {r['desc']:24s} {str(r['epoch']):>3s} "
              f"{fmt(r['AP'])} {fmt(r['AP50'])} {fmt(r['AP75'])} "
              f"{fmt(r['APS'])} {fmt(r['APM'])} {fmt(r['APL'])} "
              f"{r['params_M']:8.3f} {fmt(r['train_loss'], 7, 3)} "
              f"{r['train_time']:>10s} {r['gamma']:>12s}")

    csv_path = os.path.join(ROOT, "output/20pct/phase1_results.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV written to {csv_path}")


if __name__ == "__main__":
    main()
