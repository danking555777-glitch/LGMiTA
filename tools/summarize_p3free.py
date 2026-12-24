"""Summarize P3-free HR-LGMiTA pilot/confirmation runs and print gate checks."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS = ["AP", "AP50", "AP75", "APS", "APM", "APL"]
PILOT = {
    "P3F-B0": "output/20pct/p3free_pilot/P3F-B0_16e",
    "P3F-B1": "output/20pct/p3free_pilot/P3F-B1_16e",
    "P3F-A": "output/20pct/p3free_pilot/P3F-A_16e",
}
CONFIRM = {
    "V-C3": "output/20pct/p3free/V-C3_anneal36",
    "P3F-B0": "output/20pct/p3free/P3F-B0_anneal36",
    "P3F-A": "output/20pct/p3free/P3F-A_anneal36",
}
SEEDS = {
    "P3F-A_s1": "output/20pct/p3free/P3F-A_anneal36_seed1",
    "P3F-A_s2": "output/20pct/p3free/P3F-A_anneal36_seed2",
    "V-C3_s1": "output/20pct/p3free/V-C3_anneal36_seed1",
    "V-C3_s2": "output/20pct/p3free/V-C3_anneal36_seed2",
}
P3SA_PILOT = {
    "P3S-A": "output/20pct/p3sa_pilot/P3S-A_16e",
}
# Existing non-annealed baseline, used only as a pilot reference.
V_C3_EP15 = 41.90
V_C3_EP15_SD = 0.36


def parse(path: Path):
    rows = {}
    if not path.exists():
        return rows
    with open(path, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if '"test_coco_eval_bbox"' not in line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            vals = record.get("test_coco_eval_bbox")
            if not vals or len(vals) < 12:
                continue
            row = {m: vals[i] * 100 for i, m in enumerate(METRICS)}
            row["epoch"] = record.get("epoch")
            rows[record.get("epoch")] = row
    return rows


def last_gamma(name: str):
    candidates = list((ROOT / "output/20pct/logs").glob(f"{name}*.log"))
    if not candidates:
        return None
    path = max(candidates, key=lambda p: p.stat().st_mtime)
    values = []
    with open(path, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            match = re.search(r"\[gate\]\s+(\S+\.gamma)\s*=\s*([-0-9.]+)", line)
            if match:
                values.append((match.group(1), float(match.group(2))))
    return values[-1] if values else None


def show_table(label, runs, epoch):
    print(f"\n== {label} ==")
    print(f"{'run':12s} {'epoch':>5s} " + " ".join(f"{m:>7s}" for m in METRICS))
    for name, rel in runs.items():
        rows = parse(ROOT / rel / "log.txt")
        if not rows:
            print(f"{name:12s}  (no log yet)")
            continue
        ep = min(max(rows), epoch) if epoch is not None else max(rows)
        if ep not in rows:
            print(f"{name:12s}  (no epoch {ep}; have {sorted(rows)[:3]}..{sorted(rows)[-3:]})")
            continue
        row = rows[ep]
        values = " ".join(f"{row[m]:7.2f}" for m in METRICS)
        print(f"{name:12s} {ep:5d} {values}")
        gamma = last_gamma(name)
        if gamma:
            print(f"{'':12s}       last gate: {gamma[0]}={gamma[1]:.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["pilot", "p3sa", "confirm", "seeds", "all"], default="all")
    args = parser.parse_args()
    if args.phase in ("pilot", "all"):
        show_table("Pilot ep15 (reference V-C3 ep15 = 41.90 +/- 0.36, n=5)", PILOT, 15)
    if args.phase in ("p3sa", "all"):
        show_table("P3S-A 16ep pilot (ep15)", P3SA_PILOT, 15)
    if args.phase in ("confirm", "seeds", "all"):
        show_table("36ep annealed final results", {**CONFIRM, **SEEDS}, None)


if __name__ == "__main__":
    main()
