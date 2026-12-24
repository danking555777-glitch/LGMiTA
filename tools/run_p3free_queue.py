"""Serial runner for the P3-free HR-LGMiTA experiments.

Phases:
  pilot   - 16ep, non-annealed-prefix pilot (B0/B1/A, seed 0)
  confirm - 36ep annealed confirmation (V-C3 baseline, B0, A, seed 0)
  seeds   - 36ep annealed seeds 1/2 for A and the annealed baseline

Uses the existing training recipe (workers=0, AMP+EMA, full val2017).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
QUEUE_LOG = ROOT / "output/20pct/logs/p3free_queue.log"

B0 = "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_b0_36e_anneal.yml"
B1 = "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_b1_36e_anneal.yml"
A = "configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_a_36e_anneal.yml"
P3SA = "configs/rtdetrv2/20pct/rtdetr_r50_640_p3sa_36e_anneal.yml"
BASELINE_ANNEAL = "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_36e_anneal.yml"

PHASES = {
    "pilot": [
        ("P3F-B0_16e", B0, 16, 0, "output/20pct/p3free_pilot/P3F-B0_16e"),
        ("P3F-B1_16e", B1, 16, 0, "output/20pct/p3free_pilot/P3F-B1_16e"),
        ("P3F-A_16e", A, 16, 0, "output/20pct/p3free_pilot/P3F-A_16e"),
    ],
    "confirm": [
        ("V-C3_anneal36", BASELINE_ANNEAL, 36, 0, "output/20pct/p3free/V-C3_anneal36"),
        ("P3F-B0_anneal36", B0, 36, 0, "output/20pct/p3free/P3F-B0_anneal36"),
        ("P3F-A_anneal36", A, 36, 0, "output/20pct/p3free/P3F-A_anneal36"),
    ],
    "seeds": [
        ("P3F-A_anneal36_s1", A, 36, 1, "output/20pct/p3free/P3F-A_anneal36_seed1"),
        ("P3F-A_anneal36_s2", A, 36, 2, "output/20pct/p3free/P3F-A_anneal36_seed2"),
        ("V-C3_anneal36_s1", BASELINE_ANNEAL, 36, 1, "output/20pct/p3free/V-C3_anneal36_seed1"),
        ("V-C3_anneal36_s2", BASELINE_ANNEAL, 36, 2, "output/20pct/p3free/V-C3_anneal36_seed2"),
    ],
    "p3sa_pilot": [
        ("P3S-A_16e", P3SA, 16, 0, "output/20pct/p3sa_pilot/P3S-A_16e"),
    ],
}


def log(message: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)
    QUEUE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(QUEUE_LOG, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def completed_epochs(out_dir: Path) -> int:
    path = out_dir / "log.txt"
    highest = -1
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if '"test_coco_eval_bbox"' not in line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            epoch = record.get("epoch")
            if isinstance(epoch, int) and epoch > highest:
                highest = epoch
    return highest + 1


def run_state(out_dir: Path, target: int) -> str:
    last = out_dir / "last.pth"
    if not last.exists():
        return "fresh"
    return "done" if completed_epochs(out_dir) >= target else "resume"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=sorted(PHASES), required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    log(f"P3FREE QUEUE start phase={args.phase}")
    for name, config, target, seed, out_rel in PHASES[args.phase]:
        out_dir = ROOT / out_rel
        state = run_state(out_dir, target)
        if state == "done":
            log(f"SKIP {name} (completed {completed_epochs(out_dir)}/{target})")
            continue
        cmd = [
            PYTHON, "-u", "tools/train.py", "-c", config,
            "--seed", str(seed), "--use-amp",
            "--output-dir", out_rel,
            "-u", f"epoches={target}",
            "train_dataloader.num_workers=0",
            "val_dataloader.num_workers=0",
        ]
        if state == "resume":
            cmd += ["-r", str(out_dir / "last.pth")]
        log(f"START {name} state={state} -> {out_rel}")
        log("  cmd: " + " ".join(cmd))
        if args.dry_run:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = ROOT / "output/20pct/logs" / f"{name}.log"
        start = time.time()
        with open(log_path, "ab") as handle:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
        elapsed = time.time() - start
        log(f"END {name} exit={proc.returncode} elapsed={elapsed/3600:.2f}h")
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
    log(f"P3FREE QUEUE finished phase={args.phase}")


if __name__ == "__main__":
    main()
