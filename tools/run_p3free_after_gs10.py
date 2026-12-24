"""Resume the P3-free experiments after V-LG2_gs10 finishes.

User instruction (2026-12-17 09:16): stop the running P3-free pilot, let the old
queue finish gs10 (2 epochs left), then continue the new P3-free experiments.

This waiter polls gs10's log; once it has 36 evaluated epochs it starts
``tools/run_p3free_queue.py --phase pilot`` (B0 resumes from its last.pth),
and after the pilot completes it starts ``tools/run_p3free_pipeline.py``
(Gate 1 -> confirm -> Gate 2 -> seeds).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
LOGDIR = ROOT / "output/20pct/logs"
LOG = LOGDIR / "p3free_resume_after_gs10.log"
STDOUT = LOGDIR / "p3free_resume_after_gs10_stdout.log"
GS10_LOG = ROOT / "output/20pct/dose/V-LG2_gs10/log.txt"
TARGET = 36


def log(message: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def done_epochs() -> int:
    if not GS10_LOG.exists():
        return 0
    count = 0
    with open(GS10_LOG, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if '"test_coco_eval_bbox"' not in line:
                continue
            try:
                json.loads(line)
            except ValueError:
                continue
            count += 1
    return count


def main() -> int:
    log("waiter started: resume P3-free after gs10 reaches 36 epochs")
    while True:
        n = done_epochs()
        if n >= TARGET:
            break
        log(f"waiting: gs10 has {n}/{TARGET} epochs")
        time.sleep(60)
    log("gs10 complete; sleeping 25s for the old queue to exit")
    time.sleep(25)

    steps = [
        ("pilot", [PY, "-u", "tools/run_p3free_queue.py", "--phase", "pilot"]),
        ("pipeline", [PY, "-u", "tools/run_p3free_pipeline.py"]),
    ]
    for name, cmd in steps:
        log("running: " + " ".join(cmd))
        with open(STDOUT, "ab") as handle:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=handle,
                                stderr=subprocess.STDOUT).returncode
        log(f"{name} exit={rc}")
        if rc != 0:
            log(f"stopping: {name} failed")
            return rc
    log("all done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
