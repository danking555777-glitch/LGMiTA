"""Gate-aware supervisor for the P3-free HR-LGMiTA Phase 1->2->3 pipeline.

Waits for the currently running pilot (B0/B1/A 16ep) to finish, checks Gate 1,
then runs the confirm phase (V-C3 anneal36, B0, A), checks Gate 2, and runs the
seeds phase if the gates pass.  Every decision is written to a JSON record.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
PIPELINE_LOG = ROOT / "output/20pct/logs/p3free_pipeline.log"
DECISION_FILE = ROOT / "output/20pct/logs/p3free_pipeline_decisions.json"
METRICS = ["AP", "AP50", "AP75", "APS", "APM", "APL"]

PILOT = {
    "B0": "output/20pct/p3free_pilot/P3F-B0_16e",
    "B1": "output/20pct/p3free_pilot/P3F-B1_16e",
    "A": "output/20pct/p3free_pilot/P3F-A_16e",
}
CONFIRM = {
    "V-C3": "output/20pct/p3free/V-C3_anneal36",
    "B0": "output/20pct/p3free/P3F-B0_anneal36",
    "A": "output/20pct/p3free/P3F-A_anneal36",
}
BASELINE_PILOT_EP15 = 41.90
# Phase-0 profile: P3F-A 640 batch8 latency 87.44 ms vs V-C3 105.60 ms (-17%).
EFFICIENCY_IMPROVEMENT = 0.17


def log(message: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)
    PIPELINE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(PIPELINE_LOG, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def parse_metrics(out_rel: str):
    path = ROOT / out_rel / "log.txt"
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


def completed(out_rel: str, target: int) -> bool:
    rows = parse_metrics(out_rel)
    return bool(rows) and max(rows) >= target - 1


def wait_completed(runs: dict, target: int, label: str, interval: int = 300) -> None:
    log(f"waiting for {label}: " + ", ".join(f"{k}->{v}" for k, v in runs.items()))
    while True:
        done = {k: completed(v, target) for k, v in runs.items()}
        if all(done.values()):
            log(f"{label} complete")
            return
        log(f"{label} still waiting: {done}")
        time.sleep(interval)


def run_queue_phase(phase: str) -> None:
    log(f"launching queue phase={phase}")
    cmd = [PYTHON, "-u", "tools/run_p3free_queue.py", "--phase", phase]
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit(f"queue phase {phase} failed with {proc.returncode}")
    log(f"queue phase={phase} done")


def save_decisions(record: dict) -> None:
    existing = []
    if DECISION_FILE.exists():
        try:
            existing = json.loads(DECISION_FILE.read_text(encoding="utf-8"))
        except ValueError:
            existing = []
    existing.append(record)
    DECISION_FILE.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    log("pipeline start")

    # ---- Phase 1 gate -------------------------------------------------------
    wait_completed(PILOT, 16, "pilot")
    pilot = {k: parse_metrics(v).get(15) for k, v in PILOT.items()}
    if any(v is None for v in pilot.values()):
        log(f"pilot missing ep15 metrics: {pilot}")
        save_decisions({"gate": 1, "status": "missing", "pilot": pilot})
        return
    a = pilot["A"]
    b0 = pilot["B0"]
    gate1 = {
        "a_ep15_ap": a["AP"],
        "b0_ep15_ap": b0["AP"],
        "b1_ep15_ap": pilot["B1"]["AP"] if pilot["B1"] else None,
        "baseline_ep15_ap": BASELINE_PILOT_EP15,
        "a_ge_baseline_minus_0.3": a["AP"] >= BASELINE_PILOT_EP15 - 0.3,
        "a_ge_b0_minus_0.2": a["AP"] >= b0["AP"] - 0.2,
    }
    gate1["pass"] = bool(
        gate1["a_ge_baseline_minus_0.3"] and gate1["a_ge_b0_minus_0.2"]
    )
    log(f"GATE1: {json.dumps(gate1, ensure_ascii=False)}")
    save_decisions({"gate": 1, "status": "evaluated", **gate1})
    if not gate1["pass"]:
        log("GATE1 FAIL -> stop pipeline")
        return

    # ---- Phase 2 ------------------------------------------------------------
    run_queue_phase("confirm")
    confirm = {k: parse_metrics(v).get(35) for k, v in CONFIRM.items()}
    if any(v is None for v in confirm.values()):
        log(f"confirm missing ep35 metrics: {confirm}")
        save_decisions({"gate": 2, "status": "missing", "confirm": confirm})
        return
    v = confirm["V-C3"]
    a = confirm["A"]
    b0 = confirm["B0"]
    gate2 = {
        "v_c3_ap": v["AP"],
        "a_ap": a["AP"],
        "b0_ap": b0["AP"],
        "a_minus_v_c3": a["AP"] - v["AP"],
        "a_minus_b0": a["AP"] - b0["AP"],
        "a_aps_minus_v_c3": a["APS"] - v["APS"],
        "efficiency_improvement": EFFICIENCY_IMPROVEMENT,
    }
    gate2["noninferior_ap"] = a["AP"] >= v["AP"] - 0.2
    gate2["aps_ok"] = a["APS"] >= v["APS"] - 1.0
    gate2["efficiency_ok"] = EFFICIENCY_IMPROVEMENT >= 0.10
    gate2["pass"] = bool(
        gate2["noninferior_ap"] and gate2["aps_ok"] and gate2["efficiency_ok"]
    )
    log(f"GATE2: {json.dumps(gate2, ensure_ascii=False)}")
    save_decisions({"gate": 2, "status": "evaluated", **gate2})
    if not gate2["pass"]:
        log("GATE2 FAIL -> stop pipeline")
        return

    # ---- Phase 3 ------------------------------------------------------------
    run_queue_phase("seeds")
    log("pipeline complete: seeds phase finished")
    save_decisions({"gate": "pipeline", "status": "complete"})


if __name__ == "__main__":
    main()
