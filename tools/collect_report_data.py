"""Collect every experiment record in the workspace into one JSON the report
builder can consume, so the report contains no hand-copied numbers.

Sources
    output/20pct/runs/*/log.txt           seed 0 of the four core 640 configs
    output/20pct/seeds/seed*/**/log.txt   seeds 1-4
    output/20pct/controlled/**/log.txt    the controlled-init pair
    output/20pct/rtdetr_r50_1280_*/       the 1280 runs
    output/20pct/logs/*.log               per-phase logs (num_workers, gamma)
    output/20pct/*.csv                    the hand-maintained summaries
"""
import csv
import glob
import json
import os
import re
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "report_data.json")
METRICS = ["AP", "AP50", "AP75", "APS", "APM", "APL"]


def parse_curve(path):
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
            row = {k: round(v * 100, 2) for k, v in zip(METRICS, values)}
            row["epoch"] = record.get("epoch")
            row["train_loss"] = record.get("train_loss")
            rows[record.get("epoch")] = row
    return rows


def parse_meta(path):
    """num_workers and gamma series from a training stdout log."""
    text = open(path, "r", encoding="utf-8", errors="ignore").read()
    workers = re.search(r"'train_dataloader': \{.*?'num_workers': (\d+)", text)
    gammas = [float(x) for x in re.findall(r"\[gate\]\s+\S+gamma\s*=\s*([-0-9.]+)", text)]
    epochs = sorted({int(x) for x in re.findall(r"Epoch: \[(\d+)\]", text)})
    return {
        "num_workers": int(workers.group(1)) if workers else None,
        "gamma": gammas,
        "epoch_range": [epochs[0], epochs[-1]] if epochs else None,
    }


def main():
    runs = {}

    def add(name, rel, meta_name=None):
        path = os.path.join(ROOT, rel, "log.txt")
        if not os.path.exists(path):
            return
        curve = parse_curve(path)
        if not curve:
            return
        entry = {"dir": rel, "curve": curve, "final_epoch": max(curve)}
        if meta_name:
            mp = os.path.join(ROOT, "output", "20pct", "logs", meta_name)
            if os.path.exists(mp):
                entry["meta"] = parse_meta(mp)
        runs[name] = entry

    # seed 0 core configs
    for cfg in ("V-C3", "V-C2", "V-LG2", "M-C3", "M-C2", "M-LG2",
                "V-CS2", "M-CS2", "M-LG3", "B01-naive", "B11-naive"):
        add(cfg, f"output/20pct/runs/{cfg}")

    # historical naive-fusion runs live elsewhere
    add("B01-naive", "output/20pct/rtdetr_r50_640_vanilla_fusion")
    add("B11-naive", "output/20pct/rtdetr_r50_640_mita_fusion")

    # seeds 1-4
    for d in sorted(glob.glob(os.path.join(ROOT, "output/20pct/seeds/seed*"))):
        seed = os.path.basename(d)
        for cfgdir in sorted(glob.glob(os.path.join(d, "*"))):
            if not os.path.isdir(cfgdir):
                continue
            name = f"{os.path.basename(cfgdir)}_{seed}"
            add(name, os.path.relpath(cfgdir, ROOT))

    # controlled pair
    for d in sorted(glob.glob(os.path.join(ROOT, "output/20pct/controlled/*"))):
        if not os.path.isdir(d):
            continue
        add(os.path.basename(d), os.path.relpath(d, ROOT))

    # 1280
    for name in ("rtdetr_r50_1280_vanilla", "rtdetr_r50_1280_mita"):
        add(name, f"output/20pct/{name}")

    # phase metadata for the seed-0 core configs: the workers schedule is split
    # across the 8-epoch start and the continuation logs.
    phase_files = {
        "V-C3": ["V-C3.log", "continue_V-C3.log", "continue36_V-C3.log"],
        "V-C2": ["V-C2.log", "continue2_V-C2.log", "continue36_V-C2.log"],
        "V-LG2": ["V-LG2.log", "continue_V-LG2.log", "continue36_V-LG2.log"],
        "M-C3": ["M-C3.log", "continue_M-C3.log", "continue36_M-C3.log"],
        "M-C2": ["M-C2.log", "continue2_M-C2.log", "continue36b_M-C2.log"],
        "M-LG2": ["M-LG2.log", "continue_M-LG2.log", "continue36_M-LG2.log"],
        "V-CS2": ["V-CS2.log", "continue_V-CS2.log", "continue36_V-CS2.log"],
        "M-CS2": ["M-CS2.log", "continue2_M-CS2.log", "continue36_M-CS2.log"],
        "M-LG3": ["M-LG3.log", "continue2_M-LG3.log", "continue36b_M-LG3.log"],
    }
    phases = {}
    for cfg, files in phase_files.items():
        rec = []
        for f in files:
            p = os.path.join(ROOT, "output", "20pct", "logs", f)
            if os.path.exists(p):
                m = parse_meta(p)
                rec.append({"log": f, **m})
        phases[cfg] = rec

    seeds_meta = {}
    for p in glob.glob(os.path.join(ROOT, "output/20pct/logs/seed*.log")) + \
             glob.glob(os.path.join(ROOT, "output/20pct/logs/ctl_*.log")):
        seeds_meta[os.path.basename(p)] = parse_meta(p)

    # CSV summaries written by hand earlier
    csvs = {}
    for p in glob.glob(os.path.join(ROOT, "output/20pct/*.csv")):
        with open(p, "r", encoding="utf-8", newline="") as handle:
            csvs[os.path.basename(p)] = list(csv.DictReader(handle))

    # latency table
    lat = {}
    lp = os.path.join(ROOT, "output/20pct/latency_results.csv")
    if os.path.exists(lp):
        with open(lp, "r", encoding="utf-8", newline="") as handle:
            lat = list(csv.DictReader(handle))

    payload = {
        "runs": runs,
        "phases": phases,
        "seed_logs": seeds_meta,
        "csv": csvs,
        "latency": lat,
    }
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, ensure_ascii=False)
    print(f"wrote {OUT}")
    print(f"  runs parsed: {len(runs)}")
    for name in sorted(runs):
        e = runs[name]
        print(f"    {name:26s} epochs={len(e['curve']):3d} final={e['final_epoch']:2d} "
              f"AP={e['curve'][e['final_epoch']]['AP']:.2f}")


if __name__ == "__main__":
    main()
