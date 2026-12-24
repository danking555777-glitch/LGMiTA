"""Collect every experiment record for the mid-term report.

Output: docs/midterm_data.json containing, for each run, the full per-epoch
curve plus final metrics, and the grouped tables the report needs.  Nothing is
hand-copied into the report: the builder reads this file, so the document can
never drift from the logs.
"""
import glob
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "midterm_data.json")
METRICS = ["AP", "AP50", "AP75", "APS", "APM", "APL"]


def parse(path):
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
            row = {m: round(v * 100, 2) for m, v in zip(METRICS, values)}
            row["epoch"] = record.get("epoch")
            row["train_loss"] = record.get("train_loss")
            rows[record.get("epoch")] = row
    return rows


def scan():
    runs = {}
    for path in glob.glob(os.path.join(ROOT, "output", "**", "log.txt"), recursive=True):
        rel = os.path.relpath(os.path.dirname(path), os.path.join(ROOT, "output"))
        rel = rel.replace("\\", "/")
        rows = parse(path)
        if rows:
            runs[rel] = rows
    return runs


def last(run):
    if not run:
        return None
    ep = max(run)
    return run[ep]


def agg(runs, dirs, metric="AP", epoch=None):
    vals = []
    for d in dirs:
        series = runs.get(d)
        if not series:
            continue
        if epoch is None:
            row = last(series)
        else:
            row = series.get(epoch)
        if row:
            vals.append(row[metric])
    if not vals:
        return None
    return {"mean": round(st.mean(vals), 3),
            "sd": round(st.stdev(vals), 3) if len(vals) > 1 else None,
            "n": len(vals), "vals": vals}


def main():
    runs = scan()

    core_dirs = {
        name: [f"20pct/runs/{name}"] + [f"20pct/seeds/seed{k}/{name}" for k in range(1, 5)]
        for name in ("V-C3", "V-C2", "V-LG2")
    }
    single_dirs = {name: [f"20pct/runs/{name}"] for name in
                   ("M-C3", "M-C2", "M-LG2", "M-LG3", "V-CS2", "M-CS2")}

    payload = {
        "runs": runs,
        "core": {name: {d: last(runs.get(d)) for d in dirs}
                 for name, dirs in core_dirs.items()},
        "single": {name: last(runs.get(dirs[0])) for name, dirs in single_dirs.items()},
        "controlled": {
            "V-C2ctl_seed0": last(runs.get("20pct/controlled/V-C2ctl_seed0")),
            "V-LG2ctl_seed0": last(runs.get("20pct/controlled/V-LG2ctl_seed0")),
            "V-LG2ctl_seed3": last(runs.get("20pct/controlled/V-LG2ctl_seed3")),
            "V-LG2ctl_seed4": last(runs.get("20pct/controlled/V-LG2ctl_seed4")),
        },
        "pivot": {r: last(runs.get(f"20pct/pivot/{r}")) for r in ("R3-A", "R3-B", "R3-C")},
        "hires": {
            "1280_vanilla": last(runs.get("20pct/rtdetr_r50_1280_vanilla")),
            "1280_mita": last(runs.get("20pct/rtdetr_r50_1280_mita")),
        },
        "early8": {
            "V-C3": last(runs.get("20pct/runs/V-C3")),
            "M-C3": last(runs.get("20pct/runs/M-C3")),
        },
    }

    # aggregate tables
    payload["tables"] = {
        "fiveseed": {name: agg(runs, dirs) for name, dirs in core_dirs.items()},
        "baseline_ep15": agg(runs, core_dirs["V-C3"], epoch=15),
        "R3_at_ep15": {r: (runs.get(f"20pct/pivot/{r}", {}).get(15))
                       for r in ("R3-A", "R3-B", "R3-C")},
    }

    # paired deltas for the paper comparisons
    def paired(a_dirs, b_dirs):
        deltas = []
        for da, db in zip(a_dirs, b_dirs):
            va, vb = last(runs.get(da)), last(runs.get(db))
            if va and vb:
                deltas.append(round(va["AP"] - vb["AP"], 3))
        if len(deltas) < 2:
            return {"deltas": deltas}
        m, sd = st.mean(deltas), st.stdev(deltas)
        t = m / (sd / len(deltas) ** 0.5) if sd else None
        return {"deltas": deltas, "mean": round(m, 3), "sd": round(sd, 3),
                "n": len(deltas), "t": round(t, 2) if t else None}

    payload["tables"]["paired"] = {
        "LG2_minus_C2": paired(core_dirs["V-LG2"], core_dirs["V-C2"]),
        "LG2_minus_C3": paired(core_dirs["V-LG2"], core_dirs["V-C3"]),
        "C2_minus_C3": paired(core_dirs["V-C2"], core_dirs["V-C3"]),
        "controlled": {
            "deltas": [round(payload["controlled"]["V-LG2ctl_seed0"]["AP"]
                             - payload["controlled"]["V-C2ctl_seed0"]["AP"], 3),
                       round(payload["controlled"]["V-LG2ctl_seed3"]["AP"]
                             - last(runs["20pct/seeds/seed3/V-C2"])["AP"], 3),
                       round(payload["controlled"]["V-LG2ctl_seed4"]["AP"]
                             - last(runs["20pct/seeds/seed4/V-C2"])["AP"], 3)],
        },
    }

    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, ensure_ascii=False)
    print(f"wrote {OUT}")
    print(f"  runs parsed: {len(runs)}")
    print()
    print("5-seed means:")
    for name, info in payload["tables"]["fiveseed"].items():
        if info:
            print(f"  {name:8s} {info['mean']:.2f} ± {info['sd']:.2f} (n={info['n']})")
    print()
    print("paired:")
    for key, info in payload["tables"]["paired"].items():
        print(f"  {key}: {info}")
    print()
    print("R3 at ep15:")
    for name, row in payload["tables"]["R3_at_ep15"].items():
        print(f"  {name}: {row}")
    print(f"  baseline ep15: {payload['tables']['baseline_ep15']}")


if __name__ == "__main__":
    main()
