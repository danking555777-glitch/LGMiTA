#!/usr/bin/env python
"""COCO small-object size distribution on the P3 (stride-8) feature grid.

For val2017, computes the object box size in pixels after the standard
Resize([640,640]) / Resize([1280,1280]) transform, and the corresponding P3
token footprint (stride 8).  Uses the original COCO annotation area for the
small/tiny definition (area < 32^2 / area < 16^2), matching APS/AP_tiny.

Usage:
  python tools/analyze_p3_token_sizes.py \
    --ann E:/Learning/datasets/_instances_json/instances_val2017.json \
    --sizes 640 1280 --out output/20pct/token_size_distribution.json
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

SMALL_AREA = 32 ** 2
TINY_AREA = 16 ** 2


def token_centers_1d(lo: float, hi: float, stride: int) -> int:
    """Number of grid centers (j+0.5)*stride lying in [lo, hi]."""
    j0 = math.ceil(lo / stride - 0.5)
    j1 = math.floor(hi / stride - 0.5)
    return max(0, j1 - j0 + 1)


def pct(values, q):
    if not len(values):
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize_obj(obj, size, stride):
    w_px = obj["w_px"] * size / obj["img_w"]
    h_px = obj["h_px"] * size / obj["img_h"]
    return {
        "w_px": w_px,
        "h_px": h_px,
        "w_cells": w_px / stride,
        "h_cells": h_px / stride,
        "tokens": token_centers_1d(obj["x1"] * size / obj["img_w"],
                                   obj["x2"] * size / obj["img_w"], stride)
                  * token_centers_1d(obj["y1"] * size / obj["img_h"],
                                     obj["y2"] * size / obj["img_h"], stride),
    }


def run(ann_path, sizes, stride):
    data = json.load(open(ann_path, "r", encoding="utf-8"))
    images = {im["id"]: im for im in data["images"]}
    small, tiny = [], []
    for a in data["annotations"]:
        if a.get("iscrowd", 0):
            continue
        if a.get("area", 0) <= 0:
            continue
        im = images[a["image_id"]]
        x, y, w, h = a["bbox"]
        o = {
            "img_w": im["width"], "img_h": im["height"],
            "x1": x, "y1": y, "x2": x + w, "y2": y + h,
            "w_px": w, "h_px": h,
            "area": a["area"],
        }
        if a["area"] < SMALL_AREA:
            small.append(o)
        if a["area"] < TINY_AREA:
            tiny.append(o)

    out = {"annotation": ann_path, "n_images": len(images),
           "n_small_objects": len(small), "n_tiny_objects": len(tiny),
           "stride": stride, "results": {}}
    for size in sizes:
        res = {"size": size, "groups": {}}
        for name, objs in (("small", small), ("tiny", tiny)):
            rows = [summarize_obj(o, size, stride) for o in objs]
            tokens = [r["tokens"] for r in rows]
            wc = [r["w_cells"] for r in rows]
            hc = [r["h_cells"] for r in rows]
            hist = Counter()
            for t in tokens:
                if t == 0:
                    hist["0"] += 1
                elif t == 1:
                    hist["1"] += 1
                elif t == 2:
                    hist["2"] += 1
                elif t <= 4:
                    hist["3-4"] += 1
                elif t <= 8:
                    hist["5-8"] += 1
                elif t <= 16:
                    hist["9-16"] += 1
                elif t <= 32:
                    hist["17-32"] += 1
                elif t <= 64:
                    hist["33-64"] += 1
                else:
                    hist[">64"] += 1
            width_hist = Counter()
            for v in wc:
                if v < 1:
                    width_hist["<1"] += 1
                elif v < 2:
                    width_hist["1-2"] += 1
                elif v < 3:
                    width_hist["2-3"] += 1
                elif v < 4:
                    width_hist["3-4"] += 1
                elif v < 5:
                    width_hist["4-5"] += 1
                else:
                    width_hist[">=5"] += 1
            res["groups"][name] = {
                "count": len(rows),
                "w_cells_percentiles": {q: pct(wc, q) for q in (0, 5, 25, 50, 75, 95, 100)},
                "h_cells_percentiles": {q: pct(hc, q) for q in (0, 5, 25, 50, 75, 95, 100)},
                "token_count_percentiles": {q: pct(tokens, q) for q in (0, 5, 25, 50, 75, 95, 100)},
                "tokens_histogram": dict(hist),
                "width_cells_histogram": dict(width_hist),
                "percent_le_1_token": 100.0 * sum(t <= 1 for t in tokens) / max(len(tokens), 1),
                "percent_le_4_tokens": 100.0 * sum(t <= 4 for t in tokens) / max(len(tokens), 1),
                "percent_le_16_tokens": 100.0 * sum(t <= 16 for t in tokens) / max(len(tokens), 1),
            }
        out["results"][str(size)] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[640, 1280])
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out = run(args.ann, args.sizes, args.stride)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"), indent=2)
    for size, res in out["results"].items():
        print(f"\n=== input {size} (P3 stride {args.stride}) ===")
        for name, g in res["groups"].items():
            print(f"{name:5s} n={g['count']}: token-count P50/P75/P95="
                  f"{g['token_count_percentiles'][50]:.2f}/"
                  f"{g['token_count_percentiles'][75]:.2f}/"
                  f"{g['token_count_percentiles'][95]:.2f}, "
                  f"w-cells P50/P95={g['w_cells_percentiles'][50]:.2f}/"
                  f"{g['w_cells_percentiles'][95]:.2f}, "
                  f"<=1 tok {g['percent_le_1_token']:.1f}%, "
                  f"<=4 tok {g['percent_le_4_tokens']:.1f}%")
            print("  tokens hist:", g["tokens_histogram"])
            print("  width cells hist:", g["width_cells_histogram"])


if __name__ == "__main__":
    main()
