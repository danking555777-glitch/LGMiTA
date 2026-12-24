"""Convert VisDrone2019-DET annotations (txt) to COCO JSON.

VisDrone annotation line format (per image .txt):
    x, y, w, h, score, category, truncation, occlusion

Categories 1..10 are the detection classes (id 0..9 in COCO output);
0 (ignored regions) and 11 (others) are ignored.  Boxes with score <= 0 or
non-positive size are skipped.

Output layout:
    <out-dir>/annotations/instances_<split>.json
Images stay in their original folders, e.g.:
    E:/Learning/datasets/visdrone/VisDrone2019-DET-<split>/images/

Usage:
    python tools/convert_visdrone2coco.py \
        --root E:/Learning/datasets/visdrone \
        --out-dir E:/Learning/datasets/visdrone/coco \
        --splits train val test-dev
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from PIL import Image

# VisDrone category id -> (COCO id, name)
VISDRONE_CLASSES = {
    1: (0, "pedestrian"),
    2: (1, "people"),
    3: (2, "bicycle"),
    4: (3, "car"),
    5: (4, "van"),
    6: (5, "truck"),
    7: (6, "tricycle"),
    8: (7, "awning-tricycle"),
    9: (8, "bus"),
    10: (9, "motor"),
}


def convert_split(root: Path, out_dir: Path, split: str) -> dict:
    split_dir = root / f"VisDrone2019-DET-{split}"
    img_dir = split_dir / "images"
    ann_dir = split_dir / "annotations"
    if not img_dir.exists():
        raise FileNotFoundError(img_dir)
    if not ann_dir.exists():
        print(f"[{split}] no annotations dir -> skipped ({ann_dir})")
        return {}

    images = sorted(p for p in img_dir.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    ann_files = {p.stem: p for p in ann_dir.iterdir() if p.suffix == ".txt"}

    coco = {
        "info": {"description": f"VisDrone2019-DET-{split} (COCO format)",
                 "version": "1.0"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": cid, "name": name, "supercategory": "object"}
            for _, (cid, name) in sorted(VISDRONE_CLASSES.items(),
                                         key=lambda kv: kv[1][0])
        ],
    }

    ann_id = 1
    cls_counter: Counter = Counter()
    skipped_cls = 0
    skipped_box = 0
    size_counter: Counter = Counter()
    matched = 0
    for image_id, img_path in enumerate(images, start=1):
        with Image.open(img_path) as im:
            width, height = im.size
        coco["images"].append({"id": image_id, "file_name": img_path.name,
                               "width": width, "height": height})
        ann_file = ann_files.get(img_path.stem)
        if ann_file is None:
            continue
        matched += 1
        with open(ann_file, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) < 8:
                    continue
                try:
                    x, y, w, h = (float(v) for v in parts[:4])
                    score = float(parts[4])
                    cat = int(float(parts[5]))
                except ValueError:
                    continue
                if score <= 0 or w <= 0 or h <= 0:
                    skipped_box += 1
                    continue
                if cat not in VISDRONE_CLASSES:
                    skipped_cls += 1
                    continue
                # clamp to image bounds
                x0, y0 = max(0.0, x), max(0.0, y)
                x1, y1 = min(float(width), x + w), min(float(height), y + h)
                w2, h2 = x1 - x0, y1 - y0
                if w2 <= 0 or h2 <= 0:
                    skipped_box += 1
                    continue
                cid = VISDRONE_CLASSES[cat][0]
                area = w2 * h2
                area_frac = area / (width * height)
                if area < 32 * 32:
                    size_counter["small(<32^2)"] += 1
                elif area < 96 * 96:
                    size_counter["medium"] += 1
                else:
                    size_counter["large"] += 1
                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": cid,
                    "bbox": [round(x0, 2), round(y0, 2), round(w2, 2), round(h2, 2)],
                    "area": round(area, 2),
                    "iscrowd": 0,
                    "segmentation": [],
                })
                ann_id += 1
                cls_counter[VISDRONE_CLASSES[cat][1]] += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = out_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    out_file = ann_dir / f"instances_{split}.json"
    with open(out_file, "w", encoding="utf-8") as handle:
        json.dump(coco, handle)

    print(f"[{split}] images={len(images)} (with ann={matched}), "
          f"anns={len(coco['annotations'])}, skipped_cls={skipped_cls}, "
          f"skipped_box={skipped_box}")
    print("   classes:", dict(cls_counter.most_common()))
    print("   size:", dict(size_counter))
    print("   wrote:", out_file)
    return {"images": len(images), "annotations": len(coco["annotations"]),
            "classes": dict(cls_counter), "size": dict(size_counter),
            "out_file": str(out_file)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="E:/Learning/datasets/visdrone")
    parser.add_argument("--out-dir", default="E:/Learning/datasets/visdrone/coco")
    parser.add_argument("--splits", nargs="+",
                        default=["val", "test-dev", "train"])
    args = parser.parse_args()
    root = Path(args.root)
    out_dir = Path(args.out_dir)
    summary = {}
    for split in args.splits:
        summary[split] = convert_split(root, out_dir, split)
    with open(out_dir / "conversion_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
