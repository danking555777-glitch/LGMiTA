#!/usr/bin/env python
"""Diagnose how often MiTA's top-k token routing selects small objects.

The script runs an existing RT-DETR checkpoint on a paired subset of val2017
images in two modes:

* ``base``: original 640x640 input;
* ``zoom``: a center crop of the image, resized back to 640x640.

For each MiTA call it records the unique top-k KV tokens (across heads and
landmarks) and measures how many of the small-object tokens they cover.  The
same small objects are used in both modes; objects cut by the zoom crop are
excluded from both modes.  This is a mechanism diagnostic, not an AP eval.

Usage (CPU, safe while another job trains):

    python tools/diagnose_mita_coverage.py \
      --config configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_a_36e_anneal.yml \
      --ckpt output/20pct/p3free_pilot/P3F-A_16e/last.pth \
      --num-images 32 --zoom 2.0 --threads 4 \
      --out output/20pct/dazoom/diag_p3f_a.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import src.zoo.rtdetr.mita_self_attention as msa  # noqa: E402
from src.core import YAMLConfig  # noqa: E402

IMG_SIZE = 640.0
SMALL_AREA = 32.0 * 32.0


class MiTACoverageMonitor:
    """Monkey-patches ``_mita_core`` and records top-k token coverage."""

    def __init__(self):
        self.stack = []          # [(module, spatial_shapes), ...]
        self.records = []
        self.boxes = None        # [n, 4] xyxy pixels in current image
        self.image_id = None
        self.mode = None
        self._orig_core = None

        self._orig = msa._mita_core
        monitor = self

        def wrapped(q, k, v, router, mask, topk, scale, coords=None,
                    reference=None, spatial_lambda=0.0):
            out = monitor._orig(q, k, v, router, mask, topk, scale,
                                coords=coords, reference=reference,
                                spatial_lambda=spatial_lambda)
            if monitor.stack:
                mod, shapes = monitor.stack[-1]
                try:
                    monitor._record(mod, shapes, q, k, router, mask, topk, scale)
                except Exception as exc:  # never break the forward
                    print(f"[diag] record failed ({type(exc).__name__}: {exc})",
                          file=sys.stderr)
            return out

        self._orig_core = wrapped
        msa._mita_core = wrapped

    def attach(self, model):
        for name, mod in model.named_modules():
            if isinstance(mod, (msa.MiTASelfAttention, msa.MiTACrossAttention)):
                mod._debug_name = name
                mod.register_forward_pre_hook(self._pre, with_kwargs=True)
                mod.register_forward_hook(self._post, with_kwargs=True)

    @staticmethod
    def _normalize_shapes(shapes):
        if shapes is None:
            return None
        if torch.is_tensor(shapes):
            shapes = shapes.tolist()
        if isinstance(shapes, (list, tuple)) and len(shapes) == 2 \
                and all(isinstance(x, (int, float)) for x in shapes):
            shapes = [shapes]
        try:
            return [(int(h), int(w)) for h, w in shapes]
        except Exception:
            return None

    def _pre(self, mod, args, kwargs):
        shapes = kwargs.get("spatial_shapes", None)
        if shapes is None:
            shapes = kwargs.get("spatial_shape", None)
        if shapes is None:
            if isinstance(mod, msa.MiTASelfAttention):
                if len(args) > 4:
                    shapes = args[4]
                elif len(args) > 3:
                    shapes = args[3]
            else:
                if len(args) > 5:
                    shapes = args[5]
        self.stack.append((mod, self._normalize_shapes(shapes)))

    def _post(self, mod, args, kwargs, out):
        if self.stack:
            self.stack.pop()

    def start_image(self, image_id, mode, boxes):
        self.image_id = image_id
        self.mode = mode
        self.boxes = boxes.detach().float().cpu() if boxes is not None else None

    def _record(self, mod, shapes, q, k, router, mask, topk, scale):
        if self.boxes is None or self.boxes.numel() == 0:
            return
        if shapes is None:
            return
        n = int(k.shape[2])
        if sum(h * w for h, w in shapes) != n:
            print(f"[diag] shape mismatch on {getattr(mod, '_debug_name', '?')}: "
                  f"{shapes}, n={n}", file=sys.stderr)
            return

        with torch.no_grad():
            router_key = torch.einsum("bhmd,bhnd->bhmn", router, k) * scale
            if mask is not None:
                router_key = router_key.masked_fill(mask[:, None, None, :], -1e4)
            topk_idx = torch.topk(router_key, k=min(int(topk), n), dim=-1).indices

            selected = topk_idx[0].reshape(-1).long()
            selected = torch.unique(selected)
            sel_mask = torch.zeros(n, dtype=torch.bool, device=selected.device)
            sel_mask[selected] = True

            coords = msa._token_coords(shapes, device=q.device, dtype=torch.float32)
            px = coords * IMG_SIZE
            union_mask = torch.zeros(n, dtype=torch.bool, device=px.device)
            obj_stats = []
            boxes = self.boxes.to(px.device)
            for box in boxes:
                x1, y1, x2, y2 = (float(v) for v in box[:4])
                hit = (
                    (px[:, 0] >= x1) & (px[:, 0] <= x2)
                    & (px[:, 1] >= y1) & (px[:, 1] <= y2)
                )
                ntok = int(hit.sum().item())
                nsel = int((hit & sel_mask).sum().item())
                obj_stats.append((ntok, nsel))
                union_mask |= hit

            n_objs = len(obj_stats)
            small_tokens = int(union_mask.sum().item())
            selected_total = int(sel_mask.sum().item())
            selected_small = int((sel_mask & union_mask).sum().item())
            zero = sum(1 for ntok, _ in obj_stats if ntok == 0)

            # Per-head view: the union across heads can look much denser than
            # an individual head's routing set.
            head_rec, head_frac, head_ratio = [], [], []
            for h in range(topk_idx.shape[1]):
                sel_h = torch.unique(topk_idx[0, h].reshape(-1))
                if sel_h.numel() == 0:
                    head_rec.append(0.0)
                    head_frac.append(0.0)
                    head_ratio.append(0.0)
                    continue
                mask_h = torch.zeros(n, dtype=torch.bool, device=sel_h.device)
                mask_h[sel_h] = True
                rec_h = ((mask_h & union_mask).sum().item()
                         / small_tokens) if small_tokens else 0.0
                frac_h = sel_h.numel() / n if n else 0.0
                head_rec.append(rec_h)
                head_frac.append(frac_h)
                head_ratio.append(rec_h / frac_h if frac_h else 0.0)
            hit_objs = sum(1 for ntok, nsel in obj_stats if ntok > 0 and nsel > 0)
            rec_vals = [nsel / ntok for ntok, nsel in obj_stats if ntok > 0]
            selected_fraction = selected_total / n if n else 0.0
            object_token_share = small_tokens / n if n else 0.0
            small_recall = (selected_small / small_tokens) if small_tokens else 0.0
            self.records.append({
                "image_id": self.image_id,
                "mode": self.mode,
                "module": getattr(mod, "_debug_name", type(mod).__name__),
                "shapes": [[int(h), int(w)] for h, w in shapes],
                "pool_size": int(mod.pool_size) if not isinstance(mod.pool_size, tuple)
                else [int(p) for p in mod.pool_size],
                "topk": int(topk),
                "n_tokens": n,
                "n_objects": n_objs,
                "n_objects_zero_tokens": zero,
                "small_tokens": small_tokens,
                "selected_total": selected_total,
                "selected_small": selected_small,
                "tokens_per_object": small_tokens / max(n_objs, 1),
                "selected_per_object": selected_small / max(n_objs, 1),
                "small_recall": small_recall,
                "selected_fraction": selected_fraction,
                "object_token_share": object_token_share,
                "selectivity_ratio": (
                    small_recall / selected_fraction) if selected_fraction else 0.0,
                "selected_small_precision": (
                    selected_small / selected_total) if selected_total else 0.0,
                "obj_hit_rate": (hit_objs / n_objs) if n_objs else 0.0,
                "obj_recall_mean": (sum(rec_vals) / len(rec_vals)) if rec_vals else 0.0,
                "small_recall_per_head": sum(head_rec) / len(head_rec),
                "selected_fraction_per_head": sum(head_frac) / len(head_frac),
                "selectivity_ratio_per_head": sum(head_ratio) / len(head_ratio),
            })

    def close(self):
        msa._mita_core = self._orig


def build_model(config_path, ckpt_path, device):
    cfg = YAMLConfig(config_path)
    model = cfg.model
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("ema", {}).get("module", None)
    if state is None:
        state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[load] missing={len(missing)} unexpected={len(unexpected)}",
              file=sys.stderr)
        if missing:
            print("  missing sample:", missing[:5], file=sys.stderr)
        if unexpected:
            print("  unexpected sample:", unexpected[:5], file=sys.stderr)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return cfg, model


def zoom_boxes(boxes, crop, factor):
    """Transform xyxy pixel boxes from the 640 canvas to center zoom canvas."""
    x0 = (IMG_SIZE - crop) * 0.5
    y0 = x0
    s = IMG_SIZE / crop
    out = (boxes - torch.tensor([x0, y0, x0, y0])) * s
    return out


def inside_crop(boxes, crop, tol=0.5):
    x0 = (IMG_SIZE - crop) * 0.5
    y0 = x0
    x1 = x0 + crop
    y1 = y0 + crop
    return ((boxes[:, 0] >= x0 - tol) & (boxes[:, 1] >= y0 - tol)
            & (boxes[:, 2] <= x1 + tol) & (boxes[:, 3] <= y1 + tol))


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[(r["module"], r["mode"])].append(r)

    summary = {}
    for (module, mode), rs in groups.items():
        n = len(rs)
        obj = sum(r["n_objects"] for r in rs)
        sm_tok = sum(r["small_tokens"] for r in rs)
        sel_tot = sum(r["selected_total"] for r in rs)
        sel_sm = sum(r["selected_small"] for r in rs)
        zero = sum(r["n_objects_zero_tokens"] for r in rs)
        total_slots = sum(r["n_tokens"] for r in rs)
        selected_fraction = sel_tot / total_slots if total_slots else 0.0
        small_recall = sel_sm / sm_tok if sm_tok else 0.0
        summary[f"{module}|{mode}"] = {
            "module": module,
            "mode": mode,
            "images": n,
            "objects": obj,
            "objects_zero_tokens": zero,
            "n_tokens": rs[0]["n_tokens"],
            "shapes": rs[0]["shapes"],
            "pool_size": rs[0]["pool_size"],
            "topk": rs[0]["topk"],
            "tokens_per_object": sm_tok / max(obj, 1),
            "selected_per_object": sel_sm / max(obj, 1),
            "small_tokens_per_object": sm_tok / max(obj, 1),
            "object_token_share": sm_tok / total_slots if total_slots else 0.0,
            "selected_fraction": selected_fraction,
            "selectivity_ratio": (
                small_recall / selected_fraction) if selected_fraction else 0.0,
            "small_recall_micro": small_recall,
            "selected_small_precision_micro": (sel_sm / sel_tot) if sel_tot else 0.0,
            "obj_hit_rate_macro": sum(r["obj_hit_rate"] for r in rs) / n,
            "obj_recall_mean_macro": sum(r["obj_recall_mean"] for r in rs) / n,
            "small_recall_macro": sum(r["small_recall"] for r in rs) / n,
            "selected_small_precision_macro": (
                sum(r["selected_small_precision"] for r in rs) / n),
            "small_recall_per_head_macro": (
                sum(r["small_recall_per_head"] for r in rs) / n),
            "selected_fraction_per_head_macro": (
                sum(r["selected_fraction_per_head"] for r in rs) / n),
            "selectivity_ratio_per_head_macro": (
                sum(r["selectivity_ratio_per_head"] for r in rs) / n),
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--num-images", type=int, default=32)
    ap.add_argument("--zoom", type=float, default=2.0)
    ap.add_argument("--pool-size", default="", help="Override MiTA pool grid, e.g. 8 or 8,5")
    ap.add_argument("--topk", type=int, default=0, help="Override MiTA top-k (0 = keep)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-scan", type=int, default=2000)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    print(f"[diag] config={args.config}\n[diag] ckpt={args.ckpt}\n"
          f"[diag] device={device} threads={args.threads} zoom={args.zoom}")

    cfg, model = build_model(args.config, args.ckpt, device)
    if args.pool_size or args.topk:
        pool_vals = [int(x) for x in args.pool_size.split(",") if x.strip()] \
            if args.pool_size else []
        for name, mod in model.named_modules():
            if not isinstance(mod, (msa.MiTASelfAttention, msa.MiTACrossAttention)):
                continue
            if pool_vals:
                if isinstance(mod.pool_size, tuple):
                    if len(pool_vals) == 1:
                        mod.pool_size = tuple(pool_vals * len(mod.pool_size))
                    elif len(pool_vals) == len(mod.pool_size):
                        mod.pool_size = tuple(pool_vals)
                    else:
                        raise ValueError(
                            f"{name}: need 1 or {len(mod.pool_size)} pool sizes")
                else:
                    mod.pool_size = pool_vals[0]
            if args.topk:
                mod.topk = int(args.topk)
            print(f"[diag] override {name}: pool={mod.pool_size} topk={mod.topk}")
    dataset = cfg.val_dataloader.dataset
    monitor = MiTACoverageMonitor()
    monitor.attach(model)

    crop = int(round(IMG_SIZE / args.zoom))
    crop = max(8, min(int(IMG_SIZE), crop))
    records = []
    t0 = time.time()
    n_kept = 0
    idx = 0
    while n_kept < args.num_images and idx < min(len(dataset), args.max_scan):
        img, target = dataset[idx]
        idx += 1
        boxes = torch.as_tensor(target["boxes"], dtype=torch.float32)
        areas = torch.as_tensor(target["area"], dtype=torch.float32)
        small = areas < SMALL_AREA
        keep = small & inside_crop(boxes, crop)
        if int(keep.sum()) == 0:
            continue
        keep_boxes = boxes[keep]
        image_id = int(target["image_id"].item())
        n_kept += 1

        # baseline: same objects, original image
        monitor.start_image(image_id, "base", keep_boxes)
        with torch.no_grad():
            model(img.unsqueeze(0).to(device), None)
        records.extend(monitor.records)
        monitor.records = []

        # zoom: center crop + resize, transform the same object boxes
        x0 = (int(IMG_SIZE) - crop) // 2
        y0 = x0
        crop_img = img[:, y0:y0 + crop, x0:x0 + crop]
        crop_img = F.interpolate(
            crop_img.unsqueeze(0).float(), size=(int(IMG_SIZE), int(IMG_SIZE)),
            mode="bilinear", align_corners=False,
        ).squeeze(0).to(device)
        zboxes = zoom_boxes(keep_boxes, crop, args.zoom)
        monitor.start_image(image_id, "zoom", zboxes)
        with torch.no_grad():
            model(crop_img.unsqueeze(0), None)
        records.extend(monitor.records)
        monitor.records = []

        if n_kept % 4 == 0:
            print(f"[diag] images={n_kept} scanned={idx} elapsed={time.time()-t0:.1f}s")
        if args.num_images == 1:
            break

    summary = summarize(records)
    result = {
        "config": args.config,
        "ckpt": args.ckpt,
        "zoom": args.zoom,
        "pool_override": args.pool_size,
        "topk_override": args.topk,
        "crop": crop,
        "num_images": n_kept,
        "scanned": idx,
        "elapsed_sec": time.time() - t0,
        "summary": summary,
        "per_image": records,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"[diag] wrote {args.out}")

    print(f"\n[diag] images={n_kept} records={len(records)} elapsed={time.time()-t0:.1f}s")
    print(f"{'module|mode':<70} {'imgs':>4} {'objs':>5} {'tok/obj':>8} "
          f"{'sel/obj':>8} {'recall':>7} {'precision':>9} {'hit':>6} "
          f"{'selfrac':>7} {'sel/rand':>8} {'headrec':>7} {'headrand':>8}")
    for key in sorted(summary):
        s = summary[key]
        print(f"{key:<70} {s['images']:>4} {s['objects']:>5} "
              f"{s['tokens_per_object']:>8.2f} {s['selected_per_object']:>8.2f} "
              f"{s['small_recall_micro']:>7.3f} "
              f"{s['selected_small_precision_micro']:>9.3f} "
              f"{s['obj_hit_rate_macro']:>6.3f} "
              f"{s['selected_fraction']:>7.3f} {s['selectivity_ratio']:>8.3f} "
              f"{s['small_recall_per_head_macro']:>7.3f} "
              f"{s['selectivity_ratio_per_head_macro']:>8.3f}")

    monitor.close()


if __name__ == "__main__":
    main()
