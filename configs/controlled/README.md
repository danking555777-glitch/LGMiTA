# Controlled DETR vs RT-DETR comparison

Four runs share one recipe so that the attention module is the only variable
inside each matched pair:

| run | config |
|---|---|
| DETR vanilla encoder | `detr_r50_640_vanilla.yml` |
| DETR MiTA encoder (all 6 layers) | `detr_r50_640_mita.yml` |
| RT-DETR vanilla AIFI | `rtdetr_r50_640_vanilla.yml` |
| RT-DETR MiTA AIFI (1 layer) | `rtdetr_r50_640_mita.yml` |

Both models use the *same* `TransformerEncoderLayer` implementation
(`src/zoo/rtdetr/hybrid_encoder.py`); DETR stacks 6 of them, RT-DETR uses 1
inside AIFI and keeps its CNN cross-scale fusion.

## Shared recipe (`configs/include/recipe_controlled.yml`)

- data: `coco_20pct` train (23,657 images), full `val2017` (5,000) evaluation
- input: 640x640; same augmentation for all runs
  (PhotometricDistort / ZoomOut / IoUCrop / Flip / Resize)
- loss: softmax CE + L1 + GIoU, Hungarian matching
  (applies to RT-DETR too; its official VFL + denoising recipe is *not* used)
- optimizer: AdamW, lr 1e-4 (backbone 1e-5), wd 1e-4, clip 0.1, warmup 2000
- schedule: 12 epochs, constant LR after warmup (`milestones: [1000]`)
- EMA: off; AMP: on; batch 8; seed 0; 300 queries; 6 decoder layers
- both heads emit 80 logits; `DetrCriterion` appends a fixed zero no-object
  logit, so DETR and RT-DETR are trained with exactly the same CE loss
- RT-DETR denoising and `use_focal_loss` are disabled

## Relation to the earlier runs

`configs/rtdetrv2/20pct/*` (8 epochs, official RT-DETRv2 recipe: VFL,
denoising, EMA) is a separate, closer-to-official validation. Its numbers must
**not** be compared directly against these four runs.

## Commands

```bash
bash scripts/run_controlled_experiments.sh          # 4 runs, sequential
```
