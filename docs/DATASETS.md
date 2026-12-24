# 数据集资产（VisDrone2019-DET）

> 更新：2026-12-18 09:58
> 位置：`E:\Learning\datasets\visdrone\`

## 1. 已下载 / 已转换的 splits

官方 VisDrone2019-DET（Task 1: object detection in images），10 个检测类别。

| split | 图片 | 原始标注 txt | COCO 标注 | COCO 实例数 | 其中 small(<32²) |
|---|---:|---:|---|---:|---:|
| train | 6,471 | 6,471 | `coco/annotations/instances_train.json`（45.3 MB） | 343,204 | 207,524（60.5%） |
| val | 548 | 548 | `coco/annotations/instances_val.json`（5.0 MB） | 38,759 | 26,575（68.6%） |
| test-dev | 1,610 | 1,610 | `coco/annotations/instances_test-dev.json`（9.8 MB） | 75,102 | 50,816（67.6%） |

- 原始目录：`VisDrone2019-DET-{train,val,test-dev}/{images,annotations}`
- 压缩包（保留备份）：`zips/VisDrone2019-DET-{train,val,test-dev}.zip`（1.81 GB）
- 磁盘占用：约 3.7 GB（含 zips）；E: 剩余约 67 GB。

## 2. 类别映射（原始 → COCO id）

原始类别 1..10（0=ignored regions、11=others 已丢弃）：

| COCO id | 类别 | train | val | test-dev |
|---:|---|---:|---:|---:|
| 0 | pedestrian | 79,337 | 8,844 | 21,006 |
| 1 | people | 27,059 | 5,125 | 6,376 |
| 2 | bicycle | 10,480 | 1,287 | 1,302 |
| 3 | car | 144,866 | 14,064 | 28,074 |
| 4 | van | 24,956 | 1,975 | 5,771 |
| 5 | truck | 12,875 | 750 | 2,659 |
| 6 | tricycle | 4,812 | 1,045 | 530 |
| 7 | awning-tricycle | 3,246 | 532 | 599 |
| 8 | bus | 5,926 | 251 | 2,940 |
| 9 | motor | 29,647 | 4,886 | 5,845 |

## 3. 工具与配置

| 文件 | 作用 |
|---|---|
| `tools/download_visdrone.py` | 从 hf-mirror 并行分块下载官方 zip（Google Drive/Baidu 不可达）；支持断点续传 |
| `tools/convert_visdrone2coco.py` | 原始 txt → COCO JSON；丢弃 ignored regions(0)/others(11) 与 score≤0 的框；裁剪越界框 |
| `configs/dataset/visdrone_detection.yml` | `num_classes: 10`、`remap_mscoco_category: False`，train/val 路径 |
| `configs/rtdetrv2/visdrone/rtdetr_r50_640_visdrone_36e_anneal.yml` | VisDrone 基线（V-C3，640，36ep annealed） |
| `configs/rtdetrv2/visdrone/rtdetr_r50_640_visdrone_lgmita_36e_anneal.yml` | VisDrone + LG-MiTA（与 COCO V-LG2 同模块），作小目标对照 |

已验证：
- `CocoDetection` 可用 `instances_{train,val,test-dev}.json` 正常加载，labels 为 0..9；
- `YAMLConfig` 可加载两个 VisDrone 训练配置（`num_classes=10`、`fuse_type=lg_mita`）。

## 4. 训练提示（算力估算）

- VisDrone 训练集 6,471 张，约为 20% COCO（23,657 张）的 1/3.7：
  - 640 / batch 8：约 **6–7 分钟/epoch** → 16ep ≈ 1.8 h、36ep ≈ 4 h、72ep ≈ 8 h（单卡 5070 Ti）；
  - 对比：全量 COCO 72ep ≈ 157 h/run。
- 因此 **VisDrone 适合做单卡多 seed、多改动的筛选主战场**；全量 COCO 只保 1–2 个主配置。
- 注意：VisDrone 原图 1920×1080 / 2000×1500 等，默认 640×640 resize 会进一步缩小目标；
  若精度需要，可另试 960/1024 输入（单独实验，成本约随面积增加）。
- test-dev 有官方 GT（71k 实例），可直接用 `CocoEvaluator` 评估；正式论文通常同时报 val 和 test-dev。

## 5. 复现命令

```powershell
# 重新下载（通常不需要，已完整保留 zips）
E:/Anaconda/anaconda/envs/mita/python.exe tools/download_visdrone.py

# 重新转换（例如改了过滤规则）
E:/Anaconda/anaconda/envs/mita/python.exe tools/convert_visdrone2coco.py `
  --root E:/Learning/datasets/visdrone --out-dir E:/Learning/datasets/visdrone/coco `
  --splits train val test-dev

# 快速检查加载
E:/Anaconda/anaconda/envs/mita/python.exe -c "import sys; sys.path.insert(0,'.'); from src.data.dataset.coco_dataset import CocoDetection; ds=CocoDetection('E:/Learning/datasets/visdrone/VisDrone2019-DET-val/images','E:/Learning/datasets/visdrone/coco/annotations/instances_val.json',transforms=None); print(len(ds))"
```
