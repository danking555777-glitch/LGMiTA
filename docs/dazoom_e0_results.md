# DA-Zoom E0 机制诊断结果（2026-12-18）

> 计划见 `docs/exp_plan_dazoom_1page.md`。脚本：`tools/diagnose_mita_coverage.py`。
> 结论先行：**Gate 0 未通过。相对 2× zoom 没有提高 MiTA 对小目标 token 的“选择比例/选择性”；提高的是绝对 token 数与命中率。不要按原计划继续训练 DA-Zoom 的“MiTA 协同”版本。**

## 1. 设置
- 模型/权重：P3F-A_16e，epoch 15 last checkpoint（EMA），detail-MiTA `pool=5, topk=16`，P4 stride 16；KV = 3200 token（D4 + P4，各 1600）。
- 数据：val2017 前 128 张含“原图小目标（COCO area < 32²）且完全落在中心 2× crop 内”的图像，共 **383 个小目标**。
- 模式：`base` 原图 640；`zoom` 中心裁剪 320×320 → resize 640，框同步变换；两种模式用**同一批小目标**，被裁掉的目标两种模式都排除。
- 设备：CPU，4 线程；每组 128 图 × 2 模式约 82–102 s。训练进程未受影响（P3S-A 仍为唯一活跃训练）。
- 指标：
  - `recall`：小目标框内 token 中被任一 head/landmark 的 top-k 选中的比例（union，跨 head）；
  - `selected fraction`：所有 token 中被选中的比例；
  - `selectivity`：recall / selected fraction；≈1 表示接近随机选 token；
  - `per-head recall/selectivity`：按 head 平均（避免跨 head union 把选择率抬高）。

## 2. 结果：p=5（默认）base 与 2× zoom

| 指标（micro，除注明外） | base | zoom | zoom−base |
|---|---:|---:|---:|
| 目标 token 数 / 目标 | 7.63 | 29.86 | **+22.23（约 3.9×）** |
| 被选中目标 token / 目标 | 3.39 | 12.85 | +9.46 |
| 至少命中 1 个 token 的目标比例（macro） | 0.839 | 0.941 | +0.102 |
| **recall（union，micro）** | **0.444** | **0.430** | **−0.014** |
| selected fraction（union） | 0.392 | 0.386 | −0.006 |
| **selectivity（union，micro）** | **1.133** | **1.115** | **−0.018** |
| recall（per-head，macro） | 0.073 | 0.076 | +0.003 |
| selectivity（per-head，macro） | 1.078 | 1.157 | +0.079 |

配对（128 张图，按图平均，zoom−base）：recall 差 **−0.0037 ± 0.0181（SE）**，62 张为正 / 60 张为负；selectivity 差 +0.011 ± 0.046（SE），67/60。**没有“选择比例上升”的证据。**

## 3. 结果：p 从 5 提到 8/16（不重训，只改 pool grid）

| pool | recall（union） | selected fraction | selectivity | recall（per-head） | selectivity（per-head） |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.444 | 0.392 | 1.133 | 0.073 | 1.078 |
| 8 | 0.674 | 0.599 | 1.126 | 0.137 | 1.124 |
| 16 | 0.916 | 0.850 | 1.078 | 0.268 | 1.114 |

- p 从 5→8→16，recall 单调上升（+0.24、+0.21；配对 113/0、110/0 为正），**但 selected fraction 同时从 0.39 升到 0.85**。
- selectivity 并没有系统提升（union 从 1.13 降到 1.08；per-head 仅 1.08→1.12→1.11）。
- 也就是说：**p 变大主要是“选了更多 token”，不是“更会选小目标”**；p=16 时 85% 的 token 都被选中，路由已接近稠密。p=8/16 的代价需另测，不能直接当作小目标 remedy。
- 对 p=8；p=16，zoom 后 recall 也没有提高（0.674→0.655；0.916→0.896），selectivity 同样没有提高（见 `diag_p3f_a_ep15_128img_p8.json` / `_p16.json`）。

## 4. 解释与决策
- **MiTA 的 top-k 对这个小目标集并不“选择性”**：p=5 时 union 选择率约 39%，小目标 token 召回约 44%，selectivity≈1.13（仅比随机选 token 高约 13%）；per-head 仅约 7% 召回、selectivity≈1.08。相对 zoom 只让目标从约 10 个 token 变成约 39 个 token，**同比例**地被选中，所以绝对选中数 ×3.8、命中率上升，但“选择比例”不变。
- 因此原先的“相对 zoom → landmark 占比↑ → MiTA 更会检索小目标”链条**不成立**；landmark 占比变化没有转化为 top-k 选择比例提升。
- **Gate 0：FAIL**。原计划“E1 无训练缩放 AP 基线 / E2 DA-Zoom 实现 / E3 训练”暂不启动，避免在 P3S-A 训练期间叠第二个训练，也避免用不成立的机制写论文。
- 仍需补的对照：
  1. P3S-A（P3*，stride-8，`pool=[8,5], topk=32`）epoch 15 后跑同一诊断；它和 P3F-A 的 detail p=5 不是同一 MiTA 配置，结论不能直接外推。
  2. 若目标仍是“小目标 AP”，下一步优先做**无训练的 P3*/1280/相对缩放 AP 对照**，把“分辨率/更多 token”与“MiTA 路由”分开；不要用 PSNR/重建指标选模块。
  3. 若要从路由侧改 MiTA，方向应是显式的**小目标空间先验 / 密度偏置 / landmark 粒度**，而不是图像 zoom；本次结果正说明只改输入放大不改变路由选择性。

## 5. 复现命令
```powershell
# p=5 / p=8 / p=16（CPU，约 80–100 s/组，128 图）
python tools/diagnose_mita_coverage.py \
  --config configs/rtdetrv2/20pct/rtdetr_r50_640_p3f_a_36e_anneal.yml \
  --ckpt output/20pct/p3free_pilot/P3F-A_16e/last.pth \
  --num-images 128 --zoom 2.0 --pool-size 5 --threads 4 \
  --out output/20pct/dazoom/diag_p3f_a_ep15_128img.json
```
输出：`output/20pct/dazoom/diag_p3f_a_ep15_128img{,_p8,_p16}.json`。
