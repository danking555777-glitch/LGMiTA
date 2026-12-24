# P3-A 640 / 16ep 结果（2026-12-19）

## 设置
- 配置：`configs/rtdetrv2/20pct/rtdetr_r50_640_p3a_16e.yml`
- 模型：原版 RT-DETR R50，P3 上 vanilla 全注意力，P5 上 vanilla AIFI（`use_encoder_idx: [0,2]`，`attn_type: [vanilla, vanilla]`）
- 数据/训练：640 输入，20% COCO，16ep，seed 0，AMP+EMA，workers 0，optimizer_anneal_36e
- 输出：`output/20pct/p3/P3-A_640_16e`
- 日志：`output/20pct/logs/P3-A_640_16e.log`
- 训练时间：7:24:37

> 后台任务报告 exit=1，但日志没有 Traceback，末尾为 `Training time 7:24:37` 和 `best_stat epoch 15`；这是 PowerShell 将 PyTorch `FutureWarning` 记为 `NativeCommandError`，不是训练失败。

## 最终结果（epoch 15，full val2017）

| 指标 | 值 |
|---|---:|
| AP | **42.16** |
| AP50 | 58.83 |
| AP75 | 45.40 |
| APs | **23.94** |
| APm | 45.98 |
| APl | 59.87 |
| ARs | **44.25** |

## 与已有 16ep 对照

| 模型 | AP | APs | ARs |
|---|---:|---:|---:|
| V-C3（5-seed 均值） | 41.90 | 24.14 | 43.60 |
| V-C3（seed 0） | 41.51 | 23.81 | — |
| P3S-A（seed 0） | 40.51 | 22.49 | 40.69 |
| P3F-A（seed 0） | 39.51 | 20.22 | 36.94 |
| **P3-A（seed 0）** | **42.16** | **23.94** | **44.25** |

## 读法
- P3-A 相对 V-C3 5-seed 均值：**AP +0.26、APs −0.20、ARs +0.65**。
- P3-A 相对 V-C3 seed0：AP +0.65、APs +0.13。
- P3-A 相对 P3S-A：AP +1.65、APs +1.45、ARs +3.56。
- 即：在 640 / 16ep / 20% COCO 这一个 seed 上，P3 全量注意力**提高了整体 AP 和 ARs，但没有提高 APs**；它还不能证明“在 P3 上加注意力能改善小目标”。
- 只有一个 seed、16ep、20% COCO，且未做多 seed/full COCO/小目标数据集验证，不能作为最终论文结论。
