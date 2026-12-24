# P3 token 尺寸分布与 AP_tiny（2026-12-19）

## 1. COCO val2017 小目标在 P3（stride 8）上的 token 尺寸

脚本：`tools/analyze_p3_token_sizes.py`；输入 `instances_val2017.json`；面积定义沿用 COCO 原始 `area`。
val2017 共 **5000 张图**，统计到 **15264 个小目标**（area<32²）、**7028 个 tiny 目标**（area<16²）。token 数按 P3 网格中心落在框内的数量计算。

| 输入 | 目标组 | 宽度 P50 / P95（P3 cells） | token 数 P50 / P75 / P95 | ≤1 token | ≤4 token | ≤16 token |
|---|---|---:|---:|---:|---:|---:|
| 640 | small | 2.72 / 8.13 | 12 / 24 / 54 | 7.5% | 24.8% | 61.5% |
| 640 | tiny | 1.60 / 4.78 | 4 / 8 / 16 | 16.2% | 53.7% | 95.6% |
| 1280 | small | 5.44 / 16.27 | 49 / 98 / 215 | 1.2% | 5.6% | 22.3% |
| 1280 | tiny | 3.19 / 9.56 | 18 / 30 / 63 | 2.5% | 12.1% | 48.4% |

读法：
- 640 下**典型** COCO small 目标仍有约 **12 个 P3 token**（中位数），并不是所有小目标都只剩几个像素；
- 但 **24.8%** 的小目标只有 ≤4 个 token，**7.5%** 只有 ≤1 个 token；tiny 组更严重（53.7% ≤4 token）。
- 1280 输入使同一批目标的 token 数约为 640 的 **4 倍**（中位 12→49），但 token 数本身不等于可用细节质量。

结果文件：`output/20pct/token_size_distribution.json`。

## 2. P3-A 与 V-C3 的 AP_tiny

脚本：`tools/eval_ap_tiny.py`，用 faster-coco-eval 自定义面积桶：
`tiny=[0,16²], small=[16²,32²], medium=[32²,96²], large=[96²,∞)`。
这里的 `AP_small` 是 **16–32px 桶**，不是标准 COCO APS；标准 APS 见原日志。

| 模型 | 训练预算 | AP | AP_tiny | AP 16-32 | AR_tiny | 标准 APs |
|---|---:|---:|---:|---:|---:|---:|
| **P3-A 640** | 16ep, seed0 | 42.16 | **15.47** | 29.79 | 29.73 | 23.94 |
| V-C3 seed0 | 36ep | 45.08 | 18.44 | 32.32 | 33.06 | 26.63 |
| V-C3 5-seed 均值 | 36ep | 45.43 | **18.58** | 33.08 | 33.89 | 27.30 |

注意：**P3-A 是 16ep，V-C3 是 36ep，训练预算不对等**；V-C3 的 16ep checkpoint 没有保留，因此无法做严格的同 epoch AP_tiny 比较。当前只能说明：在已有 checkpoint 下，P3-A（16ep）的 AP_tiny 明显低于 V-C3（36ep）；不能把这个差值全部归因于 P3 注意力。

可比的 16ep 标准指标来自训练日志：P3-A AP 42.16 / APs 23.94，V-C3 16ep 5-seed 均值 AP 41.90 / APs 24.14。即 P3-A 整体 AP 略高，但 APs 没有提高，AP_tiny 趋势也一致（小目标没有获益）。

## 3. 正在进行的消融

**P3S-A local-only**（`p3star_global_scale: 0.0`，P3* 只剩 local Conv3×3）已完成，16ep，训练 7:17:58：
- 配置：`configs/rtdetrv2/20pct/rtdetr_r50_640_p3sa_local16e.yml`
- 输出：`output/20pct/p3sa_local_16e`
- 日志：`output/20pct/logs/P3S-A_local_16e.log`
- 最终：AP 40.44 / APs 22.21 / **AP_tiny 14.00** / ARs 39.49
- 完整 P3S-A：AP 40.51 / APs 22.49 / **AP_tiny 13.64** / ARs 40.69

结论：去掉 P3* 的 MiTA 全局分支后，AP/APs/AP_tiny 与完整 P3S-A 基本一致（差异在单 seed 噪声内）。因此 **P3S-A 相对 P3F-A 的提升主要来自 P3* local 细节恢复与 3-level decoder，而不是全局注意力**；P3* 中 MiTA 的有效残差只有约 1.4%，与此一致。详见 `docs/p3sa_local_16e_results.md`。
