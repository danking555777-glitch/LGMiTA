# P3S-A local-only 16ep 消融结果（2026-12-20）

## 设置
- 配置：`configs/rtdetrv2/20pct/rtdetr_r50_640_p3sa_local16e.yml`
- 改动：`p3star_global_scale: 0.0`，P3* 只剩 local Conv3×3；P4 detail-MiTA 保持
- 其余：640 / 20% COCO / 16ep / seed0 / AMP+EMA / workers0
- 输出：`output/20pct/p3sa_local_16e`
- 日志：`output/20pct/logs/P3S-A_local_16e.log`
- 训练时间：7:17:58
- 后台退出码为 1，但日志末尾正常完成验证；同 P3-A 的 exit=1 是 PowerShell 把 `FutureWarning` 记为 `NativeCommandError`，不是训练失败。

## 最终结果（epoch 15）

| 指标 | local-only | 完整 P3S-A | 差值（local-only − P3S-A） |
|---|---:|---:|---:|
| AP | 40.44 | 40.51 | −0.07 |
| AP50 | 57.36 | 57.56 | −0.20 |
| AP75 | 43.64 | 43.64 | 0.00 |
| APs | 22.21 | 22.49 | −0.28 |
| ARs | 39.49 | 40.69 | −1.20 |
| **AP_tiny**（<16²） | **14.00** | **13.64** | **+0.36** |
| AP 16-32 | 27.68 | 27.98 | −0.30 |
| AR_tiny | 25.45 | 25.60 | −0.15 |

## 结论
- 去掉 P3* MiTA 全局分支后，AP/APs/AP_tiny 与完整 P3S-A 基本一致；差异量级在单 seed + 20% COCO 噪声内。
- 因此 **P3S-A 相对 P3F-A 的提升主要来自 P3* local 细节恢复和 3-level decoder，而不是 P3* 的 MiTA 全局注意力**。
- 这也与完整 P3S-A 的 `gamma3≈0.141`、`global_scale=0.1`、有效残差仅约 1.4% 一致。
- 仍需注意：这只是一个 seed、16ep、20% COCO；不能替代多 seed 结论，但已经足以否掉“P3* 的收益主要来自全局注意力”的说法。
