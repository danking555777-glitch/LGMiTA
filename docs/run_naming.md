# 统一实验命名

## Phase 1 主结果（640 / 20% COCO / 8ep）

| 旧名 | 新名 | 含义 | 输出目录 | 日志 |
|---|---|---|---|---|
| B00 | **V-C3** | vanilla AIFI + CSPRep-3 | `output/20pct/runs/V-C3` | `output/20pct/logs/V-C3.log` |
| B10 | **M-C3** | MiTA AIFI + CSPRep-3 | `output/20pct/runs/M-C3` | `output/20pct/logs/M-C3.log` |
| — | **V-C2** | vanilla AIFI + CSPRep-2 | `output/20pct/runs/V-C2` | `output/20pct/logs/V-C2.log` |
| — | **M-C2** | MiTA AIFI + CSPRep-2 | `output/20pct/runs/M-C2` | `output/20pct/logs/M-C2.log` |
| — | **V-LG2** | vanilla AIFI + LG-MiTA local2 | `output/20pct/runs/V-LG2` | `output/20pct/logs/V-LG2.log` |
| — | **M-LG2** | MiTA AIFI + LG-MiTA local2 | `output/20pct/runs/M-LG2` | `output/20pct/logs/M-LG2.log` |
| — | **M-LG3** | MiTA AIFI + LG-MiTA local3 | `output/20pct/runs/M-LG3` | `output/20pct/logs/M-LG3.log` |

命名规则：

```text
<AIFI> - <fusion>
V = vanilla AIFI
M = MiTA AIFI
C3 = CSPRep-3block（原版）
C2 = CSPRep-2block（容量对照）
LG2 = LG-MiTA, local branch = 2 RepVGG blocks
LG3 = LG-MiTA, local branch = 3 RepVGG blocks
```

## 历史实验

旧 B01/B11（naive MiTA fusion）不在 Phase 1 主表中，目录保留为历史归档：

- `output/20pct/rtdetr_r50_640_vanilla_fusion`（B01）
- `output/20pct/rtdetr_r50_640_mita_fusion`（B11）
- `output/20pct/rtdetr_r50_640_mita_b10`（B10 rerun）

## 汇总

```bash
python tools/summarize_phase1.py
```

结果写入 `output/20pct/phase1_results.csv`。
