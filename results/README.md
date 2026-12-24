# 结果文件说明

## 汇总表

| 文件 | 内容 |
|---|---|
| `phase1_results.csv` | Phase 1（640 / 20% COCO / 8ep）各配置终值：V-C3、M-C3、V-C2、M-C2、V-LG2、M-LG2、M-LG3、V-CS2、M-CS2 |
| `all_results.csv` | 全家族汇总（含 naive MiTA fusion、1280 早期结果） |
| `seed_all_results.csv` | 多 seed 结果（seed1/2 的 36ep 终值、1280 24/36ep） |
| `seed3_results.csv` | seed3 结果 |
| `latency_results.csv` | 延迟 / 峰值显存测量 |

AP 均为百分数（full val2017，`last.pth`）。列含义见 `docs/run_naming.md`。

## 逐 epoch 日志

`run_logs/<家族>/<run>/log.txt`，每行一个 JSON，对应一个 epoch：

- `epoch`：epoch 编号
- `train_loss`：训练损失
- `test_coco_eval_bbox`：COCO 12 项指标，第 0 项是 AP（0–1 小数，×100 得百分数），
  依次为 AP、AP50、AP75、APS、APM、APL、AR1、AR10、AR100、ARs、ARm、ARl
- `n_parameters`：模型参数量

家族含义：

| 目录 | 说明 |
|---|---|
| `runs/` | Phase 1 8ep 各配置（V-C3 基线、V-C2 容量对照、V-LG2 主结果、M-LG2、M-LG3、M-C2、M-C3、V-CS2、M-CS2） |
| `seeds/seed1..seed4/` | 36ep 复验（V-C3、V-C2、V-LG2，部分含 M-C3） |
| `controlled/` | 受控实验（同初始化 + 同 RNG）：`V-C2ctl_*` 对照、`V-LG2ctl_*` 方法 |
| `dose/` | 强度扫描：`V-LG2_gs05`（global_scale 0.5）、`V-LG2_gs10`（global_scale 1.0） |

示例：取 V-LG2 的最终 AP：

```python
import json
last = None
with open("run_logs/runs/V-LG2/log.txt") as f:
    for line in f:
        if line.strip():
            last = json.loads(line)
print(last["epoch"], last["test_coco_eval_bbox"][0] * 100)
```
