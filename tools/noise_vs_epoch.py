"""Does the measurement noise depend on where we are on the learning curve?

Hypothesis: at epoch 7 the curve climbs about 2 AP per epoch, so any tiny
difference in update order becomes a large AP difference.  At epoch 35 the
curve climbs 0.085 AP per epoch, so the same perturbation becomes ~20x smaller
in AP.  If true, early-epoch comparisons are intrinsically noisier and the
16-epoch R3 verdict is far less reliable than the 36-epoch one.

Two independent probes:
  * seed-to-seed sd of V-C3 at each epoch (5 seeds, includes init + data + noise)
  * run-to-run sd of the identical R3-B config (3 runs, only CUDA non-determinism)
"""
import json
import os
import statistics as st
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def cur(rel):
    path = os.path.join("output", "20pct", rel, "log.txt")
    if not os.path.exists(path):
        return {}
    return {json.loads(l)["epoch"]: json.loads(l)["test_coco_eval_bbox"][0] * 100
            for l in open(path, encoding="utf-8") if l.strip()}


base_dirs = ["runs/V-C3"] + [f"seeds/seed{k}/V-C3" for k in range(1, 5)]
base = [cur(d) for d in base_dirs]
base = [b for b in base if b]

repro = [cur(d) for d in ("pivot/R3-B", "pivot/R3-B_36ep",
                         "pivot/R3-B_repro1", "pivot/R3-B_repro2")]
repro = [r for r in repro if r]

print("=" * 78)
print("噪声随 epoch 的变化")
print("=" * 78)
print(f"{'ep':>4}{'曲线位置':>10}{'每epoch增速':>12}{'V-C3种子sd':>12}"
      f"{'同配置重复sd':>14}{'重复次数':>10}")
print("-" * 78)

for ep in range(0, 36):
    if ep not in [e for b in base for e in b]:
        continue
    vals = [b[ep] for b in base if ep in b]
    if len(vals) < 2:
        continue
    seed_sd = st.stdev(vals)
    level = st.mean(vals)
    # slope: AP change over the next 3 epochs
    nxt = [b.get(ep + 3) for b in base if ep + 3 in b]
    slope = (st.mean(nxt) - level) / 3 if len(nxt) > 1 else float("nan")

    rvals = [r[ep] for r in repro if ep in r]
    repro_sd = st.stdev(rvals) if len(rvals) > 1 else float("nan")

    if ep % 2 == 0 or ep >= 30:
        print(f"{ep:4d}{level:10.2f}{slope:12.2f}{seed_sd:12.2f}"
              f"{repro_sd:14.2f}{len(rvals):10d}")

print()
print("=" * 78)
print("读数")
print("=" * 78)
print("  '每epoch增速' = 接下来 3 个 epoch 的平均 AP 增长率。")
print("  若噪声随增速一起变大，说明早期比较的噪声来自曲线陡峭，而非初始化差异。")
