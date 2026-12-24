#!/usr/bin/env bash
# Full-val2017 re-evaluation of the 1280 AIFI runs (their training-time
# validation used the 1k subset of coco_20pct).
set -u
cd "$(dirname "$0")/.."

PY="E:/Anaconda/anaconda/envs/mita/python.exe"

for tag in 1280_vanilla 1280_mita; do
  cfg="configs/rtdetrv2/20pct/eval/eval_${tag}_fullval.yml"
  for which in last best; do
    ckpt="output/20pct/rtdetr_r50_${tag}/${which}.pth"
    if [ -f "$ckpt" ]; then
      echo "[$(date '+%F %T')] EVAL ${tag} ${which}"
      "$PY" -u tools/train.py -c "$cfg" --test-only -r "$ckpt" \
        --output-dir "output/20pct/eval_${tag}_${which}" \
        > "output/20pct/logs/eval_${tag}_${which}.log" 2>&1
      echo "[$(date '+%F %T')] DONE ${tag} ${which} rc=$?"
    fi
  done
done
echo "[$(date '+%F %T')] EVAL_1280_ALL_DONE"
