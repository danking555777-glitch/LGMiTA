#!/usr/bin/env bash
# Controlled DETR vs RT-DETR comparison on 20% COCO.
# All four runs share recipe_controlled.yml: same data, augmentation, CE+L1+GIoU
# criterion, optimizer, 12-epoch schedule, no EMA, batch 8, seed 0.
set -u
cd "$(dirname "$0")/.."

PY="E:/Anaconda/anaconda/envs/mita/python.exe"
LOG_DIR="output/controlled/logs"
mkdir -p "$LOG_DIR"

run_one() {
  local name="$1"
  local cfg="$2"
  echo "[$(date '+%F %T')] START ${name}"
  "$PY" -u tools/train.py -c "$cfg" --seed 0 --use-amp > "${LOG_DIR}/${name}.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] END ${name} rc=${rc}"
  return ${rc}
}

run_one detr_vanilla    configs/controlled/detr_r50_640_vanilla.yml    || exit 1
run_one detr_mita       configs/controlled/detr_r50_640_mita.yml       || exit 1
run_one rtdetr_vanilla  configs/controlled/rtdetr_r50_640_vanilla.yml  || exit 1
run_one rtdetr_mita     configs/controlled/rtdetr_r50_640_mita.yml     || exit 1

echo "[$(date '+%F %T')] CONTROLLED ALL DONE"
