#!/usr/bin/env bash
# Run the four 20%-COCO / 8-epoch AIFI experiments sequentially.
# 640 runs validate on full val2017; 1280 runs validate on the 1k subset
# (full-val evaluation of their best/last checkpoints happens afterwards).
set -u
cd "$(dirname "$0")/.."

PY="E:/Anaconda/anaconda/envs/mita/python.exe"
LOG_DIR="output/20pct/logs"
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

run_one 640_vanilla  configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml  || exit 1
run_one 640_mita     configs/rtdetrv2/20pct/rtdetr_r50_640_mita_8e.yml     || exit 1
run_one 1280_vanilla configs/rtdetrv2/20pct/rtdetr_r50_1280_vanilla_8e.yml || exit 1
run_one 1280_mita    configs/rtdetrv2/20pct/rtdetr_r50_1280_mita_8e.yml    || exit 1

echo "[$(date '+%F %T')] ALL DONE"
