#!/usr/bin/env bash
# CS-MiTA screen: V-CS2 then M-CS2, 640 / 20% COCO / 8 epoch / seed 0.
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

run_one V-CS2 configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_csmita_8e.yml || exit 1
run_one M-CS2 configs/rtdetrv2/20pct/rtdetr_r50_640_mita_csmita_8e.yml    || exit 1

echo "[$(date '+%F %T')] CSMITA ALL DONE"
