#!/usr/bin/env bash
# Phase 1: LG-MiTA / capacity controls, 640, 20% COCO, 8 epochs, seed 0.
# Order is chosen to get the main result (M-LG2) and its capacity control
# (M-C2) first; the vanilla pair and the strict local3 variant follow.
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

run_one M-LG2 configs/rtdetrv2/20pct/rtdetr_r50_640_mita_lgmita_8e.yml       || exit 1
run_one M-C2  configs/rtdetrv2/20pct/rtdetr_r50_640_mita_cnn2_8e.yml         || exit 1
run_one V-LG2 configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml   || exit 1
run_one V-C2  configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml      || exit 1
run_one M-LG3 configs/rtdetrv2/20pct/rtdetr_r50_640_mita_lgmita_local3_8e.yml || exit 1

echo "[$(date '+%F %T')] PHASE1 ALL DONE"
