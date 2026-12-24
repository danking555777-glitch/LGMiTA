#!/usr/bin/env bash
# Full-val2017 evaluation for 1280 checkpoints at 24ep and 36ep.
set -u
cd "$(dirname "$0")/.."

PY="E:/Anaconda/anaconda/envs/mita/python.exe"
LOG_DIR="output/20pct/logs"
mkdir -p "$LOG_DIR"

run_eval() {
  local name="$1" cfg="$2" ckpt="$3" out="$4"
  echo "[$(date '+%F %T')] EVAL START ${name}"
  "$PY" -u tools/train.py -c "${cfg}" --test-only -r "${ckpt}" \
    --output-dir "${out}" -u val_dataloader.num_workers=0 \
    > "${LOG_DIR}/eval1280_${name}.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] EVAL END ${name} rc=${rc}"
  return ${rc}
}

run_eval vanilla_24ep configs/rtdetrv2/20pct/eval/eval_1280_vanilla_fullval.yml \
  output/20pct/rtdetr_r50_1280_vanilla/last_24ep.pth output/20pct/eval1280_vanilla_24ep || exit 1
run_eval vanilla_36ep configs/rtdetrv2/20pct/eval/eval_1280_vanilla_fullval.yml \
  output/20pct/rtdetr_r50_1280_vanilla/last.pth output/20pct/eval1280_vanilla_36ep || exit 1
run_eval mita_24ep configs/rtdetrv2/20pct/eval/eval_1280_mita_fullval.yml \
  output/20pct/rtdetr_r50_1280_mita/last_24ep.pth output/20pct/eval1280_mita_24ep || exit 1
run_eval mita_36ep configs/rtdetrv2/20pct/eval/eval_1280_mita_fullval.yml \
  output/20pct/rtdetr_r50_1280_mita/last.pth output/20pct/eval1280_mita_36ep || exit 1

echo "[$(date '+%F %T')] EVAL1280 ALL DONE"
