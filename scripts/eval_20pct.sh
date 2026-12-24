#!/usr/bin/env bash
# Full-val2017 evaluation of the trained 20%-COCO checkpoints.
# Evaluates both best.pth (selected on the 1k subset for 1280 runs) and
# last.pth so the comparison does not hinge on noisy subset selection.
set -u
cd "$(dirname "$0")/.."

PY="E:/Anaconda/anaconda/envs/mita/python.exe"
LOG_DIR="output/20pct/logs"
mkdir -p "$LOG_DIR"

eval_one() {
  local name="$1" cfg="$2" ckpt="$3"
  echo "[$(date '+%F %T')] EVAL START ${name} (${ckpt})"
  "$PY" -u tools/train.py -c "$cfg" --test-only -r "$ckpt" \
    --output-dir "output/20pct/eval_${name}" > "${LOG_DIR}/eval_${name}.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] EVAL END ${name} rc=${rc}"
  return ${rc}
}

for tag in 640_vanilla 640_mita 1280_vanilla 1280_mita; do
  cfg="configs/rtdetrv2/20pct/eval/eval_${tag}_fullval.yml"
  case "${tag}" in
    640_vanilla)  run_id="V-C3"; ckpt_dir="output/20pct/runs/V-C3" ;;
    640_mita)     run_id="M-C3"; ckpt_dir="output/20pct/runs/M-C3" ;;
    1280_vanilla) run_id="1280_vanilla"; ckpt_dir="output/20pct/rtdetr_r50_1280_vanilla" ;;
    1280_mita)    run_id="1280_mita"; ckpt_dir="output/20pct/rtdetr_r50_1280_mita" ;;
  esac
  for which in best last; do
    ckpt="${ckpt_dir}/${which}.pth"
    if [ -f "${ckpt}" ]; then
      eval_one "${run_id}_${which}" "${cfg}" "${ckpt}"
    else
      echo "skip missing ${ckpt}"
    fi
  done
done

echo "[$(date '+%F %T')] EVAL ALL DONE"
