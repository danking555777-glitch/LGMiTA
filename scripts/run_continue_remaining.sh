#!/usr/bin/env bash
# Resume the remaining runs after the V-CS2 shared-memory crash.
# Completed 24ep runs (V-C3, M-C3, V-LG2, M-LG2) are skipped.
# num_workers=0 avoids the Windows torch shared-file-mapping error 1455.
set -u
cd "$(dirname "$0")/.."

PY="E:/Anaconda/anaconda/envs/mita/python.exe"
LOG_DIR="output/20pct/logs"
mkdir -p "$LOG_DIR"

run_one() {
  local name="$1"
  local cfg="$2"
  local ckpt="$3"
  if [ ! -f "${ckpt}" ]; then
    echo "[$(date '+%F %T')] ERROR: missing checkpoint ${ckpt}"
    exit 1
  fi
  echo "[$(date '+%F %T')] START ${name} (resume ${ckpt}, 24ep total)"
  "${PY}" -u tools/train.py -c "${cfg}" --resume "${ckpt}" \
    -u epoches=24 train_dataloader.num_workers=0 val_dataloader.num_workers=0 \
    --seed 0 --use-amp > "${LOG_DIR}/continue2_${name}.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] END ${name} rc=${rc}"
  return ${rc}
}

run_one V-CS2  configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_csmita_8e.yml     output/20pct/runs/V-CS2/last.pth  || exit 1
run_one M-CS2  configs/rtdetrv2/20pct/rtdetr_r50_640_mita_csmita_8e.yml        output/20pct/runs/M-CS2/last.pth  || exit 1
run_one V-C2   configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml       output/20pct/runs/V-C2/last.pth   || exit 1
run_one M-C2   configs/rtdetrv2/20pct/rtdetr_r50_640_mita_cnn2_8e.yml          output/20pct/runs/M-C2/last.pth   || exit 1
run_one M-LG3  configs/rtdetrv2/20pct/rtdetr_r50_640_mita_lgmita_local3_8e.yml output/20pct/runs/M-LG3/last.pth  || exit 1
run_one 1280-V configs/rtdetrv2/20pct/rtdetr_r50_1280_vanilla_8e.yml           output/20pct/rtdetr_r50_1280_vanilla/last.pth || exit 1
run_one 1280-M configs/rtdetrv2/20pct/rtdetr_r50_1280_mita_8e.yml              output/20pct/rtdetr_r50_1280_mita/last.pth    || exit 1

echo "[$(date '+%F %T')] CONTINUE REMAINING ALL DONE"
