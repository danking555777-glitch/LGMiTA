#!/usr/bin/env bash
# After the current 1280 continuation queue finishes, resume every main model
# from last.pth and train 12 more epochs (total 36).  B01/B11 naive are excluded.
# num_workers=0 avoids the Windows shared-file-mapping error 1455.
set -u
cd "$(dirname "$0")/.."

PY="E:/Anaconda/anaconda/envs/mita/python.exe"
LOG_DIR="output/20pct/logs"
PREV_LOG="${LOG_DIR}/continue_remaining_queue.log"
mkdir -p "$LOG_DIR"

echo "[$(date '+%F %T')] WAIT for current 1280 queue"
# Wait up to 48 hours for the current queue to finish.
for _ in $(seq 1 2880); do
  if [ -f "${PREV_LOG}" ] && grep -q "CONTINUE REMAINING ALL DONE" "${PREV_LOG}"; then
    echo "[$(date '+%F %T')] current queue finished"
    break
  fi
  sleep 60
done
if ! grep -q "CONTINUE REMAINING ALL DONE" "${PREV_LOG}"; then
  echo "[$(date '+%F %T')] ERROR: current queue did not finish in time"
  exit 1
fi

run_one() {
  local name="$1"
  local cfg="$2"
  local ckpt="$3"
  if [ ! -f "${ckpt}" ]; then
    echo "[$(date '+%F %T')] ERROR: missing checkpoint ${ckpt}"
    exit 1
  fi
  echo "[$(date '+%F %T')] START ${name} (resume ${ckpt}, 36ep total)"
  "${PY}" -u tools/train.py -c "${cfg}" --resume "${ckpt}" \
    -u epoches=36 train_dataloader.num_workers=0 val_dataloader.num_workers=0 \
    --seed 0 --use-amp > "${LOG_DIR}/continue36_${name}.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] END ${name} rc=${rc}"
  return ${rc}
}

# 640 main results.
run_one V-C3   configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml            output/20pct/runs/V-C3/last.pth   || exit 1
run_one M-C3   configs/rtdetrv2/20pct/rtdetr_r50_640_mita_8e.yml               output/20pct/runs/M-C3/last.pth   || exit 1
run_one V-LG2  configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml     output/20pct/runs/V-LG2/last.pth  || exit 1
run_one M-LG2  configs/rtdetrv2/20pct/rtdetr_r50_640_mita_lgmita_8e.yml        output/20pct/runs/M-LG2/last.pth  || exit 1
run_one V-CS2  configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_csmita_8e.yml     output/20pct/runs/V-CS2/last.pth  || exit 1
run_one M-CS2  configs/rtdetrv2/20pct/rtdetr_r50_640_mita_csmita_8e.yml        output/20pct/runs/M-CS2/last.pth  || exit 1
run_one V-C2   configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml       output/20pct/runs/V-C2/last.pth   || exit 1
run_one M-C2   configs/rtdetrv2/20pct/rtdetr_r50_640_mita_cnn2_8e.yml          output/20pct/runs/M-C2/last.pth   || exit 1
run_one M-LG3  configs/rtdetrv2/20pct/rtdetr_r50_640_mita_lgmita_local3_8e.yml output/20pct/runs/M-LG3/last.pth  || exit 1

# 1280 last.
run_one 1280-V configs/rtdetrv2/20pct/rtdetr_r50_1280_vanilla_8e.yml           output/20pct/rtdetr_r50_1280_vanilla/last.pth || exit 1
run_one 1280-M configs/rtdetrv2/20pct/rtdetr_r50_1280_mita_8e.yml              output/20pct/rtdetr_r50_1280_mita/last.pth    || exit 1

echo "[$(date '+%F %T')] CONTINUE 36E ALL DONE"
