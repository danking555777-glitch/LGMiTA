#!/usr/bin/env bash
# After the CS-MiTA 8-epoch queue finishes, resume every main run from last.pth
# and train 16 more epochs (total 24).  B01-naive / B11-naive are excluded.
set -u
cd "$(dirname "$0")/.."

PY="E:/Anaconda/anaconda/envs/mita/python.exe"
LOG_DIR="output/20pct/logs"
CS_LOG="${LOG_DIR}/csmita_queue.log"
mkdir -p "$LOG_DIR"

echo "[$(date '+%F %T')] WAIT for CS-MiTA queue"
# Wait up to 12 hours for the CS-MiTA queue to finish.
for _ in $(seq 1 720); do
  if [ -f "${CS_LOG}" ] && grep -q "CSMITA ALL DONE" "${CS_LOG}"; then
    echo "[$(date '+%F %T')] CS-MiTA queue finished"
    break
  fi
  sleep 60
done
if ! grep -q "CSMITA ALL DONE" "${CS_LOG}"; then
  echo "[$(date '+%F %T')] ERROR: CS-MiTA queue did not finish in time"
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
  echo "[$(date '+%F %T')] START ${name} (resume ${ckpt}, 24ep total)"
  "${PY}" -u tools/train.py -c "${cfg}" --resume "${ckpt}" \
    -u epoches=24 --seed 0 --use-amp > "${LOG_DIR}/continue_${name}.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] END ${name} rc=${rc}"
  return ${rc}
}

# 640 main results first (skip B01/B11 naive fusion).
run_one V-C3   configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml            output/20pct/runs/V-C3/last.pth   || exit 1
run_one M-C3   configs/rtdetrv2/20pct/rtdetr_r50_640_mita_8e.yml               output/20pct/runs/M-C3/last.pth   || exit 1
run_one V-LG2  configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml     output/20pct/runs/V-LG2/last.pth  || exit 1
run_one M-LG2  configs/rtdetrv2/20pct/rtdetr_r50_640_mita_lgmita_8e.yml        output/20pct/runs/M-LG2/last.pth  || exit 1
run_one V-CS2  configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_csmita_8e.yml     output/20pct/runs/V-CS2/last.pth  || exit 1
run_one M-CS2  configs/rtdetrv2/20pct/rtdetr_r50_640_mita_csmita_8e.yml        output/20pct/runs/M-CS2/last.pth  || exit 1
run_one V-C2   configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml       output/20pct/runs/V-C2/last.pth   || exit 1
run_one M-C2   configs/rtdetrv2/20pct/rtdetr_r50_640_mita_cnn2_8e.yml          output/20pct/runs/M-C2/last.pth   || exit 1
run_one M-LG3  configs/rtdetrv2/20pct/rtdetr_r50_640_mita_lgmita_local3_8e.yml output/20pct/runs/M-LG3/last.pth  || exit 1

# 1280 pilots last (16 more epochs; expensive).
run_one 1280-V configs/rtdetrv2/20pct/rtdetr_r50_1280_vanilla_8e.yml           output/20pct/rtdetr_r50_1280_vanilla/last.pth || exit 1
run_one 1280-M configs/rtdetrv2/20pct/rtdetr_r50_1280_mita_8e.yml              output/20pct/rtdetr_r50_1280_mita/last.pth    || exit 1

echo "[$(date '+%F %T')] CONTINUE ALL DONE"
