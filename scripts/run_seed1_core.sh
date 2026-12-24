#!/usr/bin/env bash
# After the 36ep queue finishes, train seed 1 from scratch for the four
# decisive 640 models.  seed 0 already exists, so this gives 2 seeds total.
set -u
cd "$(dirname "$0")/.."

PY="E:/Anaconda/anaconda/envs/mita/python.exe"
LOG_DIR="output/20pct/logs"
PREV_LOG="${LOG_DIR}/continue36b_queue.log"
mkdir -p "$LOG_DIR"

echo "[$(date '+%F %T')] WAIT for 36ep queue"
for _ in $(seq 1 2880); do
  if [ -f "${PREV_LOG}" ] && grep -q "CONTINUE REMAINING 36E ALL DONE" "${PREV_LOG}"; then
    echo "[$(date '+%F %T')] 36ep queue finished"
    break
  fi
  sleep 60
done
if ! grep -q "CONTINUE REMAINING 36E ALL DONE" "${PREV_LOG}"; then
  echo "[$(date '+%F %T')] ERROR: 36ep queue did not finish in time"
  exit 1
fi

run_one() {
  local name="$1"
  local cfg="$2"
  local out="output/20pct/seeds/seed1/${name}"
  if [ -e "${out}" ]; then
    echo "[$(date '+%F %T')] ERROR: ${out} already exists"
    exit 1
  fi
  mkdir -p "${out}"
  echo "[$(date '+%F %T')] START seed1 ${name}"
  "${PY}" -u tools/train.py -c "${cfg}" \
    --seed 1 --use-amp --output-dir "${out}" \
    -u epoches=36 train_dataloader.num_workers=0 val_dataloader.num_workers=0 \
    > "${LOG_DIR}/seed1_${name}.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] END seed1 ${name} rc=${rc}"
  return ${rc}
}

run_one V-C3  configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml       || exit 1
run_one M-C3  configs/rtdetrv2/20pct/rtdetr_r50_640_mita_8e.yml          || exit 1
run_one V-LG2 configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml || exit 1
run_one V-C2  configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml  || exit 1

echo "[$(date '+%F %T')] SEED1 CORE ALL DONE"
