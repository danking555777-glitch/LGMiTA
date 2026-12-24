#!/usr/bin/env bash
# Wait for seed2 V-C3 to finish, then run the other three seed2 models.
set -u
cd "$(dirname "$0")/.."

PY="E:/Anaconda/anaconda/envs/mita/python.exe"
LOG_DIR="output/20pct/logs"
VLOG="${LOG_DIR}/seed2d_V-C3.log"
mkdir -p "$LOG_DIR"

echo "[$(date '+%F %T')] WAIT for seed2 V-C3"
for _ in $(seq 1 1440); do
  if [ -f "${VLOG}" ] && grep -q "Training time" "${VLOG}"; then
    echo "[$(date '+%F %T')] seed2 V-C3 finished"
    break
  fi
  sleep 60
done
if ! grep -q "Training time" "${VLOG}"; then
  echo "[$(date '+%F %T')] ERROR: seed2 V-C3 did not finish"
  exit 1
fi

run_one() {
  local name="$1" cfg="$2"
  local out="output/20pct/seeds/seed2/${name}"
  if [ -e "${out}" ]; then
    echo "[$(date '+%F %T')] ERROR: ${out} already exists"
    exit 1
  fi
  mkdir -p "${out}"
  echo "[$(date '+%F %T')] START seed2 ${name}"
  "${PY}" -u tools/train.py -c "${cfg}" \
    --seed 2 --use-amp --output-dir "${out}" \
    -u epoches=36 train_dataloader.num_workers=0 val_dataloader.num_workers=0 \
    > "${LOG_DIR}/seed2d_${name}.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] END seed2 ${name} rc=${rc}"
  return ${rc}
}

run_one M-C3  configs/rtdetrv2/20pct/rtdetr_r50_640_mita_8e.yml          || exit 1
run_one V-LG2 configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml || exit 1
run_one V-C2  configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml  || exit 1

echo "[$(date '+%F %T')] SEED2 REST ALL DONE"
