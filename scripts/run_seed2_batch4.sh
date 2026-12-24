#!/usr/bin/env bash
# seed 2 retry with batch 4 + accumulate 2 (effective batch 8).
# Host RAM / GPU memory is tight, so avoid the batch-8 peak.
set -u
cd "$(dirname "$0")/.."

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64

PY="E:/Anaconda/anaconda/envs/mita/python.exe"
LOG_DIR="output/20pct/logs"
mkdir -p "$LOG_DIR"

run_one() {
  local name="$1"
  local cfg="$2"
  local out="output/20pct/seeds/seed2/${name}"
  if [ -e "${out}" ]; then
    echo "[$(date '+%F %T')] ERROR: ${out} already exists"
    exit 1
  fi
  mkdir -p "${out}"
  echo "[$(date '+%F %T')] START seed2 ${name} (batch4 x accumulate2)"
  "${PY}" -u tools/train.py -c "${cfg}" \
    --seed 2 --use-amp --output-dir "${out}" \
    -u epoches=36 accumulate=2 \
       train_dataloader.total_batch_size=4 val_dataloader.total_batch_size=4 \
       train_dataloader.num_workers=0 val_dataloader.num_workers=0 \
    > "${LOG_DIR}/seed2c_${name}.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] END seed2 ${name} rc=${rc}"
  return ${rc}
}

run_one V-C3  configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml       || exit 1
run_one M-C3  configs/rtdetrv2/20pct/rtdetr_r50_640_mita_8e.yml          || exit 1
run_one V-LG2 configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml || exit 1
run_one V-C2  configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml  || exit 1

echo "[$(date '+%F %T')] SEED2 CORE ALL DONE"
