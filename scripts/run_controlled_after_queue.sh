#!/usr/bin/env bash
# Wait for the 20%-COCO AIFI queue (640/1280) to finish, then start the
# controlled DETR vs RT-DETR queue on the freed GPU.
set -u
cd "$(dirname "$0")/.."

while ps -ef | grep -F "run_20pct_experiments.sh" | grep -v grep > /dev/null; do
  sleep 300
done

echo "[$(date '+%F %T')] previous queue finished, starting controlled experiments"
bash scripts/run_controlled_experiments.sh
