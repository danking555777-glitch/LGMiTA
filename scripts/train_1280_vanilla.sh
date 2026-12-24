#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
python tools/train.py -c configs/rtdetrv2/rtdetr_r50_1280_vanilla.yml --seed 0 --use-amp
