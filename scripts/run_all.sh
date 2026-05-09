#!/bin/bash
set -e
cd "$(dirname "$0")/.."

mkdir -p results/checkpoints results/tables results/figures results/logs

if [ ! -f "results/checkpoints/teacher_wrn40_2.pt" ]; then
    echo "[1/4] Training teacher WRN-40-2..."
    python experiments/run.py teacher --config configs/experiment/teacher_wrn40_2.yaml
fi

if [ ! -f "results/checkpoints/teacher_resnet50.pt" ]; then
    echo "[2/4] Training teacher ResNet-50..."
    python experiments/run.py teacher --config configs/experiment/teacher_resnet50.yaml
fi

echo "[3/4] Running all experiments..."
python experiments/run_all_experiments.py --exp all

echo "[4/4] Generating report figures..."
python report/finalize_report.py
