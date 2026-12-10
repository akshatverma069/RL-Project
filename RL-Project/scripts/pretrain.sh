#!/bin/bash
# Multi-task offline pretraining on 9 Robosuite tasks.
# Run in the tdmpc2 conda environment.
#
# Usage:
#   bash scripts/pretrain.sh [extra Key=Value overrides...]

set -euo pipefail

cd "$(dirname "$0")/.."

echo "======================================================="
echo "  Phase 2: Multi-Task Offline Pretraining (Robosuite)"
echo "======================================================="

if [ ! -f "data/robosuite_pt/task_info.json" ]; then
    echo "ERROR: Converted dataset not found at data/robosuite_pt/"
    echo "Run these steps first:"
    echo "  1. bash scripts/collect_robosuite_data.sh"
    echo "  2. python scripts/convert_h5_to_pt.py --input data/robosuite --output data/robosuite_pt --tasks Lift Stack PickPlace NutAssembly Door Wipe TwoArmLift TwoArmPegInHole TwoArmHandover"
    exit 1
fi

python src/pretrain_runner.py "$@"

echo ""
echo "Pretraining complete!"
echo "Checkpoint: checkpoints/pretrain-robosuite9/final.pt"
echo "Next step: bash scripts/finetune.sh"
