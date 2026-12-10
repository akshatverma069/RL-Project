#!/bin/bash
# Transfer fine-tuning on Meta-World Door Lock (mw-door-lock).
# Run in the tdmpc2 conda environment (with Meta-World installed).
#
# Usage:
#   bash scripts/finetune.sh [extra Key=Value overrides...]

set -euo pipefail

cd "$(dirname "$0")/.."

echo "======================================================="
echo "  Phase 3: Transfer Fine-Tuning on Door Lock"
echo "======================================================="

CKPT="checkpoints/pretrain-robosuite9/final.pt"
if [ ! -f "$CKPT" ]; then
    echo "ERROR: Pretrained checkpoint not found at $CKPT"
    echo "Run pretraining first: bash scripts/pretrain.sh"
    exit 1
fi

python src/finetune_runner.py "$@"

echo ""
echo "Fine-tuning complete!"
echo "Checkpoint: checkpoints/finetune-door-lock/final.pt"
