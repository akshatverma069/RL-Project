#!/bin/bash
# Fine-tune the existing Robosuite-pretrained checkpoint on a ManiSkill2 task
# without touching any earlier Door Lock checkpoints, logs, or results.
#
# Default task: stack-cube (ManiSkill2 StackCube-v0, closest to Robosuite Stack)
# Supported tasks: stack-cube, pick-cube, lift-cube, pick-ycb, turn-faucet
#
# Usage:
#   bash scripts/finetune_maniskill.sh [task] [extra Key=Value overrides...]

set -euo pipefail

cd "$(dirname "$0")/.."

TASK=${1:-stack-cube}
if [ "$#" -ge 1 ]; then
    shift
fi

CKPT="checkpoints/pretrain-robosuite9/final.pt"
if [ ! -f "$CKPT" ]; then
    echo "ERROR: Pretrained checkpoint not found at $CKPT"
    exit 1
fi

echo "======================================================="
echo "  Transfer Fine-Tuning on ManiSkill2: $TASK"
echo "  Pretrained checkpoint: $CKPT"
echo "  Output checkpoint:     checkpoints/finetune-${TASK}/final.pt"
echo "  Output logs:           logs/finetune-${TASK}/"
echo "======================================================="

python src/finetune_runner.py \
    task="$TASK" \
    task_title="$TASK" \
    exp_name="finetune-${TASK}" \
    pretrained_checkpoint="$CKPT" \
    "$@"

echo ""
echo "ManiSkill2 fine-tuning complete!"
echo "Checkpoint: checkpoints/finetune-${TASK}/final.pt"
