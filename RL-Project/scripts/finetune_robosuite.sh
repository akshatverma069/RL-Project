#!/bin/bash
# Fine-tune the existing Robosuite-pretrained checkpoint on an unseen Robosuite v1.5 task
# (default: PickPlaceCan) without touching earlier Door Lock or ManiSkill2 outputs.
# Run in the tdmpc2-robosuite conda environment.
#
# Usage:
#   bash scripts/finetune_robosuite.sh [task] [extra Key=Value overrides...]

set -euo pipefail

cd "$(dirname "$0")/.."

TASK=${1:-PickPlaceCan}
if [ "$#" -ge 1 ]; then
    shift
fi

CKPT="checkpoints/pretrain-robosuite9/final.pt"
if [ ! -f "$CKPT" ]; then
    echo "ERROR: Pretrained checkpoint not found at $CKPT"
    exit 1
fi

echo "======================================================="
echo "  Transfer Fine-Tuning on Robosuite v1.5: $TASK"
echo "  Pretrained checkpoint: $CKPT"
echo "  Output checkpoint:     checkpoints/finetune-${TASK}/final.pt"
echo "  Output logs:           logs/finetune-${TASK}/"
echo "======================================================="

python src/finetune_runner.py \
    task="$TASK" \
    task_title="$TASK" \
    exp_name="finetune-${TASK}" \
    pretrained_checkpoint="$CKPT" \
    freeze_encoder_steps=0 \
    finetune_lr_scale=1.0 \
    "$@"

echo ""
echo "Robosuite fine-tuning complete!"
echo "Checkpoint: checkpoints/finetune-${TASK}/final.pt"
