#!/bin/bash
# Train TD-MPC2 from scratch on an unseen Robosuite v1.5 task (default: PickPlaceCan)
# without touching earlier Door Lock or ManiSkill2 outputs.
# Run in the tdmpc2-robosuite conda environment.
#
# Usage:
#   bash scripts/train_scratch_robosuite.sh [task] [extra Key=Value overrides...]

set -euo pipefail

cd "$(dirname "$0")/.."

TASK=${1:-PickPlaceCan}
if [ "$#" -ge 1 ]; then
    shift
fi

echo "======================================================="
echo "  From-Scratch Baseline on Robosuite v1.5: $TASK"
echo "  Output checkpoint: checkpoints/scratch-${TASK}/final.pt"
echo "  Output logs:       logs/scratch-${TASK}/"
echo "======================================================="

python src/scratch_runner.py \
    task="$TASK" \
    task_title="$TASK" \
    exp_name="scratch-${TASK}" \
    "$@"

echo ""
echo "Robosuite from-scratch training complete!"
echo "Checkpoint: checkpoints/scratch-${TASK}/final.pt"
