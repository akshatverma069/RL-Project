#!/bin/bash
# Train TD-MPC2 from scratch on a ManiSkill2 task (baseline)
# without touching any earlier Door Lock checkpoints, logs, or results.
#
# Usage:
#   bash scripts/train_scratch_maniskill.sh [task] [extra Key=Value overrides...]

set -euo pipefail

cd "$(dirname "$0")/.."

TASK=${1:-stack-cube}
if [ "$#" -ge 1 ]; then
    shift
fi

echo "======================================================="
echo "  From-Scratch Baseline on ManiSkill2: $TASK"
echo "  Output checkpoint: checkpoints/scratch-${TASK}/final.pt"
echo "  Output logs:       logs/scratch-${TASK}/"
echo "======================================================="

python src/scratch_runner.py \
    task="$TASK" \
    task_title="$TASK" \
    exp_name="scratch-${TASK}" \
    "$@"

echo ""
echo "ManiSkill2 from-scratch training complete!"
echo "Checkpoint: checkpoints/scratch-${TASK}/final.pt"
