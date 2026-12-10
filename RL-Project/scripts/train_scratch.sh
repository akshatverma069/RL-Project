#!/bin/bash
# From-scratch baseline training on Meta-World Door Lock (mw-door-lock).
# Run in the tdmpc2 conda environment (with Meta-World installed).
#
# Usage:
#   bash scripts/train_scratch.sh [extra Key=Value overrides...]

set -euo pipefail

cd "$(dirname "$0")/.."

echo "======================================================="
echo "  Phase 4: From-Scratch Baseline on Door Lock"
echo "======================================================="

python src/scratch_runner.py "$@"

echo ""
echo "Baseline training complete!"
echo "Checkpoint: checkpoints/scratch-door-lock/final.pt"
