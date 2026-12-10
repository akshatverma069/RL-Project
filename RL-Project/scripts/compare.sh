#!/bin/bash
# Evaluate both models on mw-door-lock and generate comparison plots.
#
# Usage:
#   bash scripts/compare.sh [episodes]

set -euo pipefail

cd "$(dirname "$0")/.."

EPISODES=${1:-50}

echo "======================================================="
echo "  Phase 5: Comparison & Evaluation"
echo "======================================================="

FT_CKPT="checkpoints/finetune-door-lock/final.pt"
SC_CKPT="checkpoints/scratch-door-lock/final.pt"

if [ ! -f "$FT_CKPT" ]; then
    echo "ERROR: Fine-tuned checkpoint not found at $FT_CKPT"
    exit 1
fi

if [ ! -f "$SC_CKPT" ]; then
    echo "ERROR: From-scratch checkpoint not found at $SC_CKPT"
    exit 1
fi

python src/evaluation.py \
    --finetune "$FT_CKPT" \
    --scratch "$SC_CKPT" \
    --episodes "$EPISODES" \
    --output results/comparison.json

python scripts/plot_results.py \
    --comparison results/comparison.json \
    --output results/plots

echo ""
echo "Comparison complete!"
echo "Results: results/comparison.json"
echo "Plots:   results/plots/"
