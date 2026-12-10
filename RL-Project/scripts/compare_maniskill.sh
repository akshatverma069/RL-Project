#!/bin/bash
# Evaluate Pretrained+FT vs From-Scratch on a ManiSkill2 task and generate
# new isolated graphs under results/<task>/plots/ (preserving earlier results).
#
# Usage:
#   bash scripts/compare_maniskill.sh [task] [episodes] [seed]

set -euo pipefail

cd "$(dirname "$0")/.."

TASK=${1:-stack-cube}
EPISODES=${2:-50}
SEED=${3:-1}

FT_CKPT="checkpoints/finetune-${TASK}/final.pt"
SC_CKPT="checkpoints/scratch-${TASK}/final.pt"
OUT_DIR="results/${TASK}"

if [ ! -f "$FT_CKPT" ]; then
    echo "ERROR: Fine-tuned checkpoint not found at $FT_CKPT"
    exit 1
fi

if [ ! -f "$SC_CKPT" ]; then
    echo "ERROR: From-scratch checkpoint not found at $SC_CKPT"
    exit 1
fi

echo "======================================================="
echo "  Evaluation & Graphs for ManiSkill2: $TASK"
echo "  Results: ${OUT_DIR}/comparison.json"
echo "  Plots:   ${OUT_DIR}/plots/"
echo "======================================================="

mkdir -p "${OUT_DIR}/plots"

python src/evaluation.py \
    --task "$TASK" \
    --finetune "$FT_CKPT" \
    --scratch "$SC_CKPT" \
    --episodes "$EPISODES" \
    --output "${OUT_DIR}/comparison.json"

python scripts/plot_results.py \
    --finetune-log "logs/finetune-${TASK}/${SEED}/default/eval_metrics.csv" \
    --scratch-log "logs/scratch-${TASK}/${SEED}/default/eval_metrics.csv" \
    --comparison "${OUT_DIR}/comparison.json" \
    --output "${OUT_DIR}/plots" \
    --title-prefix "$TASK"

echo ""
echo "Done! New graphs saved to ${OUT_DIR}/plots/"
