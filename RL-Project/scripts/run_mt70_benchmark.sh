#!/bin/bash
# Reproduce TD-MPC2's held-out transfer benchmark:
# Official MT70 pretrained checkpoint -> 5 held-out Meta-World ML45 tasks
# (mw-door-lock, mw-door-unlock, mw-bin-picking, mw-box-close, mw-hand-insert)
# vs From-Scratch TD-MPC2 of identical model_size (default: 5M, 100k steps/task).
#
# Isolated outputs under checkpoints/mt70-*, logs/mt70-*, results/mt70/.
# Run in the `tdmpc2` conda environment (NOT tdmpc2-robosuite).
#
# Usage:
#   bash scripts/run_mt70_benchmark.sh [model_size: 5|19] [steps] [eval_freq]

set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_SIZE=${1:-5}
STEPS=${2:-100000}
EVAL_FREQ=${3:-5000}
SEED=1

CKPT="checkpoints/official/mt70-${MODEL_SIZE}M.pt"
mkdir -p checkpoints/official results/mt70

if [ ! -f "$CKPT" ]; then
    echo "Downloading official MT70 (${MODEL_SIZE}M) checkpoint from Hugging Face..."
    URL="https://huggingface.co/nicklashansen/tdmpc2/resolve/main/multitask/mt70-${MODEL_SIZE}M.pt"
    if command -v wget >/dev/null 2>&1; then
        wget -O "$CKPT" "$URL"
    else
        curl -L -o "$CKPT" "$URL"
    fi
fi

# Model architecture dimensions matching TD-MPC2 MODEL_SIZE
if [ "$MODEL_SIZE" = "19" ]; then
    ENC_DIM=1024; MLP_DIM=1024; LATENT_DIM=768; NUM_ENC_LAYERS=3
else
    ENC_DIM=256; MLP_DIM=512; LATENT_DIM=512; NUM_ENC_LAYERS=2
fi

HELD_OUT_TASKS=(
    "mw-door-lock"
    "mw-door-unlock"
    "mw-bin-picking"
    "mw-box-close"
    "mw-hand-insert"
)

for TASK in "${HELD_OUT_TASKS[@]}"; do
    echo ""
    echo "======================================================="
    echo "  Task: $TASK (MT70-${MODEL_SIZE}M FT vs From-Scratch, ${STEPS} steps)"
    echo "======================================================="

    python src/finetune_runner.py \
        task="$TASK" \
        task_title="$TASK" \
        exp_name="mt70-ft-${TASK}" \
        pretrained_checkpoint="$CKPT" \
        freeze_encoder_steps=0 \
        finetune_lr_scale=1.0 \
        steps="$STEPS" \
        eval_freq="$EVAL_FREQ" \
        compile=true \
        model_size="$MODEL_SIZE" \
        enc_dim="$ENC_DIM" \
        mlp_dim="$MLP_DIM" \
        latent_dim="$LATENT_DIM" \
        num_enc_layers="$NUM_ENC_LAYERS" \
        seed="$SEED"

    python src/scratch_runner.py \
        task="$TASK" \
        task_title="$TASK" \
        exp_name="mt70-scratch-${TASK}" \
        steps="$STEPS" \
        eval_freq="$EVAL_FREQ" \
        compile=true \
        model_size="$MODEL_SIZE" \
        enc_dim="$ENC_DIM" \
        mlp_dim="$MLP_DIM" \
        latent_dim="$LATENT_DIM" \
        num_enc_layers="$NUM_ENC_LAYERS" \
        seed="$SEED"

    OUT_DIR="results/mt70/${TASK}"
    mkdir -p "${OUT_DIR}/plots"

    python src/evaluation.py \
        --task "$TASK" \
        --model-size "$MODEL_SIZE" \
        --finetune "checkpoints/mt70-ft-${TASK}/final.pt" \
        --scratch "checkpoints/mt70-scratch-${TASK}/final.pt" \
        --episodes 50 \
        --output "${OUT_DIR}/comparison.json"

    python scripts/plot_results.py \
        --finetune-log "logs/mt70-ft-${TASK}/${SEED}/default/eval_metrics.csv" \
        --scratch-log "logs/mt70-scratch-${TASK}/${SEED}/default/eval_metrics.csv" \
        --comparison "${OUT_DIR}/comparison.json" \
        --output "${OUT_DIR}/plots" \
        --title-prefix "MT70-${MODEL_SIZE}M ${TASK}"
done

python scripts/summarize_mt70.py --results-dir results/mt70 --logs-dir logs --seed "$SEED"

echo ""
echo "All 5 held-out Meta-World tasks completed!"
echo "Aggregate summary: results/mt70/summary.json"
echo "Aggregate plot:    results/mt70/mt70_5task_summary.png"
