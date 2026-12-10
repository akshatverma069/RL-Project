# TD-MPC2 Reproduction: Multi-Task Robosuite Pretraining -> Door Lock Transfer

## Project Overview

This repository reproduces the **TD-MPC2** architecture to test whether **multi-task offline pretraining** across nine robotic manipulation tasks (Robosuite v1.5) improves sample efficiency, learning speed, and final performance when transferred to an unseen **Door Lock** task (`mw-door-lock` in Meta-World) via online RL fine-tuning, compared against a TD-MPC2 agent trained from scratch.

### Pipeline

1. **Data Collection (Robosuite v1.5)**: Collect offline trajectories across 9 manipulation tasks (`Lift`, `Stack`, `PickPlace`, `NutAssembly`, `Door`, `Wipe`, `TwoArmLift`, `TwoArmPegInHole`, `TwoArmHandover`) using `tdmpc2-upstream/tdmpc2/collect_robosuite.py`.
2. **Dataset Conversion**: Convert HDF5 episodes into `(T+1)` shifted TensorDict `.pt` files aligned with `Buffer._prepare_batch` (`scripts/convert_h5_to_pt.py`).
3. **Multi-Task Offline Pretraining**: Train a shared latent world model (`WorldModel` with `task_dim=96`, SimNorm latent space, discrete reward/value regression, Q-ensemble, policy prior) across all 9 tasks (`src/pretrain_runner.py`).
4. **Online Transfer Fine-Tuning**: Adapt the pretrained world model weights for `mw-door-lock` (`src/transfer_utils.py`) — aligning `[z, task_emb, a] -> [z, a]` and `[mean, log_std]` — with optional encoder freezing/gradual unfreezing and differentiated learning rates (`src/finetune_runner.py`).
5. **From-Scratch Baseline**: Train a single-task `model_size=5` TD-MPC2 agent from scratch on `mw-door-lock` (`src/scratch_runner.py`).
6. **Evaluation & Comparison**: Run statistical evaluation (`src/evaluation.py`) and plot learning curves, sample efficiency, and final bar charts (`scripts/plot_results.py`).

---

## Directory Structure

```
RL-Project/
├── tdmpc2-upstream/              # Upstream TD-MPC2 codebase + Robosuite v1.5 collector
├── configs/
│   ├── pretrain_robosuite9.yaml  # Reference pretraining config
│   ├── finetune_door_lock.yaml   # Reference fine-tuning config
│   └── scratch_door_lock.yaml    # Reference from-scratch config
├── scripts/
│   ├── collect_robosuite_data.sh # Step 1: Collect 9-task Robosuite HDF5 datasets
│   ├── convert_h5_to_pt.py       # Step 2: Convert HDF5 -> TensorDict .pt
│   ├── pretrain.sh               # Step 3: Multi-task offline pretraining
│   ├── finetune.sh               # Step 4: Online fine-tuning on mw-door-lock
│   ├── train_scratch.sh          # Step 5: Online from-scratch baseline on mw-door-lock
│   ├── compare.sh                # Step 6: Evaluate + plot comparison
│   └── plot_results.py           # Generate learning curves, sample efficiency, bar charts
├── src/
│   ├── __init__.py
│   ├── robosuite_multitask.py    # Multi-task Robosuite v1.5 wrapper (for robosuite-env eval)
│   ├── robosuite_buffer.py       # Offline replay buffer for converted Robosuite .pt files
│   ├── transfer_utils.py         # Weight alignment, differentiated LR, gradual unfreezing
│   ├── csv_logger.py             # Logger extension saving step, reward, and success to CSV
│   ├── pretrain_runner.py        # Multi-task offline pretraining entry point
│   ├── finetune_runner.py        # Transfer fine-tuning entry point
│   ├── scratch_runner.py         # From-scratch baseline entry point
│   └── evaluation.py             # Side-by-side evaluation + Welch t-test comparison
└── README.md
```

---

## Server Setup & Execution Guide

> **Note**: Robosuite v1.5 (`mujoco==3.9.0`) and TD-MPC2 (`mujoco==3.1.2`) require **separate** conda/pip environments due to MuJoCo version conflicts (see `tdmpc2-upstream/requirements-robosuite.txt` and `tdmpc2-upstream/requirements-tdmpc2.txt`).

### 0. Create Environments on Your Training Server

```bash
# Environment 1: Robosuite v1.5 data collection
conda create -n robosuite-collect python=3.11 -y
conda activate robosuite-collect
pip install -r tdmpc2-upstream/requirements-robosuite.txt

# Environment 2: TD-MPC2 training & Meta-World evaluation
conda create -n tdmpc2 python=3.11 -y
conda activate tdmpc2
pip install -r tdmpc2-upstream/requirements-tdmpc2.txt
pip install matplotlib scipy
# Meta-World (see tdmpc2-upstream/docker/environment.yaml for gym==0.21.0 notes if needed)
pip install "cython<3" wheel==0.38.0 setuptools==65.5.0
pip install gym==0.21.0 mujoco-py==2.1.2.14 || true
pip install git+https://github.com/Farama-Foundation/Metaworld.git@04be337a12305e393c0caf0cbf5ec7755c7c8feb
```

### 1. Collect Robosuite v1.5 Data (9 Tasks)

```bash
conda activate robosuite-collect
bash scripts/collect_robosuite_data.sh 1000 500
```

### 2. Convert HDF5 Datasets to TD-MPC2 `.pt` Format

```bash
conda activate tdmpc2
python scripts/convert_h5_to_pt.py \
    --input data/robosuite \
    --output data/robosuite_pt \
    --tasks Lift Stack PickPlace NutAssembly Door Wipe TwoArmLift TwoArmPegInHole TwoArmHandover
```

### 3. Multi-Task Offline Pretraining

```bash
conda activate tdmpc2
bash scripts/pretrain.sh
# Optional CLI overrides:
# bash scripts/pretrain.sh steps=500000 batch_size=512 seed=1
```

### 4. Transfer Fine-Tuning on Door Lock

```bash
conda activate tdmpc2
bash scripts/finetune.sh
# Optional CLI overrides:
# bash scripts/finetune.sh seed=1 steps=1000000 freeze_encoder_steps=50000
```

### 5. From-Scratch Baseline on Door Lock

```bash
conda activate tdmpc2
bash scripts/train_scratch.sh
# Optional CLI overrides:
# bash scripts/train_scratch.sh seed=1 steps=1000000
```

### 6. Evaluate & Compare

```bash
conda activate tdmpc2
bash scripts/compare.sh 50
```

Outputs will be saved under `results/comparison.json` and `results/plots/` (`learning_curves.png`, `sample_efficiency.png`, `comparison_bars.png`).
