# TD-MPC2 Multi-Task Pretraining & Transfer Learning — Repository Guide

This repository reproduces and evaluates the **TD-MPC2** (*Temporal Difference Model Predictive Control 2*, Hansen et al., ICLR 2024) model-based reinforcement learning architecture on continuous robotic manipulation transfer learning.

It covers two complementary transfer regimes:
1. **Custom Robosuite v1.5 Offline Pretraining → Cross-Domain & Same-Domain Fine-Tuning**  
   Offline multi-task pretraining on **9 Robosuite v1.5 tasks** (`5M` parameter world model), followed by online fine-tuning vs. from-scratch baselines across **Meta-World** (`mw-door-lock`), **ManiSkill2** (`stack-cube`), and unseen **Robosuite v1.5** tasks (`PickPlaceCan`, `ToolHang`).
2. **Official `MT70-19M` Multi-Task Transfer Benchmark**  
   Transferring the official **`mt70-19M.pt`** checkpoint (70 DMControl + Meta-World tasks) to the **5 held-out Meta-World ML45 tasks** (`mw-door-lock`, `mw-door-unlock`, `mw-bin-picking`, `mw-box-close`, `mw-hand-insert`) over `100k` online steps.

---

## 1. Repository Structure

```text
RL-Project/
├── README.md                         # Setup & server execution quickstart
├── REPO_OVERVIEW.md                  # This comprehensive architecture & results guide
├── tdmpc2-upstream/                  # Upstream TD-MPC2 codebase + Robosuite collector
│   ├── requirements-tdmpc2.txt       # TD-MPC2 / Meta-World / ManiSkill2 base deps (mujoco==3.1.2)
│   ├── requirements-robosuite.txt    # Robosuite v1.5 collector deps (mujoco==3.9.0)
│   ├── docker/                       # Upstream Dockerfile & environment.yaml
│   ├── datasets/                     # Upstream MT30 / MT80 download scripts
│   └── tdmpc2/
│       ├── tdmpc2.py                 # Core TDMPC2 agent (MPPI _plan, _update, update_pi)
│       ├── train.py                  # Upstream Hydra training entry point
│       ├── evaluate.py               # Upstream evaluation entry point
│       ├── collect_robosuite.py      # Uniform-random Robosuite v1.5 HDF5 episode collector
│       ├── config.yaml               # Default TD-MPC2 hyperparameters
│       ├── common/                   # WorldModel, Ensemble/SimNorm/NormedLinear layers, Buffer, Logger, math
│       ├── envs/                     # DMControl, Meta-World, ManiSkill2, MyoSuite, Robosuite task registry
│       └── trainer/                  # OfflineTrainer & OnlineTrainer
│
├── src/                              # Custom pipeline modules
│   ├── __init__.py
│   ├── pretrain_runner.py            # Multi-task offline pretraining on Robosuite-9 (.pt buffer)
│   ├── finetune_runner.py            # Online fine-tuning runner with transfer weight adaptation & unfreezing
│   ├── scratch_runner.py             # Online from-scratch baseline wrapping upstream OnlineTrainer
│   ├── transfer_utils.py             # Weight alignment, legacy key conversion, task-emb bias folding, LR groups
│   ├── robosuite_buffer.py           # TorchRL SliceSampler offline replay buffer for converted Robosuite data
│   ├── robosuite_multitask.py        # Gymnasium-compatible multi-task wrapper over the 9 Robosuite tasks
│   ├── env_utils.py                  # Unified target env factory (Meta-World, ManiSkill2, Robosuite v1.5)
│   ├── csv_logger.py                 # Extends Logger to write step, episode_reward, episode_success to CSV
│   └── evaluation.py                 # 50-episode checkpoint comparison & Welch t-test statistics
│
├── scripts/                          # End-to-end launchers & plotting utilities
│   ├── collect_robosuite_data.sh     # Phase 1: Collect 9-task Robosuite v1.5 HDF5 datasets
│   ├── convert_h5_to_pt.py           # Phase 2a: Convert HDF5 -> (T+1) shifted TensorDict .pt files
│   ├── pretrain.sh                   # Phase 2b: Run multi-task offline pretraining
│   ├── finetune.sh / train_scratch.sh / compare.sh                  # Meta-World Door Lock workflow
│   ├── finetune_maniskill.sh / train_scratch_maniskill.sh / compare_maniskill.sh   # ManiSkill2 workflow
│   ├── finetune_robosuite.sh / train_scratch_robosuite.sh / compare_robosuite.sh   # Robosuite target workflow
│   ├── run_mt70_benchmark.sh         # Official MT70 -> 5 held-out Meta-World tasks benchmark
│   ├── summarize_mt70.py             # Aggregates 5-task MT70 metrics into summary.json & summary PNG
│   └── plot_results.py               # Generates learning_curves.png, sample_efficiency.png, comparison_bars.png
│
├── configs/                          # Reference YAML configurations
│   ├── pretrain_robosuite9.yaml
│   ├── finetune_door_lock.yaml / scratch_door_lock.yaml
│   ├── finetune_stack_cube.yaml / scratch_stack_cube.yaml
│   ├── finetune_pickplace_can.yaml / scratch_pickplace_can.yaml
│   └── finetune_toolhang.yaml / scratch_toolhang.yaml
│
└── server_results/                   # Downloaded evaluation JSONs and PNG plots from GPU server
    ├── comparison.json & plots/      # Door Lock (Robosuite-9 FT vs Scratch)
    ├── stack-cube/                   # ManiSkill2 StackCube-v0
    ├── PickPlaceCan/                 # Robosuite v1.5 PickPlaceCan
    ├── ToolHang/                     # Robosuite v1.5 ToolHang (lr=0.003)
    └── mt70/                         # Official MT70-19M across 5 held-out Meta-World tasks
```

---

## 2. Core Architecture & Implementation Details

### World Model (`tdmpc2-upstream/tdmpc2/common/world_model.py`, `layers.py`)
TD-MPC2 learns an **implicit (decoder-free) latent world model** using `NormedLinear` blocks (`Linear -> Dropout -> LayerNorm -> Mish`) and **SimNorm** (`SimNorm(dim=8)` softmax-projected simplicial groups on latent states):
- **Encoder (`_encoder`):** Maps state observations (plus `task_emb` in multi-task mode) to latent $z_t \in \mathbb{R}^{512}$ (`5M`) or $\mathbb{R}^{768}$ (`19M`).
- **Latent Dynamics (`_dynamics`):** Predicts $z_{t+1} = f(z_t, a_t, e_{\text{task}})$ with `SimNorm` output, trained via horizon-discounted (`rho=0.5`) latent consistency loss (`consistency_coef=20`).
- **Reward (`_reward`) & Q-Ensemble (`_Qs`):** Uses `101`-bin discrete regression in signed-log (`symlog`/`symexp`) space (`vmin=-10`, `vmax=+10`) trained via `soft_ce` loss; `_Qs` is a vectorized `5`-network `Ensemble` using `torch.vmap` plus target/detached `TensorDictParams`.
- **Policy Prior (`_pi`):** Squashed Gaussian actor trained by maximizing scaled Q-values + entropy (`entropy_coef=1e-4`), used to seed trajectory rollouts inside **MPPI planning** (`horizon=3`, `iterations=6`, `num_samples=512`, `num_elites=64`, `num_pi_trajs=24`).

### Data Alignment (`scripts/convert_h5_to_pt.py`, `src/robosuite_buffer.py`)
Upstream `Buffer._prepare_batch` expects `(T + 1)`-step trajectories where index `0` stores `obs = s_0` with `NaN` action/reward/terminated, and index `t + 1` stores `(s_{t+1}, a_t, r_t, term_t)`. `convert_h5_to_pt.py` transforms raw `(obs, next_obs, action, reward, terminated)` HDF5 groups from `collect_robosuite.py` into this exact shifted `(T + 1)` layout, zero-pads observations/actions to the maximum dimensions across the 9 tasks, and writes `task_info.json`.

### Transfer Learning Mechanics (`src/transfer_utils.py`)
`load_pretrained_for_transfer` bridges multi-task checkpoints (`task_dim > 0`) to single-task target agents (`task_dim = 0`):
1. **Legacy key conversion:** Automatically maps older `_Qs.params.<idx>` checkpoints (such as Hugging Face `mt70-*.pt`) to `_Qs.params.<layer>.<attr>` + `_detach_Qs_params` + `_target_Qs_params`.
2. **Dynamic dimension inference:** Reads `source_num_tasks`, `source_task_dim`, `source_obs_dim`, and `source_action_dim` directly from the loaded `state_dict`.
3. **Concatenation alignment:** Because `WorldModel` orders inputs as `[z, task_emb, a]` in multi-task mode and `[z, a]` in single-task mode, `_copy_z_and_action_cols` skips the `task_emb` block so `z` and `a` columns align cleanly in `_dynamics`, `_reward`, and 3D `_Qs` ensemble weights.
4. **Policy output splitting:** Splits `_pi.2` (`2 * action_dim`) into separate `mean` and `log_std` slices before padding/truncating.
5. **Task-embedding bias folding:** Computes $W_{\text{task}} \bar{e}_{\text{mw}}$ (averaging the Meta-World slice `task_emb[25:]` for `MT70` or `task_emb[30:]` for `MT80`) and adds it to layer-0 biases so step-0 forward passes match the multi-task model without domain-shift shock.
6. **Optimizer & unfreezing:** `build_finetune_optimizer` supports scaled learning rates (`finetune_lr_scale`) on pretrained backbone layers, and `GradualUnfreezer` supports optional initial encoder freezing.

### Target Environment Wrapper (`src/env_utils.py`)
`make_target_env(cfg)` unifies three domains while fixing upstream `envs/metaworld.py` / `envs/maniskill.py` compatibility issues:
- Avoids writing to `Timeout.max_episode_steps` (a read-only `@property` in upstream `envs/wrappers/timeout.py`).
- Separates `TimeLimit` truncation from true environment termination so `episodic=false` runs do not crash on horizon timeouts.
- Supports **Meta-World** (`mw-*`, `100` steps), **ManiSkill2** (`stack-cube`, `pick-cube`, `lift-cube`, `pick-ycb`, `turn-faucet`, `100` steps with action repeat 2), and **Robosuite v1.5** (`PickPlaceCan`, `ToolHang`, `TwoArmTransport`, etc., `500` steps).

---

## 3. Environment Separation

Because `robosuite==1.5.1` requires `mujoco==3.9.0` while upstream `tdmpc2` / `dm-control` pins `mujoco==3.1.2` (and Meta-World / ManiSkill2 `0.4.1` use `gym==0.21.0` + `mujoco210`), experiments use isolated environments:
- **`robosuite-collect`:** `robosuite==1.5.1`, `mujoco==3.9.0`, `h5py==3.11.0` (data collection).
- **`tdmpc2`:** `torch==2.7.1`, `mujoco==3.1.2`, `gym==0.21.0`, `mujoco-py==2.1.2.14`, `Metaworld`, `mani-skill2==0.4.1` (offline pretraining, Meta-World, ManiSkill2, `MT70` benchmark).
- **`tdmpc2-robosuite`:** Cloned from `tdmpc2` with `robosuite==1.5.1`, `mujoco==3.9.0`, `numpy==1.24.4` (online Robosuite v1.5 target runs).

---

## 4. Pretraining Sources & Experimental Results

### Pretraining Sources
1. **Custom `pretrain-robosuite9` (`5M` params, `task_dim=96`):** Trained for `500,000` offline iterations (`batch_size=512`, `lr=3e-4`, `enc_lr_scale=0.3`) on `9,000` episodes (`4,083,716` transitions) collected with uniform-random actions across `Lift`, `Stack`, `PickPlace`, `NutAssembly`, `Door`, `Wipe`, `TwoArmLift`, `TwoArmPegInHole`, and `TwoArmHandover`.
2. **Official `MT70-19M` (`mt70-19M.pt`, `19M` params):** Trained by the TD-MPC2 authors across 70 DMControl + Meta-World tasks, holding out 5 DMControl and 5 Meta-World `ML45` test tasks.

### Summary of All Experiments (50-Episode Evaluation)

| Source Pretrain | Target Task | Model / Steps | Settings | Pretrained+FT Reward (`Success`) | From-Scratch Reward (`Success`) | Result Path |
|---|---|---|---|---|---|---|
| Robosuite-9 (`5M`) | `mw-door-lock` | `5M` / `1M` | `lr=3e-4`, `0.1×` FT LR, `50k` freeze | `1734.26 ± 140.23` (`0.98`) | `1790.32 ± 36.42` (`1.00`) | [comparison.json](file:///home/dexter/Pictures/RL-Project/server_results/comparison.json) |
| Robosuite-9 (`5M`) | `stack-cube` | `5M` / `500k` | `lr=3e-4`, `0.1×` FT LR, `50k` freeze | `319.51 ± 26.93` (`0.00`) | `1480.53 ± 532.49` (`0.00`) | [comparison.json](file:///home/dexter/Pictures/RL-Project/server_results/stack-cube/comparison.json) |
| Robosuite-9 (`5M`) | `PickPlaceCan` | `5M` / `500k` | `lr=3e-4`, `1.0×` FT LR, `0` freeze | `66.19 ± 53.25` (`0.00`) | `74.38 ± 57.52` (`0.00`) | [comparison.json](file:///home/dexter/Pictures/RL-Project/server_results/PickPlaceCan/comparison.json) |
| Robosuite-9 (`5M`) | `ToolHang` | `5M` / `500k` | `lr=0.003`, `1.0×` FT LR, `0` freeze | `0.00 ± 0.00` (`0.00`) | `0.00 ± 0.00` (`0.00`) | [comparison.json](file:///home/dexter/Pictures/RL-Project/server_results/ToolHang/comparison.json) |
| **`MT70-19M`** | `mw-door-lock` | `19M` / `100k` | `lr=3e-4`, `1.0×` FT LR, `0` freeze | `1769.46` (`0.98`) | `1711.69` (`1.00`) | [comparison.json](file:///home/dexter/Pictures/RL-Project/server_results/mt70/mw-door-lock/comparison.json) |
| **`MT70-19M`** | `mw-door-unlock` | `19M` / `100k` | `lr=3e-4`, `1.0×` FT LR, `0` freeze | `1790.57` (`1.00`) | `1732.52` (`0.98`) | [comparison.json](file:///home/dexter/Pictures/RL-Project/server_results/mt70/mw-door-unlock/comparison.json) |
| **`MT70-19M`** | `mw-bin-picking` | `19M` / `100k` | `lr=3e-4`, `1.0×` FT LR, `0` freeze | `1508.86` (`0.98`) | `1516.11` (`0.98`) | [comparison.json](file:///home/dexter/Pictures/RL-Project/server_results/mt70/mw-bin-picking/comparison.json) |
| **`MT70-19M`** | `mw-box-close` | `19M` / `100k` | `lr=3e-4`, `1.0×` FT LR, `0` freeze | `1450.71` (`0.90`) | `1544.09` (`0.96`) | [comparison.json](file:///home/dexter/Pictures/RL-Project/server_results/mt70/mw-box-close/comparison.json) |
| **`MT70-19M`** | `mw-hand-insert` | `19M` / `100k` | `lr=3e-4`, `1.0×` FT LR, `0` freeze | `1721.96` (`0.96`) | `1546.53` (`0.92`) | [comparison.json](file:///home/dexter/Pictures/RL-Project/server_results/mt70/mw-hand-insert/comparison.json) |
| **`MT70-19M` Avg** | **5 Held-Out Tasks** | `19M` / `100k` | `lr=3e-4`, `1.0×` FT LR, `0` freeze | **`1648.31` (`0.964`)** | **`1610.19` (`0.968`)** | [summary.json](file:///home/dexter/Pictures/RL-Project/server_results/mt70/summary.json) |

### Key Conclusions
- **Same-domain RL pretraining (`MT70-19M` → Meta-World):** Directly reproduces TD-MPC2's transfer claims — reaching `80%` 5-task mean success in **15k steps** vs. **40k steps** from scratch (~2.7× faster early sample efficiency, [mt70_5task_summary.png](file:///home/dexter/Pictures/RL-Project/server_results/mt70/mt70_5task_summary.png)), with statistically significant final reward gains on `mw-door-unlock` (`p = 6.9e-17`) and `mw-hand-insert` (`p = 0.0048`).
- **Random-policy Robosuite pretraining:** Offline uniform-random rollouts + cross-simulator state shifts (`Robosuite` → `Meta-World`/`ManiSkill2`) or excessive LR (`lr=0.003` on `ToolHang`) do not outperform training from scratch; using full encoder plasticity (`freeze_encoder_steps=0`, `finetune_lr_scale=1.0`, `lr=3e-4`) on same-domain `PickPlaceCan` allows both models to learn cleanly (`p = 0.466`).

---

## 5. Quick Command Reference (Server)

```bash
# 1. Robosuite data collection + conversion
conda activate robosuite-collect && bash scripts/collect_robosuite_data.sh 1000 500
conda activate tdmpc2 && python scripts/convert_h5_to_pt.py --input data/robosuite --output data/robosuite_pt --tasks Lift Stack PickPlace NutAssembly Door Wipe TwoArmLift TwoArmPegInHole TwoArmHandover

# 2. Multi-task offline pretraining on Robosuite-9
conda activate tdmpc2 && bash scripts/pretrain.sh

# 3. Robosuite target experiment (e.g. PickPlaceCan)
conda activate tdmpc2-robosuite
bash scripts/finetune_robosuite.sh PickPlaceCan steps=500000 compile=true
bash scripts/train_scratch_robosuite.sh PickPlaceCan steps=500000 compile=true
bash scripts/compare_robosuite.sh PickPlaceCan 50

# 4. Official MT70 -> 5 held-out Meta-World benchmark (with gpurun)
conda activate tdmpc2
gpurun -g 1 bash scripts/run_mt70_benchmark.sh 19 100000 5000
```
