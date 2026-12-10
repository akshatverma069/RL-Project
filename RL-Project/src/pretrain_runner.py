#!/usr/bin/env python3
"""Multi-task offline pretraining on 9 Robosuite tasks.

Loads converted .pt dataset files, creates a multi-task world model with
9 task embeddings, trains offline using TD-MPC2 losses, and saves
checkpoints for downstream transfer.

Usage:
    cd RL-Project
    python src/pretrain_runner.py
    python src/pretrain_runner.py steps=250000 batch_size=256 seed=2
"""
import json
import os
import sys
import warnings
from pathlib import Path
from time import time

UPSTREAM = Path(__file__).resolve().parent.parent / "tdmpc2-upstream" / "tdmpc2"
sys.path.insert(0, str(UPSTREAM))

os.environ["MUJOCO_GL"] = os.getenv("MUJOCO_GL", "egl")
os.environ["LAZY_LEGACY_OP"] = "0"
os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"
warnings.filterwarnings("ignore")

import torch
from omegaconf import OmegaConf
from termcolor import colored

from common.logger import Logger
from common.parser import cfg_to_dataclass
from common.seed import set_seed
from tdmpc2 import TDMPC2

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


def build_pretraining_config():
    """Build config for multi-task Robosuite pretraining, supporting CLI overrides."""
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data" / "robosuite_pt"
    info_path = data_dir / "task_info.json"

    if not info_path.exists():
        raise FileNotFoundError(
            f"Task info not found at {info_path}. "
            "Run scripts/convert_h5_to_pt.py first."
        )

    with open(info_path) as f:
        task_info = json.load(f)

    tasks = task_info["tasks"]
    max_obs_dim = task_info["max_obs_dim"]
    max_action_dim = task_info["max_action_dim"]

    cfg = OmegaConf.create({
        "task": "robosuite9", "task_title": "ROBOSUITE9",
        "obs": "state", "episodic": False, "multitask": True,
        "tasks": tasks, "data_dir": str(data_dir),

        "obs_shape": {"state": [max_obs_dim]},
        "obs_shapes": [task_info["task_info"][t]["obs_dim"] for t in tasks],
        "action_dim": max_action_dim,
        "action_dims": [task_info["task_info"][t]["action_dim"] for t in tasks],
        "episode_length": 500,
        "episode_lengths": [task_info["task_info"][t]["horizon"] for t in tasks],
        "seed_steps": 2500, "bin_size": 0.2,

        "steps": 500_000, "batch_size": 512, "buffer_size": 5_000_000,
        "reward_coef": 0.1, "value_coef": 0.1, "consistency_coef": 20,
        "termination_coef": 1, "rho": 0.5, "lr": 3e-4, "enc_lr_scale": 0.3,
        "grad_clip_norm": 20, "tau": 0.01, "discount_denom": 5,
        "discount_min": 0.95, "discount_max": 0.995,
        "exp_name": "pretrain-robosuite9",

        "mpc": True, "iterations": 6, "num_samples": 512, "num_elites": 64,
        "num_pi_trajs": 24, "horizon": 3, "min_std": 0.05, "max_std": 2.0,
        "temperature": 0.5,

        "log_std_min": -10, "log_std_max": 2, "entropy_coef": 1e-4,
        "num_bins": 101, "vmin": -10, "vmax": 10,

        "model_size": 5, "num_enc_layers": 2, "enc_dim": 256, "mlp_dim": 512,
        "latent_dim": 512, "task_dim": 96, "num_q": 5, "dropout": 0.01,
        "simnorm_dim": 8,

        "wandb_project": "tdmpc2-robosuite-pretrain", "wandb_entity": "none",
        "wandb_silent": False, "enable_wandb": False, "save_csv": True,

        "compile": False, "save_video": False, "save_agent": True, "seed": 1,
        "checkpoint": None, "eval_episodes": 3, "eval_freq": 25000,
        "work_dir": None,
    })

    cli_cfg = OmegaConf.from_cli()
    cfg = OmegaConf.merge(cfg, cli_cfg)
    cfg.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
    if cfg.work_dir is None:
        cfg.work_dir = str(project_root / "logs" / cfg.exp_name / str(cfg.seed) / "default")
    dc = cfg_to_dataclass(cfg)
    dc.work_dir = Path(dc.work_dir)
    return dc


def main():
    cfg = build_pretraining_config()
    set_seed(cfg.seed)

    print(colored("=" * 60, "yellow", attrs=["bold"]))
    print(colored("  TD-MPC2 Multi-Task Pretraining on 9 Robosuite Tasks", "yellow", attrs=["bold"]))
    print(colored("=" * 60, "yellow", attrs=["bold"]))
    print(f"  Tasks: {cfg.tasks}")
    print(f"  Steps: {cfg.steps:,}  |  Batch size: {cfg.batch_size}  |  Seed: {cfg.seed}")
    print()

    assert torch.cuda.is_available(), "CUDA required for training"

    agent = TDMPC2(cfg)
    print(f"\nModel architecture:\n{agent.model}")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from robosuite_buffer import RobosuiteOfflineBuffer

    buffer = RobosuiteOfflineBuffer(cfg, cfg.data_dir)
    buffer.load()

    logger = Logger(cfg)

    print(f"\nStarting offline pretraining for {cfg.steps:,} iterations...")
    start_time = time()

    ckpt_dir = Path(cfg.work_dir) / "models"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for step in range(cfg.steps):
        train_metrics = agent.update(buffer)

        if step % cfg.eval_freq == 0 or step % 10_000 == 0:
            metrics = {"iteration": step, "elapsed_time": time() - start_time}
            metrics.update({
                k: v.item() if isinstance(v, torch.Tensor) else v
                for k, v in train_metrics.items()
            })
            if step % cfg.eval_freq == 0 and step > 0:
                agent.save(ckpt_dir / f"step_{step}.pt")
            logger.log(metrics, "pretrain")

        if step % 1000 == 0:
            elapsed = time() - start_time
            sps = step / elapsed if elapsed > 0 else 0.0
            eta = (cfg.steps - step) / sps if sps > 0 else 0.0
            loss = train_metrics.get("total_loss", torch.tensor(0.0))
            print(
                f"  Step {step:>8,}/{cfg.steps:,} | {sps:.1f} it/s "
                f"| ETA: {eta/3600:.1f}h | Loss: {loss.item():.4f}"
            )

    final_ckpt = Path(__file__).resolve().parent.parent / "checkpoints" / cfg.exp_name
    final_ckpt.mkdir(parents=True, exist_ok=True)
    agent.save(final_ckpt / "final.pt")
    print(colored(f"\nFinal checkpoint saved to {final_ckpt / 'final.pt'}", "green", attrs=["bold"]))
    logger.finish(agent)
    print(colored("\nPretraining completed successfully!", "green", attrs=["bold"]))


if __name__ == "__main__":
    main()
