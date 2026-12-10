#!/usr/bin/env python3
"""Train TD-MPC2 from scratch on Meta-World Door Lock (baseline).

Thin wrapper around upstream OnlineTrainer for mw-door-lock, producing
logs and checkpoints in the same format as finetune_runner for comparison.

Usage:
    cd RL-Project
    python src/scratch_runner.py
    python src/scratch_runner.py seed=2 steps=500000
"""
import os
import sys
import warnings
from pathlib import Path

UPSTREAM = Path(__file__).resolve().parent.parent / "tdmpc2-upstream" / "tdmpc2"
sys.path.insert(0, str(UPSTREAM))

os.environ["MUJOCO_GL"] = os.getenv("MUJOCO_GL", "egl")
os.environ["LAZY_LEGACY_OP"] = "0"
os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"
warnings.filterwarnings("ignore")

import torch
from omegaconf import OmegaConf
from termcolor import colored

from common.buffer import Buffer
from common.parser import cfg_to_dataclass
from common.seed import set_seed
from tdmpc2 import TDMPC2
from trainer.online_trainer import OnlineTrainer

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from csv_logger import EvalCSVLogger
from env_utils import make_target_env


def build_scratch_config():
    project_root = Path(__file__).resolve().parent.parent
    cfg = OmegaConf.create({
        "task": "mw-door-lock", "task_title": "MW Door Lock",
        "obs": "state", "episodic": False, "multitask": False,
        "tasks": ["mw-door-lock"],
        "obs_shape": None, "action_dim": None,
        "episode_length": None, "seed_steps": None, "bin_size": 0.2,

        "steps": 1_000_000, "batch_size": 256, "buffer_size": 1_000_000,
        "reward_coef": 0.1, "value_coef": 0.1, "consistency_coef": 20,
        "termination_coef": 1, "rho": 0.5, "lr": 3e-4, "enc_lr_scale": 0.3,
        "grad_clip_norm": 20, "tau": 0.01, "discount_denom": 5,
        "discount_min": 0.95, "discount_max": 0.995,
        "exp_name": "scratch-door-lock",

        "mpc": True, "iterations": 6, "num_samples": 512, "num_elites": 64,
        "num_pi_trajs": 24, "horizon": 3, "min_std": 0.05, "max_std": 2.0,
        "temperature": 0.5,

        "log_std_min": -10, "log_std_max": 2, "entropy_coef": 1e-4,
        "num_bins": 101, "vmin": -10, "vmax": 10,

        "model_size": 5, "num_enc_layers": 2, "enc_dim": 256, "mlp_dim": 512,
        "latent_dim": 512, "task_dim": 0, "num_q": 5, "dropout": 0.01,
        "simnorm_dim": 8,

        "wandb_project": "tdmpc2-door-lock-scratch", "wandb_entity": "none",
        "wandb_silent": False, "enable_wandb": False, "save_csv": True,

        "compile": False, "save_video": False, "save_agent": True, "seed": 1,
        "checkpoint": None, "eval_episodes": 10, "eval_freq": 10000,
        "work_dir": None,
    })

    cli_cfg = OmegaConf.from_cli()
    cfg = OmegaConf.merge(cfg, cli_cfg)
    cfg.tasks = [cfg.task]
    cfg.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
    if cfg.work_dir is None:
        cfg.work_dir = str(project_root / "logs" / cfg.exp_name / str(cfg.seed) / "default")
    return cfg


def main():
    cfg_omega = build_scratch_config()
    cfg_for_env = cfg_to_dataclass(cfg_omega)
    set_seed(cfg_for_env.seed)
    env = make_target_env(cfg_for_env)

    try:
        cfg_omega.obs_shape = {k: list(v.shape) for k, v in env.observation_space.spaces.items()}
    except Exception:
        cfg_omega.obs_shape = {"state": list(env.observation_space.shape)}
    cfg_omega.action_dim = env.action_space.shape[0]
    cfg_omega.episode_length = env.max_episode_steps
    cfg_omega.seed_steps = max(1000, 5 * env.max_episode_steps)
    cfg = cfg_to_dataclass(cfg_omega)
    cfg.work_dir = Path(cfg.work_dir)

    print(colored("=" * 60, "magenta", attrs=["bold"]))
    print(colored(f"  TD-MPC2 From-Scratch Baseline: {cfg.task}", "magenta", attrs=["bold"]))
    print(colored("=" * 60, "magenta", attrs=["bold"]))
    print(f"  Task: {cfg.task}  |  Steps: {cfg.steps:,}  |  Seed: {cfg.seed}")
    print()

    assert torch.cuda.is_available(), "CUDA required"

    agent = TDMPC2(cfg)
    buffer = Buffer(cfg)
    logger = EvalCSVLogger(cfg)

    trainer = OnlineTrainer(cfg=cfg, env=env, agent=agent, buffer=buffer, logger=logger)
    trainer.train()

    final_dir = Path(__file__).resolve().parent.parent / "checkpoints" / cfg.exp_name
    final_dir.mkdir(parents=True, exist_ok=True)
    agent.save(final_dir / "final.pt")
    logger.finish(agent)
    print(colored(f"\nFrom-scratch training completed! Checkpoint: {final_dir / 'final.pt'}", "green", attrs=["bold"]))


if __name__ == "__main__":
    main()
