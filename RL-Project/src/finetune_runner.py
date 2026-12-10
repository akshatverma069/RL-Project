#!/usr/bin/env python3
"""Fine-tune a pretrained TD-MPC2 model on Meta-World Door Lock.

Loads the multi-task pretrained checkpoint, aligns and adapts parameters
for single-task transfer, optionally freezes the encoder during initial
steps, and runs online RL with differentiated learning rates.

Usage:
    cd RL-Project
    python src/finetune_runner.py
    python src/finetune_runner.py seed=2 steps=500000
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

import numpy as np
import torch
from omegaconf import OmegaConf
from tensordict.tensordict import TensorDict
from termcolor import colored

from common.buffer import Buffer
from common.parser import cfg_to_dataclass
from common.seed import set_seed
from tdmpc2 import TDMPC2

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from csv_logger import EvalCSVLogger
from env_utils import make_target_env
from transfer_utils import GradualUnfreezer, build_finetune_optimizer, load_pretrained_for_transfer


def build_finetune_config():
    """Build config for fine-tuning on mw-door-lock, supporting CLI overrides."""
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data" / "robosuite_pt"
    info_path = data_dir / "task_info.json"

    source_obs_dim, source_action_dim = 0, 0
    if info_path.exists():
        with open(info_path) as f:
            ti = json.load(f)
        source_obs_dim = ti["max_obs_dim"]
        source_action_dim = ti["max_action_dim"]

    cfg = OmegaConf.create({
        "task": "mw-door-lock", "task_title": "MW Door Lock",
        "obs": "state", "episodic": False, "multitask": False,
        "tasks": ["mw-door-lock"],
        "obs_shape": None, "action_dim": None,
        "episode_length": None, "seed_steps": None, "bin_size": 0.2,

        "pretrained_checkpoint": str(project_root / "checkpoints" / "pretrain-robosuite9" / "final.pt"),
        "freeze_encoder_steps": 50000,
        "source_obs_dim": source_obs_dim,
        "source_action_dim": source_action_dim,
        "source_task_dim": 96, "source_num_tasks": 9,
        "finetune_lr_scale": 0.1,

        "steps": 1_000_000, "batch_size": 256, "buffer_size": 1_000_000,
        "reward_coef": 0.1, "value_coef": 0.1, "consistency_coef": 20,
        "termination_coef": 1, "rho": 0.5, "lr": 3e-4, "enc_lr_scale": 0.3,
        "grad_clip_norm": 20, "tau": 0.01, "discount_denom": 5,
        "discount_min": 0.95, "discount_max": 0.995,
        "exp_name": "finetune-door-lock",

        "mpc": True, "iterations": 6, "num_samples": 512, "num_elites": 64,
        "num_pi_trajs": 24, "horizon": 3, "min_std": 0.05, "max_std": 2.0,
        "temperature": 0.5,

        "log_std_min": -10, "log_std_max": 2, "entropy_coef": 1e-4,
        "num_bins": 101, "vmin": -10, "vmax": 10,

        "model_size": 5, "num_enc_layers": 2, "enc_dim": 256, "mlp_dim": 512,
        "latent_dim": 512, "task_dim": 0, "num_q": 5, "dropout": 0.01,
        "simnorm_dim": 8,

        "wandb_project": "tdmpc2-door-lock-finetune", "wandb_entity": "none",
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


def _to_td(obs, env, action=None, reward=None, terminated=None):
    if isinstance(obs, dict):
        obs_td = TensorDict(obs, batch_size=(), device="cpu")
    else:
        obs_td = obs.unsqueeze(0).cpu()
    if action is None:
        action = torch.full_like(env.rand_act(), float("nan"))
    if reward is None:
        reward = torch.tensor(float("nan"))
    if terminated is None:
        terminated = torch.tensor(float("nan"))
    return TensorDict(
        obs=obs_td,
        action=action.unsqueeze(0),
        reward=(reward if isinstance(reward, torch.Tensor) else torch.tensor(float(reward))).unsqueeze(0),
        terminated=torch.tensor(float(terminated)).unsqueeze(0),
        batch_size=(1,),
    )


def main():
    cfg_omega = build_finetune_config()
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

    print(colored("=" * 60, "cyan", attrs=["bold"]))
    print(colored(f"  TD-MPC2 Transfer Fine-Tuning: {cfg.task}", "cyan", attrs=["bold"]))
    print(colored("=" * 60, "cyan", attrs=["bold"]))
    print(f"  Task: {cfg.task}  |  Steps: {cfg.steps:,}  |  Seed: {cfg.seed}")
    print(f"  Pretrained: {cfg.pretrained_checkpoint}")
    print()

    assert torch.cuda.is_available(), "CUDA required"

    want_compile = bool(cfg.compile)
    cfg.compile = False
    agent = TDMPC2(cfg)

    target_obs_dim = (
        list(cfg.obs_shape.values())[0][0]
        if isinstance(cfg.obs_shape, dict)
        else cfg.obs_shape[0]
    )
    agent = load_pretrained_for_transfer(
        agent=agent,
        checkpoint_path=cfg.pretrained_checkpoint,
        source_obs_dim=cfg.source_obs_dim,
        source_action_dim=cfg.source_action_dim,
        target_obs_dim=target_obs_dim,
        target_action_dim=cfg.action_dim,
        source_task_dim=cfg.source_task_dim,
        source_num_tasks=cfg.source_num_tasks,
        freeze_encoder=cfg.freeze_encoder_steps > 0,
    )

    model_optim, pi_optim = build_finetune_optimizer(agent.model, cfg)
    agent.optim = model_optim
    agent.pi_optim = pi_optim

    cfg.compile = want_compile
    if want_compile:
        print("Compiling fine-tuning update function with torch.compile...")
        agent._update = torch.compile(agent._update, mode="reduce-overhead")

    unfreezer = None
    if cfg.freeze_encoder_steps > 0:
        unfreezer = GradualUnfreezer(
            agent.model,
            agent.optim,
            cfg.freeze_encoder_steps,
            cfg.lr * cfg.enc_lr_scale * cfg.finetune_lr_scale,
            ramp_steps=1 if want_compile else 10000,
        )

    buffer = Buffer(cfg)
    logger = EvalCSVLogger(cfg)
    print(f"\nModel:\n{agent.model}")
    print(f"\nStarting online fine-tuning for {cfg.steps:,} steps...")

    step, ep_idx, start_time = 0, 0, time()
    train_metrics, done, eval_next, _tds = {}, True, False, []

    while step <= cfg.steps:
        if step % cfg.eval_freq == 0:
            eval_next = True

        if done:
            if eval_next:
                ep_rewards, ep_successes = [], []
                for _ in range(cfg.eval_episodes):
                    obs, _d, ep_r, t = env.reset(), False, 0.0, 0
                    while not _d:
                        torch.compiler.cudagraph_mark_step_begin()
                        action = agent.act(obs, t0=t == 0, eval_mode=True)
                        obs, reward, _d, info = env.step(action)
                        ep_r += float(reward)
                        t += 1
                    ep_rewards.append(ep_r)
                    ep_successes.append(float(info["success"]))
                eval_metrics = {
                    "step": step,
                    "episode": ep_idx,
                    "elapsed_time": time() - start_time,
                    "episode_reward": np.nanmean(ep_rewards),
                    "episode_success": np.nanmean(ep_successes),
                }
                logger.log(eval_metrics, "eval")
                print(
                    colored(
                        f"  [Eval @ {step:>8,}] R={eval_metrics['episode_reward']:.1f} "
                        f"S={eval_metrics['episode_success']:.2f}",
                        "green",
                    )
                )
                eval_next = False
                ckpt_dir = Path(cfg.work_dir) / "models"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                agent.save(ckpt_dir / f"step_{step}.pt")

            if step > 0:
                train_metrics.update(
                    episode_reward=torch.tensor([td["reward"] for td in _tds[1:]]).sum(),
                    episode_success=info["success"],
                    episode_length=len(_tds),
                    step=step,
                    episode=ep_idx,
                    elapsed_time=time() - start_time,
                )
                logger.log(train_metrics, "train")
                ep_idx = buffer.add(torch.cat(_tds))

            obs = env.reset()
            _tds = [_to_td(obs, env)]

        if step > cfg.seed_steps:
            action = agent.act(obs, t0=len(_tds) == 1)
        else:
            action = env.rand_act()
        obs, reward, done, info = env.step(action)
        _tds.append(_to_td(obs, env, action, reward, info.get("terminated", False)))

        if step >= cfg.seed_steps:
            num_updates = cfg.seed_steps if step == cfg.seed_steps else 1
            if step == cfg.seed_steps:
                print("Pretraining agent on seed data...")
            for _ in range(num_updates):
                _train_metrics = agent.update(buffer)
            train_metrics.update(_train_metrics)

        if unfreezer is not None:
            unfreezer.step(step)
        step += 1

    final_dir = Path(__file__).resolve().parent.parent / "checkpoints" / cfg.exp_name
    final_dir.mkdir(parents=True, exist_ok=True)
    agent.save(final_dir / "final.pt")
    logger.finish(agent)
    print(colored(f"\nFine-tuning completed! Checkpoint: {final_dir / 'final.pt'}", "green", attrs=["bold"]))


if __name__ == "__main__":
    main()
