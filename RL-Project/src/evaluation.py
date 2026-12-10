#!/usr/bin/env python3
"""Unified evaluation and comparison of pretrained-transfer vs from-scratch models.

Evaluates both checkpoints on Meta-World Door Lock (mw-door-lock) and computes
summary metrics + statistical significance tests.

Usage:
    python src/evaluation.py \
        --finetune checkpoints/finetune-door-lock/final.pt \
        --scratch checkpoints/scratch-door-lock/final.pt \
        --episodes 50 \
        --output results/comparison.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

UPSTREAM = Path(__file__).resolve().parent.parent / "tdmpc2-upstream" / "tdmpc2"
sys.path.insert(0, str(UPSTREAM))

os.environ['MUJOCO_GL'] = os.getenv("MUJOCO_GL", 'egl')

import numpy as np
import torch
from termcolor import colored
from omegaconf import OmegaConf

from common import MODEL_SIZE
from common.parser import cfg_to_dataclass
from common.seed import set_seed
from tdmpc2 import TDMPC2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_utils import make_target_env


def build_eval_config(task: str = "mw-door-lock", model_size: int = 5):
    """Build config for evaluation on a target task."""
    size_cfg = MODEL_SIZE[model_size]
    return OmegaConf.create({
        "task": task, "task_title": task.replace("-", " ").title(),
        "obs": "state", "episodic": False, "multitask": False,
        "tasks": [task],
        "obs_shape": None, "action_dim": None,
        "episode_length": None, "seed_steps": None, "bin_size": 0.2,
        "steps": 0, "batch_size": 256, "buffer_size": 1,
        "mpc": True, "iterations": 6, "num_samples": 512, "num_elites": 64,
        "num_pi_trajs": 24, "horizon": 3, "min_std": 0.05, "max_std": 2.0,
        "temperature": 0.5, "log_std_min": -10, "log_std_max": 2,
        "entropy_coef": 1e-4, "num_bins": 101, "vmin": -10, "vmax": 10,
        "model_size": model_size,
        "num_enc_layers": size_cfg["num_enc_layers"],
        "enc_dim": size_cfg["enc_dim"],
        "mlp_dim": size_cfg["mlp_dim"],
        "latent_dim": size_cfg["latent_dim"],
        "task_dim": 0,
        "num_q": size_cfg.get("num_q", 5),
        "dropout": 0.01,
        "simnorm_dim": 8, "compile": False, "save_video": False,
        "save_agent": False, "seed": 1, "checkpoint": None,
        "eval_episodes": 10, "eval_freq": 10000, "reward_coef": 0.1,
        "value_coef": 0.1, "consistency_coef": 20, "termination_coef": 1,
        "rho": 0.5, "lr": 3e-4, "enc_lr_scale": 0.3, "grad_clip_norm": 20,
        "tau": 0.01, "discount_denom": 5, "discount_min": 0.95,
        "discount_max": 0.995, "exp_name": "eval",
        "wandb_project": "none", "wandb_entity": "none",
        "enable_wandb": False, "save_csv": False, "wandb_silent": True,
        "work_dir": "/tmp/tdmpc2-eval",
    })


def evaluate_checkpoint(ckpt_path: str, env, cfg, num_episodes: int, label: str):
    """Evaluate a single checkpoint on the target environment."""
    print(colored(f"\nEvaluating {label}: {ckpt_path}", "cyan", attrs=["bold"]))
    agent = TDMPC2(cfg)
    agent.load(ckpt_path)
    agent.model.eval()

    rewards, successes, lengths = [], [], []
    for ep in range(num_episodes):
        obs, done, ep_reward, t = env.reset(), False, 0.0, 0
        while not done:
            torch.compiler.cudagraph_mark_step_begin()
            action = agent.act(obs, t0=t == 0, eval_mode=True)
            obs, reward, done, info = env.step(action)
            ep_reward += float(reward)
            t += 1
        rewards.append(ep_reward)
        successes.append(float(info["success"]))
        lengths.append(t)
        if (ep + 1) % 10 == 0:
            print(f"  Episode {ep+1}/{num_episodes}: R={np.mean(rewards[-10:]):.1f} S={np.mean(successes[-10:]):.2f}")

    return {
        "label": label, "checkpoint": ckpt_path, "num_episodes": num_episodes,
        "rewards": rewards, "successes": successes, "lengths": lengths,
        "mean_reward": float(np.mean(rewards)), "std_reward": float(np.std(rewards)),
        "mean_success": float(np.mean(successes)), "std_success": float(np.std(successes)),
        "mean_length": float(np.mean(lengths)),
    }


def compare_results(finetune_results: dict, scratch_results: dict) -> dict:
    """Compare two sets of evaluation results using Welch's t-test (fallback if scipy missing)."""
    ft_r = np.array(finetune_results["rewards"])
    sc_r = np.array(scratch_results["rewards"])
    ft_s = np.array(finetune_results["successes"])
    sc_s = np.array(scratch_results["successes"])

    comp = {
        "reward_difference": float(np.mean(ft_r) - np.mean(sc_r)),
        "success_difference": float(np.mean(ft_s) - np.mean(sc_s)),
    }
    try:
        from scipy import stats
        t_r, p_r = stats.ttest_ind(ft_r, sc_r, equal_var=False)
        t_s, p_s = stats.ttest_ind(ft_s, sc_s, equal_var=False)
        comp.update({
            "reward_t_statistic": float(t_r), "reward_p_value": float(p_r),
            "success_t_statistic": float(t_s), "success_p_value": float(p_s),
            "reward_significant_005": bool(p_r < 0.05),
            "success_significant_005": bool(p_s < 0.05),
        })
    except ImportError:
        comp.update({"note": "Install scipy for Welch t-test p-values"})
    return comp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="mw-door-lock")
    parser.add_argument("--model-size", type=int, default=5)
    parser.add_argument("--finetune", type=str, required=True)
    parser.add_argument("--scratch", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--output", type=str, default="results/comparison.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required for TDMPC2 evaluation"

    cfg_omega = build_eval_config(args.task, args.model_size)
    cfg_omega.seed = args.seed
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

    ft_results = evaluate_checkpoint(args.finetune, env, cfg, args.episodes, "Pretrained+FT")
    sc_results = evaluate_checkpoint(args.scratch, env, cfg, args.episodes, "From-Scratch")
    comparison = compare_results(ft_results, sc_results)

    print(colored("\n" + "=" * 60, "green", attrs=["bold"]))
    print(colored("  RESULTS SUMMARY", "green", attrs=["bold"]))
    print(colored("=" * 60, "green", attrs=["bold"]))
    print(f"  {'Metric':<25} {'Pretrained+FT':>15} {'From-Scratch':>15}")
    print(f"  {'-' * 55}")
    print(f"  {'Mean Reward':<25} {ft_results['mean_reward']:>15.2f} {sc_results['mean_reward']:>15.2f}")
    print(f"  {'Std Reward':<25} {ft_results['std_reward']:>15.2f} {sc_results['std_reward']:>15.2f}")
    print(f"  {'Mean Success':<25} {ft_results['mean_success']:>15.3f} {sc_results['mean_success']:>15.3f}")
    print(f"  {'Std Success':<25} {ft_results['std_success']:>15.3f} {sc_results['std_success']:>15.3f}")
    print(f"  {'Mean Ep Length':<25} {ft_results['mean_length']:>15.1f} {sc_results['mean_length']:>15.1f}")
    print(f"\n  Reward diff: {comparison['reward_difference']:+.2f}")
    print(f"  Success diff: {comparison['success_difference']:+.3f}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"finetune": ft_results, "scratch": sc_results, "comparison": comparison}, f, indent=2)
    print(f"\n  Results saved to {output_path}")


if __name__ == "__main__":
    main()
