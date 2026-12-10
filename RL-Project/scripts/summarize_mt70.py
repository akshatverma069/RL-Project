#!/usr/bin/env python3
"""Aggregate results and generate summary plots across the 5 held-out Meta-World tasks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TASKS = [
    "mw-door-lock",
    "mw-door-unlock",
    "mw-bin-picking",
    "mw-box-close",
    "mw-hand-insert",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/mt70"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs"))
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    summary = {}
    ft_curves, sc_curves = [], []
    ft_means_s, sc_means_s = [], []
    ft_means_r, sc_means_r = [], []
    present_tasks = []

    for task in TASKS:
        comp_path = args.results_dir / task / "comparison.json"
        if not comp_path.exists():
            print(f"Skipping {task}: {comp_path} not found")
            continue
        with open(comp_path) as f:
            data = json.load(f)

        ft, sc = data["finetune"], data["scratch"]
        present_tasks.append(task)
        ft_means_s.append(ft["mean_success"])
        sc_means_s.append(sc["mean_success"])
        ft_means_r.append(ft["mean_reward"])
        sc_means_r.append(sc["mean_reward"])
        summary[task] = {
            "mt70_ft_mean_success": ft["mean_success"],
            "scratch_mean_success": sc["mean_success"],
            "mt70_ft_mean_reward": ft["mean_reward"],
            "scratch_mean_reward": sc["mean_reward"],
            "success_diff": data["comparison"]["success_difference"],
            "reward_diff": data["comparison"]["reward_difference"],
        }

        ft_csv = args.logs_dir / f"mt70-ft-{task}" / str(args.seed) / "default" / "eval_metrics.csv"
        sc_csv = args.logs_dir / f"mt70-scratch-{task}" / str(args.seed) / "default" / "eval_metrics.csv"
        if ft_csv.exists() and sc_csv.exists():
            ft_curves.append(pd.read_csv(ft_csv))
            sc_curves.append(pd.read_csv(sc_csv))

    if not present_tasks:
        raise FileNotFoundError(f"No task comparison files found under {args.results_dir}")

    summary["aggregate"] = {
        "tasks": present_tasks,
        "mt70_ft_avg_success": float(np.mean(ft_means_s)),
        "scratch_avg_success": float(np.mean(sc_means_s)),
        "mt70_ft_avg_reward": float(np.mean(ft_means_r)),
        "scratch_avg_reward": float(np.mean(sc_means_r)),
    }

    out_json = args.results_dir / "summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_json}")

    # Plot 5-task summary
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # 1) Average learning curve across tasks (success rate)
    if ft_curves and sc_curves:
        min_len = min(min(len(df) for df in ft_curves), min(len(df) for df in sc_curves))
        common_steps = ft_curves[0]["step"].values[:min_len]
        ft_s_mat = np.stack([df["episode_success"].values[:min_len] for df in ft_curves])
        sc_s_mat = np.stack([df["episode_success"].values[:min_len] for df in sc_curves])
        ft_r_mat = np.stack([df["episode_reward"].values[:min_len] for df in ft_curves])
        sc_r_mat = np.stack([df["episode_reward"].values[:min_len] for df in sc_curves])

        axes[0].plot(common_steps, ft_r_mat.mean(axis=0), "b-", lw=2, label="MT70 Pretrained+FT")
        axes[0].plot(common_steps, sc_r_mat.mean(axis=0), "r-", lw=2, label="From-Scratch")
        axes[0].set_title("5-Task Mean Episode Reward")
        axes[0].set_xlabel("Environment Steps")
        axes[0].set_ylabel("Episode Reward")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(common_steps, ft_s_mat.mean(axis=0), "b-", lw=2, label="MT70 Pretrained+FT")
        axes[1].plot(common_steps, sc_s_mat.mean(axis=0), "r-", lw=2, label="From-Scratch")
        axes[1].set_title("5-Task Mean Success Rate")
        axes[1].set_xlabel("Environment Steps")
        axes[1].set_ylabel("Success Rate")
        axes[1].set_ylim(-0.05, 1.05)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    # 3) Per-task final success bars
    x = np.arange(len(present_tasks))
    w = 0.35
    axes[2].bar(x - w / 2, ft_means_s, w, color="#2196F3", alpha=0.85, label="MT70 Pretrained+FT")
    axes[2].bar(x + w / 2, sc_means_s, w, color="#F44336", alpha=0.85, label="From-Scratch")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([t.replace("mw-", "") for t in present_tasks], rotation=20, ha="right")
    axes[2].set_ylim(0, 1.1)
    axes[2].set_ylabel("Success Rate (50 eval eps)")
    axes[2].set_title("Per-Task Final Success Rate")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_png = args.results_dir / "mt70_5task_summary.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png}")

    print("\n=== MT70 5-Task Held-Out Summary ===")
    for t in present_tasks:
        s = summary[t]
        print(
            f"  {t:<18} | FT S={s['mt70_ft_mean_success']:.2f} R={s['mt70_ft_mean_reward']:.1f} "
            f"| Scratch S={s['scratch_mean_success']:.2f} R={s['scratch_mean_reward']:.1f}"
        )
    agg = summary["aggregate"]
    print(
        f"  {'AVERAGE':<18} | FT S={agg['mt70_ft_avg_success']:.2f} R={agg['mt70_ft_avg_reward']:.1f} "
        f"| Scratch S={agg['scratch_avg_success']:.2f} R={agg['scratch_avg_reward']:.1f}"
    )


if __name__ == "__main__":
    main()
