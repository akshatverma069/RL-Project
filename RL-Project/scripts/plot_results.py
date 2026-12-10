#!/usr/bin/env python3
"""Generate comparison plots from training logs and evaluation results.

Usage:
    python scripts/plot_results.py
"""
import argparse
import json
from pathlib import Path
import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


def load_eval_csv(filepath):
    p = Path(filepath)
    if p.exists():
        return pd.read_csv(p)
    fallback = p.parent / "eval.csv"
    if fallback.exists():
        return pd.read_csv(fallback)
    return None


def plot_learning_curves(ft_df, sc_df, output_dir, title_prefix=""):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    if ft_df is not None:
        ax.plot(ft_df['step'], ft_df['episode_reward'], 'b-', label='Pretrained+FT', linewidth=2)
    if sc_df is not None:
        ax.plot(sc_df['step'], sc_df['episode_reward'], 'r-', label='From-Scratch', linewidth=2)
    ax.set_xlabel('Environment Steps')
    ax.set_ylabel('Episode Reward')
    ax.set_title(f'{title_prefix}Learning Curve: Episode Reward')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    if ft_df is not None and 'episode_success' in ft_df.columns:
        ax.plot(ft_df['step'], ft_df['episode_success'], 'b-', label='Pretrained+FT', linewidth=2)
    if sc_df is not None and 'episode_success' in sc_df.columns:
        ax.plot(sc_df['step'], sc_df['episode_success'], 'r-', label='From-Scratch', linewidth=2)
    ax.set_xlabel('Environment Steps')
    ax.set_ylabel('Success Rate')
    ax.set_title(f'{title_prefix}Learning Curve: Success Rate')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    plt.savefig(output_dir / 'learning_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved learning_curves.png")


def plot_comparison_bars(comparison_path, output_dir, title_prefix=""):
    if not Path(comparison_path).exists():
        print(f"Comparison file not found: {comparison_path}")
        return
    with open(comparison_path) as f:
        data = json.load(f)
    ft, sc = data["finetune"], data["scratch"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    labels = ['Pretrained+FT', 'From-Scratch']

    axes[0].bar(labels, [ft['mean_reward'], sc['mean_reward']],
                yerr=[ft['std_reward'], sc['std_reward']], capsize=5, color=['#2196F3', '#F44336'], alpha=0.85)
    axes[0].set_ylabel('Episode Reward')
    axes[0].set_title(f'{title_prefix}Final Performance: Reward')
    axes[0].grid(axis='y', alpha=0.3)

    axes[1].bar(labels, [ft['mean_success'], sc['mean_success']],
                yerr=[ft['std_success'], sc['std_success']], capsize=5, color=['#2196F3', '#F44336'], alpha=0.85)
    axes[1].set_ylabel('Success Rate')
    axes[1].set_title(f'{title_prefix}Final Performance: Success Rate')
    axes[1].set_ylim(0, 1.1)
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'comparison_bars.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved comparison_bars.png")


def plot_sample_efficiency(ft_df, sc_df, output_dir, thresholds=(0.5, 0.7, 0.9), title_prefix=""):
    if ft_df is None or sc_df is None:
        return
    if 'episode_success' not in ft_df.columns or 'episode_success' not in sc_df.columns:
        return

    ft_steps, sc_steps = [], []
    for thresh in thresholds:
        ft_hit = ft_df[ft_df['episode_success'] >= thresh]
        sc_hit = sc_df[sc_df['episode_success'] >= thresh]
        ft_steps.append(int(ft_hit['step'].iloc[0]) if len(ft_hit) > 0 else int(ft_df['step'].max()))
        sc_steps.append(int(sc_hit['step'].iloc[0]) if len(sc_hit) > 0 else int(sc_df['step'].max()))

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(thresholds))
    width = 0.35
    ax.bar(x - width / 2, ft_steps, width, label='Pretrained+FT', color='#2196F3', alpha=0.85)
    ax.bar(x + width / 2, sc_steps, width, label='From-Scratch', color='#F44336', alpha=0.85)
    ax.set_xlabel('Success Threshold')
    ax.set_ylabel('Steps to Reach Threshold')
    ax.set_title(f'{title_prefix}Sample Efficiency: Steps to Success Thresholds')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{t:.0%}' for t in thresholds])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'sample_efficiency.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved sample_efficiency.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetune-log", type=str, default="logs/finetune-door-lock/1/default/eval_metrics.csv")
    parser.add_argument("--scratch-log", type=str, default="logs/scratch-door-lock/1/default/eval_metrics.csv")
    parser.add_argument("--comparison", type=str, default="results/comparison.json")
    parser.add_argument("--output", type=str, default="results/plots")
    parser.add_argument("--title-prefix", type=str, default="")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not HAS_MPL or not HAS_PANDAS:
        print("Install matplotlib and pandas to generate plots.")
        return

    prefix = f"{args.title_prefix} - " if args.title_prefix else ""
    ft_df = load_eval_csv(args.finetune_log)
    sc_df = load_eval_csv(args.scratch_log)
    if ft_df is not None or sc_df is not None:
        plot_learning_curves(ft_df, sc_df, output_dir, title_prefix=prefix)
    if ft_df is not None and sc_df is not None:
        plot_sample_efficiency(ft_df, sc_df, output_dir, title_prefix=prefix)
    plot_comparison_bars(args.comparison, output_dir, title_prefix=prefix)


if __name__ == "__main__":
    main()
