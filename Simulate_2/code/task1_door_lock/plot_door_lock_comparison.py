
#!/usr/bin/env python3

"""
TD-MPC2 Door Lock comparison.

Fine-tuning:
    3 seeds, mean and 95% confidence interval.

From scratch:
    3 seeds, mean and 95% confidence interval.

Both methods:
    19M model
    40,000 environment steps
    2,000-step evaluation frequency
    10 evaluation episodes per checkpoint

The plot follows the presentation of Figure 17
in the TD-MPC2 paper.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib

# Allow plotting on a headless server.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent

# 95% two-sided Student-t critical value for
# three independent seeds (degrees of freedom = 2).
T_CRITICAL_95_N3 = 4.3026527299


def parse_args():

    parser = argparse.ArgumentParser(
        description="Plot Door Lock fine-tuning vs scratch."
    )

    parser.add_argument(
        "--finetune-dir",
        type=Path,
        default=ROOT / "runs" / "door_lock_finetune",
    )

    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=ROOT / "runs" / "door_lock_scratch",
    )

    parser.add_argument(
        "--finetune-seeds",
        type=int,
        nargs="+",
        default=[1, 2, 3],
    )

    parser.add_argument(
        "--scratch-seeds",
        type=int,
        nargs="+",
        default=[1, 2, 3],
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=40000,
    )

    parser.add_argument(
        "--eval-freq",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "runs" / "door_lock_comparison",
    )

    return parser.parse_args()


def load_eval_csv(path, max_steps):

    if not path.is_file():
        raise FileNotFoundError(
            f"Evaluation file not found:\n{path}"
        )

    steps = []
    successes = []

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)

        required = {"step", "episode_success"}

        if not required.issubset(
            set(reader.fieldnames or [])
        ):
            raise ValueError(
                f"{path} must contain columns {required}. "
                f"Found: {reader.fieldnames}"
            )

        for row in reader:

            try:
                step = float(row["step"])
                success = float(row["episode_success"])
            except (TypeError, ValueError):
                continue

            if not np.isfinite(step) or not np.isfinite(success):
                continue

            if step < 0:
                continue

            # Keep all rows, including a possible final
            # evaluation at step 40001.
            steps.append(step)
            successes.append(success)

    if not steps:
        raise ValueError(
            f"No valid evaluation data in {path}"
        )

    steps = np.asarray(steps, dtype=float)
    successes = np.asarray(successes, dtype=float)

    # Success rate is sometimes stored as a fraction.
    if np.max(successes) <= 1.0:
        successes *= 100.0

    if np.any(successes < 0) or np.any(successes > 100):
        raise ValueError(
            f"Success rates must be between 0 and 100: {path}"
        )

    # Sort chronologically.
    order = np.argsort(steps)

    steps = steps[order]
    successes = successes[order]

    # Average duplicate evaluations at the same step.
    unique_steps = np.unique(steps)

    unique_successes = np.asarray([
        np.mean(successes[steps == step])
        for step in unique_steps
    ])

    # We need an evaluation at step 0 and data
    # that reaches or passes the requested final step.
    if unique_steps[0] != 0:
        raise ValueError(
            f"{path} does not contain an evaluation at step 0."
        )

    if unique_steps[-1] < max_steps:
        raise ValueError(
            f"{path} ends at step {unique_steps[-1]:.0f}, "
            f"before the requested {max_steps} steps."
        )

    print(
        f"  Loaded {path.parent.name}: "
        f"{len(unique_steps)} evaluations, "
        f"steps {unique_steps[0]:.0f}–{unique_steps[-1]:.0f}"
    )

    return unique_steps, unique_successes


def load_seed_group(root_dir, seeds, grid, max_steps):

    curves = []

    for seed in seeds:

        path = root_dir / f"seed_{seed}" / "eval.csv"

        steps, success = load_eval_csv(
            path,
            max_steps,
        )

        # Common evaluation grid.
        curve = np.interp(
            grid,
            steps,
            success,
        )

        curves.append(curve)

    return np.stack(curves, axis=0)


def calculate_mean_ci(curves):

    n = curves.shape[0]

    if n != 3:
        raise ValueError(
            f"Expected exactly 3 seeds, received {n}."
        )

    mean = np.mean(curves, axis=0)

    std = np.std(
        curves,
        axis=0,
        ddof=1,
    )

    # 95% Student-t confidence interval for the mean.
    standard_error = std / np.sqrt(n)

    margin = T_CRITICAL_95_N3 * standard_error

    lower = np.clip(mean - margin, 0, 100)
    upper = np.clip(mean + margin, 0, 100)

    return mean, lower, upper


def main():

    args = parse_args()

    if args.max_steps <= 0 or args.eval_freq <= 0:
        raise ValueError(
            "max-steps and eval-freq must be positive."
        )

    if args.max_steps % args.eval_freq != 0:
        raise ValueError(
            "max-steps must be divisible by eval-freq."
        )

    if len(args.finetune_seeds) != 3:
        raise ValueError(
            "Provide exactly three fine-tuning seeds."
        )

    if len(args.scratch_seeds) != 3:
        raise ValueError(
            "Provide exactly three scratch seeds."
        )

    if len(set(args.finetune_seeds)) != 3:
        raise ValueError("Fine-tuning seed IDs must be unique.")

    if len(set(args.scratch_seeds)) != 3:
        raise ValueError("Scratch seed IDs must be unique.")

    # Common x-axis: 0, 2000, ..., 40000.
    grid = np.arange(
        0,
        args.max_steps + 1,
        args.eval_freq,
        dtype=float,
    )

    # --------------------------------------------------
    # 1. Load all three fine-tuning seeds.
    # --------------------------------------------------

    print("\n========== FINE-TUNING RESULTS ==========")

    finetune_curves = load_seed_group(
        args.finetune_dir,
        args.finetune_seeds,
        grid,
        args.max_steps,
    )

    finetune_mean, finetune_lower, finetune_upper = (
        calculate_mean_ci(finetune_curves)
    )

    # --------------------------------------------------
    # 2. Load all three scratch seeds.
    # --------------------------------------------------

    print("\n========== SCRATCH RESULTS ==========")

    scratch_curves = load_seed_group(
        args.scratch_dir,
        args.scratch_seeds,
        grid,
        args.max_steps,
    )

    scratch_mean, scratch_lower, scratch_upper = (
        calculate_mean_ci(scratch_curves)
    )

    # --------------------------------------------------
    # 3. Plot both methods.
    # --------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(4.5, 3.3)
    )

    x = grid / 1000.0

    # From scratch: grey mean and 95% CI.
    ax.fill_between(
        x,
        scratch_lower,
        scratch_upper,
        color="#858585",
        alpha=0.20,
        linewidth=0,
    )

    ax.plot(
        x,
        scratch_mean,
        color="#858585",
        linewidth=2.0,
    )

    # Fine-tuned: red mean and 95% CI.
    ax.fill_between(
        x,
        finetune_lower,
        finetune_upper,
        color="#d65f5f",
        alpha=0.20,
        linewidth=0,
    )

    ax.plot(
        x,
        finetune_mean,
        color="#d65f5f",
        linewidth=2.0,
    )

    # --------------------------------------------------
    # 4. Match the Door Lock panel in Figure 17.
    # --------------------------------------------------

    ax.set_title(
        "Door Lock",
        fontsize=11,
        pad=7,
    )

    ax.set_xlim(0, 40)
    ax.set_ylim(0, 100)

    ax.set_xticks([0, 20, 40])
    ax.set_xticklabels(
        ["0", "20k", "40k"]
    )

    ax.set_yticks([0, 50, 100])

    ax.set_xlabel(
        "Environment steps",
        fontsize=10,
    )

    ax.set_ylabel(
        "Success rate (%)",
        fontsize=10,
    )

    ax.tick_params(
        axis="both",
        labelsize=9,
    )

    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=0.6,
        alpha=0.35,
    )

    # Legend below the plot, similar to the paper.
    handles = [
        Line2D(
            [0], [0],
            color="#858585",
            linewidth=2,
            label="From scratch",
        ),
        Line2D(
            [0], [0],
            color="#d65f5f",
            linewidth=2,
            label="Finetuned",
        ),
    ]

    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        frameon=False,
        fontsize=9,
    )

    fig.subplots_adjust(
        left=0.16,
        right=0.97,
        top=0.88,
        bottom=0.27,
    )

    # --------------------------------------------------
    # 5. Save all results.
    # --------------------------------------------------

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_path = output_dir / "door_lock_comparison.png"
    pdf_path = output_dir / "door_lock_comparison.pdf"
    csv_path = output_dir / "comparison_summary.csv"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------
    # 6. Save the aggregate values and individual seeds.
    # --------------------------------------------------

    headers = [
        "step",
        "scratch_mean",
        "scratch_ci95_lower",
        "scratch_ci95_upper",
        "finetune_mean",
        "finetune_ci95_lower",
        "finetune_ci95_upper",
    ]

    for seed in args.scratch_seeds:
        headers.append(f"scratch_seed_{seed}")

    for seed in args.finetune_seeds:
        headers.append(f"finetune_seed_{seed}")

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)
        writer.writerow(headers)

        for i, step in enumerate(grid):

            row = [
                int(step),
                scratch_mean[i],
                scratch_lower[i],
                scratch_upper[i],
                finetune_mean[i],
                finetune_lower[i],
                finetune_upper[i],
            ]

            row.extend(scratch_curves[:, i].tolist())
            row.extend(finetune_curves[:, i].tolist())

            writer.writerow(row)

    # --------------------------------------------------
    # 7. Print final summary.
    # --------------------------------------------------

    print("\n========== FINAL COMPARISON ==========")

    print("Fine-tuning seeds:", args.finetune_seeds)
    print("Scratch seeds:", args.scratch_seeds)

    print("\nSuccess rate at 40k steps:")

    print(
        "From scratch:",
        f"{scratch_mean[-1]:.2f}% "
        f"[{scratch_lower[-1]:.2f}, {scratch_upper[-1]:.2f}]"
    )

    print(
        "Finetuned:",
        f"{finetune_mean[-1]:.2f}% "
        f"[{finetune_lower[-1]:.2f}, {finetune_upper[-1]:.2f}]"
    )

    print("\nSaved files:")
    print("PNG:", png_path)
    print("PDF:", pdf_path)
    print("CSV:", csv_path)

    print("\nPLOT GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
