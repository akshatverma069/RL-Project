import csv
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Experiment result directories
FINETUNE_CSV = Path(
    "runs/pickcube_mt70_50k_seed1/eval.csv"
)

SCRATCH_CSV = Path(
    "runs/pickcube_scratch_50k_seed1/eval.csv"
)

OUTPUT_DIR = Path("runs/pickcube_comparison")

TOTAL_STEPS = 50_000


def load_evaluation_data(csv_path):
    """Load evaluation steps and success rates from an experiment CSV."""

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find evaluation file: {csv_path}"
        )

    steps = []
    success_rates = []

    with csv_path.open("r", newline="") as file:
        reader = csv.DictReader(file)

        required_columns = {"step", "success_rate"}

        if not reader.fieldnames or not required_columns.issubset(
            reader.fieldnames
        ):
            raise ValueError(
                f"Unexpected CSV columns in {csv_path}. "
                f"Expected {required_columns}, got {reader.fieldnames}"
            )

        for row in reader:
            steps.append(int(float(row["step"])))
            # Training scripts record success rate between 0 and 1.
            success_rates.append(float(row["success_rate"]) * 100.0)

    if not steps:
        raise ValueError(f"No evaluation records found in {csv_path}")

    steps = np.asarray(steps, dtype=int)
    success_rates = np.asarray(success_rates, dtype=float)

    if not np.isfinite(success_rates).all():
        raise ValueError(f"Non-finite success rates in {csv_path}")

    if np.any((success_rates < 0) | (success_rates > 100)):
        raise ValueError(f"Success rates outside 0–100% in {csv_path}")

    if len(np.unique(steps)) != len(steps):
        raise ValueError(f"Duplicate evaluation steps in {csv_path}")

    return steps, success_rates


def main():

    print("========== LOADING EVALUATION RESULTS ==========")

    finetune_steps, finetune_success = load_evaluation_data(
        FINETUNE_CSV
    )

    scratch_steps, scratch_success = load_evaluation_data(
        SCRATCH_CSV
    )

    # Both conditions must have evaluation at identical environment steps.
    if not np.array_equal(finetune_steps, scratch_steps):
        raise RuntimeError(
            "Evaluation steps differ between fine-tuning and scratch runs.\n"
            f"Fine-tuning: {finetune_steps}\n"
            f"Scratch: {scratch_steps}"
        )

    if finetune_steps[0] != 0 or finetune_steps[-1] != TOTAL_STEPS:
        raise RuntimeError(
            f"Expected evaluation steps from 0 to {TOTAL_STEPS}, "
            f"got {finetune_steps}"
        )

    print("Fine-tuning evaluations:", len(finetune_steps))
    print("Scratch evaluations:", len(scratch_steps))
    print("Evaluation steps:", finetune_steps.tolist())

    print("\n========== GENERATING COMPARISON PLOT ==========")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Same red/grey convention and layout as the Door Lock plot.
    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    ax.plot(
        scratch_steps,
        scratch_success,
        color="#9e9e9e",
        linewidth=2.5,
        marker="s",
        markersize=5,
        label="From scratch (seed 1)",
        zorder=2,
    )

    ax.plot(
        finetune_steps,
        finetune_success,
        color="#e41a1c",
        linewidth=2.5,
        marker="o",
        markersize=5,
        label="Fine-tuned (seed 1)",
        zorder=3,
    )

    ax.set_title("PickCube — few-shot fine-tuning")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Success rate (%)")

    ax.set_xlim(0, TOTAL_STEPS)
    ax.set_ylim(0, 100)

    ax.set_xticks(
        np.arange(0, TOTAL_STEPS + 1, 10_000)
    )

    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()

    # Save high-resolution PNG.
    png_path = OUTPUT_DIR / "pickcube_finetune_vs_scratch.png"

    fig.savefig(
        png_path,
        dpi=220,
        bbox_inches="tight"
    )

    # Also save a vector PDF for reports and presentations.
    pdf_path = OUTPUT_DIR / "pickcube_finetune_vs_scratch.pdf"

    fig.savefig(
        pdf_path,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved PNG:", png_path)
    print("Saved PDF:", pdf_path)

    # Save the exact values used to generate the plot.
    difference = finetune_success - scratch_success

    comparison_path = OUTPUT_DIR / "pickcube_comparison.csv"

    with comparison_path.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "environment_steps",
            "finetune_success_rate_percent",
            "scratch_success_rate_percent",
            "finetune_minus_scratch_percentage_points",
        ])

        for values in zip(
            finetune_steps,
            finetune_success,
            scratch_success,
            difference,
        ):
            writer.writerow(values)

    print("Saved comparison CSV:", comparison_path)

    print("\n========== FINAL COMPARISON ==========")
    print(
        f"Fine-tuning final success rate: "
        f"{finetune_success[-1]:.2f}%"
    )
    print(
        f"Scratch final success rate: "
        f"{scratch_success[-1]:.2f}%"
    )
    print(
        f"Difference: {difference[-1]:+.2f} percentage points"
    )

    print("\nComparison plotting completed successfully.")


if __name__ == "__main__":
    main()
