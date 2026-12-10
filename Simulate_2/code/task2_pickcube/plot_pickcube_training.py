import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


# =========================================================
# EXPERIMENTS
# =========================================================

RUNS = {
    "MT70 Fine-tuning": Path(
        "runs/pickcube_ft_39d_50k_seed1_fixed/eval.csv"
    ),

    "Scratch": Path(
        "runs/pickcube_scratch_39d_50k_seed1_fixed/eval.csv"
    ),
}

OUTPUT_DIR = Path("plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# LOAD EVALUATION CSV FILES
# =========================================================

def load_evaluation(filepath):

    with filepath.open("r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise ValueError(f"No evaluation data found in {filepath}")

    required = {
        "step",
        "mean_episode_reward",
        "success_rate",
    }

    if not required.issubset(rows[0].keys()):
        raise ValueError(
            f"Missing columns in {filepath}: "
            f"{required - set(rows[0].keys())}"
        )

    steps = [
        int(row["step"])
        for row in rows
    ]

    rewards = [
        float(row["mean_episode_reward"])
        for row in rows
    ]

    success = [
        float(row["success_rate"])
        for row in rows
    ]

    # Convert rates from [0, 1] to percentages.
    if max(success) <= 1.0:
        success = [x * 100 for x in success]

    # Sort according to training steps.
    data = sorted(
        zip(steps, rewards, success),
        key=lambda x: x[0],
    )

    steps, rewards, success = map(list, zip(*data))

    return steps, rewards, success


# Only load experiments whose evaluation CSV exists.
experiments = {}

for name, filepath in RUNS.items():

    if not filepath.exists():
        print(f"Skipping {name}: {filepath} not found.")
        continue

    experiments[name] = load_evaluation(filepath)

    print(f"\nLoaded: {name}")
    print("Evaluation checkpoints:", experiments[name][0])


if not experiments:
    raise RuntimeError("No evaluation CSV files were found.")


# =========================================================
# GRAPH 1: SUCCESS RATE VS TRAINING STEPS
# =========================================================

fig, ax = plt.subplots(figsize=(10, 6))

for name, (steps, rewards, success) in experiments.items():

    ax.plot(
        steps,
        success,
        marker="o",
        markersize=6,
        linewidth=2.2,
        label=name,
    )

ax.set_title(
    "PickCube: Success Rate vs Training Steps",
    fontsize=15,
    pad=15,
)

ax.set_xlabel("Environment Training Steps", fontsize=12)
ax.set_ylabel("Evaluation Success Rate (%)", fontsize=12)

ax.set_ylim(0, 105)
ax.yaxis.set_major_locator(MultipleLocator(10))

ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(fontsize=10)

fig.tight_layout()

success_png = OUTPUT_DIR / "pickcube_success_rate_vs_training_steps.png"
success_pdf = OUTPUT_DIR / "pickcube_success_rate_vs_training_steps.pdf"

fig.savefig(success_png, dpi=300, bbox_inches="tight")
fig.savefig(success_pdf, bbox_inches="tight")

plt.close(fig)


# =========================================================
# GRAPH 2: MEAN EVALUATION REWARD VS TRAINING STEPS
# =========================================================

fig, ax = plt.subplots(figsize=(10, 6))

for name, (steps, rewards, success) in experiments.items():

    ax.plot(
        steps,
        rewards,
        marker="o",
        markersize=6,
        linewidth=2.2,
        label=name,
    )

ax.set_title(
    "PickCube: Mean Evaluation Reward vs Training Steps",
    fontsize=15,
    pad=15,
)

ax.set_xlabel("Environment Training Steps", fontsize=12)
ax.set_ylabel("Mean Evaluation Episode Reward", fontsize=12)

ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(fontsize=10)

fig.tight_layout()

reward_png = OUTPUT_DIR / "pickcube_mean_reward_vs_training_steps.png"
reward_pdf = OUTPUT_DIR / "pickcube_mean_reward_vs_training_steps.pdf"

fig.savefig(reward_png, dpi=300, bbox_inches="tight")
fig.savefig(reward_pdf, bbox_inches="tight")

plt.close(fig)


# =========================================================
# SUMMARY
# =========================================================

print("\n========== PLOTS CREATED ==========")

for filepath in [
    success_png,
    success_pdf,
    reward_png,
    reward_pdf,
]:
    print(filepath)
