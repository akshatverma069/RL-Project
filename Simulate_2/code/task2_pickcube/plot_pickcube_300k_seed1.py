
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


# ============================================================
# EXPERIMENT DIRECTORIES
# ============================================================

ROOT = Path(__file__).resolve().parent

RUNS = {
    "MT70 Fine-tuning": (
        ROOT / "runs/pickcube_ft_39d_300k_seed1"
    ),

    "Training from Scratch": (
        ROOT / "runs/pickcube_scratch_39d_300k_seed1"
    ),
}

OUTPUT_DIR = ROOT / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD EVALUATION DATA
# ============================================================

def load_evaluation(run_dir):

    csv_path = run_dir / "eval.csv"

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    with csv_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"No evaluation data in {csv_path}")

    steps = []
    rewards = []
    success_rates = []

    for row in rows:

        steps.append(int(row["step"]))

        rewards.append(
            float(row["mean_episode_reward"])
        )

        # Convert [0, 1] success rate into percentage.
        success = float(row["success_rate"])

        if 0 <= success <= 1:
            success *= 100

        success_rates.append(success)

    return steps, rewards, success_rates


# ============================================================
# LOAD ONLY COMPLETED EXPERIMENTS
# ============================================================

experiments = {}

for name, run_dir in RUNS.items():

    final_checkpoint = run_dir / "models" / "final.pt"

    if not final_checkpoint.exists():
        print(f"Skipping incomplete experiment: {name}")
        continue

    data = load_evaluation(run_dir)

    experiments[name] = data

    print(f"\nLoaded: {name}")
    print("Evaluation checkpoints:", len(data[0]))
    print("Last training step:", data[0][-1])
    print("Final mean reward:", data[1][-1])
    print("Final success rate:", data[2][-1], "%")


if not experiments:
    raise RuntimeError("No completed experiment found.")


# ============================================================
# GRAPH 1: SUCCESS RATE VS TRAINING STEPS
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6))

for name, (steps, rewards, success_rates) in experiments.items():

    ax.plot(
        steps,
        success_rates,
        marker="o",
        markersize=5,
        linewidth=2.3,
        label=name,
    )

ax.set_title(
    "PickCube: Success Rate vs Training Steps",
    fontsize=15,
    pad=15,
)

ax.set_xlabel("Environment Training Steps", fontsize=12)
ax.set_ylabel("Evaluation Success Rate (%)", fontsize=12)

ax.set_xlim(left=0)
ax.set_ylim(0, 105)

ax.xaxis.set_major_locator(MultipleLocator(25000))
ax.yaxis.set_major_locator(MultipleLocator(10))

ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(fontsize=11)

fig.tight_layout()

success_png = (
    OUTPUT_DIR /
    "pickcube_39d_300k_seed1_success_rate_vs_training_steps.png"
)

success_pdf = (
    OUTPUT_DIR /
    "pickcube_39d_300k_seed1_success_rate_vs_training_steps.pdf"
)

fig.savefig(success_png, dpi=300, bbox_inches="tight")
fig.savefig(success_pdf, bbox_inches="tight")

plt.close(fig)


# ============================================================
# GRAPH 2: MEAN EPISODE REWARD VS TRAINING STEPS
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6))

for name, (steps, rewards, success_rates) in experiments.items():

    ax.plot(
        steps,
        rewards,
        marker="o",
        markersize=5,
        linewidth=2.3,
        label=name,
    )

ax.set_title(
    "PickCube: Mean Evaluation Episode Reward vs Training Steps",
    fontsize=15,
    pad=15,
)

ax.set_xlabel("Environment Training Steps", fontsize=12)
ax.set_ylabel("Mean Evaluation Episode Reward", fontsize=12)

ax.set_xlim(left=0)

ax.xaxis.set_major_locator(MultipleLocator(25000))

ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(fontsize=11)

fig.tight_layout()

reward_png = (
    OUTPUT_DIR /
    "pickcube_39d_300k_seed1_mean_reward_vs_training_steps.png"
)

reward_pdf = (
    OUTPUT_DIR /
    "pickcube_39d_300k_seed1_mean_reward_vs_training_steps.pdf"
)

fig.savefig(reward_png, dpi=300, bbox_inches="tight")
fig.savefig(reward_pdf, bbox_inches="tight")

plt.close(fig)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== PLOTS GENERATED ==========")

for filepath in [
    success_png,
    success_pdf,
    reward_png,
    reward_pdf,
]:
    print(filepath)

print("\nNumber of experiments plotted:", len(experiments))
print("Number of seeds: 1")
print("Training budget per experiment: 300,000 steps")
