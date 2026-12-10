
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


# ============================================================
# CONFIGURATION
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

EXPECTED_FINAL_STEP = 300_000


# ============================================================
# LOAD EVALUATION CSV
# ============================================================

def load_evaluation(run_name, run_directory):

    csv_path = run_directory / "eval.csv"
    final_checkpoint = run_directory / "models" / "final.pt"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Evaluation CSV not found: {csv_path}"
        )

    if not final_checkpoint.exists():
        raise FileNotFoundError(
            f"Final checkpoint not found: {final_checkpoint}"
        )

    with csv_path.open("r", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"Empty evaluation CSV: {csv_path}")

    required_columns = {
        "step",
        "mean_episode_reward",
        "success_rate",
        "eval_episodes",
    }

    missing = required_columns - set(rows[0].keys())

    if missing:
        raise ValueError(
            f"Missing columns in {csv_path}: {missing}"
        )

    data = []

    for row in rows:

        step = int(row["step"])
        reward = float(row["mean_episode_reward"])
        success = float(row["success_rate"])
        eval_episodes = int(row["eval_episodes"])

        # The training scripts store success rate in [0, 1].
        # Convert it to percentage for plotting.
        success_percent = success * 100.0

        data.append({
            "step": step,
            "reward": reward,
            "success": success_percent,
            "episodes": eval_episodes,
        })

    data.sort(key=lambda item: item["step"])

    steps = [item["step"] for item in data]

    if len(steps) != len(set(steps)):
        raise ValueError(
            f"Duplicate evaluation steps in {csv_path}"
        )

    if steps[-1] != EXPECTED_FINAL_STEP:
        raise ValueError(
            f"{run_name} has final evaluation at {steps[-1]}, "
            f"not {EXPECTED_FINAL_STEP}."
        )

    if any(item["episodes"] != 10 for item in data):
        raise ValueError(
            f"Expected 10 evaluation episodes at every checkpoint "
            f"for {run_name}."
        )

    print(f"\nLoaded experiment: {run_name}")
    print("Evaluation checkpoints:", len(data))
    print("First evaluation step:", steps[0])
    print("Final evaluation step:", steps[-1])
    print("Final mean reward:", data[-1]["reward"])
    print("Final success rate:", data[-1]["success"], "%")

    return {
        "steps": steps,
        "rewards": [item["reward"] for item in data],
        "success": [item["success"] for item in data],
    }


# ============================================================
# LOAD BOTH EXPERIMENTS
# ============================================================

experiments = {}

for name, directory in RUNS.items():
    experiments[name] = load_evaluation(name, directory)

print("\nBoth completed experiments loaded successfully.")


# ============================================================
# GRAPH 1: SUCCESS RATE VS TRAINING STEPS
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6.5))

for name, result in experiments.items():

    ax.plot(
        result["steps"],
        result["success"],
        marker="o",
        markersize=4,
        linewidth=2.2,
        label=name,
    )

ax.set_title(
    "PickCube: Success Rate vs Training Steps",
    fontsize=16,
    pad=16,
)

ax.set_xlabel(
    "Environment Training Steps",
    fontsize=12,
)

ax.set_ylabel(
    "Evaluation Success Rate (%)",
    fontsize=12,
)

ax.set_xlim(0, EXPECTED_FINAL_STEP)
ax.set_ylim(0, 105)

ax.xaxis.set_major_locator(MultipleLocator(25000))
ax.yaxis.set_major_locator(MultipleLocator(10))

ax.grid(
    True,
    linestyle="--",
    alpha=0.35,
)

ax.legend(
    fontsize=11,
    loc="best",
    frameon=True,
)

fig.tight_layout()

success_png = (
    OUTPUT_DIR /
    "pickcube_39d_300k_seed1_success_rate_comparison.png"
)

success_pdf = (
    OUTPUT_DIR /
    "pickcube_39d_300k_seed1_success_rate_comparison.pdf"
)

fig.savefig(
    success_png,
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    success_pdf,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# GRAPH 2: MEAN EVALUATION REWARD VS TRAINING STEPS
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6.5))

for name, result in experiments.items():

    ax.plot(
        result["steps"],
        result["rewards"],
        marker="o",
        markersize=4,
        linewidth=2.2,
        label=name,
    )

ax.set_title(
    "PickCube: Mean Evaluation Episode Reward vs Training Steps",
    fontsize=16,
    pad=16,
)

ax.set_xlabel(
    "Environment Training Steps",
    fontsize=12,
)

ax.set_ylabel(
    "Mean Evaluation Episode Reward",
    fontsize=12,
)

ax.set_xlim(0, EXPECTED_FINAL_STEP)

ax.xaxis.set_major_locator(MultipleLocator(25000))

ax.grid(
    True,
    linestyle="--",
    alpha=0.35,
)

ax.legend(
    fontsize=11,
    loc="best",
    frameon=True,
)

fig.tight_layout()

reward_png = (
    OUTPUT_DIR /
    "pickcube_39d_300k_seed1_mean_reward_comparison.png"
)

reward_pdf = (
    OUTPUT_DIR /
    "pickcube_39d_300k_seed1_mean_reward_comparison.pdf"
)

fig.savefig(
    reward_png,
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    reward_pdf,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PICKCUBE FINAL COMPARISON GRAPHS GENERATED")
print("=" * 65)

print("\nSUCCESS RATE GRAPH:")
print(success_png)

print("\nSUCCESS RATE PDF:")
print(success_pdf)

print("\nMEAN REWARD GRAPH:")
print(reward_png)

print("\nMEAN REWARD PDF:")
print(reward_pdf)

print("\nExperiments compared: 2")
print("Seeds per experiment: 1")
print("Training steps per experiment: 300,000")
print("Evaluation episodes per checkpoint: 10")

print("\nAll graphs saved successfully.")
