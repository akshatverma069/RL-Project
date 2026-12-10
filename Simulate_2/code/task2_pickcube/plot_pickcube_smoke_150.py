import csv
from pathlib import Path
import matplotlib.pyplot as plt

runs = {
    "MT70 fine-tuning": "runs/pickcube_ft_smoke_39d_seed1/eval.csv",
    "Scratch": "runs/pickcube_scratch_smoke_39d_seed1/eval.csv",
}

fig, ax = plt.subplots(figsize=(9, 5.5))

for label, filepath in runs.items():
    with open(filepath, newline="") as f:
        rows = list(csv.DictReader(f))

    steps = [int(r["step"]) for r in rows]
    rewards = [float(r["mean_episode_reward"]) for r in rows]

    ax.plot(steps, rewards, marker="o", linewidth=2.4,
            markersize=7, label=label)

    for x, y in zip(steps, rewards):
        ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 9),
                    textcoords="offset points", ha="center")

ax.set_title("PickCube: 150-step smoke-test evaluation")
ax.set_xlabel("Environment steps")
ax.set_ylabel("Mean evaluation episode reward")
ax.set_xticks([0, 100, 150])
ax.grid(True, alpha=0.3)
ax.legend(frameon=False)

fig.text(
    0.5, 0.01,
    "One evaluation episode per checkpoint; diagnostic smoke test.",
    ha="center", fontsize=8
)

fig.tight_layout(rect=(0, 0.05, 1, 1))

fig.savefig("plots/pickcube_smoke_150_comparison.png",
            dpi=220, bbox_inches="tight")
fig.savefig("plots/pickcube_smoke_150_comparison.pdf",
            bbox_inches="tight")

print("Plots saved successfully.")
