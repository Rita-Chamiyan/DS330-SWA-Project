
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("runs")
OUT = ROOT / "analysis" / "training_curves"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [11, 22, 33]
METHODS = {
    "standard": "Standard SGD",
    "constant": "Constant LR",
    "cyclic": "Cyclical LR",
}


def read_history(seed, branch):
    path = ROOT / f"seed_{seed}" / branch / "history.jsonl"

    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def plot_metric(metric, ylabel, title, filename, show_sd=True):
    fig, ax = plt.subplots(figsize=(10, 5))

    # Shared initial training
    histories = [read_history(s, "warmup") for s in SEEDS]
    epochs = [r["epoch"] for r in histories[0]]

    values = np.array([
        [r[metric] for r in h] for h in histories
    ])

    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1)

    ax.plot(epochs, mean, color="gray", label="Shared SGD")

    if show_sd:
        ax.fill_between(
            epochs, mean - sd, mean + sd,
            color="gray", alpha=0.15
        )

    # Three continuation trajectories
    for branch, label in METHODS.items():
        histories = [read_history(s, branch) for s in SEEDS]
        epochs = [r["epoch"] for r in histories[0]]

        values = np.array([
            [r[metric] for r in h] for h in histories
        ])

        mean = values.mean(axis=0)
        sd = values.std(axis=0, ddof=1)

        line, = ax.plot(epochs, mean, label=label)

        if show_sd:
            ax.fill_between(
                epochs, mean - sd, mean + sd,
                color=line.get_color(), alpha=0.15
            )

    ax.axvline(90, color="black", linestyle="--",
               alpha=0.6, label="Branching point")

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=300)
    plt.close(fig)


plot_metric(
    "augmented_train_loss",
    "Training loss",
    "Training loss across epochs",
    "figure3_training_loss.png"
)

plot_metric(
    "augmented_train_accuracy",
    "Training accuracy (%)",
    "Training accuracy across epochs",
    "figure4_training_accuracy.png"
)

plot_metric(
    "lr_last",
    "Learning rate",
    "End-of-epoch learning rates",
    "figure5_learning_rates.png",
    show_sd=False
)

# Training time comparison
times = []

for seed in SEEDS:
    path = ROOT / f"seed_{seed}" / "training_times.json"

    with path.open() as f:
        times.append(json.load(f))

branches = ["warmup", "standard", "constant", "cyclic"]

values = np.array([
    [t[b] / 60 for b in branches] for t in times
])

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    ["Shared SGD", "Standard LR", "Constant LR", "Cyclical LR"],
    values.mean(axis=0),
    yerr=values.std(axis=0, ddof=1),
    capsize=5
)

ax.set_ylabel("Training time (minutes)")
ax.set_title("Training time by phase")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(OUT / "figure6_training_time.png", dpi=300)
plt.close(fig)

print(f"All four figures saved to {OUT}")
