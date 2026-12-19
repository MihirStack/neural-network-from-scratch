
"""Visualize neural network training history."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

HISTORY_PATH = PROJECT_ROOT / "outputs" / "training_history.npz"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def plot_training_history() -> None:
    """Plot loss and accuracy from saved training history."""

    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            "Training history not found. Run python train.py first."
        )

    with np.load(HISTORY_PATH) as history:
        losses = history["loss"]
        accuracies = history["accuracy"]

    epochs = np.arange(1, len(losses) + 1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Loss graph
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(epochs, losses, marker="o", label="Training Loss")

    ax.set_title("Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xticks(epochs)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "training_loss.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

    # Accuracy graph
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        epochs,
        accuracies,
        marker="o",
        label="Training Accuracy",
    )

    ax.set_title("Training Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(epochs)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "training_accuracy.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

    print("Training graphs saved in outputs/.")


if __name__ == "__main__":
    plot_training_history()
