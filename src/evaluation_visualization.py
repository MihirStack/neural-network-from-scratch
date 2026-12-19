
"""Visualize MNIST model evaluation results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import load_mnist


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_PATH = PROJECT_ROOT / "outputs" / "evaluation_results.npz"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def load_evaluation_results():
    """Load actual labels, predictions and confusion matrix."""

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            "Evaluation results not found. "
            "Run python -m src.evaluate first."
        )

    with np.load(RESULTS_PATH) as results:

        actual = results["actual"].copy()
        predicted = results["predicted"].copy()
        matrix = results["confusion_matrix"].copy()

    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted labels must have equal shapes.")

    if matrix.shape != (10, 10):
        raise ValueError("Expected a 10x10 confusion matrix.")

    return actual, predicted, matrix


def plot_confusion_matrix(matrix: np.ndarray) -> None:
    """Create and save the confusion matrix heatmap."""

    fig, ax = plt.subplots(figsize=(10, 8))

    image = ax.imshow(matrix, cmap="Blues")

    fig.colorbar(
        image,
        ax=ax,
        label="Number of predictions",
    )

    ax.set_title("MNIST Confusion Matrix")
    ax.set_xlabel("Predicted Digit")
    ax.set_ylabel("Actual Digit")

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))

    threshold = matrix.max() / 2

    # Display values inside each cell
    for row in range(10):
        for column in range(10):

            value = matrix[row, column]

            ax.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=8,
            )

    fig.tight_layout()

    output_path = OUTPUT_DIR / "confusion_matrix.png"

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    print(f"Confusion matrix saved: {output_path}")

    plt.show()
    plt.close(fig)


def show_prediction_examples(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> None:
    """Display correct and incorrect prediction examples."""

    # Load test images
    _, _, X_test, _ = load_mnist()

    X_test = X_test.T

    correct_indices = np.flatnonzero(actual == predicted)
    incorrect_indices = np.flatnonzero(actual != predicted)

    fig, axes = plt.subplots(2, 5, figsize=(12, 6))

    # Show five correct and five incorrect examples
    for index in range(5):

        # Correct prediction: top row
        correct_ax = axes[0, index]

        if index < len(correct_indices):

            sample_index = correct_indices[index]

            correct_ax.imshow(
                X_test[sample_index].reshape(28, 28),
                cmap="gray",
            )

            correct_ax.set_title(
                f"Correct: {actual[sample_index]}"
            )

        else:
            correct_ax.axis("off")

        correct_ax.axis("off")

        # Incorrect prediction: bottom row
        incorrect_ax = axes[1, index]

        if index < len(incorrect_indices):

            sample_index = incorrect_indices[index]

            incorrect_ax.imshow(
                X_test[sample_index].reshape(28, 28),
                cmap="gray",
            )

            incorrect_ax.set_title(
                f"Actual: {actual[sample_index]}\n"
                f"Predicted: {predicted[sample_index]}"
            )

        else:
            incorrect_ax.axis("off")

        incorrect_ax.axis("off")

    fig.suptitle(
        "MNIST Prediction Examples",
        fontsize=14,
    )

    fig.tight_layout()

    output_path = OUTPUT_DIR / "prediction_examples.png"

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    print(f"Prediction examples saved: {output_path}")

    plt.show()
    plt.close(fig)


def visualize_evaluation() -> None:
    """Generate all model evaluation visualizations."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    actual, predicted, matrix = load_evaluation_results()

    print("Generating evaluation visualizations...")

    plot_confusion_matrix(matrix)

    show_prediction_examples(actual, predicted)

    print("\nAll evaluation visualizations generated successfully.")


if __name__ == "__main__":
    visualize_evaluation()
