
"""Compare the original and best experimental MNIST models."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import load_mnist
from src.neural_network import NeuralNetwork
from src.metrics import calculate_accuracy, classification_metrics


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

ORIGINAL_MODEL_PATH = MODEL_DIR / "mnist_model.npz"
BEST_MODEL_PATH = MODEL_DIR / "mnist_model_best.npz"

RESULTS_PATH = OUTPUT_DIR / "model_comparison_results.npz"
CHART_PATH = OUTPUT_DIR / "model_comparison.png"

BATCH_SIZE = 256

EXPECTED_SHAPES = {
    "W1": (784, 128),
    "b1": (1, 128),
    "W2": (128, 10),
    "b2": (1, 10),
}


def load_model(model_path: Path) -> NeuralNetwork:
    """Load and validate a saved neural network."""

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    network = NeuralNetwork(
        input_size=784,
        hidden_size=128,
        output_size=10,
        seed=42
    )

    with np.load(model_path) as saved_model:

        for name, expected_shape in EXPECTED_SHAPES.items():

            if name not in saved_model.files:
                raise ValueError(
                    f"Model is missing parameter: {name}"
                )

            parameter = saved_model[name]

            if parameter.shape != expected_shape:
                raise ValueError(
                    f"Invalid shape for {name}: "
                    f"expected {expected_shape}, "
                    f"received {parameter.shape}"
                )

            if not np.all(np.isfinite(parameter)):
                raise ValueError(
                    f"Invalid values in model parameter: {name}"
                )

            setattr(network, name, parameter.copy())

    print(f"Loaded model: {model_path.name}")

    return network


def predict_in_batches(network, X):
    """Predict all images in batches."""

    predictions = []

    for start in range(0, X.shape[0], BATCH_SIZE):

        end = start + BATCH_SIZE

        batch_predictions = network.predict(X[start:end])

        predictions.append(batch_predictions)

    return np.concatenate(predictions)


def evaluate_single_model(network, X_test, y_test):
    """Calculate accuracy and classification metrics."""

    predicted = predict_in_batches(network, X_test)

    accuracy = calculate_accuracy(y_test, predicted)

    correct = int(np.sum(y_test == predicted))
    incorrect = int(len(y_test) - correct)

    matrix = np.zeros((10, 10), dtype=np.int64)

    np.add.at(matrix, (y_test, predicted), 1)

    metrics = classification_metrics(matrix)

    return {
        "predicted": predicted,
        "accuracy": accuracy,
        "correct": correct,
        "incorrect": incorrect,
        "confusion_matrix": matrix,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
    }


def save_comparison(original, best):
    """Save both model evaluation results."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        RESULTS_PATH,

        original_accuracy=original["accuracy"],
        original_correct=original["correct"],
        original_incorrect=original["incorrect"],
        original_confusion_matrix=original["confusion_matrix"],
        original_precision=original["precision"],
        original_recall=original["recall"],
        original_f1_score=original["f1_score"],

        best_accuracy=best["accuracy"],
        best_correct=best["correct"],
        best_incorrect=best["incorrect"],
        best_confusion_matrix=best["confusion_matrix"],
        best_precision=best["precision"],
        best_recall=best["recall"],
        best_f1_score=best["f1_score"],
    )

    print(f"\nComparison results saved: {RESULTS_PATH}")


def plot_comparison(original, best):
    """Create a visual comparison of both models."""

    names = ["Original Model", "Best Experiment"]

    accuracies = [
        original["accuracy"],
        best["accuracy"]
    ]

    macro_f1 = [
        original["macro_f1"] * 100,
        best["macro_f1"] * 100
    ]

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(names, accuracies)
    axes[0].set_title("Test Accuracy Comparison")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 100)
    axes[0].grid(axis="y", alpha=0.3)

    for index, value in enumerate(accuracies):
        axes[0].text(
            index,
            value + 0.5,
            f"{value:.2f}%",
            ha="center"
        )

    axes[1].bar(names, macro_f1)
    axes[1].set_title("Macro F1-score Comparison")
    axes[1].set_ylabel("Macro F1-score (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(axis="y", alpha=0.3)

    for index, value in enumerate(macro_f1):
        axes[1].text(
            index,
            value + 0.5,
            f"{value:.2f}%",
            ha="center"
        )

    figure.tight_layout()

    figure.savefig(
        CHART_PATH,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(figure)

    print(f"Comparison chart saved: {CHART_PATH}")


def main():
    """Evaluate and compare both models."""

    print("=" * 60)
    print("ORIGINAL VS BEST MODEL COMPARISON")
    print("=" * 60)

    print("\nLoading MNIST test dataset...")

    _, _, X_test, y_test = load_mnist()

    X_test = X_test.T.astype(np.float32)
    y_test = y_test.astype(np.int64)

    print(f"Test images: {X_test.shape[0]}")

    print("\nLoading original model...")
    original_network = load_model(ORIGINAL_MODEL_PATH)

    print("\nLoading best experiment model...")
    best_network = load_model(BEST_MODEL_PATH)

    print("\nEvaluating original model...")
    original = evaluate_single_model(
        original_network,
        X_test,
        y_test
    )

    print("\nEvaluating best experiment model...")
    best = evaluate_single_model(
        best_network,
        X_test,
        y_test
    )

    difference = best["accuracy"] - original["accuracy"]

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print(
        f"{'Metric':<25}"
        f"{'Original':<18}"
        f"{'Best Model':<18}"
    )

    print("-" * 60)

    print(
        f"{'Test Accuracy':<25}"
        f"{original['accuracy']:<18.2f}"
        f"{best['accuracy']:<18.2f}"
    )

    print(
        f"{'Correct Predictions':<25}"
        f"{original['correct']:<18}"
        f"{best['correct']:<18}"
    )

    print(
        f"{'Incorrect Predictions':<25}"
        f"{original['incorrect']:<18}"
        f"{best['incorrect']:<18}"
    )

    print(
        f"{'Macro F1-score':<25}"
        f"{original['macro_f1']:<18.4f}"
        f"{best['macro_f1']:<18.4f}"
    )

    print("-" * 60)

    print(f"\nAccuracy difference: {difference:+.2f} percentage points")

    if difference > 0:
        print("The best experiment model performed better.")
    elif difference < 0:
        print("The original model performed better.")
    else:
        print("Both models achieved the same test accuracy.")

    save_comparison(original, best)
    plot_comparison(original, best)

    print("\nMODEL COMPARISON COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
