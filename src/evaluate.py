
"""Evaluate a trained neural network on the MNIST test dataset."""

from pathlib import Path

import numpy as np

from src.data_loader import load_mnist
from src.neural_network import NeuralNetwork
from src.metrics import (
    confusion_matrix,
    calculate_accuracy,
    classification_metrics,
)


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "mnist_model.npz"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

BATCH_SIZE = 256


def load_trained_model() -> NeuralNetwork:
    """Load trained weights and biases from the saved model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}\n"
            "Run python -m src.train first."
        )

    network = NeuralNetwork(
        input_size=784,
        hidden_size=128,
        output_size=10,
        seed=42,
    )

    expected_shapes = {
        "W1": (784, 128),
        "b1": (1, 128),
        "W2": (128, 10),
        "b2": (1, 10),
    }

    with np.load(MODEL_PATH) as saved_model:

        for name, expected_shape in expected_shapes.items():

            if name not in saved_model.files:
                raise ValueError(
                    f"Saved model is missing parameter: {name}"
                )

            parameter = saved_model[name]

            if parameter.shape != expected_shape:
                raise ValueError(
                    f"Invalid shape for {name}. "
                    f"Expected {expected_shape}, got {parameter.shape}."
                )

            if not np.all(np.isfinite(parameter)):
                raise ValueError(
                    f"Saved parameter {name} contains invalid values."
                )

            setattr(network, name, parameter.copy())

    print("Trained model loaded successfully.")

    return network


def evaluate_model() -> None:
    """Evaluate the trained model and calculate classification metrics."""

    print("=" * 60)
    print("MNIST MODEL EVALUATION")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load MNIST test dataset
    print("\nLoading MNIST test dataset...")

    _, _, X_test, y_test = load_mnist()

    # Convert image shape from (784, samples) to (samples, 784)
    X_test = X_test.T

    print(f"Test images: {X_test.shape}")
    print(f"Test labels: {y_test.shape}")

    # 2. Load trained neural network
    network = load_trained_model()

    # 3. Generate predictions in batches
    print("\nPredicting test images...")

    all_predictions = []

    for start in range(0, len(X_test), BATCH_SIZE):

        end = start + BATCH_SIZE

        X_batch = X_test[start:end]

        predictions = network.predict(X_batch)

        all_predictions.append(predictions)

    predicted_labels = np.concatenate(all_predictions)

    # 4. Calculate overall accuracy
    accuracy = calculate_accuracy(
        y_test,
        predicted_labels,
    )

    correct_predictions = int(np.sum(y_test == predicted_labels))
    incorrect_predictions = len(y_test) - correct_predictions

    # 5. Calculate confusion matrix
    matrix = confusion_matrix(
        y_test,
        predicted_labels,
        num_classes=10,
    )

    # 6. Calculate precision, recall and F1-score
    metrics = classification_metrics(matrix)

    # 7. Print evaluation results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    print(f"\nTotal test images:       {len(y_test)}")
    print(f"Correct predictions:     {correct_predictions}")
    print(f"Incorrect predictions:   {incorrect_predictions}")
    print(f"Test accuracy:           {accuracy:.2f}%")

    print("\nCLASSIFICATION REPORT")
    print("-" * 60)

    print(
        f"{'Digit':<10}"
        f"{'Precision':<15}"
        f"{'Recall':<15}"
        f"{'F1-score':<15}"
    )

    for digit in range(10):

        print(
            f"{digit:<10}"
            f"{metrics['precision'][digit]:<15.4f}"
            f"{metrics['recall'][digit]:<15.4f}"
            f"{metrics['f1_score'][digit]:<15.4f}"
        )

    print("-" * 60)

    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall:    {metrics['macro_recall']:.4f}")
    print(f"Macro F1-score:  {metrics['macro_f1']:.4f}")

    # 8. Find the most common classification mistake
    errors = matrix.copy()

    np.fill_diagonal(errors, 0)

    actual_digit, predicted_digit = np.unravel_index(
        np.argmax(errors),
        errors.shape,
    )

    print("\nMOST COMMON CONFUSION")

    print(
        f"Actual digit {actual_digit} was predicted as "
        f"{predicted_digit}: "
        f"{errors[actual_digit, predicted_digit]} times."
    )

    # 9. Save evaluation results for visualization
    results_path = OUTPUT_DIR / "evaluation_results.npz"

    np.savez_compressed(
        results_path,
        actual=y_test,
        predicted=predicted_labels,
        confusion_matrix=matrix,
        accuracy=np.array(accuracy),
        precision=metrics["precision"],
        recall=metrics["recall"],
        f1_score=metrics["f1_score"],
    )

    print(f"\nEvaluation results saved: {results_path}")

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    evaluate_model()
