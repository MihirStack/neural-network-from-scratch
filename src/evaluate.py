
"""Evaluate the trained neural network on MNIST test data."""

from pathlib import Path

import numpy as np

from src.data_loader import load_mnist
from src.neural_network import NeuralNetwork


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "mnist_model.npz"

BATCH_SIZE = 256


def load_trained_model() -> NeuralNetwork:
    """Load trained weights into a neural network."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run python train.py first."
        )

    network = NeuralNetwork(seed=42)

    with np.load(MODEL_PATH) as saved_model:
        network.W1 = saved_model["W1"]
        network.b1 = saved_model["b1"]
        network.W2 = saved_model["W2"]
        network.b2 = saved_model["b2"]

    return network


def evaluate_model() -> None:
    """Calculate accuracy on the MNIST test dataset."""

    print("=" * 60)
    print("MNIST MODEL EVALUATION")
    print("=" * 60)

    _, _, X_test, y_test = load_mnist()

    # Convert to (samples, pixels)
    X_test = X_test.T

    network = load_trained_model()

    total_correct = 0
    total_samples = len(y_test)

    # Evaluate in batches to reduce memory usage
    for start in range(0, total_samples, BATCH_SIZE):

        end = start + BATCH_SIZE

        X_batch = X_test[start:end]
        y_batch = y_test[start:end]

        predictions = network.predict(X_batch)

        total_correct += int(
            np.sum(predictions == y_batch)
        )

    accuracy = total_correct / total_samples * 100

    print(f"\nTest samples: {total_samples}")
    print(f"Correct predictions: {total_correct}")
    print(f"Incorrect predictions: {total_samples - total_correct}")
    print(f"Test accuracy: {accuracy:.2f}%")

    print("\nEvaluation completed.")


if __name__ == "__main__":
    evaluate_model()
