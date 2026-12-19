
"""Train the neural network using the MNIST dataset."""

import time
from pathlib import Path

import numpy as np

from config import EPOCHS, BATCH_SIZE, RANDOM_SEED, LEARNING_RATE
from src.data_loader import load_mnist
from src.neural_network import NeuralNetwork


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def create_one_hot_labels(labels: np.ndarray) -> np.ndarray:
    """Convert digit labels into one-hot encoded rows."""

    return np.eye(10, dtype=np.float64)[labels]


def train_model() -> None:
    """Train the neural network on MNIST."""

    print("=" * 60)
    print("MNIST NEURAL NETWORK TRAINING")
    print("=" * 60)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load MNIST data
    print("\nLoading MNIST dataset...")

    X_train, y_train, X_test, y_test = load_mnist()

    # Convert images from (784, samples) to (samples, 784)
    X_train = X_train.T
    X_test = X_test.T

    print(f"Training images: {X_train.shape}")
    print(f"Training labels: {y_train.shape}")
    print(f"Testing images:  {X_test.shape}")
    print(f"Testing labels:  {y_test.shape}")

    # Convert labels to one-hot format
    Y_train = create_one_hot_labels(y_train)

    # 2. Initialize neural network
    network = NeuralNetwork(
        input_size=784,
        hidden_size=128,
        output_size=10,
        seed=RANDOM_SEED,
        learning_rate=LEARNING_RATE,
    )

    rng = np.random.default_rng(RANDOM_SEED)

    history = {
        "loss": [],
        "accuracy": [],
    }

    print("\nStarting training...")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")

    # 3. Train over multiple epochs
    for epoch in range(EPOCHS):

        start_time = time.time()

        # Shuffle training examples
        indices = rng.permutation(len(X_train))

        X_shuffled = X_train[indices]
        Y_shuffled = Y_train[indices]

        total_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        # 4. Process mini-batches
        for start in range(0, len(X_shuffled), BATCH_SIZE):

            end = start + BATCH_SIZE

            X_batch = X_shuffled[start:end]
            Y_batch = Y_shuffled[start:end]

            # One training step
            batch_loss, _ = network.train_step(
                X_batch,
                Y_batch,
            )

            # Calculate weighted loss
            batch_count = len(X_batch)
            total_loss += batch_loss * batch_count

            # Measure accuracy after this update
            predictions = network.predict(X_batch)
            actual_labels = y_train[indices[start:end]]

            correct_predictions += int(
                np.sum(predictions == actual_labels)
            )

            total_samples += batch_count

        epoch_loss = total_loss / total_samples
        epoch_accuracy = correct_predictions / total_samples * 100

        elapsed_time = time.time() - start_time

        history["loss"].append(epoch_loss)
        history["accuracy"].append(epoch_accuracy)

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Accuracy: {epoch_accuracy:.2f}% | "
            f"Time: {elapsed_time:.2f}s"
        )

    # 5. Save trained model
    model_path = MODEL_DIR / "mnist_model.npz"

    np.savez_compressed(
        model_path,
        W1=network.W1,
        b1=network.b1,
        W2=network.W2,
        b2=network.b2,
    )

    print(f"\nModel saved: {model_path}")

    # 6. Save training history
    history_path = OUTPUT_DIR / "training_history.npz"

    np.savez(
        history_path,
        loss=np.array(history["loss"]),
        accuracy=np.array(history["accuracy"]),
    )

    print(f"Training history saved: {history_path}")

    # 7. Print final training results
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(f"Final training loss: {history['loss'][-1]:.4f}")
    print(f"Final training accuracy: {history['accuracy'][-1]:.2f}%")

    print("\nNext: Run evaluate.py to measure test accuracy.")


if __name__ == "__main__":
    train_model()
