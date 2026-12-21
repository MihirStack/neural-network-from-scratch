
"""Compare neural network training configurations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import load_mnist
from src.neural_network import NeuralNetwork


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

VALIDATION_SIZE = 10_000
BATCH_SIZE = 64
RANDOM_SEED = 42

EXPERIMENTS = [
    {"name": "A", "learning_rate": 0.01, "epochs": 5},
    {"name": "B", "learning_rate": 0.005, "epochs": 5},
    {"name": "C", "learning_rate": 0.01, "epochs": 8},
]


def split_validation_data(X, y, validation_size=VALIDATION_SIZE, seed=42):
    """Split training data into training and validation sets."""

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")

    if y.ndim != 1:
        raise ValueError("y must be a 1D array.")

    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must contain the same number of samples.")

    if validation_size <= 0 or validation_size >= X.shape[0]:
        raise ValueError("Invalid validation size.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(X.shape[0])

    validation_indices = indices[:validation_size]
    training_indices = indices[validation_size:]

    return (
        X[training_indices],
        y[training_indices],
        X[validation_indices],
        y[validation_indices],
    )


def calculate_accuracy(network, X, y, batch_size=BATCH_SIZE):
    """Calculate accuracy in batches to reduce memory usage."""

    if X.shape[0] == 0:
        raise ValueError("Cannot calculate accuracy on an empty dataset.")

    correct = 0

    for start in range(0, X.shape[0], batch_size):
        end = start + batch_size

        predictions = network.predict(X[start:end])
        correct += np.sum(predictions == y[start:end])

    return float(correct / X.shape[0] * 100)


def train_experiment(name, learning_rate, epochs, X_train, y_train,
                     X_validation, y_validation):
    """Train one configuration and track validation performance."""

    print("\n" + "=" * 60)
    print(f"EXPERIMENT {name}")
    print(f"Learning rate: {learning_rate}")
    print(f"Epochs: {epochs}")
    print("=" * 60)

    network = NeuralNetwork(
        learning_rate=learning_rate,
        seed=RANDOM_SEED
    )

    rng = np.random.default_rng(RANDOM_SEED)

    training_losses = []
    validation_accuracies = []

    one_hot_labels = np.eye(10, dtype=np.float32)[y_train]

    for epoch in range(epochs):

        shuffled_indices = rng.permutation(X_train.shape[0])

        shuffled_X = X_train[shuffled_indices]
        shuffled_Y = one_hot_labels[shuffled_indices]

        total_loss = 0.0
        total_samples = 0

        for start in range(0, X_train.shape[0], BATCH_SIZE):

            end = start + BATCH_SIZE

            X_batch = shuffled_X[start:end]
            Y_batch = shuffled_Y[start:end]

            loss, _ = network.train_step(X_batch, Y_batch)

            batch_count = X_batch.shape[0]

            total_loss += loss * batch_count
            total_samples += batch_count

        average_loss = total_loss / total_samples

        validation_accuracy = calculate_accuracy(
            network,
            X_validation,
            y_validation
        )

        training_losses.append(average_loss)
        validation_accuracies.append(validation_accuracy)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {average_loss:.4f} | "
            f"Validation Accuracy: {validation_accuracy:.2f}%"
        )

    best_epoch_index = int(np.argmax(validation_accuracies))

    return {
        "name": name,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "network": network,
        "training_losses": training_losses,
        "validation_accuracies": validation_accuracies,
        "best_epoch": best_epoch_index + 1,
        "best_validation_accuracy": validation_accuracies[best_epoch_index],
    }


def save_experiment_results(results, best_result):
    """Save experiment metrics and the best model."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez(
        OUTPUT_DIR / "experiment_results.npz",
        experiment_names=np.array([r["name"] for r in results]),
        learning_rates=np.array([r["learning_rate"] for r in results]),
        epoch_counts=np.array([r["epochs"] for r in results]),
        best_epochs=np.array([r["best_epoch"] for r in results]),
        best_validation_accuracies=np.array(
            [r["best_validation_accuracy"] for r in results]
        ),
        training_losses=np.array(
            [r["training_losses"] for r in results],
            dtype=object
        ),
        validation_accuracies=np.array(
            [r["validation_accuracies"] for r in results],
            dtype=object
        ),
    )

    np.savez(
        MODEL_DIR / "mnist_model_best.npz",
        W1=best_result["network"].W1,
        b1=best_result["network"].b1,
        W2=best_result["network"].W2,
        b2=best_result["network"].b2,
    )

    print("\nExperiment results saved.")
    print("Best model saved to models/mnist_model_best.npz")


def plot_experiment_comparison(results):
    """Create a chart comparing validation accuracy."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 2, figsize=(13, 5))

    for result in results:
        epochs = np.arange(1, result["epochs"] + 1)

        axes[0].plot(
            epochs,
            result["training_losses"],
            marker="o",
            label=f"Experiment {result['name']}"
        )

        axes[1].plot(
            epochs,
            result["validation_accuracies"],
            marker="o",
            label=f"Experiment {result['name']}"
        )

    axes[0].set_title("Training Loss Comparison")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Validation Accuracy Comparison")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    figure.tight_layout()

    output_path = OUTPUT_DIR / "experiment_comparison.png"

    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)

    print(f"Comparison chart saved: {output_path}")


def main():
    print("=" * 60)
    print("NEURAL NETWORK HYPERPARAMETER EXPERIMENTS")
    print("=" * 60)

    print("\nLoading MNIST training dataset...")

    X_train, y_train, _, _ = load_mnist()

    # Convert from (784, samples) to (samples, 784).
    X_train = X_train.T.astype(np.float32)
    y_train = y_train.astype(np.int64)

    X_train, y_train, X_validation, y_validation = split_validation_data(
        X_train,
        y_train
    )

    print(f"Training samples: {X_train.shape[0]}")
    print(f"Validation samples: {X_validation.shape[0]}")

    results = []

    for experiment in EXPERIMENTS:

        result = train_experiment(
            name=experiment["name"],
            learning_rate=experiment["learning_rate"],
            epochs=experiment["epochs"],
            X_train=X_train,
            y_train=y_train,
            X_validation=X_validation,
            y_validation=y_validation,
        )

        results.append(result)

    best_result = max(
        results,
        key=lambda result: result["best_validation_accuracy"]
    )

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPARISON")
    print("=" * 60)

    for result in results:
        print(
            f"Experiment {result['name']} | "
            f"LR: {result['learning_rate']} | "
            f"Best Epoch: {result['best_epoch']} | "
            f"Validation Accuracy: "
            f"{result['best_validation_accuracy']:.2f}%"
        )

    print("\nBEST EXPERIMENT")
    print(f"Experiment: {best_result['name']}")
    print(f"Learning rate: {best_result['learning_rate']}")
    print(f"Best epoch: {best_result['best_epoch']}")
    print(
        f"Validation accuracy: "
        f"{best_result['best_validation_accuracy']:.2f}%"
    )

    save_experiment_results(results, best_result)
    plot_experiment_comparison(results)

    print("\nAll experiments completed successfully.")


if __name__ == "__main__":
    main()
