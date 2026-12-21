
"""Visualize handwritten digit predictions."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.image_preprocessing import preprocess_image
from src.neural_network import NeuralNetwork


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "mnist_model.npz"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def load_model():
    """Load trained neural network parameters."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    required_keys = ("W1", "b1", "W2", "b2")

    with np.load(MODEL_PATH) as model_data:
        missing_keys = [
            key for key in required_keys
            if key not in model_data.files
        ]

        if missing_keys:
            raise ValueError(
                f"Model file is missing parameters: {missing_keys}"
            )

        network = NeuralNetwork(seed=42)

        for key in required_keys:
            parameter = model_data[key].copy()

            if not np.all(np.isfinite(parameter)):
                raise ValueError(
                    f"Invalid values in model parameter: {key}"
                )

            expected_shape = getattr(network, key).shape

            if parameter.shape != expected_shape:
                raise ValueError(
                    f"Incorrect shape for {key}: "
                    f"expected {expected_shape}, got {parameter.shape}"
                )

            setattr(network, key, parameter)

    return network


def visualize_prediction(image_path):
    """Predict and visualize a handwritten digit."""

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Load trained network.
    network = load_model()

    # Prepare input image.
    processed_image = preprocess_image(image_path)

    # Get probabilities for all digits.
    probabilities = network.forward(processed_image)[0]

    predicted_digit = int(np.argmax(probabilities))

    confidence = float(
        probabilities[predicted_digit] * 100
    )

    print("\n========== PREDICTION RESULT ==========")
    print(f"Image           : {image_path.name}")
    print(f"Predicted digit : {predicted_digit}")
    print(f"Confidence      : {confidence:.2f}%")
    print("=======================================\n")

    print("Probability for each digit:")

    for digit, probability in enumerate(probabilities):
        print(f"Digit {digit}: {probability * 100:.2f}%")

    # Create output folder.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Create visualizations.
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    # Left: processed handwritten image.
    axes[0].imshow(
        processed_image.reshape(28, 28),
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[0].set_title(
        f"Predicted Digit: {predicted_digit}"
    )

    axes[0].axis("off")

    # Right: probability chart.
    digits = np.arange(10)

    axes[1].bar(
        digits,
        probabilities * 100
    )

    axes[1].set_title("Prediction Probability")
    axes[1].set_xlabel("Digit")
    axes[1].set_ylabel("Probability (%)")
    axes[1].set_xticks(digits)
    axes[1].set_ylim(0, 100)
    axes[1].grid(axis="y", alpha=0.3)

    figure.suptitle(
        f"Handwritten Digit Recognition | "
        f"Confidence: {confidence:.2f}%"
    )

    figure.tight_layout()

    output_path = OUTPUT_DIR / "handwritten_prediction.png"

    figure.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print(f"\nVisualization saved at: {output_path}")

    plt.show()
    plt.close(figure)


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print(
            "Usage: python -m src.prediction_visualization "
            "sample_images/digit_7.png"
        )
        sys.exit(1)

    visualize_prediction(sys.argv[1])
