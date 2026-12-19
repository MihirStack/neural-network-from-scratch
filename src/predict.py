
"""Predict handwritten digits using the trained MNIST neural network."""

from pathlib import Path

import numpy as np

from src.neural_network import NeuralNetwork
from src.image_preprocessing import preprocess_image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "mnist_model.npz"


def load_trained_model() -> NeuralNetwork:
    """Load the saved neural network parameters."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. "
            "Run python -m src.train first."
        )

    network = NeuralNetwork(seed=42)

    expected_shapes = {
        "W1": (784, 128),
        "b1": (1, 128),
        "W2": (128, 10),
        "b2": (1, 10),
    }

    with np.load(MODEL_PATH) as saved_model:

        for name, expected_shape in expected_shapes.items():

            if name not in saved_model.files:
                raise ValueError(f"Missing model parameter: {name}")

            parameter = saved_model[name]

            if parameter.shape != expected_shape:
                raise ValueError(f"Invalid shape for {name}")

            if not np.all(np.isfinite(parameter)):
                raise ValueError(f"Invalid values in {name}")

            setattr(network, name, parameter.copy())

    return network


def predict_digit(image_path: str | Path) -> dict:
    """Predict a digit and return its probabilities."""

    # Load image and preprocess
    inputs = preprocess_image(image_path)

    # Load trained model
    network = load_trained_model()

    # Get probabilities
    probabilities = network.forward(inputs)[0]

    # Find highest probability
    predicted_digit = int(np.argmax(probabilities))

    confidence = float(probabilities[predicted_digit] * 100)

    return {
        "predicted_digit": predicted_digit,
        "confidence": confidence,
        "probabilities": probabilities,
    }


def main() -> None:
    """Run prediction on an example image."""

    image_path = input(
        "Enter handwritten digit image path: "
    ).strip().strip('"')

    result = predict_digit(image_path)

    print("\n" + "=" * 40)
    print("HANDWRITTEN DIGIT PREDICTION")
    print("=" * 40)

    print(f"\nPredicted digit: {result['predicted_digit']}")
    print(f"Confidence: {result['confidence']:.2f}%")

    print("\nProbability for each digit:")

    for digit, probability in enumerate(result["probabilities"]):
        print(f"Digit {digit}: {probability * 100:.2f}%")

    print("\nPrediction completed.")


if __name__ == "__main__":
    main()
