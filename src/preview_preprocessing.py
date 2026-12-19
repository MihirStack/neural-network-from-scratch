
"""Visualize the exact image passed to the neural network."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.image_preprocessing import preprocess_image
from src.predict import predict_digit


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def preview_image(image_path: str) -> None:
    """Display original and processed images."""

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Preprocess image
    processed = preprocess_image(image_path)

    # Convert flattened input into 28x28 image
    processed_image = processed.reshape(28, 28)

    # Get model prediction
    result = predict_digit(image_path)

    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    # Original image
    axes[0].imshow(
        plt.imread(image_path),
        cmap="gray"
    )
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Processed image
    axes[1].imshow(
        processed_image,
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1].set_title("Processed 28x28 Image")
    axes[1].axis("off")

    fig.suptitle(
        f"Predicted: {result['predicted_digit']} | "
        f"Confidence: {result['confidence']:.2f}%"
    )

    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "preprocessing_preview.png"

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print(f"\nPrediction: {result['predicted_digit']}")
    print(f"Confidence: {result['confidence']:.2f}%")
    print(f"Preview saved: {output_path}")

    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    image_path = input("Enter image path: ").strip().strip('"')
    preview_image(image_path)
