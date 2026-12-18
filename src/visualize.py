
"""Visualize MNIST handwritten digits."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import load_mnist


# Project output directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def show_samples(
    images: np.ndarray,
    labels: np.ndarray,
    number: int = 10
) -> None:
    """Display and save sample MNIST handwritten digits."""

    if images.ndim != 2 or images.shape[0] != 784:
        raise ValueError("Images must have shape (784, number_of_images).")

    if len(labels) != images.shape[1]:
        raise ValueError("Image and label counts must match.")

    if number <= 0:
        raise ValueError("Number of images must be greater than zero.")

    number = min(number, images.shape[1])

    # Create a figure with a row of digit images.
    fig, axes = plt.subplots(
        1,
        number,
        figsize=(15, 3),
        squeeze=False
    )

    for index in range(number):

        image = images[:, index].reshape(28, 28)

        axes[0, index].imshow(image, cmap="gray")

        axes[0, index].set_title(
            f"Label: {labels[index]}"
        )

        axes[0, index].axis("off")

    fig.suptitle("MNIST Handwritten Digit Samples")

    fig.tight_layout()

    # Save the visualization before displaying it.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "mnist_samples.png"

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print(f"Visualization saved successfully: {output_path}")

    plt.show()

    plt.close(fig)


if __name__ == "__main__":

    X_train, y_train, _, _ = load_mnist()

    show_samples(
        X_train,
        y_train,
        number=10
    )
