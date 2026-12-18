
"""Visualize neural network activation functions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.activations import relu


# Get the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Define the output directory
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def visualize_relu() -> None:
    """Plot and save the ReLU activation function."""

    # Generate input values from -10 to 10
    x = np.linspace(-10, 10, 200)

    # Apply ReLU activation
    y = relu(x)

    # Create the output directory if it doesn't exist
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Create the figure
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(x, y, label="ReLU", linewidth=2)

    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)

    ax.set_title("ReLU Activation Function")
    ax.set_xlabel("Input")
    ax.set_ylabel("Output")

    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    # Save the graph
    output_path = OUTPUT_DIR / "relu_activation.png"

    fig.savefig(output_path, dpi=150, bbox_inches="tight")

    print(f"ReLU visualization saved successfully: {output_path}")

    # Display the graph
    plt.show()

    # Close the figure to release memory
    plt.close(fig)


if __name__ == "__main__":
    visualize_relu()
