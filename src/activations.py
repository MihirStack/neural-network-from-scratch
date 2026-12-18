
"""Activation functions for our neural network."""

import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    """
    Apply ReLU activation.

    Negative values become zero.
    Positive values remain unchanged.
    """
    return np.maximum(0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """
    Calculate the derivative of ReLU.

    Returns 1 for positive values and 0 otherwise.
    """
    return (z > 0).astype(np.float32)


def softmax(
    z: np.ndarray,
    axis: int = 0
) -> np.ndarray:
    """
    Convert logits into probabilities using Softmax.

    Subtracting the maximum value improves numerical stability.
    The default axis=0 is suitable for our column-based
    neural network batches.
    """

    if z.size == 0:
        raise ValueError("Softmax input cannot be empty.")

    shifted_z = z - np.max(z, axis=axis, keepdims=True)

    exp_values = np.exp(shifted_z)

    probabilities = exp_values / np.sum(
        exp_values,
        axis=axis,
        keepdims=True
    )

    return probabilities
