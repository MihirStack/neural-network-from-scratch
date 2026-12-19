
"""Backpropagation algorithm for a two-layer neural network."""

import numpy as np

from src.activations import relu_derivative


def compute_gradients(
    X: np.ndarray,
    Y: np.ndarray,
    parameters: dict[str, np.ndarray],
    cache: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Calculate gradients for all weights and biases.

    X shape: (number_of_samples, 784)
    Y shape: (number_of_samples, 10)
    """

    W2 = parameters["W2"]

    Z1 = cache["Z1"]
    A1 = cache["A1"]
    A2 = cache["A2"]

    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X and Y must be 2D arrays.")

    if X.shape[0] == 0 or X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must contain the same non-zero sample count.")

    if A2.shape != Y.shape:
        raise ValueError("Output predictions and targets must have the same shape.")

    m = X.shape[0]

    # --------------------------------
    # 1. Output layer gradients
    # --------------------------------

    dZ2 = (A2 - Y) / m

    dW2 = A1.T @ dZ2

    db2 = np.sum(dZ2, axis=0, keepdims=True)

    # --------------------------------
    # 2. Hidden layer gradients
    # --------------------------------

    dA1 = dZ2 @ W2.T

    dZ1 = dA1 * relu_derivative(Z1)

    dW1 = X.T @ dZ1

    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return {
        "dW1": dW1,
        "db1": db1,
        "dW2": dW2,
        "db2": db2,
    }
