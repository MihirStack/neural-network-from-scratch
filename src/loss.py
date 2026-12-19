
"""Loss functions for neural network training."""

import numpy as np


def cross_entropy_loss(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> float:
    """Calculate average categorical cross-entropy loss."""

    predictions = np.asarray(predictions, dtype=float)
    targets = np.asarray(targets, dtype=float)

    if predictions.ndim != 2 or targets.ndim != 2:
        raise ValueError("Predictions and targets must be 2D arrays.")

    if predictions.shape != targets.shape:
        raise ValueError(
            "Predictions and targets must have the same shape."
        )

    if predictions.shape[0] == 0 or predictions.shape[1] == 0:
        raise ValueError("Input arrays cannot be empty.")

    if not np.all(np.isfinite(predictions)):
        raise ValueError("Predictions must contain finite values.")

    if not np.all(np.isfinite(targets)):
        raise ValueError("Targets must contain finite values.")

    if np.any(predictions < 0) or np.any(predictions > 1):
        raise ValueError("Predictions must be between 0 and 1.")

    if np.any(targets < 0) or np.any(targets > 1):
        raise ValueError("Targets must be between 0 and 1.")

    # Prevent log(0)
    epsilon = 1e-12
    predictions = np.clip(predictions, epsilon, 1.0)

    # Average cross-entropy loss
    loss = -np.sum(targets * np.log(predictions)) / predictions.shape[0]

    return float(loss)
