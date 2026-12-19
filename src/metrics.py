
"""Evaluation metrics implemented using NumPy."""

import numpy as np


def confusion_matrix(
    actual: np.ndarray,
    predicted: np.ndarray,
    num_classes: int = 10,
) -> np.ndarray:
    """Calculate a confusion matrix without scikit-learn."""

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Labels must be one-dimensional.")

    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted labels must have equal lengths.")

    if len(actual) == 0:
        raise ValueError("Labels cannot be empty.")

    if (
        not isinstance(num_classes, int)
        or isinstance(num_classes, bool)
        or num_classes <= 0
    ):
        raise ValueError("num_classes must be a positive integer.")

    if not np.issubdtype(actual.dtype, np.integer):
        raise ValueError("Actual labels must be integers.")

    if not np.issubdtype(predicted.dtype, np.integer):
        raise ValueError("Predicted labels must be integers.")

    if (
        np.any(actual < 0)
        or np.any(actual >= num_classes)
        or np.any(predicted < 0)
        or np.any(predicted >= num_classes)
    ):
        raise ValueError("Labels must be within the valid class range.")

    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    np.add.at(matrix, (actual, predicted), 1)

    return matrix


def calculate_accuracy(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    """Calculate overall prediction accuracy."""

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Labels must be one-dimensional.")

    if actual.shape != predicted.shape:
        raise ValueError("Label arrays must have equal lengths.")

    if len(actual) == 0:
        raise ValueError("Labels cannot be empty.")

    return float(np.mean(actual == predicted) * 100)


def classification_metrics(
    matrix: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Calculate precision, recall and F1-score for each class."""

    matrix = np.asarray(matrix)

    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[0] != matrix.shape[1]
    ):
        raise ValueError("Confusion matrix must be a non-empty square matrix.")

    if (
        not np.issubdtype(matrix.dtype, np.integer)
        or np.any(matrix < 0)
    ):
        raise ValueError("Confusion matrix must contain non-negative integers.")

    true_positives = np.diag(matrix).astype(float)

    false_positives = np.sum(matrix, axis=0) - true_positives

    false_negatives = np.sum(matrix, axis=1) - true_positives

    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives

    precision = np.divide(
        true_positives,
        precision_denominator,
        out=np.zeros_like(true_positives),
        where=precision_denominator != 0,
    )

    recall = np.divide(
        true_positives,
        recall_denominator,
        out=np.zeros_like(true_positives),
        where=recall_denominator != 0,
    )

    f1_score = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1_score)),
    }
