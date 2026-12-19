
"""Tests for model evaluation metrics."""

import numpy as np
import pytest

from src.metrics import (
    confusion_matrix,
    calculate_accuracy,
    classification_metrics,
)


def test_confusion_matrix():
    actual = np.array([0, 1, 2, 1, 0])
    predicted = np.array([0, 2, 2, 1, 0])

    matrix = confusion_matrix(actual, predicted, num_classes=3)

    expected = np.array([
        [2, 0, 0],
        [0, 1, 1],
        [0, 0, 1],
    ])

    np.testing.assert_array_equal(matrix, expected)


def test_confusion_matrix_total():
    actual = np.array([0, 1, 2, 1, 0])
    predicted = np.array([0, 2, 2, 1, 0])

    matrix = confusion_matrix(actual, predicted, num_classes=3)

    assert np.sum(matrix) == len(actual)


def test_accuracy():
    actual = np.array([0, 1, 2, 3])
    predicted = np.array([0, 1, 2, 0])

    accuracy = calculate_accuracy(actual, predicted)

    assert accuracy == 75.0


def test_perfect_accuracy():
    actual = np.array([0, 1, 2, 3])

    accuracy = calculate_accuracy(actual, actual)

    assert accuracy == 100.0


def test_classification_metrics():
    matrix = np.array([
        [2, 0],
        [1, 1],
    ])

    metrics = classification_metrics(matrix)

    np.testing.assert_allclose(
        metrics["precision"],
        np.array([2 / 3, 1.0]),
    )

    np.testing.assert_allclose(
        metrics["recall"],
        np.array([1.0, 0.5]),
    )

    np.testing.assert_allclose(
        metrics["f1_score"],
        np.array([0.8, 2 / 3]),
    )


def test_empty_labels():
    with pytest.raises(ValueError):
        calculate_accuracy(
            np.array([], dtype=int),
            np.array([], dtype=int),
        )


def test_confusion_matrix_invalid_labels():
    actual = np.array([0, 5])
    predicted = np.array([0, 1])

    with pytest.raises(ValueError):
        confusion_matrix(actual, predicted, num_classes=3)


def test_invalid_confusion_matrix_shape():
    with pytest.raises(ValueError):
        classification_metrics(np.array([1, 2, 3]))
