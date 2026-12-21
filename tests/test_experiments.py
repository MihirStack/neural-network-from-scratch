
"""Tests for model training experiments."""

import numpy as np
import pytest

from src.neural_network import NeuralNetwork
from src.train_experiments import (
    split_validation_data,
    calculate_accuracy,
)


def test_validation_split_has_correct_sizes():
    X = np.zeros((100, 784), dtype=np.float32)
    y = np.zeros(100, dtype=np.int64)

    X_train, y_train, X_val, y_val = split_validation_data(
        X, y, validation_size=20
    )

    assert X_train.shape == (80, 784)
    assert y_train.shape == (80,)
    assert X_val.shape == (20, 784)
    assert y_val.shape == (20,)


def test_validation_split_has_no_shared_samples():
    X = np.arange(100).reshape(100, 1)
    y = np.arange(100)

    X_train, y_train, X_val, y_val = split_validation_data(
        X, y, validation_size=20
    )

    assert len(set(X_train[:, 0]) & set(X_val[:, 0])) == 0
    assert len(set(y_train) & set(y_val)) == 0


def test_validation_split_is_reproducible():
    X = np.arange(100).reshape(100, 1)
    y = np.arange(100)

    first = split_validation_data(X, y, validation_size=20, seed=42)
    second = split_validation_data(X, y, validation_size=20, seed=42)

    for first_array, second_array in zip(first, second):
        np.testing.assert_array_equal(first_array, second_array)


def test_validation_split_rejects_invalid_size():
    X = np.zeros((10, 784))
    y = np.zeros(10, dtype=np.int64)

    with pytest.raises(ValueError):
        split_validation_data(X, y, validation_size=10)


def test_validation_split_rejects_mismatched_samples():
    X = np.zeros((10, 784))
    y = np.zeros(9, dtype=np.int64)

    with pytest.raises(ValueError):
        split_validation_data(X, y)


def test_calculate_accuracy():
    network = NeuralNetwork(seed=42)

    # Force the network to produce valid predictions, then
    # compare its predictions against its own output.
    X = np.zeros((5, 784), dtype=np.float32)
    predictions = network.predict(X)

    accuracy = calculate_accuracy(network, X, predictions)

    assert accuracy == 100.0


def test_calculate_accuracy_rejects_empty_data():
    network = NeuralNetwork(seed=42)

    X = np.empty((0, 784), dtype=np.float32)
    y = np.empty((0,), dtype=np.int64)

    with pytest.raises(ValueError):
        calculate_accuracy(network, X, y)
