
import numpy as np
import pytest

from src.activations import relu, relu_derivative, softmax


def test_relu():
    values = np.array([-5, -2, 0, 3, 8])

    result = relu(values)

    expected = np.array([0, 0, 0, 3, 8])

    np.testing.assert_array_equal(result, expected)


def test_relu_derivative():
    values = np.array([-2, 0, 3])

    result = relu_derivative(values)

    expected = np.array([0, 0, 1], dtype=np.float32)

    np.testing.assert_array_equal(result, expected)


def test_softmax_probabilities_sum_to_one():
    values = np.array([[2.0], [1.0], [0.5]])

    result = softmax(values)

    np.testing.assert_allclose(
        result.sum(axis=0),
        [1.0]
    )


def test_softmax_probabilities_are_positive():
    values = np.array([[2.0], [1.0], [0.5]])

    result = softmax(values)

    assert np.all(result > 0)


def test_softmax_large_values():
    values = np.array([[1000.0], [1001.0], [1002.0]])

    result = softmax(values)

    assert np.all(np.isfinite(result))

    np.testing.assert_allclose(
        result.sum(axis=0),
        [1.0]
    )


def test_softmax_empty_input():
    with pytest.raises(ValueError):
        softmax(np.array([]))
