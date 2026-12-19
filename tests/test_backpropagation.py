
"""Tests for backpropagation and gradient descent."""

import numpy as np
import pytest

from src.neural_network import NeuralNetwork
from src.loss import cross_entropy_loss


@pytest.fixture
def training_data():
    rng = np.random.default_rng(42)

    X = rng.random((8, 784))

    labels = np.array([0, 1, 2, 3, 4, 5, 6, 7])

    Y = np.zeros((8, 10))
    Y[np.arange(8), labels] = 1

    return X, Y


@pytest.fixture
def network():
    return NeuralNetwork(seed=42, learning_rate=0.01)



def test_loss_is_finite(training_data, network):
    X, Y = training_data

    predictions = network.forward(X)

    loss = cross_entropy_loss(predictions, Y)

    assert np.isfinite(loss)
    assert loss >= 0


def test_gradient_shapes(training_data, network):
    X, Y = training_data

    _, cache = network.forward_with_cache(X)

    gradients = network.backward(X, Y, cache)

    assert gradients["dW1"].shape == (784, 128)
    assert gradients["db1"].shape == (1, 128)
    assert gradients["dW2"].shape == (128, 10)
    assert gradients["db2"].shape == (1, 10)


def test_gradients_are_finite(training_data, network):
    X, Y = training_data

    _, cache = network.forward_with_cache(X)

    gradients = network.backward(X, Y, cache)

    for gradient in gradients.values():
        assert np.all(np.isfinite(gradient))


def test_parameters_update(training_data, network):
    X, Y = training_data

    old_parameters = {
        key: value.copy()
        for key, value in network.parameters.items()
    }

    network.train_step(X, Y)

    for key in old_parameters:
        assert not np.array_equal(
            old_parameters[key],
            network.parameters[key],
        )


def test_train_step_returns_loss_and_gradients(training_data, network):
    X, Y = training_data

    loss, gradients = network.train_step(X, Y)

    assert isinstance(loss, float)
    assert np.isfinite(loss)

    assert "dW1" in gradients
    assert "dW2" in gradients


def test_invalid_learning_rate():
    with pytest.raises(ValueError):
        NeuralNetwork(learning_rate=0)


def test_cross_entropy_rejects_wrong_shapes():
    predictions = np.ones((2, 10)) / 10
    targets = np.ones((3, 10)) / 10

    with pytest.raises(ValueError):
        cross_entropy_loss(predictions, targets)



def test_output_bias_gradient_matches_numerical_gradient(
    training_data,
    network,
):
    X, Y = training_data

    _, cache = network.forward_with_cache(X)

    gradients = network.backward(X, Y, cache)

    analytical_gradient = gradients["db2"][0, 0]

    epsilon = 1e-5
    original_bias = network.b2[0, 0]

    network.b2[0, 0] = original_bias + epsilon
    loss_plus = cross_entropy_loss(network.forward(X), Y)

    network.b2[0, 0] = original_bias - epsilon
    loss_minus = cross_entropy_loss(network.forward(X), Y)

    network.b2[0, 0] = original_bias

    numerical_gradient = (
        loss_plus - loss_minus
    ) / (2 * epsilon)

    np.testing.assert_allclose(
        analytical_gradient,
        numerical_gradient,
        rtol=1e-4,
        atol=1e-6,
    )
