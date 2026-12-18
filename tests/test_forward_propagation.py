
"""Tests for neural network forward propagation."""

import numpy as np
import pytest

from src.neural_network import NeuralNetwork


@pytest.fixture
def network():
    """Create a reproducible neural network."""
    return NeuralNetwork(seed=42)


def test_network_initialization(network):
    """Check weight and bias dimensions."""

    assert network.W1.shape == (784, 128)
    assert network.b1.shape == (1, 128)

    assert network.W2.shape == (128, 10)
    assert network.b2.shape == (1, 10)


def test_hidden_layer_output_shape(network):
    """Check hidden layer output dimensions."""

    inputs = np.random.default_rng(42).random((1, 784))

    output = network.forward_hidden(inputs)

    assert output.shape == (1, 128)


def test_relu_output_non_negative(network):
    """Check that ReLU produces no negative values."""

    inputs = np.random.default_rng(42).random((1, 784))

    output = network.forward_hidden(inputs)

    assert np.all(output >= 0)


def test_single_image_input(network):
    """Check that a single image is supported."""

    inputs = np.random.default_rng(42).random(784)

    output = network.forward_hidden(inputs)

    assert output.shape == (1, 128)


def test_softmax_probabilities(network):
    """Check Softmax output and probability sum."""

    scores = np.array([[2.0, 1.0, 0.5]])

    # This test uses the network's configured 10 output classes.
    scores = np.pad(scores, ((0, 0), (0, 7)))

    probabilities = network.softmax(scores)

    assert probabilities.shape == (1, 10)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )


def test_output_layer_shape(network):
    """Check output layer dimensions."""

    hidden_output = np.random.default_rng(42).random((1, 128))

    output = network.forward_output(hidden_output)

    assert output.shape == (1, 10)


def test_complete_forward_propagation(network):
    """Check complete forward propagation."""

    inputs = np.random.default_rng(42).random((1, 784))

    output = network.forward(inputs)

    assert output.shape == (1, 10)
    assert np.all(output >= 0)
    assert np.all(output <= 1)

    assert np.allclose(output.sum(axis=1), 1.0)


def test_multiple_images(network):
    """Check batch processing."""

    inputs = np.random.default_rng(42).random((5, 784))

    output = network.forward(inputs)

    assert output.shape == (5, 10)

    assert np.allclose(
        output.sum(axis=1),
        np.ones(5)
    )


def test_prediction(network):
    """Check predicted digit classes."""

    inputs = np.random.default_rng(42).random((5, 784))

    predictions = network.predict(inputs)

    assert predictions.shape == (5,)
    assert np.all(predictions >= 0)
    assert np.all(predictions <= 9)


def test_invalid_input_shape(network):
    """Check invalid input dimensions."""

    inputs = np.random.default_rng(42).random((1, 100))

    with pytest.raises(ValueError):
        network.forward_hidden(inputs)


def test_invalid_layer_size():
    """Check invalid network configuration."""

    with pytest.raises(ValueError):
        NeuralNetwork(input_size=0)


def test_empty_input_batch(network):
    """Check empty input rejection."""

    inputs = np.empty((0, 784))

    with pytest.raises(ValueError):
        network.forward(inputs)
