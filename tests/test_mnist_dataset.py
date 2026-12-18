
import numpy as np

from src.data_loader import load_mnist


def test_mnist_dataset_shapes():
    X_train, y_train, X_test, y_test = load_mnist()

    assert X_train.shape == (784, 60000)
    assert y_train.shape == (60000,)

    assert X_test.shape == (784, 10000)
    assert y_test.shape == (10000,)


def test_pixel_normalization():
    X_train, _, X_test, _ = load_mnist()

    assert X_train.min() >= 0.0
    assert X_train.max() <= 1.0

    assert X_test.min() >= 0.0
    assert X_test.max() <= 1.0


def test_digit_labels():
    _, y_train, _, y_test = load_mnist()

    assert np.all((y_train >= 0) & (y_train <= 9))
    assert np.all((y_test >= 0) & (y_test <= 9))
