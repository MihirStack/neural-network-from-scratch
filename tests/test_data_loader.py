
import numpy as np

from src.data_loader import one_hot_encode


def test_one_hot_encoding():
    labels = np.array([0, 3, 7, 9])

    result = one_hot_encode(labels)

    assert result.shape == (10, 4)
    assert result[0, 0] == 1
    assert result[3, 1] == 1
    assert result[7, 2] == 1
    assert result[9, 3] == 1


def test_one_hot_columns_sum_to_one():
    labels = np.array([1, 2, 5])

    result = one_hot_encode(labels)

    assert np.all(result.sum(axis=0) == 1)


def test_one_hot_values_are_binary():
    labels = np.array([2, 4, 6])

    result = one_hot_encode(labels)

    assert np.all(np.isin(result, [0.0, 1.0]))
