
"""Tests for handwritten digit image preprocessing."""

import numpy as np
import pytest

from PIL import Image, ImageDraw

from src.image_preprocessing import preprocess_image


def create_test_digit(path, background=0, foreground=255):
    """Create a simple test image containing a digit-like shape."""

    image = Image.new("L", (100, 100), color=background)
    draw = ImageDraw.Draw(image)

    draw.line(
        [(50, 15), (50, 85)],
        fill=foreground,
        width=12,
    )

    image.save(path)


def test_preprocessed_image_shape(tmp_path):
    image_path = tmp_path / "digit.png"
    create_test_digit(image_path)

    result = preprocess_image(image_path)

    assert result.shape == (1, 784)


def test_pixel_values_are_normalized(tmp_path):
    image_path = tmp_path / "digit.png"
    create_test_digit(image_path)

    result = preprocess_image(image_path)

    assert np.all(result >= 0)
    assert np.all(result <= 1)


def test_white_background_is_supported(tmp_path):
    image_path = tmp_path / "digit.png"

    create_test_digit(
        image_path,
        background=255,
        foreground=0,
    )

    result = preprocess_image(image_path)

    assert result.shape == (1, 784)
    assert np.max(result) > 0


def test_missing_image_raises_error(tmp_path):
    image_path = tmp_path / "missing.png"

    with pytest.raises(FileNotFoundError):
        preprocess_image(image_path)


def test_blank_image_raises_error(tmp_path):
    image_path = tmp_path / "blank.png"

    Image.new("L", (100, 100), color=0).save(image_path)

    with pytest.raises(ValueError):
        preprocess_image(image_path)
