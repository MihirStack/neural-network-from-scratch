
"""Tests for handwritten digit image preprocessing."""

import numpy as np
import pytest

from PIL import Image, ImageDraw

from src.image_preprocessing import (
    preprocess_image,
    center_by_mass
)


def create_test_digit(path, background=0, foreground=255):
    """Create a simple digit-like test image."""

    image = Image.new("L", (100, 100), color=background)
    draw = ImageDraw.Draw(image)

    draw.line(
        [(50, 15), (50, 85)],
        fill=foreground,
        width=12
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
        foreground=0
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


def test_center_by_mass_moves_digit_toward_center():
    pixels = np.zeros((28, 28), dtype=np.uint8)

    # Create a white block away from the center.
    pixels[2:8, 2:8] = 255

    image = Image.fromarray(pixels)

    centered = center_by_mass(image)

    result = np.asarray(centered, dtype=np.float32)

    rows, columns = np.indices(result.shape)

    total_mass = np.sum(result)

    center_x = np.sum(columns * result) / total_mass
    center_y = np.sum(rows * result) / total_mass

    assert abs(center_x - 13.5) <= 1
    assert abs(center_y - 13.5) <= 1


def test_center_by_mass_keeps_blank_image_blank():
    image = Image.new("L", (28, 28), color=0)

    centered = center_by_mass(image)

    assert np.sum(np.asarray(centered)) == 0
