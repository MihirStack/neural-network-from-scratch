
"""Preprocess handwritten digit images for MNIST prediction."""

from pathlib import Path

import numpy as np
from PIL import Image


def center_by_mass(image: Image.Image) -> Image.Image:
    """
    Align a digit using its center of mass.

    The digit's visual center is moved close to
    the center of the 28x28 image.
    """
    pixels = np.asarray(image, dtype=np.float32)

    if pixels.shape != (28, 28):
        raise ValueError("Image must have dimensions 28x28.")

    total_mass = np.sum(pixels)

    if total_mass <= 0:
        return image.copy()

    rows, columns = np.indices(pixels.shape)

    center_x = np.sum(columns * pixels) / total_mass
    center_y = np.sum(rows * pixels) / total_mass

    target_x = 13.5
    target_y = 13.5

    shift_x = int(round(target_x - center_x))
    shift_y = int(round(target_y - center_y))

    # Move pixels without wrapping around image edges.
    shifted = np.zeros_like(pixels)

    source_x_start = max(0, -shift_x)
    source_x_end = min(28, 28 - shift_x)

    source_y_start = max(0, -shift_y)
    source_y_end = min(28, 28 - shift_y)

    destination_x_start = max(0, shift_x)
    destination_x_end = min(28, 28 + shift_x)

    destination_y_start = max(0, shift_y)
    destination_y_end = min(28, 28 + shift_y)

    shifted[
        destination_y_start:destination_y_end,
        destination_x_start:destination_x_end
    ] = pixels[
        source_y_start:source_y_end,
        source_x_start:source_x_end
    ]

    shifted = np.clip(shifted, 0, 255).astype(np.uint8)

    return Image.fromarray(shifted)


def preprocess_image(image_path: str | Path) -> np.ndarray:
    """
    Convert an external handwritten digit into MNIST-like format.

    Processing:
    1. Load and convert to grayscale.
    2. Detect and invert a light background.
    3. Crop around the digit.
    4. Resize while preserving aspect ratio.
    5. Place on a 28x28 canvas.
    6. Align using center of mass.
    7. Normalize pixel values to [0, 1].

    Returns:
        NumPy array with shape (1, 784).
    """
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # 1. Load image as grayscale.
    image = Image.open(image_path).convert("L")
    pixels = np.asarray(image, dtype=np.float32)

    if pixels.size == 0:
        raise ValueError("Image cannot be empty.")

    # 2. Detect background brightness.
    border = np.concatenate([
        pixels[0, :],
        pixels[-1, :],
        pixels[:, 0],
        pixels[:, -1]
    ])

    # MNIST uses a dark background and bright digits.
    if np.median(border) > 127:
        pixels = 255.0 - pixels

    # 3. Find digit boundaries.
    mask = pixels > 30

    if not np.any(mask):
        raise ValueError("No handwritten digit detected in the image.")

    rows, columns = np.where(mask)

    top = rows.min()
    bottom = rows.max() + 1
    left = columns.min()
    right = columns.max() + 1

    digit_pixels = np.clip(
        pixels[top:bottom, left:right],
        0,
        255
    ).astype(np.uint8)

    digit = Image.fromarray(digit_pixels)

    # 4. Resize while preserving aspect ratio.
    digit.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # 5. Place digit on a black 28x28 canvas.
    canvas = Image.new("L", (28, 28), color=0)

    x_offset = (28 - digit.width) // 2
    y_offset = (28 - digit.height) // 2

    canvas.paste(digit, (x_offset, y_offset))

    # 6. Align digit using its center of mass.
    canvas = center_by_mass(canvas)

    # 7. Normalize pixels to [0, 1].
    normalized = np.asarray(
        canvas,
        dtype=np.float32
    ) / 255.0

    # 8. Flatten into one row.
    return normalized.reshape(1, 784)
