
"""Preprocess handwritten digit images for MNIST prediction."""

from pathlib import Path

import numpy as np
from PIL import Image


def preprocess_image(image_path: str | Path) -> np.ndarray:
    """
    Convert an external handwritten digit into MNIST-like format.

    Processing:
    1. Convert to grayscale.
    2. Detect and invert a light background.
    3. Crop around the digit.
    4. Resize while preserving aspect ratio.
    5. Center geometrically on a 28x28 canvas.
    6. Adjust alignment using the center of mass.
    7. Normalize pixel values to [0, 1].

    Returns:
        Array with shape (1, 784).
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # 1. Load grayscale image
    image = Image.open(image_path).convert("L")
    pixels = np.asarray(image, dtype=np.float32)

    if pixels.size == 0:
        raise ValueError("Image cannot be empty.")

    # 2. Detect background brightness
    border = np.concatenate([
        pixels[0, :],
        pixels[-1, :],
        pixels[:, 0],
        pixels[:, -1],
    ])

    # MNIST uses dark background and bright digits
    if np.median(border) > 127:
        pixels = 255.0 - pixels

    # 3. Find digit boundaries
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
        255,
    ).astype(np.uint8)

    digit = Image.fromarray(digit_pixels)

    # 4. Resize while preserving the original aspect ratio
    digit.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # 5. Place the digit on a black 28x28 canvas
    canvas = Image.new("L", (28, 28), color=0)

    x_offset = (28 - digit.width) // 2
    y_offset = (28 - digit.height) // 2

    canvas.paste(digit, (x_offset, y_offset))

    # 6. Calculate center of mass
    canvas_array = np.asarray(canvas, dtype=np.float32)

    total_mass = np.sum(canvas_array)

    if total_mass <= 0:
        raise ValueError("Digit image contains no visible pixels.")

    y_coordinates, x_coordinates = np.indices((28, 28))

    center_x = np.sum(x_coordinates * canvas_array) / total_mass
    center_y = np.sum(y_coordinates * canvas_array) / total_mass

    # Target center of a 28x28 image
    target_x = 13.5
    target_y = 13.5

    shift_x = int(round(target_x - center_x))
    shift_y = int(round(target_y - center_y))

    # Translate without wrapping pixels around image edges
    aligned = canvas.transform(
        (28, 28),
        Image.Transform.AFFINE,
        (1, 0, -shift_x, 0, 1, -shift_y),
        resample=Image.Resampling.BICUBIC,
        fillcolor=0,
    )

    # 7. Normalize pixel values
    normalized = np.asarray(
        aligned,
        dtype=np.float32,
    ) / 255.0

    # 8. Flatten into one row
    return normalized.reshape(1, 784)
