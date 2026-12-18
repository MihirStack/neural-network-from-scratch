
"""
MNIST Dataset Loader
Downloads, reads and preprocesses raw MNIST IDX files.
"""

import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np


# Project root and dataset directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist"

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def download_dataset() -> None:
    """Download the four compressed MNIST dataset files."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for filename in FILES.values():
        file_path = DATA_DIR / filename

        if file_path.exists():
            print(f"Already downloaded: {filename}")
            continue

        url = f"{BASE_URL}/{filename}"
        print(f"Downloading: {filename}")

        try:
            urllib.request.urlretrieve(url, file_path)
            print(f"Downloaded: {filename}")

        except Exception:
            if file_path.exists():
                file_path.unlink()
            raise RuntimeError(
                f"Could not download {filename}. Check your internet connection."
            )


def load_images(file_path: Path) -> np.ndarray:
    """Read MNIST image data from a compressed IDX file."""

    with gzip.open(file_path, "rb") as file:
        magic, count, rows, cols = struct.unpack(
            ">IIII", file.read(16)
        )

        if magic != 2051:
            raise ValueError("Invalid MNIST image file.")

        image_data = np.frombuffer(
            file.read(), dtype=np.uint8
        )

    if image_data.size != count * rows * cols:
        raise ValueError("Image data size does not match its header.")

    return image_data.reshape(count, rows, cols)


def load_labels(file_path: Path) -> np.ndarray:
    """Read MNIST labels from a compressed IDX file."""

    with gzip.open(file_path, "rb") as file:
        magic, count = struct.unpack(">II", file.read(8))

        if magic != 2049:
            raise ValueError("Invalid MNIST label file.")

        labels = np.frombuffer(file.read(), dtype=np.uint8)

    if labels.size != count:
        raise ValueError("Label count does not match its header.")

    return labels


def one_hot_encode(labels: np.ndarray) -> np.ndarray:
    """Convert integer labels into one-hot encoded columns."""

    encoded = np.zeros((10, labels.size), dtype=np.float32)
    encoded[labels, np.arange(labels.size)] = 1.0

    return encoded


def load_mnist():
    """
    Download and load MNIST.

    Returns:
        X_train: (784, 60000), normalized image data
        y_train: (60000,), integer labels
        X_test:  (784, 10000), normalized image data
        y_test:  (10000,), integer labels
    """

    download_dataset()

    train_images = load_images(DATA_DIR / FILES["train_images"])
    train_labels = load_labels(DATA_DIR / FILES["train_labels"])

    test_images = load_images(DATA_DIR / FILES["test_images"])
    test_labels = load_labels(DATA_DIR / FILES["test_labels"])

    if len(train_images) != len(train_labels):
        raise ValueError("Training image and label counts differ.")

    if len(test_images) != len(test_labels):
        raise ValueError("Testing image and label counts differ.")

    # Convert pixels from 0-255 into 0-1.
    X_train = train_images.reshape(-1, 784).T.astype(np.float32) / 255.0
    X_test = test_images.reshape(-1, 784).T.astype(np.float32) / 255.0

    return X_train, train_labels, X_test, test_labels


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()

    print("\nMNIST Dataset Loaded Successfully!")
    print("Training images:", X_train.shape)
    print("Training labels:", y_train.shape)
    print("Testing images:", X_test.shape)
    print("Testing labels:", y_test.shape)
    print("Pixel minimum:", X_train.min())
    print("Pixel maximum:", X_train.max())
    print("First image label:", y_train[0])
