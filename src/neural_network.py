
"""Neural network initialization and forward propagation."""

import numpy as np

from src.activations import relu


class NeuralNetwork:
    """A fully connected neural network for digit classification."""

    def __init__(
        self,
        input_size: int = 784,
        hidden_size: int = 128,
        output_size: int = 10,
        seed: int | None = None,
    ) -> None:
        """Initialize network weights and biases."""

        if not all(
            isinstance(size, int) and not isinstance(size, bool) and size > 0
            for size in (input_size, hidden_size, output_size)
        ):
            raise ValueError("Layer sizes must be positive integers.")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Random number generator
        rng = np.random.default_rng(seed)

        # Hidden layer parameters
        self.W1 = (
            rng.standard_normal((input_size, hidden_size))
            * np.sqrt(2.0 / input_size)
        )
        self.b1 = np.zeros((1, hidden_size))

        # Output layer parameters
        self.W2 = (
            rng.standard_normal((hidden_size, output_size))
            * np.sqrt(1.0 / hidden_size)
        )
        self.b2 = np.zeros((1, output_size))

    def forward_hidden(self, inputs: np.ndarray) -> np.ndarray:
        """Calculate hidden layer output using ReLU."""

        inputs = np.asarray(inputs, dtype=float)

        # Convert a single image into a batch of one
        if inputs.ndim == 1:
            inputs = inputs.reshape(1, -1)

        # Validate input shape
        if inputs.ndim != 2 or inputs.shape[1] != self.input_size:
            raise ValueError(
                f"Expected input shape (batch_size, {self.input_size})."
            )

        if inputs.shape[0] == 0:
            raise ValueError("Input batch cannot be empty.")

        if not np.all(np.isfinite(inputs)):
            raise ValueError("Input must contain only finite values.")

        # Weighted sum
        z1 = inputs @ self.W1 + self.b1

        # Apply ReLU
        a1 = relu(z1)

        return a1

    def softmax(self, values: np.ndarray) -> np.ndarray:
        """Convert output scores into probabilities."""

        values = np.asarray(values, dtype=float)

        if values.ndim != 2 or values.shape[1] != self.output_size:
            raise ValueError(
                f"Expected scores shape (batch_size, {self.output_size})."
            )

        if values.shape[0] == 0:
            raise ValueError("Input batch cannot be empty.")

        if not np.all(np.isfinite(values)):
            raise ValueError("Scores must contain only finite values.")

        # Improve numerical stability
        shifted_values = values - np.max(
            values, axis=1, keepdims=True
        )

        # Exponential values
        exp_values = np.exp(shifted_values)

        # Convert into probabilities
        probabilities = exp_values / np.sum(
            exp_values, axis=1, keepdims=True
        )

        return probabilities

    def forward_output(
        self, hidden_output: np.ndarray
    ) -> np.ndarray:
        """Calculate output layer probabilities using Softmax."""

        hidden_output = np.asarray(hidden_output, dtype=float)

        if (
            hidden_output.ndim != 2
            or hidden_output.shape[1] != self.hidden_size
        ):
            raise ValueError(
                f"Expected hidden output shape (batch_size, "
                f"{self.hidden_size})."
            )

        if hidden_output.shape[0] == 0:
            raise ValueError("Input batch cannot be empty.")

        if not np.all(np.isfinite(hidden_output)):
            raise ValueError("Hidden output must contain finite values.")

        # Output layer weighted sum
        z2 = hidden_output @ self.W2 + self.b2

        # Apply Softmax
        probabilities = self.softmax(z2)

        return probabilities

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """Run complete forward propagation."""

        hidden_output = self.forward_hidden(inputs)

        probabilities = self.forward_output(hidden_output)

        return probabilities

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """Return predicted digit classes."""

        probabilities = self.forward(inputs)

        predictions = np.argmax(probabilities, axis=1)

        return predictions
