
"""Neural network initialization, forward propagation and training."""

import numpy as np

from src.activations import relu, relu_derivative, softmax
from src.backpropagation import compute_gradients
from src.loss import cross_entropy_loss


class NeuralNetwork:
    """A fully connected neural network for digit classification."""

    def __init__(
        self,
        input_size: int = 784,
        hidden_size: int = 128,
        output_size: int = 10,
        seed: int | None = None,
        learning_rate: float = 0.01,
    ) -> None:

        if not all(
            isinstance(size, int)
            and not isinstance(size, bool)
            and size > 0
            for size in (input_size, hidden_size, output_size)
        ):
            raise ValueError("Layer sizes must be positive integers.")

        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be positive and finite.")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate

        self.rng = np.random.default_rng(seed)

        # Hidden layer
        self.W1 = (
            self.rng.standard_normal((input_size, hidden_size))
            * np.sqrt(2.0 / input_size)
        )
        self.b1 = np.zeros((1, hidden_size))

        # Output layer
        self.W2 = (
            self.rng.standard_normal((hidden_size, output_size))
            * np.sqrt(1.0 / hidden_size)
        )
        self.b2 = np.zeros((1, output_size))

    @property
    def parameters(self) -> dict[str, np.ndarray]:
        """Return network parameters."""

        return {
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
        }

    def _prepare_inputs(self, inputs: np.ndarray) -> np.ndarray:
        """Validate and prepare input data."""

        inputs = np.asarray(inputs, dtype=float)

        if inputs.ndim == 1:
            inputs = inputs.reshape(1, -1)

        if inputs.ndim != 2 or inputs.shape[1] != self.input_size:
            raise ValueError(
                f"Expected input shape (batch_size, {self.input_size})."
            )

        if inputs.shape[0] == 0:
            raise ValueError("Input batch cannot be empty.")

        if not np.all(np.isfinite(inputs)):
            raise ValueError("Input must contain only finite values.")

        return inputs

    def forward_hidden(self, inputs: np.ndarray) -> np.ndarray:
        """Calculate hidden layer output using ReLU."""

        inputs = self._prepare_inputs(inputs)

        z1 = inputs @ self.W1 + self.b1

        return relu(z1)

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

        return softmax(values, axis=1)

    def forward_output(
        self,
        hidden_output: np.ndarray,
    ) -> np.ndarray:
        """Calculate output layer probabilities."""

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

        z2 = hidden_output @ self.W2 + self.b2

        return self.softmax(z2)

    def forward_with_cache(
        self,
        inputs: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Perform forward propagation and save intermediate values."""

        inputs = self._prepare_inputs(inputs)

        z1 = inputs @ self.W1 + self.b1
        a1 = relu(z1)

        z2 = a1 @ self.W2 + self.b2
        a2 = self.softmax(z2)

        cache = {
            "Z1": z1,
            "A1": a1,
            "Z2": z2,
            "A2": a2,
        }

        return a2, cache

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """Run complete forward propagation and return probabilities."""

        probabilities, _ = self.forward_with_cache(inputs)

        return probabilities

    def backward(
        self,
        inputs: np.ndarray,
        targets: np.ndarray,
        cache: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Calculate gradients using backpropagation."""

        inputs = self._prepare_inputs(inputs)

        return compute_gradients(
            inputs,
            targets,
            self.parameters,
            cache,
        )

    def update_parameters(
        self,
        gradients: dict[str, np.ndarray],
    ) -> None:
        """Update weights and biases using gradient descent."""

        for name in ("W1", "b1", "W2", "b2"):
            gradient_name = "d" + name

            if gradient_name not in gradients:
                raise ValueError(f"Missing gradient: {gradient_name}")

            gradient = np.asarray(gradients[gradient_name])

            if gradient.shape != self.parameters[name].shape:
                raise ValueError(
                    f"Incorrect gradient shape for {gradient_name}."
                )

            if not np.all(np.isfinite(gradient)):
                raise ValueError(
                    f"Gradient {gradient_name} must be finite."
                )

        self.W1 -= self.learning_rate * gradients["dW1"]
        self.b1 -= self.learning_rate * gradients["db1"]

        self.W2 -= self.learning_rate * gradients["dW2"]
        self.b2 -= self.learning_rate * gradients["db2"]

    def train_step(
        self,
        inputs: np.ndarray,
        targets: np.ndarray,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Perform one complete training step."""

        inputs = self._prepare_inputs(inputs)

        predictions, cache = self.forward_with_cache(inputs)

        loss = cross_entropy_loss(predictions, targets)

        gradients = self.backward(inputs, targets, cache)

        self.update_parameters(gradients)

        return loss, gradients

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """Return predicted digit classes."""

        probabilities = self.forward(inputs)

        return np.argmax(probabilities, axis=1)
