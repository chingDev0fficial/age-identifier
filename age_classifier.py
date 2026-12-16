from pathlib import Path
from artifacts import atomic
import numpy as np

from core.backend import Backend, array_module, host, memory_guard
from core import ActivationFunction, LossFunction

class AgeClassifier(ActivationFunction, LossFunction):
    AGE_FEATURES = 31 * 31 * 8

    def __init__(self,
                 input_size: int,
                 hidden_size1: int,
                 hidden_size2: int,
                 output_size: int,
                 learning_rate: float = 0.1, *,
                 device: str = "auto", dtype=None):
        self.backend = Backend(device)
        self.xp = self.backend.xp
        self.dtype = np.dtype(dtype if dtype is not None else (
            np.float64 if self.xp is np else np.float32))
        if self.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("Use float32 or float64")
        self.metadata = {}

        self.lr = learning_rate

        self.rng = np.random.default_rng(42)

        # Initialize param
        self.age_mode = output_size == 1
        self.parameters = ("W1", "b1", "W2", "b2", "W3", "b3")
        if self.age_mode:
            if input_size != self.AGE_FEATURES:
                raise ValueError("Use input_size=AgeClassifier.AGE_FEATURES for age regression")
            self.conv_weights = self.rng.normal(0, np.sqrt(2 / 9), (8, 3, 3))
            self.conv_bias = np.zeros(8)
            self.parameters += ("conv_weights", "conv_bias")
            self.W1 = self.rng.normal(0, np.sqrt(1 / input_size), (input_size, hidden_size1))
        else:
            self.W1 = self.rng.uniform(-0.5, 0.5, (input_size, hidden_size1))
        self.b1 = np.zeros((1, hidden_size1))

        self.W2 = self.rng.uniform(-0.5, 0.5, (hidden_size1, hidden_size2))
        self.b2 = np.zeros((1, hidden_size2))

        self.W3 = self.rng.uniform(-0.5, 0.5, (hidden_size2, output_size))
        self.b3 = np.zeros((1, output_size))

        # Same seeded initialization on both devices.
        for name in self.parameters:
            setattr(self, name, self.backend.array(getattr(self, name), self.dtype))

    def _outputs(self, X):
        xp = self.xp
        X = self.backend.array(X, self.dtype)
        if self.age_mode:
            if X.ndim != 3 or X.shape[1:] != (64, 64):
                raise ValueError("Expected grayscale images shaped (batch, 64, 64)")
            # Valid 3x3 windows, stride 2. Last pixel touched is (62, 62).
            b, h, w = X.strides
            self.patches = xp.lib.stride_tricks.as_strided(
                X, shape=(len(X), 31, 31, 3, 3), strides=(b, 2*h, 2*w, h, w))
            # Flatten the contracted ij axes once for both einsum equivalents.
            self.columns = self.patches.reshape(len(X) * 31 * 31, 9)
            z = self.columns @ self.conv_weights.reshape(8, 9).T
            self.conv_z = z.reshape(len(X), 31, 31, 8)
            self.conv_z += self.conv_bias
            X = xp.maximum(self.conv_z, 0).reshape(len(X), self.AGE_FEATURES)
        self.features = X
        Z1 = self.features @ self.W1 + self.b1
        self.A1 = self.sigmoid(Z1) # activation 1

        Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = self.sigmoid(Z2)

        Z3 = self.A2 @ self.W3 + self.b3
        self.A3 = Z3 if self.age_mode else self.softmax(Z3)
        return self.A3

    def _age_error(self, ages):
        ages = self.backend.array(ages, self.dtype)
        if ages.shape != self.A3.shape:
            raise ValueError(f"Expected ages shaped {self.A3.shape}, got {ages.shape}")
        return self.A3 - ages

    @memory_guard
    def forward(self, X, y_true):
        """Return MSE and MAE in age mode, cross-entropy and accuracy for classes."""
        self._outputs(X)
        if self.age_mode:
            error = self._age_error(y_true)
            return self.xp.mean(error ** 2), self.xp.mean(self.xp.abs(error))

        y_true = self.backend.array(y_true)
        loss = self.cross_entropy(self.A3, y_true)

        # Calculate accuracy
        predictions = self.xp.argmax(self.A3, axis=1)
        accuracy = self.xp.mean(predictions == y_true)

        return (loss, accuracy,)

    @memory_guard
    def gradients(self, y_true) -> dict:
        """Manual derivatives before any parameter changes."""

        # Number of samples in the current batch
        m = len(y_true)

        # -------------------------
        # OUTPUT LAYER (W3)
        # -------------------------

        if self.age_mode:
            dZ3 = 2 * self._age_error(y_true) / m
        else:
            dZ3 = self.A3.copy()
            dZ3[self.xp.arange(m), self.backend.array(y_true)] -= 1
            dZ3 /= m

        # Calculate gradients for W3 and b3
        dW3 = self.A2.T @ dZ3
        db3 = self.xp.sum(dZ3, axis=0, keepdims=True)

        # -------------------------
        # HIDDEN LAYER 2 (W2)
        # -------------------------

        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * self.A2 * (1 - self.A2)

        dW2 = self.A1.T @ dZ2
        db2 = self.xp.sum(dZ2, axis=0, keepdims=True)

        # -------------------------
        # HIDDEN LAYER 1 (W1)
        # -------------------------

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * self.A1 * (1 - self.A1)

        dW1 = self.features.T @ dZ1
        db1 = self.xp.sum(dZ1, axis=0, keepdims=True)

        if self.age_mode:
            d_features = dZ1 @ self.W1.T
            d_conv = d_features.reshape(self.conv_z.shape) * (self.conv_z > 0)
            d_conv_weights = (d_conv.reshape(-1, 8).T @ self.columns).reshape(8, 3, 3)
            d_conv_bias = d_conv.sum(axis=(0, 1, 2))
        gradients = dict(W1=dW1, b1=db1, W2=dW2, b2=db2, W3=dW3, b3=db3)
        if self.age_mode:
            gradients.update(conv_weights=d_conv_weights, conv_bias=d_conv_bias)
        return gradients

    @memory_guard
    def backward(self, X, y_true):
        """Apply SGD using the immediately preceding forward pass."""
        for name, grad in self.gradients(y_true).items():
            parameter = getattr(self, name)
            parameter -= self.lr * grad

    @memory_guard
    def predict(self, X, y=None, *, batch_size: int = 128, on_device=False):
        if self.age_mode:
            if batch_size < 1:
                raise ValueError("batch_size must be positive")
            result = self.xp.empty((len(X), 1), dtype=self.dtype)
            for i in range(0, len(X), batch_size):
                result[i:i+batch_size] = self._outputs(X[i:i+batch_size])
            return result if on_device else host(result)
        # Forward propagation
        loss, accuracy = self.forward(X, y)

        # Get predicted classes for all samples
        predictions = self.xp.argmax(self.A3, axis=1)

        # Get confidence for each prediction
        confidence = self.A3[
            self.xp.arange(len(predictions)),
            predictions
        ] * 100

        return tuple(host(v) for v in (loss, accuracy, predictions, confidence))

    def _model_path(self, path):
        if path is not None:
            return Path(path)
        return Path("models/age_classifier.npz" if self.age_mode else "models/multiclass_classifier.npz")

    def save(self, path=None):
        path = self._model_path(path)

        # Create directory if it doesn't exist
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save trained weights and biases
        if not str(path).endswith(".npz"):
            path = Path(str(path) + ".npz")
        with atomic(path, binary=True) as stream:
            np.savez_compressed(stream, **self.metadata,
                                **{name: host(getattr(self, name)) for name in self.parameters})

        print(f"Model saved to {path}")

    def load(self, path=None):
        path = self._model_path(path)
        with np.load(path, allow_pickle=False) as data:
            # Validate architecture compatibility
            for name in self.parameters:
                saved = data[name]
                current = getattr(self, name)

                if saved.shape != current.shape:
                    raise ValueError(
                        f"{name}: expected {current.shape}, "
                        f"got {saved.shape}"
                    )

            self.metadata = {k: data[k] for k in data.files if k not in self.parameters}
            # Restore trained parameters
            for name in self.parameters:
                setattr(self, name, self.backend.array(data[name], self.dtype))

        print(f"Model loaded from {path}")


def age_memberships(ages, teen=(12, 13, 17, 20), young_adult=(17, 20, 29, 35)):
    """Example trapezoids defined by start, plateau start, plateau end, end."""
    xp = array_module(ages)
    ages = xp.asarray(ages, dtype=float)

    def trapezoid(points):
        a, b, c, d = points
        if not a < b <= c < d:
            raise ValueError("Membership boundaries must satisfy a < b <= c < d")
        return xp.clip(xp.minimum((ages - a) / (b - a), (d - ages) / (d - c)), 0, 1)

    return {"teen": trapezoid(teen), "young_adult": trapezoid(young_adult)}
