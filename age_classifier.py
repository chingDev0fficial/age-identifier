from pathlib import Path
import numpy as np

from core import ActivationFunction, LossFunction

class AgeClassifier(ActivationFunction, LossFunction):
    AGE_FEATURES = 31 * 31 * 8

    def __init__(self,
                 input_size: int,
                 hidden_size1: int,
                 hidden_size2: int,
                 output_size: int,
                 learning_rate: float = 0.1):
        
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

    def _outputs(self, X):
        if self.age_mode:
            if X.ndim != 3 or X.shape[1:] != (64, 64):
                raise ValueError("Expected grayscale images shaped (batch, 64, 64)")
            windows = np.lib.stride_tricks.sliding_window_view(X, (3, 3), axis=(1, 2))
            self.patches = windows[:, ::2, ::2]
            self.conv_z = np.einsum("bhwij,fij->bhwf", self.patches, self.conv_weights)
            self.conv_z += self.conv_bias
            X = np.maximum(self.conv_z, 0).reshape(len(X), self.AGE_FEATURES)
        self.features = X
        Z1 = self.features @ self.W1 + self.b1
        self.A1 = self.sigmoid(Z1) # activation 1
    
        Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = self.sigmoid(Z2)
    
        Z3 = self.A2 @ self.W3 + self.b3
        self.A3 = Z3 if self.age_mode else self.softmax(Z3)
        return self.A3

    def _age_error(self, ages):
        ages = np.asarray(ages)
        if ages.shape != self.A3.shape:
            raise ValueError(f"Expected ages shaped {self.A3.shape}, got {ages.shape}")
        return self.A3 - ages

    def forward(self, X, y_true):
        """Return MSE and MAE in age mode, cross-entropy and accuracy for classes."""
        self._outputs(X)
        if self.age_mode:
            error = self._age_error(y_true)
            return np.mean(error ** 2), np.mean(np.abs(error))
    
        # Binary cross-entropy loss
        loss = self.cross_entropy(self.A3, y_true)
    
        # Calculate accuracy
        predictions = np.argmax(self.A3, axis=1)
        accuracy = np.mean(predictions == y_true)
    
        return (loss, accuracy,)

    def backward(self, X, y_true): # takes an activation function A1 and A2

        # Number of samples in the current batch
        m = len(y_true)
    
        # -------------------------
        # OUTPUT LAYER (W3)
        # -------------------------
        
        if self.age_mode:
            dZ3 = 2 * self._age_error(y_true) / m
        else:
            dZ3 = self.A3.copy()
            dZ3[np.arange(m), y_true] -= 1
            dZ3 /= m

        # Calculate gradients for W3 and b3
        dW3 = self.A2.T @ dZ3
        db3 = np.sum(dZ3, axis=0, keepdims=True)
        
        # -------------------------
        # HIDDEN LAYER 2 (W2)
        # -------------------------
        
        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * self.A2 * (1 - self.A2)
    
        dW2 = self.A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)
    
        # -------------------------
        # HIDDEN LAYER 1 (W1)
        # -------------------------
        
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * self.A1 * (1 - self.A1)
    
        dW1 = self.features.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        if self.age_mode:
            d_features = dZ1 @ self.W1.T
            d_conv = d_features.reshape(self.conv_z.shape) * (self.conv_z > 0)
            d_conv_weights = np.einsum("bhwij,bhwf->fij", self.patches, d_conv)
            d_conv_bias = d_conv.sum(axis=(0, 1, 2))
            self.conv_weights -= self.lr * d_conv_weights
            self.conv_bias -= self.lr * d_conv_bias

        # -------------------------
        # UPDATE PARAMETERS
        # -------------------------

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3

    def predict(self, X, y=None):
        if self.age_mode:
            return self._outputs(X)
        # Forward propagation
        loss, accuracy = self.forward(X, y)

        # Get predicted classes for all samples
        predictions = np.argmax(self.A3, axis=1)

        # Get confidence for each prediction
        confidence = self.A3[
            np.arange(len(predictions)),
            predictions
        ] * 100

        return loss, accuracy, predictions, confidence

    def _model_path(self, path):
        if path is not None:
            return Path(path)
        return Path("models/age_classifier.npz" if self.age_mode else "models/multiclass_classifier.npz")

    def save(self, path=None):
        path = self._model_path(path)

        # Create directory if it doesn't exist
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save trained weights and biases
        np.savez_compressed(path, **{name: getattr(self, name) for name in self.parameters})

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

            # Restore trained parameters
            for name in self.parameters:
                setattr(self, name, data[name].copy())

        print(f"Model loaded from {path}")


def age_memberships(ages, teen=(12, 13, 17, 20), young_adult=(17, 20, 29, 35)):
    """Example trapezoids defined by start, plateau start, plateau end, end."""
    ages = np.asarray(ages, dtype=float)

    def trapezoid(points):
        a, b, c, d = points
        if not a < b <= c < d:
            raise ValueError("Membership boundaries must satisfy a < b <= c < d")
        return np.interp(ages, points, [0, 1, 1, 0])

    return {"teen": trapezoid(teen), "young_adult": trapezoid(young_adult)}
