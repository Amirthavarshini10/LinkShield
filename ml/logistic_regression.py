
import numpy as np
from scipy.sparse import issparse


class LogisticRegression:
    """Binary Logistic Regression implemented using NumPy and SciPy."""

    def __init__(
        self,
        learning_rate=0.1,
        epochs=1000,
        regularization=0.01,
        class_weight="balanced"
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.regularization = regularization
        self.class_weight = class_weight

        self.weights = None
        self.bias = 0.0

    def sigmoid(self, z):
        """Convert scores into probabilities."""

        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        """Train using sparse-aware batch gradient descent."""

        if not issparse(X):
            X = np.asarray(X, dtype=float)

        X = X.astype(float, copy=False)
        y = np.asarray(y, dtype=float).ravel()

        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError(
                "Training features must be a non-empty matrix."
            )

        if len(y) != X.shape[0]:
            raise ValueError(
                "Feature and label counts must match."
            )

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError(
                "Labels must contain only 0 and 1."
            )

        classes, counts = np.unique(y, return_counts=True)

        if len(classes) != 2:
            raise ValueError(
                "Training data must contain both classes."
            )

        # Calculate class weights
        if self.class_weight == "balanced":

            class_weights = {
                int(label): len(y) / (2 * count)
                for label, count in zip(classes, counts)
            }

        elif self.class_weight is None:

            class_weights = {
                0: 1.0,
                1: 1.0
            }

        elif isinstance(self.class_weight, dict):

            class_weights = self.class_weight

        else:
            raise ValueError(
                "Invalid class_weight setting."
            )

        sample_weights = np.array(
            [
                class_weights[int(label)]
                for label in y
            ],
            dtype=float
        )

        weight_sum = np.sum(sample_weights)

        self.weights = np.zeros(
            X.shape[1],
            dtype=float
        )

        self.bias = 0.0

        for _ in range(self.epochs):

            linear_output = np.asarray(
                X @ self.weights
            ).ravel() + self.bias

            predictions = self.sigmoid(linear_output)

            errors = (
                (predictions - y) * sample_weights
            )

            dw = np.asarray(
                X.T @ errors
            ).ravel() / weight_sum

            dw += (
                self.regularization * self.weights
            )

            db = np.sum(errors) / weight_sum

            self.weights -= (
                self.learning_rate * dw
            )

            self.bias -= (
                self.learning_rate * db
            )

        return self

    def predict_proba(self, X):
        """Return scam probabilities."""

        if self.weights is None:
            raise ValueError(
                "Train the model before prediction."
            )

        if not issparse(X):
            X = np.asarray(X, dtype=float)

        linear_output = np.asarray(
            X @ self.weights
        ).ravel() + self.bias

        return self.sigmoid(linear_output)

    def predict(self, X):
        """Return binary predictions: 0 or 1."""

        probabilities = self.predict_proba(X)

        return (
            probabilities >= 0.5
        ).astype(int)
