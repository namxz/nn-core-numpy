"""
trainer.py — Mini-batch SGD with Adam optimiser for the chess NN evaluator.

Adam (Adaptive Moment Estimation) is used instead of plain SGD because:
  - It adapts the learning rate per-weight automatically.
  - It converges much faster on sparse inputs like chess feature vectors
    (most of the 768 features are 0 for any given position).
  - It is robust to hyperparameter choice for first-time training runs.

Training data format:
  features: np.ndarray of shape (N, 768), dtype float32
  targets:  np.ndarray of shape (N, 1),   dtype float32
            Values are centipawns from the side-to-move's POV,
            clamped to [-2000, 2000] to prevent huge material imbalance
            positions from dominating the gradient.
"""

import numpy as np
from nn.model import Network


# Centipawn clamp: positions with eval beyond +-2000 cp are essentially decided.
# Training on them adds noise more than signal.
CP_CLAMP = 2000.0


class Trainer:
    """
    Wraps a Network and trains it with Adam optimisation.
    """

    def __init__(self, model: Network, learning_rate: float = 1e-3,
                 beta1: float = 0.9, beta2: float = 0.999,
                 epsilon: float = 1e-8):
        self.model = model
        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = epsilon

        # Adam moment estimates (initialised to zero)
        self.m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self._params().items()}
        self.t = 0  # Step counter for bias correction

    def _params(self) -> dict:
        return {"W1": self.model.W1, "b1": self.model.b1,
                "W2": self.model.W2, "b2": self.model.b2}

    def _grads(self, dW1, db1, dW2, db2) -> dict:
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def step(self, grads: dict) -> None:
        """
        Applies one Adam parameter update given a dictionary of gradients.
        """
        self.t += 1
        for key, grad in grads.items():
            # Update biased first and second moment estimates
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grad
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (grad ** 2)

            # Bias-corrected estimates
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)

            # Apply update
            param = getattr(self.model, key)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def train_epoch(self, features: np.ndarray, targets: np.ndarray,
                    batch_size: int = 1024) -> float:
        """
        Runs one full epoch over the dataset, returning the average MSE loss.

        Args:
            features:   (N, 768) float32 — input feature vectors
            targets:    (N, 1)   float32 — target centipawn scores (clamped)
            batch_size: number of samples per mini-batch

        Returns:
            Average MSE loss across all mini-batches in this epoch.
        """
        N = features.shape[0]
        indices = np.random.permutation(N)
        total_loss = 0.0
        num_batches = 0

        for start in range(0, N, batch_size):
            batch_idx = indices[start: start + batch_size]
            X_batch = features[batch_idx]                            # (B, 768)
            y_batch = targets[batch_idx]                             # (B, 1)

            # Forward pass
            output, hidden = self.model.forward(X_batch)

            # Loss
            loss = self.model.mse_loss(output, y_batch)
            total_loss += loss
            num_batches += 1

            # Backward pass
            dW1, db1, dW2, db2 = self.model.backward(X_batch, hidden, output, y_batch)

            # Adam update
            self.step(self._grads(dW1, db1, dW2, db2))

        return total_loss / num_batches

