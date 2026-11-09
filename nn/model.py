"""
model.py — Neural Network architecture built entirely in NumPy.

Architecture (matches network.hpp in chess-nn-eval):
  Input:  768 features  (12 piece types x 64 squares, side-to-move POV)
  Hidden: 128 neurons   (ReLU activation)
  Output: 1 neuron      (centipawns, side-to-move POV, linear activation)

Forward pass:
  hidden = ReLU(X @ W1 + b1)      shape: (batch, 128)
  output = hidden @ W2 + b2        shape: (batch, 1)

Loss: Mean Squared Error (MSE) between predicted and target centipawns.

Weights are stored as:
  W1: (768, 128) float32
  b1: (128,)     float32
  W2: (128,  1)  float32
  b2: (  1,)     float32
"""

import numpy as np

INPUT_FEATURES = 768
HIDDEN_NEURONS = 128
OUTPUT_NEURONS = 1


class Network:
    """
    Lightweight two-layer neural network trained with mini-batch gradient descent.
    All operations are plain NumPy — no external deep learning frameworks.
    """

    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed)

        # He initialisation for ReLU layers: scale = sqrt(2 / fan_in)
        self.W1 = rng.standard_normal((INPUT_FEATURES, HIDDEN_NEURONS)).astype(np.float32) \
                  * np.sqrt(2.0 / INPUT_FEATURES)
        self.b1 = np.zeros(HIDDEN_NEURONS, dtype=np.float32)

        self.W2 = rng.standard_normal((HIDDEN_NEURONS, OUTPUT_NEURONS)).astype(np.float32) \
                  * np.sqrt(2.0 / HIDDEN_NEURONS)
        self.b2 = np.zeros(OUTPUT_NEURONS, dtype=np.float32)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Args:
            X: float32 array of shape (batch_size, 768)

        Returns:
            (output, hidden_activated)
            output:           (batch_size, 1)  — raw centipawn predictions
            hidden_activated: (batch_size, 128) — post-ReLU hidden activations
                              (cached for use in backward pass)
        """
        pre_activation = X @ self.W1 + self.b1        # (batch, 128)
        hidden = np.maximum(0.0, pre_activation)       # ReLU: (batch, 128)
        output = hidden @ self.W2 + self.b2            # (batch, 1)
        return output, hidden

    # ------------------------------------------------------------------
    # Backward pass (MSE loss)
    # ------------------------------------------------------------------

    def backward(self, X: np.ndarray, hidden: np.ndarray,
                 output: np.ndarray, targets: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes gradients of MSE loss with respect to all weights.

        MSE = mean((output - targets)^2)
        d(MSE)/d(output) = 2 * (output - targets) / batch_size

        Args:
            X:       (batch, 768)   — input features (same as forward)
            hidden:  (batch, 128)   — cached post-ReLU activations from forward()
            output:  (batch, 1)     — predicted scores from forward()
            targets: (batch, 1)     — target centipawn scores

        Returns:
            (dW1, db1, dW2, db2) — gradients matching shapes of W1, b1, W2, b2
        """
        batch_size = X.shape[0]

        # --- Output layer gradients ---
        d_output = 2.0 * (output - targets) / batch_size   # (batch, 1)
        dW2 = hidden.T @ d_output                           # (128, 1)
        db2 = d_output.sum(axis=0)                          # (1,)

        # --- Hidden layer gradients (through ReLU) ---
        d_hidden = d_output @ self.W2.T                     # (batch, 128)
        d_hidden[hidden <= 0] = 0.0                         # ReLU derivative: 0 where input <= 0

        dW1 = X.T @ d_hidden                               # (768, 128)
        db1 = d_hidden.sum(axis=0)                          # (128,)

        return dW1, db1, dW2, db2

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    @staticmethod
    def mse_loss(output: np.ndarray, targets: np.ndarray) -> float:
        """Mean Squared Error loss."""
        return float(np.mean((output - targets) ** 2))

    # ------------------------------------------------------------------
    # Serialisation helpers (used by export_weights.py)
    # ------------------------------------------------------------------

    def save_numpy(self, path: str) -> None:
        """Save weights in NumPy .npz format for checkpointing during training."""
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)
        print(f"[Model] Checkpoint saved to '{path}'")

    def load_numpy(self, path: str) -> None:
        """Load weights from a NumPy .npz checkpoint."""
        data = np.load(path)
        self.W1 = data["W1"].astype(np.float32)
        self.b1 = data["b1"].astype(np.float32)
        self.W2 = data["W2"].astype(np.float32)
        self.b2 = data["b2"].astype(np.float32)
        print(f"[Model] Checkpoint loaded from '{path}'")

