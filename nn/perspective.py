"""
perspective.py — Two-perspective network with a manual backward pass.

  acc_us   = sum(W1[f] for f in features) + b1          (H,)
  acc_them = sum(W1[MIRROR[f]] for f in features) + b1  (H,)
  output   = [act(acc_us), act(acc_them)] @ W2 + b2,    act(x) = clip(x, 0, 1)^2

Both accumulators share W1. output * SCALE is centipawns for the side to move.
Loss = mean((sigmoid(output) - sigmoid(cp / SCALE))^2)

Features are index arrays (B, 32), see encode.py. The same code runs on numpy
and cupy.
"""

import numpy as np

from nn.backend import asnumpy, xp as default_xp
from nn.encode import MIRROR, PADDING

SCALE = 400.0
WEIGHT_LIMIT = 1.98  # the engine's int16 arithmetic relies on this bound
PARAMETERS = ("W1", "b1", "W2", "b2")


class PerspectiveNetwork:

    def __init__(self, hidden: int = 256, seed: int = 42, xp=None, dtype=np.float32):
        self.xp = xp or default_xp
        self.hidden = hidden
        self.dtype = dtype
        rng = np.random.default_rng(seed)

        # About 32 features are summed, so this spreads the accumulators over
        # roughly 0..0.5, inside the range where the activation has a gradient
        self.set_parameters({
            "W1": rng.normal(0.0, 0.05, (PADDING, hidden)),
            "b1": np.full(hidden, 0.25),
            "W2": rng.normal(0.0, 1.0 / np.sqrt(2 * hidden), (2 * hidden, 1)),
            "b2": np.zeros(1),
        })
        self._mirror = self.xp.asarray(MIRROR.astype(np.int32))

    def parameters(self) -> dict:
        return {name: getattr(self, name) for name in PARAMETERS}

    def set_parameters(self, values: dict) -> None:
        for name in PARAMETERS:
            setattr(self, name, self.xp.asarray(values[name], dtype=self.dtype))

    def numpy_parameters(self) -> dict:
        return {name: asnumpy(value) for name, value in self.parameters().items()}

    def forward(self, indices) -> tuple:
        """Returns (output (B, 1), cache for backward)."""
        xp = self.xp
        batch = len(indices)

        # One dense input matrix serves both views: summing W1[MIRROR[f]] over
        # the features is a product with the row-permuted W1. Column 768 takes
        # the padding and meets a row of zeros.
        x = xp.zeros((batch, PADDING + 1), dtype=self.dtype)
        x[xp.arange(batch)[:, None], xp.asarray(indices).astype(xp.int32)] = 1
        padded = xp.concatenate([self.W1, xp.zeros((1, self.hidden), dtype=self.dtype)])
        both = xp.concatenate([padded, padded[self._mirror]], axis=1)    # (769, 2H)
        acc = x @ both + xp.concatenate([self.b1, self.b1])              # (B, 2H)

        activated = xp.clip(acc, 0, 1) ** 2
        output = activated @ self.W2 + self.b2
        return output, (x, acc, activated)

    def loss_and_gradients(self, indices, cp) -> tuple:
        """
        Returns (loss as a 0-d array, gradients). `cp` is (B,) centipawns for the
        side to move. The loss stays on the device so that training need not
        wait for the GPU on every step.
        """
        xp = self.xp
        output, (x, acc, activated) = self.forward(indices)
        predicted = 1 / (1 + xp.exp(-output))
        target = 1 / (1 + xp.exp(-xp.asarray(cp).astype(self.dtype).reshape(-1, 1) / SCALE))
        error = predicted - target
        loss = xp.mean(error ** 2)

        d_output = 2 * error * predicted * (1 - predicted) / len(output)
        dW2 = activated.T @ d_output
        db2 = d_output.sum(axis=0)

        # d/dx clip(x,0,1)^2 is 2x inside (0, 1) and 0 outside
        d_acc = (d_output @ self.W2.T) * xp.where(acc < 1, 2 * xp.clip(acc, 0, 1), 0)
        both = x.T @ d_acc                                               # (769, 2H)
        H = self.hidden
        # The mirror is its own inverse, so it also maps the gradient back
        dW1 = (both[:, :H] + both[self._mirror, H:])[:PADDING]
        db1 = d_acc[:, :H].sum(axis=0) + d_acc[:, H:].sum(axis=0)
        return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def clip_weights(self) -> None:
        # b2 is exempt: the engine keeps it in int32
        for value in (self.W1, self.b1, self.W2):
            self.xp.clip(value, -WEIGHT_LIMIT, WEIGHT_LIMIT, out=value)
