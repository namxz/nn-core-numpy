"""
perspective.py — Two-perspective network with a manual backward pass.

  acc_us   = sum(W1[zone_us][f] for f in features_us) + b1        (H,)
  acc_them = sum(W1[zone_them][f] for f in features_them) + b1    (H,)
  output   = [act(acc_us), act(acc_them)] @ W2[:, bucket] + b2[bucket]
  act(x)   = clip(x, 0, 1)^2,  bucket = min(O - 1, (pieces - 2) // 4)

Both accumulators share the weights. output * SCALE is centipawns for the side to
move. Loss = mean((sigmoid(output) - target)^2), with target = sigmoid(cp / SCALE),
or mixed with the game's result.

Without a zone table (weights version 2) there is one zone and no mirroring. With
one (version 3), a view whose own king is on files a-d mirrors the files, and the
king's square picks the zone. With several zones W1[z] = W1 + W1z[z]: the shared
part (a factoriser) learns from every position.

Features are index arrays (B, 32), see encode.py. The same code runs on numpy
and cupy.
"""

import numpy as np

from nn.backend import asnumpy, xp as default_xp
from nn.encode import MIRROR, PADDING

SCALE = 400.0
WEIGHT_LIMIT = 1.98  # the engine's int16 arithmetic relies on this bound
PARAMETERS = ("W1", "b1", "W2", "b2")  # plus W1z when there is more than one zone

# Zone tables are indexed by the mirrored own king: rank * 4 + file - 4 (e..h).
# Four zones: castled corner and centre on ranks 1-2, ranks 3-4, the rest
ZONE_TABLES = {
    1: (0,) * 32,
    4: (1, 1, 0, 0) * 2 + (2,) * 8 + (3,) * 16,
}


class KingViews:
    """Turns stored indices into each side's features and king zone."""

    def __init__(self, table, xp):
        self.xp = xp
        self._mirror = xp.asarray(MIRROR.astype(np.int32))
        self.table = None if table is None else np.array(table, dtype=np.uint8)
        if self.table is not None:
            # By own-king square; entry 64 stands for a board without a king
            flip = np.zeros(65, np.int32)
            zone = np.zeros(65, np.int32)
            for square in range(64):
                flip[square] = 7 if square % 8 < 4 else 0
                zone[square] = self.table[square // 8 * 4 + (square ^ flip[square]) % 8 - 4]
            self._flip, self._zone = xp.asarray(flip), xp.asarray(zone)

    def __call__(self, indices) -> tuple:
        """
        (features (2B, 32), zone (2B,)): first the side to move's views, then the
        opponent's. Padding stays PADDING.
        """
        xp = self.xp
        us = xp.asarray(indices).astype(xp.int32)
        views = xp.concatenate([us, self._mirror[us]])
        if self.table is None:
            return views, xp.zeros(len(views), dtype=xp.int32)
        # The own king is piece 5; with several, the lowest square, as the engine
        king = xp.where(views // 64 == 5, views % 64, 64).min(axis=1)
        views = xp.where(views != PADDING, views ^ self._flip[king][:, None], PADDING)
        return views, self._zone[king]


class PerspectiveNetwork:

    def __init__(self, hidden: int = 256, seed: int = 42, xp=None, dtype=np.float32,
                 table=None, buckets: int = 1):
        self.xp = xp or default_xp
        self.hidden = hidden
        self.dtype = dtype
        self.buckets = buckets
        self._views = KingViews(table, self.xp)
        self.table = self._views.table
        self.zones = 1 if self.table is None else int(self.table.max()) + 1
        self.names = PARAMETERS + (("W1z",) if self.zones > 1 else ())
        rng = np.random.default_rng(seed)

        # About 32 features are summed, so this spreads the accumulators over
        # roughly 0..0.5, inside the range where the activation has a gradient
        values = {
            "W1": rng.normal(0.0, 0.05, (PADDING, hidden)),
            "b1": np.full(hidden, 0.25),
            "W2": np.repeat(rng.normal(0.0, 1.0 / np.sqrt(2 * hidden), (2 * hidden, 1)),
                            buckets, axis=1),
            "b2": np.zeros(buckets),
        }
        if self.zones > 1:
            values["W1z"] = np.zeros((self.zones, PADDING, hidden))
        self.set_parameters(values)

    def parameters(self) -> dict:
        return {name: getattr(self, name) for name in self.names}

    def set_parameters(self, values: dict) -> None:
        for name in self.names:
            setattr(self, name, self.xp.asarray(values[name], dtype=self.dtype))

    def numpy_parameters(self) -> dict:
        return {name: asnumpy(value) for name, value in self.parameters().items()}

    def merged_w1(self) -> np.ndarray:
        """The input weights each zone really uses: (zones, 768, H) in double."""
        merged = asnumpy(self.W1).astype(np.float64)[None]
        return merged + asnumpy(self.W1z) if self.zones > 1 else merged

    def forward(self, indices) -> tuple:
        """Returns (output (B, 1), cache for backward)."""
        xp = self.xp
        batch = len(indices)
        features, zone = self._views(indices)
        rows = xp.arange(2 * batch)

        # Rows are sorted by zone, so that each zone is one dense product over its
        # own rows: the same arithmetic as with a single zone
        if self.zones > 1:
            position = xp.empty(2 * batch, dtype=rows.dtype)
            position[xp.argsort(zone, kind="stable")] = rows
            counts = asnumpy(xp.bincount(zone, minlength=self.zones))
        else:  # Nothing to sort: a full slice reorders without copying
            position, counts = slice(None), np.array([2 * batch])
        ends = np.cumsum(counts)
        slices = [slice(int(end - count), int(end)) for end, count in zip(ends, counts)]

        # Column 768 takes the padding and meets a row of zeros
        x = xp.zeros((2 * batch, PADDING + 1), dtype=self.dtype)
        x[(rows if self.zones == 1 else position)[:, None], features] = 1
        zeros = xp.zeros((1, self.hidden), dtype=self.dtype)
        by_zone = []
        for k, part in enumerate(slices):
            weights = self.W1 + self.W1z[k] if self.zones > 1 else self.W1
            by_zone.append(x[part] @ xp.concatenate([weights, zeros]))
        views = xp.concatenate(by_zone)[position]                          # (2B, H)
        acc = (xp.concatenate([views[:batch], views[batch:]], axis=1)
               + xp.concatenate([self.b1, self.b1]))                       # (B, 2H)

        activated = xp.clip(acc, 0, 1) ** 2
        output = activated @ self.W2 + self.b2                             # (B, O)
        bucket = None
        if self.buckets > 1:
            count = (xp.asarray(indices) != PADDING).sum(axis=1)
            bucket = xp.clip((count - 2) // 4, 0, self.buckets - 1)
            output = output[xp.arange(batch), bucket][:, None]
        return output, ((x, position, slices, bucket), acc, activated)

    def loss_and_gradients(self, indices, cp, result=None, lam: float = 1.0) -> tuple:
        """
        Returns (loss as a 0-d array, gradients). `cp` is (B,) centipawns for the
        side to move, `result` 0 loss, 1 draw, 2 win for it; other values mean
        unknown. The loss stays on the device so that training need not wait for
        the GPU on every step.
        """
        xp = self.xp
        output, ((x, position, slices, bucket), acc, activated) = self.forward(indices)
        predicted = 1 / (1 + xp.exp(-output))
        target = 1 / (1 + xp.exp(-xp.asarray(cp).astype(self.dtype).reshape(-1, 1) / SCALE))
        if result is not None and lam < 1:
            result = xp.asarray(result).reshape(-1, 1)
            mixed = lam * target + (1 - lam) * (result.astype(self.dtype) / 2)
            target = xp.where(result <= 2, mixed, target).astype(self.dtype)
        error = predicted - target
        loss = xp.mean(error ** 2)

        batch = len(output)
        d_output = 2 * error * predicted * (1 - predicted) / batch
        if bucket is not None:  # Only the chosen output of each row has a gradient
            chosen = xp.zeros((batch, self.buckets), dtype=d_output.dtype)
            chosen[xp.arange(batch), bucket] = d_output[:, 0]
            d_output = chosen
        dW2 = activated.T @ d_output
        db2 = d_output.sum(axis=0)

        # d/dx clip(x,0,1)^2 is 2x inside (0, 1) and 0 outside
        d_acc = (d_output @ self.W2.T) * xp.where(acc < 1, 2 * xp.clip(acc, 0, 1), 0)
        H = self.hidden
        d_views = xp.empty((2 * batch, H), dtype=d_acc.dtype)
        d_views[position] = xp.concatenate([d_acc[:, :H], d_acc[:, H:]])
        by_zone = xp.stack([(x[part].T @ d_views[part])[:PADDING] for part in slices])
        db1 = d_acc[:, :H].sum(axis=0) + d_acc[:, H:].sum(axis=0)
        grads = {"W1": by_zone.sum(axis=0), "b1": db1, "W2": dW2, "b2": db2}
        if self.zones > 1:
            grads["W1z"] = by_zone
        return loss, grads

    def clip_weights(self) -> None:
        # b2 is exempt: the engine keeps it in int32
        for value in (self.W1, self.b1, self.W2):
            self.xp.clip(value, -WEIGHT_LIMIT, WEIGHT_LIMIT, out=value)
        if self.zones > 1:  # The limit is on what a zone really uses
            self.W1z += self.W1
            self.xp.clip(self.W1z, -WEIGHT_LIMIT, WEIGHT_LIMIT, out=self.W1z)
            self.W1z -= self.W1


def network_from(arrays, xp=None, dtype=np.float32) -> PerspectiveNetwork:
    """The network a checkpoint holds, with its sizes and zone table."""
    network = PerspectiveNetwork(arrays["b1"].size, xp=xp, dtype=dtype,
                                 table=arrays["table"] if "table" in arrays else None,
                                 buckets=arrays["b2"].size)
    network.set_parameters(arrays)
    return network
