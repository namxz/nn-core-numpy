"""
quantise.py — The integer evaluation the engine performs, bit for bit.

  w1 = round(W1 * QA), b1 = round(b1 * QA)            int16
  w2 = round(W2 * QB)                                 int16
  b2 = round(b2 * QA * QB)                            int32
  accumulators                                        int16
  sum = Σ v * v * w2 with v = clip(acc, 0, QA)        int64 (int32 can overflow)
  sum = sum / QA + b2
  score = sum * SCALE / (QA * QB), clamped below the engine's mate scores

Divisions truncate toward zero and weights round half away from zero, both as in
C++ (std::lround). Weights are multiplied in double precision.
"""

import numpy as np

from nn.encode import MIRROR
from nn.perspective import SCALE

QA = 255
QB = 64
MAX_SCORE = 89_999  # Score::MATE_BOUND - 1 in the engine


def round_half_away(values) -> np.ndarray:
    # np.round sends halves to even, C++ std::round does not
    values = np.asarray(values, dtype=np.float64)
    return np.trunc(values + np.copysign(0.5, values))


def _divide(value: np.ndarray, divisor: int) -> np.ndarray:
    # // rounds toward minus infinity, C++ rounds toward zero
    return np.sign(value) * (np.abs(value) // divisor)


def quantise(network) -> tuple:
    """(w1, b1, w2, b2) as the engine's integers."""
    p = network.numpy_parameters()
    return (round_half_away(p["W1"] * np.float64(QA)).astype(np.int16),
            round_half_away(p["b1"] * np.float64(QA)).astype(np.int16),
            round_half_away(p["W2"].ravel() * np.float64(QB)).astype(np.int16),
            round_half_away(p["b2"] * np.float64(QA * QB)).astype(np.int32))


def quantised_evaluate(network, indices: np.ndarray) -> np.ndarray:
    """
    Centipawns for the side to move. `indices` is (32,) giving a scalar, or
    (N, 32) giving an int64 array.
    """
    w1, b1, w2, b2 = quantise(network)
    indices = np.asarray(indices)
    rows = np.atleast_2d(indices)
    table = np.vstack([w1, np.zeros((1, w1.shape[1]), np.int16)])  # padding row

    scores = np.empty(len(rows), dtype=np.int64)
    for start in range(0, len(rows), 1024):  # bounds the (rows, 32, H) temporary
        part = rows[start:start + 1024]
        acc = np.concatenate(
            [table[view].sum(axis=1, dtype=np.int16) + b1
             for view in (part, MIRROR[part])], axis=1)
        v = np.clip(acc, 0, QA).astype(np.int64)
        total = _divide((v * v) @ w2.astype(np.int64), QA) + int(b2[0])
        scores[start:start + 1024] = np.clip(_divide(total * int(SCALE), QA * QB),
                                             -MAX_SCORE, MAX_SCORE)
    return scores[0] if indices.ndim == 1 else scores
