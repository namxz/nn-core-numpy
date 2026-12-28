"""
quantise.py — The integer evaluation the engine performs, bit for bit.

  w1 = round(W1 * QA), b1 = round(b1 * QA)            int16, per zone
  w2 = round(W2 * QB)                                 int16, per output bucket
  b2 = round(b2 * QA * QB)                            int32, per output bucket
  accumulators                                        int16
  sum = Σ v * v * w2 with v = clip(acc, 0, QA)        int64 (int32 can overflow)
  sum = sum / QA + b2
  score = sum * SCALE / (QA * QB), clamped below the engine's mate scores

Divisions truncate toward zero and weights round half away from zero, both as in
C++ (std::lround). Weights are multiplied in double precision.
"""

from typing import NamedTuple

import numpy as np

from nn.encode import PADDING
from nn.perspective import SCALE, KingViews

QA = 255
QB = 64
MAX_SCORE = 89_999  # Score::MATE_BOUND - 1 in the engine


class Quantised(NamedTuple):
    w1: np.ndarray              # int16 (zones, 768, H)
    b1: np.ndarray              # int16 (H,)
    w2: np.ndarray              # int16 (buckets, 2H)
    b2: np.ndarray              # int32 (buckets,)
    table: np.ndarray | None    # zone table; None: version 2, no mirroring


def round_half_away(values) -> np.ndarray:
    # np.round sends halves to even, C++ std::round does not
    values = np.asarray(values, dtype=np.float64)
    return np.trunc(values + np.copysign(0.5, values))


def _divide(value: np.ndarray, divisor: int) -> np.ndarray:
    # // rounds toward minus infinity, C++ rounds toward zero
    return np.sign(value) * (np.abs(value) // divisor)


def quantise(network) -> Quantised:
    """The engine's integers."""
    p = network.numpy_parameters()
    return Quantised(
        round_half_away(network.merged_w1() * QA).astype(np.int16),
        round_half_away(p["b1"] * np.float64(QA)).astype(np.int16),
        round_half_away(p["W2"].T * np.float64(QB)).astype(np.int16),
        round_half_away(p["b2"] * np.float64(QA * QB)).astype(np.int32),
        network.table)


def quantised_evaluate(network, indices: np.ndarray) -> np.ndarray:
    """
    Centipawns for the side to move, from a network or its Quantised form.
    `indices` is (32,) giving a scalar, or (N, 32) giving an int64 array.
    """
    q = network if isinstance(network, Quantised) else quantise(network)
    indices = np.asarray(indices)
    rows = np.atleast_2d(indices)
    zones, _, hidden = q.w1.shape
    table = np.vstack([q.w1.reshape(-1, hidden), np.zeros((1, hidden), np.int16)])  # padding row
    views = KingViews(q.table, np)

    scores = np.empty(len(rows), dtype=np.int64)
    for start in range(0, len(rows), 1024):  # bounds the (rows, 32, H) temporary
        part = rows[start:start + 1024]
        n = len(part)
        features, zone = views(part)
        at = np.where(features != PADDING, features + zone[:, None] * PADDING, zones * PADDING)
        both = table[at].sum(axis=1, dtype=np.int16) + q.b1
        v = np.clip(np.concatenate([both[:n], both[n:]], axis=1), 0, QA).astype(np.int64)

        count = (part != PADDING).sum(axis=1)
        bucket = np.clip((count - 2) // 4, 0, len(q.b2) - 1)
        total = (v * v * q.w2[bucket]).sum(axis=1)
        total = _divide(total, QA) + q.b2[bucket]
        scores[start:start + 1024] = np.clip(_divide(total * int(SCALE), QA * QB),
                                             -MAX_SCORE, MAX_SCORE)
    return scores[0] if indices.ndim == 1 else scores
