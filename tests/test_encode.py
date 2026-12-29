"""The vectorised encoder must agree with features.py and python-chess."""

import unittest

import chess
import numpy as np

from nn.encode import MIRROR, PADDING, encode_fens
from nn.features import board_to_features
from tests.positions import random_boards

try:
    import pyarrow as pa
except ImportError:
    pa = None


def dense(indices: np.ndarray) -> np.ndarray:
    features = np.zeros((len(indices), PADDING + 1), dtype=np.float32)
    features[np.arange(len(indices))[:, None], indices] = 1
    return features[:, :PADDING]


class TestEncode(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.boards = random_boards(3000)
        cls.fens = [board.fen() for board in cls.boards]
        cls.expected = np.stack([board_to_features(board) for board in cls.boards])

    def test_matches_features_py(self):
        indices = encode_fens(self.fens)
        self.assertEqual(indices.dtype, np.uint16)
        self.assertEqual(indices.shape, (len(self.fens), 32))
        np.testing.assert_array_equal(dense(indices), self.expected)
        # Each active feature appears once, the rest is padding
        np.testing.assert_array_equal((indices != PADDING).sum(axis=1),
                                      self.expected.sum(axis=1))

    def test_four_fields_and_bytes(self):
        short = [" ".join(fen.split()[:4]) for fen in self.fens]
        np.testing.assert_array_equal(encode_fens(np.array(short, dtype="S")),
                                      encode_fens(self.fens))

    @unittest.skipIf(pa is None, "pyarrow not installed")
    def test_pyarrow_input(self):
        expected = encode_fens(self.fens[5:50])
        for kind in (pa.string(), pa.large_string()):
            array = pa.array(self.fens, type=kind).slice(5, 45)
            np.testing.assert_array_equal(encode_fens(array), expected)

    def test_mirror_is_the_opponent_view(self):
        self.assertEqual(MIRROR.shape, (769,))
        self.assertEqual(MIRROR[PADDING], PADDING)
        np.testing.assert_array_equal(MIRROR[MIRROR], np.arange(769))
        flipped = []
        for board in self.boards[:200]:
            other = board.copy()
            other.turn = not other.turn
            flipped.append(other.fen())
        np.testing.assert_array_equal(dense(MIRROR[encode_fens(self.fens[:200])]),
                                      dense(encode_fens(flipped)))

    def test_bad_input(self):
        for fen in ("8/8/8/8/8/8/8/8", "PPPPPPPP/PPPPPPPP/PPPPPPPP/PPPPPPPP/P7/8/8/8 w - -"):
            with self.assertRaises(ValueError):
                encode_fens([chess.STARTING_FEN, fen])


if __name__ == "__main__":
    unittest.main()
