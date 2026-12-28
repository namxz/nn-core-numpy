"""Version 2 export and the engine's integer evaluation."""

import os
import struct
import tempfile
import unittest

import numpy as np

from export_perspective import export_v2, load_v2
from export_weights import MAGIC_HEADER
from nn.encode import MIRROR, PADDING, encode_fens
from nn.perspective import SCALE, PerspectiveNetwork
from nn.quantise import quantised_evaluate, round_half_away
from tests.positions import random_boards


def pad(*features):
    return np.array([*features] + [PADDING] * (32 - len(features)), dtype=np.uint16)


class TestQuantise(unittest.TestCase):

    def test_rounding_is_half_away_from_zero(self):
        np.testing.assert_array_equal(round_half_away([2.5, -2.5, 0.5, -0.5, 1.4, -1.4]),
                                      [3, -3, 1, -1, 1, -1])

    def test_hand_computed_scores(self):
        a, c = 10, 200
        W1 = np.zeros((768, 1))
        W1[a] = 0.5            # 127.5 -> 128
        W1[MIRROR[a]] = -0.1   # -25.5 -> -26
        W1[c] = 1.0            # 255
        network = PerspectiveNetwork(hidden=1, xp=np, dtype=np.float64)
        network.set_parameters({"W1": W1, "b1": [0.2],             # 51
                                "W2": [[1.0], [-0.5]],             # 64, -32
                                "b2": [0.1]})                      # 1632

        # acc 179, 25: (179²·64 - 25²·32) / 255 = 7963; (7963+1632)·400/16320 = 235
        self.assertEqual(quantised_evaluate(network, pad(a)), 235)
        # acc 25, 179: -985312/255 = -3863.97 -> -3863; -892400/16320 = -54.7 -> -54
        self.assertEqual(quantised_evaluate(network, pad(MIRROR[a])), -54)
        # acc 434 clips to 255, other side 25: 16241; 7149200/16320 = 438
        self.assertEqual(quantised_evaluate(network, pad(a, c)), 438)
        np.testing.assert_array_equal(
            quantised_evaluate(network, np.stack([pad(a), pad(a, c)])), [235, 438])

    def test_scores_stay_below_mate(self):
        network = PerspectiveNetwork(hidden=1, xp=np, dtype=np.float64)
        network.set_parameters({"W1": np.zeros((768, 1)), "b1": [0.0],
                                "W2": [[0.0], [0.0]], "b2": [1000.0]})
        self.assertEqual(quantised_evaluate(network, pad(0)), 89_999)

    def test_agrees_with_float(self):
        indices = encode_fens([b.fen() for b in random_boards(500, seed=4)])
        network = PerspectiveNetwork(hidden=256, xp=np)
        output, _ = network.forward(indices)
        difference = quantised_evaluate(network, indices) - SCALE * output[:, 0]
        # Rounding W2 to 1/64 dominates: about 5 cp on average over 512 weights
        self.assertLess(np.abs(difference).mean(), 8)
        self.assertLess(np.abs(difference).max(), 40)

    def test_export_layout_and_reload(self):
        network = PerspectiveNetwork(hidden=256, seed=5, xp=np)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "weights.bin")
            export_v2(network, path)
            self.assertEqual(os.path.getsize(path), 8 + 4 * (768 * 256 + 256 + 512 + 1))
            with open(path, "rb") as f:
                self.assertEqual(struct.unpack("<II", f.read(8)), (MAGIC_HEADER, 2))
                first = struct.unpack("<2f", f.read(8))
                f.seek(-4 * 513, os.SEEK_END)
                last = struct.unpack("<513f", f.read())
            self.assertEqual(first, (network.W1[0, 0], network.W1[0, 1]))  # row-major
            # The output layer is stored in centipawns
            np.testing.assert_array_equal(np.float32(last[:512]),
                                          np.float32(network.W2.ravel() * np.float64(SCALE)))
            self.assertEqual(last[512], np.float32(network.b2[0] * np.float64(SCALE)))
            loaded = load_v2(path)
        for name, value in network.parameters().items():
            np.testing.assert_allclose(getattr(loaded, name), value, rtol=1e-7, err_msg=name)
        indices = encode_fens([b.fen() for b in random_boards(200, seed=6)])
        np.testing.assert_array_equal(quantised_evaluate(loaded, indices),
                                      quantised_evaluate(network, indices))
        with self.assertRaises(ValueError):
            export_v2(PerspectiveNetwork(hidden=8, xp=np), path)


if __name__ == "__main__":
    unittest.main()
