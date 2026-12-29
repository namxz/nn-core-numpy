"""Perspective network: forward, gradients, clipping and the two backends."""

import unittest

import numpy as np

from nn.backend import get_backend
from nn.encode import MIRROR, PADDING, encode_fens
from nn.perspective import PARAMETERS, SCALE, WEIGHT_LIMIT, PerspectiveNetwork
from tests.positions import random_boards

FENS = [board.fen() for board in random_boards(400, seed=3)[::40]]


def has_cupy() -> bool:
    return get_backend().__name__ == "cupy"


class TestPerspective(unittest.TestCase):

    def setUp(self):
        self.indices = encode_fens(FENS)
        self.cp = np.linspace(-600, 600, len(FENS))

    def test_forward_matches_the_definition(self):
        network = PerspectiveNetwork(hidden=8, xp=np, dtype=np.float64)
        output, _ = network.forward(self.indices)
        for row, value in zip(self.indices, output[:, 0]):
            active = row[row != PADDING]
            acc = np.concatenate([network.W1[view].sum(axis=0) + network.b1
                                  for view in (active, MIRROR[active])])
            expected = np.clip(acc, 0, 1) ** 2 @ network.W2 + network.b2
            self.assertAlmostEqual(value, expected[0], places=10)

    def test_gradients_match_finite_differences(self):
        network = PerspectiveNetwork(hidden=3, seed=1, xp=np, dtype=np.float64)
        network.W1 *= 4  # reach both flat parts of the activation
        _, grads = network.loss_and_gradients(self.indices, self.cp)
        _, (_, acc, _) = network.forward(self.indices)
        self.assertTrue((acc < 0).any() and (acc > 1).any())

        eps = 1e-6
        for name in PARAMETERS:
            values = getattr(network, name)
            numeric = np.zeros_like(values)
            for at in np.ndindex(values.shape):
                kept = values[at]
                values[at] = kept + eps
                above, _ = network.loss_and_gradients(self.indices, self.cp)
                values[at] = kept - eps
                below, _ = network.loss_and_gradients(self.indices, self.cp)
                values[at] = kept
                numeric[at] = (above - below) / (2 * eps)
            np.testing.assert_allclose(grads[name], numeric, atol=1e-8, err_msg=name)
            self.assertTrue(np.abs(numeric).max() > 1e-6, name)

    def test_loss(self):
        network = PerspectiveNetwork(hidden=4, xp=np)
        output, _ = network.forward(self.indices)
        loss, _ = network.loss_and_gradients(self.indices, self.cp)
        expected = np.mean((1 / (1 + np.exp(-output[:, 0]))
                            - 1 / (1 + np.exp(-self.cp / SCALE))) ** 2)
        self.assertAlmostEqual(float(loss), expected, places=6)

    def test_clip_weights(self):
        network = PerspectiveNetwork(hidden=4, xp=np)
        for name in PARAMETERS:
            getattr(network, name)[...] = -5
        network.clip_weights()
        for name in ("W1", "b1", "W2"):
            np.testing.assert_allclose(getattr(network, name), -WEIGHT_LIMIT)
        np.testing.assert_array_equal(network.b2, -5)  # int32 in the engine

    @unittest.skipUnless(has_cupy(), "no cupy with a CUDA device")
    def test_cupy_matches_numpy(self):
        import cupy
        host = PerspectiveNetwork(hidden=16, xp=np)
        device = PerspectiveNetwork(hidden=16, xp=cupy)
        loss, grads = host.loss_and_gradients(self.indices, self.cp)
        device_loss, device_grads = device.loss_and_gradients(self.indices, self.cp)
        self.assertAlmostEqual(float(loss), float(device_loss), places=6)
        for name in PARAMETERS:
            np.testing.assert_allclose(cupy.asnumpy(device_grads[name]), grads[name],
                                       atol=1e-6, err_msg=name)


if __name__ == "__main__":
    unittest.main()
