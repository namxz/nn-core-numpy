"""
Unit tests for pure NumPy Network and Adam Trainer.
Verifies forward pass, backpropagation, and parameter optimization.
"""

import os
import unittest
import numpy as np

from nn.model import Network, INPUT_FEATURES, HIDDEN_NEURONS, OUTPUT_NEURONS
from nn.trainer import Trainer


class TestNetwork(unittest.TestCase):

    def setUp(self):
        self.model = Network(seed=123)

    def test_weight_shapes(self):
        self.assertEqual(self.model.W1.shape, (INPUT_FEATURES, HIDDEN_NEURONS))
        self.assertEqual(self.model.b1.shape, (HIDDEN_NEURONS,))
        self.assertEqual(self.model.W2.shape, (HIDDEN_NEURONS, OUTPUT_NEURONS))
        self.assertEqual(self.model.b2.shape, (OUTPUT_NEURONS,))

    def test_forward_pass_shapes_and_relu(self):
        batch_size = 16
        X = np.random.uniform(0, 1, size=(batch_size, INPUT_FEATURES)).astype(np.float32)

        output, hidden = self.model.forward(X)

        self.assertEqual(output.shape, (batch_size, 1))
        self.assertEqual(hidden.shape, (batch_size, HIDDEN_NEURONS))
        # ReLU activation must produce strictly non-negative values
        self.assertTrue(np.all(hidden >= 0.0))

    def test_backward_pass_gradient_shapes(self):
        batch_size = 8
        X = np.random.uniform(0, 1, size=(batch_size, INPUT_FEATURES)).astype(np.float32)
        targets = np.random.uniform(-100, 100, size=(batch_size, 1)).astype(np.float32)

        output, hidden = self.model.forward(X)
        dW1, db1, dW2, db2 = self.model.backward(X, hidden, output, targets)

        self.assertEqual(dW1.shape, self.model.W1.shape)
        self.assertEqual(db1.shape, self.model.b1.shape)
        self.assertEqual(dW2.shape, self.model.W2.shape)
        self.assertEqual(db2.shape, self.model.b2.shape)

    def test_trainer_reduces_loss(self):
        # On a fixed small batch, multiple Adam steps should monotonically reduce loss
        trainer = Trainer(self.model, learning_rate=1e-2)

        batch_size = 32
        X = np.random.binomial(1, 0.05, size=(batch_size, INPUT_FEATURES)).astype(np.float32)
        y = np.random.uniform(-200, 200, size=(batch_size, 1)).astype(np.float32)

        init_out, _ = self.model.forward(X)
        initial_loss = self.model.mse_loss(init_out, y)

        # Run 20 optimisation steps
        for _ in range(20):
            out, hidden = self.model.forward(X)
            grads = self.model.backward(X, hidden, out, y)
            trainer.step(trainer._grads(*grads))

        final_out, _ = self.model.forward(X)
        final_loss = self.model.mse_loss(final_out, y)

        self.assertLess(final_loss, initial_loss)

    def test_checkpoint_save_and_load(self):
        checkpoint_path = "test_chk.npz"
        try:
            self.model.save_numpy(checkpoint_path)

            loaded_model = Network(seed=999)
            loaded_model.load_numpy(checkpoint_path)

            np.testing.assert_allclose(self.model.W1, loaded_model.W1, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(self.model.b1, loaded_model.b1, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(self.model.W2, loaded_model.W2, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(self.model.b2, loaded_model.b2, rtol=1e-5, atol=1e-6)
        finally:
            if os.path.exists(checkpoint_path):
                os.remove(checkpoint_path)


if __name__ == "__main__":
    unittest.main()