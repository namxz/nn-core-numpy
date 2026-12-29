"""Training loop: split, learning, checkpoint and resume, on a tiny data set."""

import contextlib
import io
import os
import tempfile
import unittest

import numpy as np

import train_perspective as trainer
from nn.encode import encode_fens
from tests.positions import random_boards


class TestTrainPerspective(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        indices = encode_fens([b.fen() for b in random_boards(2000, seed=6)])
        own = ((indices < 384).sum(axis=1) - ((indices >= 384) & (indices < 768)).sum(axis=1))
        np.save(os.path.join(cls.directory.name, "indices.npy"), indices)
        np.save(os.path.join(cls.directory.name, "score.npy"), (own * 150).astype(np.int16))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_training(self, name, *extra):
        path = os.path.join(self.directory.name, name)
        args = trainer.build_parser().parse_args(
            ["--data", self.directory.name, "--checkpoint", path, "--backend", "numpy",
             "--format", "2", "--hidden", "8", "--batch-size", "64", "--chunk", "500", "--lr", "1e-2",
             "--epochs", "3", *extra])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            trainer.train(args)
        return dict(np.load(path)), output.getvalue()

    def test_split_holds_out_one_percent(self):
        train, held, size = trainer.split_blocks(1_000_000, seed=1)
        rows = trainer.rows_of(held, size, 1_000_000)
        self.assertAlmostEqual(len(rows) / 1_000_000, 0.01, delta=0.002)
        everything = np.concatenate([rows, trainer.rows_of(train, size, 1_000_000)])
        np.testing.assert_array_equal(np.sort(everything), np.arange(1_000_000))

    def test_learning_rate_decays(self):
        self.assertEqual(trainer.learning_rate(1e-3, 1e-5, 0), 1e-3)
        self.assertAlmostEqual(trainer.learning_rate(1e-3, 1e-5, 0.5), 1e-4)
        self.assertAlmostEqual(trainer.learning_rate(1e-3, 1e-5, 1), 1e-5)

    def test_training_lowers_the_loss_and_resumes_exactly(self):
        full, log = self.run_training("full.npz")
        losses = [float(line.split("val ")[1].split()[0])
                  for line in log.splitlines() if "val " in line]
        self.assertLess(losses[-1], 0.8 * losses[0])
        self.assertEqual((full["epoch"], full["done"]), (3, 0))

        # Stop inside the first epoch, after one batch, then carry on
        part, _ = self.run_training("part.npz", "--max-seconds", "1e-9")
        self.assertEqual((part["epoch"], part["done"]), (0, 64))
        resumed, _ = self.run_training("part.npz", "--resume")
        for name in ("W1", "b1", "W2", "b2", "t"):
            np.testing.assert_array_equal(resumed[name], full[name], err_msg=name)

    def test_resumes_in_a_later_chunk_and_epoch(self):
        full, _ = self.run_training("full.npz")
        part, _ = self.run_training("steps.npz", "--max-seconds", "1e-9")
        for _ in range(200):  # One batch per call, so every place to stop is resumed from
            if part["epoch"] == 3:
                break
            # Other values than the checkpoint's must be ignored
            part, _ = self.run_training("steps.npz", "--resume", "--max-seconds", "1e-9",
                                        "--lr", "0.5", "--batch-size", "7")
        self.assertEqual(part["epoch"], 3)
        for name in ("W1", "b1", "W2", "b2", "t"):
            np.testing.assert_array_equal(part[name], full[name], err_msg=name)

    def test_refuses_other_or_mismatched_data(self):
        self.run_training("other.npz", "--max-seconds", "1e-9")
        with tempfile.TemporaryDirectory() as directory:
            for name, rows in (("indices.npy", 1900), ("score.npy", 1900)):
                np.save(os.path.join(directory, name),
                        np.load(os.path.join(self.directory.name, name))[:rows])
            with self.assertRaisesRegex(ValueError, "was trained on"):
                self.run_training("other.npz", "--resume", "--data", directory)
            np.save(os.path.join(directory, "score.npy"), np.zeros(1899, np.int16))
            with self.assertRaisesRegex(ValueError, "prepare the data again"):
                self.run_training("fresh.npz", "--data", directory)


if __name__ == "__main__":
    unittest.main()
