"""King zones, mirroring, output buckets (version 3), self-play data and fine-tuning."""

import contextlib
import io
import os
import struct
import tempfile
import unittest

import chess
import numpy as np

import prepare_selfplay
import train_perspective as trainer
from export_perspective import export, export_v2, load, load_v3
from nn.backend import get_backend
from nn.encode import MIRROR, PADDING, encode_fens
from nn.perspective import (SCALE, WEIGHT_LIMIT, ZONE_TABLES, KingViews, PerspectiveNetwork,
                            network_from)
from nn.quantise import quantise, quantised_evaluate
from tests.positions import random_boards

ENDGAMES = ["4k3/8/8/8/8/8/8/4K3 w - - 0 1", "1k6/8/8/8/3P4/8/8/2K5 b - - 0 1",
            "8/2k5/3r4/8/8/5R2/1K6/8 w - - 0 1", "r3k3/pp6/8/8/8/8/5PPP/6KR w - - 0 1"]


def positions():
    return ENDGAMES + [b.fen() for b in random_boards(3000, seed=8)[::150]]


def bucketed(hidden=4, seed=1, **options) -> PerspectiveNetwork:
    options.setdefault("table", ZONE_TABLES[4])
    options.setdefault("buckets", 8)
    network = PerspectiveNetwork(hidden, seed=seed, xp=np, **options)
    rng = np.random.default_rng(seed)
    network.W1z[...] = rng.normal(0.0, 0.05, network.W1z.shape)
    network.W2[...] = rng.normal(0.0, 0.3, network.W2.shape)
    network.b2[...] = rng.normal(0.0, 0.3, network.b2.shape)
    return network


def plain_views(indices, table):
    """[(features, zone)] of the side to move and the opponent, the slow way."""
    views = []
    for view in (indices, MIRROR[indices]):
        active = [int(f) for f in view if f != PADDING]
        king = [f % 64 for f in active if f // 64 == 5]
        flip, zone = 0, 0
        if king:
            flip = 7 if min(king) % 8 < 4 else 0
            square = min(king) ^ flip
            zone = table[square // 8 * 4 + square % 8 - 4]
        views.append(([f ^ flip for f in active], zone))
    return views


class TestBucketed(unittest.TestCase):

    def setUp(self):
        self.indices = encode_fens(positions())
        self.cp = np.linspace(-600, 600, len(self.indices))
        self.result = np.arange(len(self.indices)) % 3
        self.result[::7] = 255  # unknown

    def test_views_match_the_definition(self):
        table = ZONE_TABLES[4]
        features, zone = KingViews(table, np)(self.indices)
        n = len(self.indices)
        for row, indices in enumerate(self.indices):
            for half, (expected, z) in enumerate(plain_views(indices, table)):
                at = half * n + row
                self.assertEqual(sorted(features[at][features[at] != PADDING]), sorted(expected))
                self.assertEqual(zone[at], z)
        self.assertEqual(set(zone), {0, 1, 2, 3})

    def test_default_zones(self):
        # King on g1: the castled corner; on b1 (mirrored to g1) likewise
        for square, zone in (("g1", 0), ("b1", 0), ("e1", 1), ("d2", 1), ("e3", 2), ("h8", 3)):
            own = 5 * 64 + chess.parse_square(square)
            row = np.full((1, 32), PADDING, np.uint16)
            row[0, 0] = own
            self.assertEqual(KingViews(ZONE_TABLES[4], np)(row)[1][0], zone, square)

    def test_forward_matches_the_definition(self):
        network = bucketed(dtype=np.float64)
        output, _ = network.forward(self.indices)
        used = set()
        for indices, value in zip(self.indices, output[:, 0]):
            acc = np.concatenate([
                (network.W1 + network.W1z[zone])[features].sum(axis=0) + network.b1
                for features, zone in plain_views(indices, ZONE_TABLES[4])])
            bucket = min(7, ((indices != PADDING).sum() - 2) // 4)
            used.add(int(bucket))
            expected = np.clip(acc, 0, 1) ** 2 @ network.W2[:, bucket] + network.b2[bucket]
            self.assertAlmostEqual(value, expected, places=10)
        self.assertGreater(len(used), 3)

    def test_gradients_match_finite_differences(self):
        network = bucketed(hidden=2, dtype=np.float64)
        network.W1 *= 4  # reach both flat parts of the activation

        def loss():
            return network.loss_and_gradients(self.indices, self.cp, self.result, 0.6)

        _, grads = loss()
        _, (_, acc, _) = network.forward(self.indices)
        self.assertTrue((acc < 0).any() and (acc > 1).any())
        self.assertEqual(set(grads), {"W1", "W1z", "b1", "W2", "b2"})
        eps = 1e-6
        for name, gradient in grads.items():
            values = getattr(network, name)
            numeric = np.zeros_like(values)
            # Weights of features that never occur have no effect to measure
            for at in zip(*np.nonzero(gradient)) if name.startswith("W1") \
                    else np.ndindex(values.shape):
                kept = values[at]
                values[at] = kept + eps
                above, _ = loss()
                values[at] = kept - eps
                below, _ = loss()
                values[at] = kept
                numeric[at] = (above - below) / (2 * eps)
            np.testing.assert_allclose(gradient, numeric, atol=1e-8, err_msg=name)
            self.assertGreater(np.abs(numeric).max(), 1e-6, name)
        # The zeros skipped above: no position of this batch uses these features
        features, zone = KingViews(ZONE_TABLES[4], np)(self.indices)
        unused = np.ones((4, 769), bool)
        unused[zone[:, None], features] = False
        self.assertFalse(grads["W1z"][unused[:, :PADDING]].any())

    @unittest.skipUnless(get_backend().__name__ == "cupy", "no cupy with a CUDA device")
    def test_cupy_matches_numpy(self):
        import cupy
        host = bucketed(hidden=16)
        device = network_from(dict(host.numpy_parameters(), table=host.table), xp=cupy)
        loss, grads = host.loss_and_gradients(self.indices, self.cp, self.result, 0.6)
        device_loss, device_grads = device.loss_and_gradients(self.indices, self.cp,
                                                              self.result, 0.6)
        self.assertAlmostEqual(float(loss), float(device_loss), places=6)
        for name in device.names:
            np.testing.assert_allclose(cupy.asnumpy(device_grads[name]), grads[name],
                                       atol=1e-6, err_msg=name)

    def test_target_mixes_score_and_result(self):
        network = bucketed()
        output, _ = network.forward(self.indices)
        predicted = 1 / (1 + np.exp(-output[:, 0]))
        score = 1 / (1 + np.exp(-self.cp / SCALE))
        mixed = np.where(self.result <= 2, 0.3 * score + 0.7 * self.result / 2, score)
        for lam, target in ((1.0, score), (0.3, mixed)):
            loss, _ = network.loss_and_gradients(self.indices, self.cp, self.result, lam)
            self.assertAlmostEqual(float(loss), np.mean((predicted - target) ** 2), places=6)

    def test_clipping_limits_the_merged_weights(self):
        network = bucketed()
        network.W1[...] = 1.5
        network.W1z[...] = 1.5
        network.W1z[0] = -5
        network.W2[...] = 5
        network.clip_weights()
        np.testing.assert_allclose(network.merged_w1()[1:], WEIGHT_LIMIT, rtol=1e-6)
        np.testing.assert_allclose(network.merged_w1()[0], -WEIGHT_LIMIT, rtol=1e-6)
        q = quantise(network)
        self.assertEqual((q.w1.max(), q.w1.min(), q.w2.max()), (505, -505, 127))

    def test_export_and_reload(self):
        for hidden in (256, 512):
            network = bucketed(hidden=hidden)
            with tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, "weights.bin")
                export(network, path)
                self.assertEqual(os.path.getsize(path),
                                 52 + 2 * (4 * 768 * hidden + hidden + 8 * 2 * hidden) + 4 * 8)
                with open(path, "rb") as f:
                    content = f.read()
                self.assertEqual(struct.unpack_from("<5I", content),
                                 (0x4E4E4556, 3, hidden, 4, 8))
                self.assertEqual(tuple(content[20:52]), ZONE_TABLES[4])
                np.testing.assert_array_equal(quantised_evaluate(load(path), self.indices),
                                              quantised_evaluate(network, self.indices))
                with open(path, "ab") as f:
                    f.write(b"\0")
                with self.assertRaises(ValueError):
                    load_v3(path)
        with self.assertRaises(ValueError):
            export(bucketed(hidden=8), "unused")
        with self.assertRaises(ValueError):
            export_v2(bucketed(hidden=256), "unused")

    def test_integer_evaluation_follows_the_float_one(self):
        network = bucketed(hidden=64)
        output, _ = network.forward(self.indices)
        difference = quantised_evaluate(network, self.indices) - SCALE * output[:, 0]
        self.assertLess(np.abs(difference).max(), 40)


def records(boards, rng) -> np.ndarray:
    out = np.zeros(len(boards), prepare_selfplay.RECORD)
    for record, board in zip(out, boards):
        record["occupied"] = board.occupied
        for n, (_, piece) in enumerate(sorted(board.piece_map().items())):
            code = piece.piece_type - 1 + (0 if piece.color else 6)
            record["pieces"][n // 2] |= code << (4 * (n % 2))
        record["score"] = rng.integers(-2000, 2000)
        record["result"] = rng.integers(3)
        record["side"] = not board.turn
    return out


class TestSelfPlayTraining(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.boards = random_boards(1500, seed=9)
        cls.records = records(cls.boards, np.random.default_rng(0))
        source = cls.path("games.bin")
        cls.records.tofile(source)
        with contextlib.redirect_stdout(io.StringIO()):
            prepare_selfplay.prepare([source], cls.path("selfplay"))
        indices = encode_fens([b.fen() for b in random_boards(2500, seed=10)])
        own = (indices < 384).sum(axis=1) - ((indices >= 384) & (indices < 768)).sum(axis=1)
        os.makedirs(cls.path("scored"))
        np.save(cls.path("scored", "indices.npy"), indices)
        np.save(cls.path("scored", "score.npy"), (own * 150).astype(np.int16))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    @classmethod
    def path(cls, *parts):
        return os.path.join(cls.directory.name, *parts)

    def run_training(self, name, *extra, data=("scored:3", "selfplay:1")):
        args = trainer.build_parser().parse_args(
            ["--data", *(self.path(d) for d in data), "--checkpoint", self.path(name),
             "--backend", "numpy", "--hidden", "8", "--batch-size", "64", "--chunk", "500",
             "--lr", "1e-2", "--epochs", "2", "--lambda", "0.7", *extra])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            trainer.train(args)
        return dict(np.load(self.path(name))), output.getvalue()

    def test_reader_matches_the_fen_encoding(self):
        expected = encode_fens([b.fen() for b in self.boards])
        read = np.load(self.path("selfplay", "indices.npy"))
        np.testing.assert_array_equal(np.sort(read, axis=1), np.sort(expected, axis=1))
        for name in ("score", "result"):
            np.testing.assert_array_equal(np.load(self.path("selfplay", name + ".npy")),
                                          self.records[name])

    def test_reader_rejects_bad_files(self):
        with open(self.path("short.bin"), "wb") as f:
            f.write(b"\0" * 33)
        with self.assertRaisesRegex(ValueError, "32-byte"):
            prepare_selfplay.prepare([self.path("short.bin")], self.path("short"))
        bad = self.records[:1].copy()
        bad["pieces"][0, 0] = 0xFF
        with self.assertRaisesRegex(ValueError, "invalid"):
            prepare_selfplay.convert(bad)

    def test_every_stretch_of_an_epoch_keeps_the_shares(self):
        sources = [trainer.Source(self.path(d)) for d in ("scored:1", "selfplay:3")]
        for source in sources:
            source.split(1)
        plan = trainer.epoch_plan(sources, np.random.default_rng(0))
        numbers = np.repeat([n for n, _ in plan], [sources[n].size for n, _ in plan])
        for start in range(0, len(numbers) - 200, 200):  # three quarters from the second
            self.assertAlmostEqual(numbers[start:start + 200].mean(), 0.75, delta=0.02)

    def test_learns_reports_each_directory_and_resumes_exactly(self):
        full, log = self.run_training("full.npz")
        self.assertIn("zones 4, buckets 8, version 3, lambda 0.7", log)
        lines = [line for line in log.splitlines() if "val " in line]
        self.assertIn("(scored ", lines[0])
        self.assertIn(", selfplay ", lines[0])
        losses = [float(line.split("scored ")[1].split(",")[0]) for line in lines]
        self.assertLess(losses[-1], losses[0])
        self.assertTrue(full["W1z"].any())

        self.run_training("part.npz", "--max-seconds", "1e-9")
        resumed, _ = self.run_training("part.npz", "--resume", "--lambda", "0.1",
                                       data=("scored", "selfplay"))  # shares are kept
        for name in ("W1", "W1z", "b1", "W2", "b2", "t", "table"):
            np.testing.assert_array_equal(resumed[name], full[name], err_msg=name)
        network = network_from(full, xp=np)
        self.assertEqual((network.zones, network.buckets), (4, 8))
        with self.assertRaisesRegex(ValueError, "was trained on"):
            self.run_training("part.npz", "--resume", data=("selfplay", "scored"))

    def test_init_takes_weights_and_a_fresh_optimiser(self):
        old, _ = self.run_training("v2.npz", "--format", "2", "--max-seconds", "1e-9")
        new, _ = self.run_training("from_v2.npz", "--init", self.path("v2.npz"),
                                   "--lr", "1e-30", "--lr-final", "1e-30", "--max-seconds", "1e-9")
        self.assertEqual(new["t"], 1)
        np.testing.assert_array_equal(new["W1"], old["W1"])
        np.testing.assert_array_equal(new["W2"], np.repeat(old["W2"], 8, axis=1))
        self.assertFalse(new["W1z"].any())
        with self.assertRaisesRegex(ValueError, "other king zones"):
            self.run_training("x.npz", "--init", self.path("from_v2.npz"), "--zones", "1")
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            self.run_training("v2.npz", "--resume", "--init", self.path("v2.npz"))


if __name__ == "__main__":
    unittest.main()
