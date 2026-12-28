"""Parquet preparation on a small synthetic file."""

import contextlib
import io
import os
import tempfile
import unittest

import chess
import numpy as np

from nn.encode import encode_fens
from tests.positions import random_boards

try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from nn import dataset
except ImportError:
    pa = None

QUEEN_UP = "4k3/p7/8/8/8/8/8/3QK3"
ROOK_DOWN = "r3k3/8/8/8/8/8/P7/4K3"


def row(fen, line, cp=10, mate=None):
    return {"fen": fen, "line": line, "cp": cp, "mate": mate}


@unittest.skipIf(pa is None, "pyarrow not installed")
class TestDataset(unittest.TestCase):

    def filtered(self, rows, previous=None):
        batch = pa.RecordBatch.from_pylist(rows, schema=pa.schema(
            [("fen", pa.string()), ("line", pa.string()),
             ("cp", pa.int64()), ("mate", pa.int64())]))
        return dataset.filter_batch(batch, previous)

    def assert_kept(self, rows, count):
        self.assertEqual(len(self.filtered(rows)[1]), count, rows)

    def test_first_row_of_a_run_only(self):
        start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
        rows = [row(start, "e2e4", 30), row(start, "d2d4", 99)]
        self.assertEqual(self.filtered(rows)[1].tolist(), [30])
        self.assertEqual(self.filtered(rows, previous=start)[1].tolist(), [])
        # A run whose first row is rejected does not fall through to the next
        self.assert_kept([row(start, "e2e4", None, 3), row(start, "d2d4", 5)], 0)

    def test_score_and_material_filters(self):
        fen = QUEEN_UP + " w - -"
        self.assert_kept([row(fen, "d1d2", 3000)], 1)
        self.assert_kept([row(fen, "d1d2", -3001)], 0)
        self.assert_kept([row(fen, "d1d2", None, 2)], 0)
        self.assert_kept([row("4k3/8/8/8/8/8/8/3QK3 w - -", "d1d2")], 0)  # 3 pieces
        self.assert_kept([row("3qk3/8/8/8/8/8/8/3QK3 w - -", "d1d2")], 1)

    def test_overfull_positions_are_dropped(self):
        crowd = "7k/PPPPPPPP/PPPPPPPP/PPPPPPPP/PPPPPPPP/PPPPPPPP/8/K7 w - -"
        fine = QUEEN_UP + " w - -"
        self.assertEqual(self.filtered([row(crowd, "a1b1", 5), row(fine, "d1d2", 7)])[1]
                         .tolist(), [7])

    def test_captures_and_promotions(self):
        noisy = [("3qk3/8/8/8/8/8/8/3QK3 w - -", "d1d8"),
                 ("3qk3/8/8/8/8/8/8/3QK3 b - -", "d8d1"),
                 ("4k3/8/8/3pP3/8/8/8/4K3 w - d6", "e5d6"),   # en passant
                 ("4k3/P7/8/8/8/8/p7/4K3 w - -", "a7a8q"),
                 ("4k3/P7/8/8/8/8/p7/4K3 b - -", "a2a1n")]
        for fen, line in noisy:
            self.assert_kept([row(fen, line + " e1e2")], 0)
        quiet = [("r3k2r/8/8/8/8/8/8/R3K2R w KQkq -", "e1h1"),  # castling
                 ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq -", "e8a8"),
                 ("4k3/8/8/3pP3/8/8/8/4K3 w - d6", "e5e6")]
        for fen, line in quiet:
            self.assert_kept([row(fen, line)], 1)

    def test_prepare_writes_side_to_move_scores(self):
        boards = [b for b in random_boards(6000, seed=1) if len(b.piece_map()) >= 4]
        values = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 300,
                  chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
        rows = []
        for board in boards:
            white = sum(values[p.piece_type] * (1 if p.color else -1)
                        for p in board.piece_map().values())
            quiet = [m for m in board.legal_moves
                     if not board.is_capture(m) and not m.promotion]
            if quiet:
                fen = " ".join(board.fen().split()[:4])
                rows.append(row(fen, quiet[0].uci(), max(-3000, min(3000, white))))
                rows.append(row(fen, quiet[-1].uci(), 0))  # same position again

        for pov in ("white", "side"):
            table = [dict(r) for r in rows]
            if pov == "side":
                for r in table:
                    r["cp"] *= -1 if r["fen"].split()[1] == "b" else 1
            with tempfile.TemporaryDirectory() as directory, \
                    contextlib.redirect_stdout(io.StringIO()):
                path = os.path.join(directory, "data.parquet")
                pq.write_table(pa.Table.from_pylist(table), path, row_group_size=500)
                read, kept = dataset.prepare([path], directory)
                indices = np.load(os.path.join(directory, "indices.npy"), mmap_mode="r")
                score = np.load(os.path.join(directory, "score.npy"), mmap_mode="r")

                self.assertEqual(read, len(table))
                self.assertEqual(indices.shape, (kept, 32))
                self.assertEqual((indices.dtype, score.dtype), (np.uint16, np.int16))
                # Duplicates that straddle a row group would raise the count
                self.assertEqual(kept, len(rows) // 2)
                first = table[::2]
                np.testing.assert_array_equal(indices, encode_fens([r["fen"] for r in first]))
                expected = [r["cp"] * (-1 if pov == "white" and " b " in r["fen"] else 1)
                            for r in first]
                np.testing.assert_array_equal(score, expected)

    def test_unclear_point_of_view_is_refused(self):
        boards = random_boards(500, seed=2)
        table = pa.Table.from_pylist(
            [row(b.fen(), "a1a1", 0) for b in boards])
        with tempfile.TemporaryDirectory() as directory, \
                contextlib.redirect_stdout(io.StringIO()):
            path = os.path.join(directory, "data.parquet")
            pq.write_table(table, path)
            with self.assertRaises(ValueError):
                dataset.prepare([path], directory)
            self.assertEqual(os.listdir(directory), ["data.parquet"])


if __name__ == "__main__":
    unittest.main()
