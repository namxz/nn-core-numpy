"""
Unit tests for board feature representation and encoding.
Verifies consistency with C++ network.hpp encoding.
"""

import unittest
import numpy as np
import chess
from nn.features import board_to_features, fen_to_features, INPUT_FEATURES


class TestFeatures(unittest.TestCase):

    def test_feature_vector_shape_and_type(self):
        board = chess.Board()
        feat = board_to_features(board)
        self.assertEqual(feat.shape, (INPUT_FEATURES,))
        self.assertEqual(feat.dtype, np.float32)

    def test_initial_position_feature_count(self):
        # Standard starting board has 32 pieces, so exactly 32 active ones
        board = chess.Board()
        feat = board_to_features(board)
        self.assertEqual(np.count_nonzero(feat), 32)
        self.assertEqual(np.sum(feat), 32.0)

    def test_white_pieces_indexing(self):
        # Test a solitary White King on e1 (square 4)
        board = chess.Board(None)
        board.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
        board.turn = chess.WHITE

        feat = board_to_features(board)
        self.assertEqual(np.count_nonzero(feat), 1)
        # White King is index 5: 5 * 64 + 4 = 324
        expected_index = 5 * 64 + chess.E1
        self.assertEqual(feat[expected_index], 1.0)

    def test_black_turn_perspective_symmetry(self):
        # Position with Black to move
        board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
        feat_black_turn = board_to_features(board)

        # From Black's perspective, Black is 'our pieces' (indices 0..5)
        # Black King on e8 (sq 60) mirrored vertically: 60 ^ 56 = 4 (e1)
        # It should appear as 'our king' (index 5) on e1 (sq 4): 5 * 64 + 4 = 324
        self.assertEqual(feat_black_turn[5 * 64 + chess.E1], 1.0)

    def test_fen_to_features_helper(self):
        start_fen = chess.STARTING_FEN
        feat1 = fen_to_features(start_fen)
        feat2 = board_to_features(chess.Board(start_fen))
        np.testing.assert_array_equal(feat1, feat2)


if __name__ == "__main__":
    unittest.main()