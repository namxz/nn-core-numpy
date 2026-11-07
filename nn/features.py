"""
features.py — Board position to 768-element binary feature vector.

Matches the C++ featureIndex(Piece p, Square s) = p * 64 + s encoding in
network.hpp exactly, so weights.bin produced here loads cleanly into the engine.

Feature layout:
  [  0 ..  63] White Pawns   on squares a1..h8
  [ 64 .. 127] White Knights on squares a1..h8
  [128 .. 191] White Bishops on squares a1..h8
  [192 .. 255] White Rooks   on squares a1..h8
  [256 .. 319] White Queens  on squares a1..h8
  [320 .. 383] White Kings   on squares a1..h8
  [384 .. 447] Black Pawns   on squares a1..h8
  [448 .. 511] Black Knights on squares a1..h8
  [512 .. 575] Black Bishops on squares a1..h8
  [576 .. 639] Black Rooks   on squares a1..h8
  [640 .. 703] Black Queens  on squares a1..h8
  [704 .. 767] Black Kings   on squares a1..h8
"""

import numpy as np
import chess

# Maps python-chess piece type + colour → piece index (0-11)
# Matches C++ Piece enum: W_PAWN=0 ... W_KING=5, B_PAWN=6 ... B_KING=11
_PIECE_INDEX = {
    (chess.PAWN,   chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK,   chess.WHITE): 3,
    (chess.QUEEN,  chess.WHITE): 4,
    (chess.KING,   chess.WHITE): 5,
    (chess.PAWN,   chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK,   chess.BLACK): 9,
    (chess.QUEEN,  chess.BLACK): 10,
    (chess.KING,   chess.BLACK): 11,
}

INPUT_FEATURES = 768  # 12 piece types x 64 squares


def board_to_features(board: chess.Board) -> np.ndarray:
    """
    Converts a python-chess Board into a float32 feature vector of shape (768,).

    The vector is always from the perspective of the side to move:
    if Black is to move, the board is mirrored so the NN always sees
    'my pieces' vs 'opponent pieces' rather than absolute White/Black.
    This matches how the C++ engine evaluates from side-to-move's POV.
    """
    features = np.zeros(INPUT_FEATURES, dtype=np.float32)

    for square, piece in board.piece_map().items():
        piece_idx = _PIECE_INDEX[(piece.piece_type, piece.color)]

        # Mirror square vertically if Black is to move (rank 0<->7, 1<->6, ...)
        # so the network always evaluates from the moving side's perspective
        effective_sq = square ^ 56 if board.turn == chess.BLACK else square

        # Mirror piece index too: flip White<->Black pieces when it's Black's turn
        if board.turn == chess.BLACK:
            piece_idx = (piece_idx + 6) % 12

        features[piece_idx * 64 + effective_sq] = 1.0

    return features


def fen_to_features(fen: str) -> np.ndarray:
    """Convenience wrapper: converts a FEN string directly to a feature vector."""
    return board_to_features(chess.Board(fen))

