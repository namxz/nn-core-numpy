"""Random positions from random games, shared by the tests."""

import chess
import numpy as np


def random_boards(count: int, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    boards, board = [], chess.Board()
    while len(boards) < count:
        moves = list(board.legal_moves)
        if not moves or board.ply() > 200:
            board = chess.Board()
            continue
        board.push(moves[rng.integers(len(moves))])
        boards.append(board.copy(stack=False))
    return boards
