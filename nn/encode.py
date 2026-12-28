"""
encode.py — Vectorised FEN parsing into sparse feature indices.

A position is up to 32 feature indices (piece * 64 + square, as in features.py),
padded with PADDING. Own pieces are P,N,B,R,Q,K = 0..5 and the opponent's 6..11;
when Black is to move the squares are flipped and the colours swapped.

All work is array operations over the concatenated FEN bytes, so there is no
Python loop per position.
"""

import numpy as np

PADDING = 768
MAX_PIECES = 32
_CHUNK = 1 << 13  # rows per pass, keeps the temporaries in cache

# Maps a feature to the same piece seen by the opponent: (piece+6)%12, square^56
_FEATURES = np.arange(768)
MIRROR = np.append(((_FEATURES // 64 + 6) % 12) * 64 + ((_FEATURES % 64) ^ 56),
                   PADDING).astype(np.uint16)

# Byte -> piece index (-1: not a piece), and byte -> squares it advances
_PIECE = np.full(256, -1, dtype=np.int16)
_ADVANCE = np.zeros(256, dtype=np.int8)
for _i, _letter in enumerate(b"PNBRQKpnbrqk"):
    _PIECE[_letter] = _i
    _ADVANCE[_letter] = 1
for _digit in range(1, 9):
    _ADVANCE[ord(str(_digit))] = _digit


def string_bytes(strings) -> tuple[np.ndarray, np.ndarray]:
    """
    (data, offsets) for a sequence of strings or bytes, or a pyarrow string
    array: string i is data[offsets[i]:offsets[i+1]].
    """
    if hasattr(strings, "combine_chunks"):
        strings = strings.combine_chunks()
    if hasattr(strings, "buffers"):
        # Read arrow's own buffers; converting to Python strings is the slow part
        _, offset_buffer, data_buffer = strings.buffers()
        width = np.int64 if str(strings.type).startswith("large") else np.int32
        offsets = np.frombuffer(offset_buffer, width)
        offsets = offsets[strings.offset:strings.offset + len(strings) + 1].astype(np.int64)
        data = np.frombuffer(data_buffer or b"", np.uint8)[offsets[0]:offsets[-1]]
        return data, offsets - offsets[0]

    array = np.asarray(strings, dtype="S")
    table = array.view(np.uint8).reshape(len(array), array.dtype.itemsize)
    used = table != 0  # numpy pads short byte strings with NUL
    offsets = np.zeros(len(array) + 1, dtype=np.int64)
    np.cumsum(used.sum(axis=1), out=offsets[1:])
    return table[used], offsets


def _parse_chunk(data, offsets, indices, black, skip_overfull):
    rows = len(offsets) - 1
    starts = offsets[:-1]

    # The piece placement ends at the first space; the side to move follows it
    spaces = np.flatnonzero(data == ord(" "))
    first = np.searchsorted(spaces, starts)
    if first.max() >= len(spaces) or (spaces[first] + 1 >= offsets[1:]).any():
        raise ValueError("FEN without a side-to-move field")
    space = spaces[first]
    black[:] = data[space + 1] == ord("b")

    piece = _PIECE[data]
    position = np.flatnonzero(piece >= 0)
    row = np.repeat(np.arange(rows), np.diff(offsets))[position]
    keep = position < space[row]  # 'b', 'KQkq' and 'b3' are not pieces
    position, row = position[keep], row[keep]

    advance = _ADVANCE[data]
    total = np.cumsum(advance, dtype=np.int32)
    before = total[starts] - advance[starts]
    linear = total[position] - 1 - before[row]  # counts from a8, rank by rank

    if len(linear) and linear.max() > 63:
        raise ValueError("FEN with more than 64 squares")
    count = np.bincount(row, minlength=rows)
    if count.max() > MAX_PIECES:
        if not skip_overfull:
            raise ValueError("FEN with more than 32 pieces")
        keep = count[row] <= MAX_PIECES
        position, row, linear = position[keep], row[keep], linear[keep]
        count[count > MAX_PIECES] = 0
    column = np.arange(len(position)) - (np.cumsum(count) - count)[row]
    indices[row, column] = piece[position] * 64 + (linear ^ 56)


def parse_fens(fens, skip_overfull: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (indices, black_to_move) with the indices from White's view,
    whoever is to move: uint16 (N, 32) and bool (N,).

    More than 32 pieces is an error, or with `skip_overfull` leaves that row
    all padding.
    """
    data, offsets = string_bytes(fens)
    rows = len(offsets) - 1
    indices = np.full((rows, MAX_PIECES), PADDING, dtype=np.uint16)
    black = np.zeros(rows, dtype=bool)
    for start in range(0, rows, _CHUNK):
        end = min(start + _CHUNK, rows)
        part = data[offsets[start]:offsets[end]]
        _parse_chunk(part, offsets[start:end + 1] - offsets[start],
                     indices[start:end], black[start:end], skip_overfull)
    return indices, black


def to_side_to_move(indices: np.ndarray, black: np.ndarray) -> np.ndarray:
    """Turns White-view indices into the side to move's view, in place."""
    indices[black] = MIRROR[indices[black]]
    return indices


def encode_fens(fens) -> np.ndarray:
    """Active features from the side to move's view: uint16 (N, 32)."""
    return to_side_to_move(*parse_fens(fens))
