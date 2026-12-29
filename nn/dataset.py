"""
dataset.py — Lichess evaluation parquet files to memory-mappable .npy arrays.

Source: https://huggingface.co/datasets/Lichess/chess-position-evaluations (CC0),
columns fen, line, depth, knodes, cp, mate.

Output:
  indices.npy  uint16 (N, 32)  active features, side to move's view (encode.py)
  score.npy    int16  (N,)     centipawns for the side to move

Needs pyarrow (optional; only data preparation uses it).
"""

import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from nn.encode import MAX_PIECES, PADDING, parse_fens, string_bytes, to_side_to_move

CP_LIMIT = 3000
MIN_PIECES = 4
BATCH_ROWS = 1 << 18
_COLUMNS = ["fen", "line", "cp", "mate"]

# Below this |correlation| the sign says nothing about the point of view
MIN_CORRELATION = 0.2

# Material value of a White-view feature: White counts +, Black -
_VALUES = np.zeros(PADDING + 1, dtype=np.int16)
_VALUES[:PADDING] = np.repeat([1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0], 64)


def noisy_best_move(indices: np.ndarray, black: np.ndarray, lines) -> np.ndarray:
    """
    True where the best move (first move of the line, UCI) is a capture or a
    promotion, or is missing. `indices` are from White's view.

    A capture means an enemy piece on the target, or a pawn leaving its file (en
    passant). A piece of the mover's own colour is castling written as king takes
    rook, which is not a capture.
    """
    data, offsets = string_bytes(lines)
    length = np.diff(offsets)
    if len(data) == 0:
        return np.ones(len(length), dtype=bool)

    def char(i):
        at = np.minimum(offsets[:-1] + i, len(data) - 1)
        return np.where(length > i, data[at], ord(" ")).astype(np.int16)

    source = (char(0) - ord("a")) + 8 * (char(1) - ord("1"))
    target = (char(2) - ord("a")) + 8 * (char(3) - ord("1"))

    used = indices != PADDING
    enemy = np.where(black[:, None], indices < 6 * 64, indices >= 6 * 64)
    captured = (used & enemy & (indices % 64 == target[:, None])).any(axis=1)

    pawn = np.where(black, 6 * 64, 0) + source
    pawn_capture = (indices == pawn[:, None]).any(axis=1) & (source % 8 != target % 8)

    return (length < 4) | (char(4) != ord(" ")) | captured | pawn_capture


def filter_batch(batch: pa.RecordBatch, previous_fen: str | None = None):
    """
    Returns (indices, cp, black) for the usable positions of one batch: White-view
    indices, the file's cp as stored, and whether Black is to move.

    Rows are denormalised, so only the first row of a run of equal FENs counts.
    `previous_fen` is the last FEN of the batch before, to join runs across batches.
    """
    fen = batch.column("fen")
    first = np.ones(len(fen), dtype=bool)
    first[1:] = pc.not_equal(fen.slice(1), fen.slice(0, len(fen) - 1)) \
                  .to_numpy(zero_copy_only=False)
    first[0] = fen[0].as_py() != previous_fen

    cp = batch.column("cp")
    keep = first & batch.column("mate").is_null().to_numpy(zero_copy_only=False) \
                 & cp.is_valid().to_numpy(zero_copy_only=False)
    cp = cp.fill_null(0).to_numpy(zero_copy_only=False)
    keep &= np.abs(cp) <= CP_LIMIT

    rows = np.flatnonzero(keep)
    # The source has composed positions with up to 64 pieces; they come back
    # empty and fail the piece count below
    indices, black = parse_fens(fen.take(rows), skip_overfull=True)
    quiet = (indices != PADDING).sum(axis=1) >= MIN_PIECES
    quiet &= ~noisy_best_move(indices, black, batch.column("line").take(rows))
    return indices[quiet], cp[rows[quiet]].astype(np.int16), black[quiet]


def point_of_view(path: str, sample_groups: int = 8) -> str:
    """
    Decides from the data whose point of view `cp` takes: "white" or "side" (to
    move). Material ahead for White must correlate positively with White's cp;
    with Black to move the sign flips only if cp is the side to move's.
    Raises ValueError if the data does not say clearly.
    """
    file = pq.ParquetFile(path)
    groups = np.unique(np.linspace(0, file.num_row_groups - 1, sample_groups).astype(int))
    material, score, black = [], [], []
    for group in groups:
        batch = next(file.iter_batches(BATCH_ROWS, row_groups=[int(group)], columns=_COLUMNS))
        indices, cp, turn = filter_batch(batch)
        material.append(_VALUES[indices].sum(axis=1))
        score.append(cp)
        black.append(turn)
    material, score, black = map(np.concatenate, (material, score, black))

    correlation = {}
    for name, side in (("White", ~black), ("Black", black)):
        x, y = material[side], score[side]
        clear = len(x) > 2 and x.std() > 0 and y.std() > 0
        correlation[name] = float(np.corrcoef(x, y)[0, 1]) if clear else 0.0
        print(f"[POV] {name} to move: correlation of cp with White's material = "
              f"{correlation[name]:+.3f} ({len(x):,} positions)")

    white, other = correlation["White"], correlation["Black"]
    if white > MIN_CORRELATION and abs(other) > MIN_CORRELATION:
        pov = "white" if other > 0 else "side"
        print(f"[POV] cp is from {'White' if pov == 'white' else 'the side to move'}'s view")
        return pov
    raise ValueError("cannot tell the point of view of cp from this data")


class _NpyAppender:
    """Writes a .npy of unknown length: the header is rewritten on close."""

    def __init__(self, path: str, dtype, tail: tuple = ()):
        self.path, self.dtype, self.tail, self.rows = path, np.dtype(dtype), tail, 0
        self.file = open(path + ".tmp", "wb")
        self._header()
        self.start = self.file.tell()

    def _header(self):
        np.lib.format.write_array_header_1_0(self.file, {
            "descr": self.dtype.str, "fortran_order": False,
            "shape": (self.rows, *self.tail)})

    def append(self, array: np.ndarray):
        self.file.write(np.ascontiguousarray(array, self.dtype).data)
        self.rows += len(array)

    def close(self):
        # numpy pads the header so that the first dimension can grow in place
        self.file.seek(0)
        self._header()
        assert self.file.tell() == self.start
        self.file.close()
        os.replace(self.path + ".tmp", self.path)  # never leave half a file behind


def prepare(paths: list[str], out_dir: str) -> tuple[int, int]:
    """Converts the parquet files; returns (rows read, positions kept)."""
    pov = point_of_view(paths[0])
    os.makedirs(out_dir, exist_ok=True)
    indices_file = _NpyAppender(os.path.join(out_dir, "indices.npy"), np.uint16, (MAX_PIECES,))
    score_file = _NpyAppender(os.path.join(out_dir, "score.npy"), np.int16)

    read, started, reported = 0, time.monotonic(), 0.0
    previous = None
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(BATCH_ROWS, columns=_COLUMNS):
            if len(batch) == 0:
                continue
            indices, cp, black = filter_batch(batch, previous)
            previous = batch.column("fen")[len(batch) - 1].as_py()
            if pov == "white":
                cp = np.where(black, -cp, cp)
            indices_file.append(to_side_to_move(indices, black))
            score_file.append(cp)

            read += len(batch)
            elapsed = time.monotonic() - started
            if elapsed - reported >= 30:
                reported = elapsed
                print(f"[Data] {read:,} rows, {score_file.rows:,} kept, "
                      f"{read / elapsed:,.0f} rows/s", flush=True)
    indices_file.close()
    score_file.close()

    elapsed = time.monotonic() - started
    print(f"[Data] Read {read:,} rows, kept {score_file.rows:,} positions in "
          f"{elapsed:.0f}s ({read / elapsed:,.0f} rows/s) -> {out_dir}")
    return read, score_file.rows
