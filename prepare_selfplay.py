"""
prepare_selfplay.py — Turn the engine's self-play files into training arrays.

One record is 32 bytes, little-endian:
  uint64  occupied squares (a1 = bit 0)
  16 B    4-bit piece codes in the order of the occupied squares from the lowest,
          low nibble first: 0-5 white P N B R Q K, 6-11 black
  int16   score in centipawns, side to move
  uint8   result for the side to move: 0 loss, 1 draw, 2 win
  uint8   side to move (0 white, 1 black)
  uint8   half-move clock
  3 B     zero

Writes indices.npy, score.npy (encode.py's layout, side to move's view) and
result.npy.

Usage:
  python prepare_selfplay.py games.bin [more.bin ...] --out DIR
"""

import argparse
import os
import time

import numpy as np

from nn.encode import MAX_PIECES, PADDING, to_side_to_move

RECORD = np.dtype([("occupied", "<u8"), ("pieces", "u1", 16), ("score", "<i2"),
                   ("result", "u1"), ("side", "u1"), ("halfmove", "u1"), ("zero", "u1", 3)])
_CHUNK = 1 << 16  # records per pass, keeps the temporaries in cache


def convert(records: np.ndarray) -> np.ndarray:
    """uint16 (N, 32) indices from the side to move's view."""
    occupied = records["occupied"].astype("<u8").reshape(-1, 1).view(np.uint8)
    squares = np.unpackbits(occupied, axis=1, bitorder="little").astype(bool)  # (N, 64)
    count = squares.sum(axis=1)
    if count.max(initial=0) > MAX_PIECES:
        raise ValueError("record with more than 32 pieces")

    packed = records["pieces"]
    codes = np.stack([packed & 15, packed >> 4], axis=2).reshape(len(records), MAX_PIECES)
    used = np.arange(MAX_PIECES) < count[:, None]
    if (codes[used] >= 12).any() or (records["side"] > 1).any() or (records["result"] > 2).any():
        raise ValueError("record with an invalid piece, side or result")

    # Both masks run row by row, so the n-th piece meets the n-th occupied square
    indices = np.full((len(records), MAX_PIECES), PADDING, dtype=np.uint16)
    indices[used] = codes[used].astype(np.uint16) * 64 + (np.flatnonzero(squares) % 64)
    return to_side_to_move(indices, records["side"] == 1)


def prepare(paths: list, out_dir: str) -> int:
    """Converts the files; returns the number of positions."""
    sizes = [os.path.getsize(path) for path in paths]
    for path, size in zip(paths, sizes):
        if size % RECORD.itemsize:
            raise ValueError(f"'{path}' does not hold whole {RECORD.itemsize}-byte records")
    total = sum(sizes) // RECORD.itemsize
    if total == 0:
        raise ValueError("no records")

    os.makedirs(out_dir, exist_ok=True)
    names = ("indices", "score", "result")
    shapes = ((np.uint16, (total, MAX_PIECES)), (np.int16, (total,)), (np.uint8, (total,)))
    partial = [os.path.join(out_dir, name + ".npy.tmp") for name in names]
    indices, score, result = (
        np.lib.format.open_memmap(path, "w+", dtype, shape)
        for path, (dtype, shape) in zip(partial, shapes))

    at, started = 0, time.monotonic()
    for path in paths:
        with open(path, "rb") as f:
            while len(records := np.fromfile(f, RECORD, _CHUNK)):
                part = slice(at, at + len(records))
                indices[part] = convert(records)
                score[part] = records["score"]
                result[part] = records["result"]
                at = part.stop
    for array, path in zip((indices, score, result), partial):
        array.flush()
        os.replace(path, path.removesuffix(".tmp"))  # never leave half a file behind

    elapsed = max(time.monotonic() - started, 1e-9)
    print(f"[Data] {total:,} positions in {elapsed:.1f}s ({total / elapsed:,.0f}/s) -> {out_dir}")
    return total


def main():
    parser = argparse.ArgumentParser(description="Prepare self-play files")
    parser.add_argument("files", nargs="+", help="Self-play record file(s)")
    parser.add_argument("--out", required=True, help="Output directory")
    args = parser.parse_args()
    prepare(args.files, args.out)


if __name__ == "__main__":
    main()
