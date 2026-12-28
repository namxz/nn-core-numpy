"""
export_perspective.py — Version 2 weights.bin for the perspective network.

Binary format (little-endian):
  uint32  magic   0x4E4E4556 ("NNEV")
  uint32  version 2
  float32 W1 (768 x 256, row-major), b1 (256), W2 (512), b2 (1)

W2 and b2 are written in centipawns (times SCALE), so the engine need not know SCALE's
training meaning and a lone bias reads as its score.

Usage:
  python export_perspective.py --checkpoint perspective.npz --output weights.bin
"""

import argparse
import os
import struct

import numpy as np

from export_weights import MAGIC_HEADER
from nn.perspective import PARAMETERS, SCALE, PerspectiveNetwork

VERSION = 2
HIDDEN = 256  # fixed by the format: there is no size field
_SHAPES = {"W1": (768, HIDDEN), "b1": (HIDDEN,), "W2": (2 * HIDDEN, 1), "b2": (1,)}
_IN_CENTIPAWNS = ("W2", "b2")
FILE_SIZE = 8 + 4 * sum(int(np.prod(shape)) for shape in _SHAPES.values())


def export_v2(network: PerspectiveNetwork, path: str) -> None:
    if network.hidden != HIDDEN:
        raise ValueError(f"version 2 needs {HIDDEN} hidden neurons, got {network.hidden}")
    values = network.numpy_parameters()
    with open(path, "wb") as f:
        f.write(struct.pack("<II", MAGIC_HEADER, VERSION))
        for name in PARAMETERS:
            unit = float(SCALE) if name in _IN_CENTIPAWNS else 1.0
            f.write((values[name].astype(np.float64) * unit).astype("<f4").tobytes())


def load_v2(path: str) -> PerspectiveNetwork:
    """Reads a version 2 file back, on numpy in double precision, as the engine does."""
    with open(path, "rb") as f:
        content = f.read()
    if len(content) != FILE_SIZE or struct.unpack_from("<II", content) != (MAGIC_HEADER, VERSION):
        raise ValueError(f"'{path}' is not a version {VERSION} weights file")
    values, offset = {}, 8
    for name, shape in _SHAPES.items():
        count = int(np.prod(shape))
        values[name] = np.frombuffer(content, "<f4", count, offset).reshape(shape)
        if name in _IN_CENTIPAWNS:
            values[name] = values[name].astype(np.float64) / float(SCALE)
        offset += 4 * count
    network = PerspectiveNetwork(HIDDEN, xp=np, dtype=np.float64)
    network.set_parameters(values)
    return network


def main():
    parser = argparse.ArgumentParser(description="Export version 2 weights")
    parser.add_argument("--checkpoint", default="perspective.npz")
    parser.add_argument("--output", default="weights.bin")
    args = parser.parse_args()

    with np.load(args.checkpoint) as data:
        network = PerspectiveNetwork(data["b1"].size, xp=np)
        network.set_parameters(data)
    export_v2(network, args.output)
    print(f"[Export] Wrote {os.path.getsize(args.output):,} bytes to '{args.output}'")


if __name__ == "__main__":
    main()
