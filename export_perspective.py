"""
export_perspective.py — weights.bin for the perspective network.

Binary format (little-endian), magic 0x4E4E4556 ("NNEV") and a version:
  version 2 (no king zones, one output):
    float32 W1 (768 x 256, row-major), b1 (256), W2 (512), b2 (1)
    W2 and b2 are written in centipawns (times SCALE), so the engine need not know
    SCALE's training meaning and a lone bias reads as its score.
  version 3 (king zones, mirroring, output buckets), already quantised:
    uint32 H (256 or 512), K, O; uint8 zone table (32)
    int16 w1 (K*768 x H), b1 (H), w2 (O x 2H); int32 b2 (O)

The version follows from the checkpoint: version 3 if it has a zone table.

Usage:
  python export_perspective.py --checkpoint perspective.npz --output weights.bin
"""

import argparse
import os
import struct

import numpy as np

from export_weights import MAGIC_HEADER
from nn.perspective import PARAMETERS, SCALE, PerspectiveNetwork, network_from
from nn.quantise import Quantised, quantise

VERSION = 2
HIDDEN = 256  # fixed by the format: there is no size field
BUCKETED_VERSION = 3
HIDDEN_SIZES = (256, 512)  # what the engine is built for
MAX_ZONES, MAX_BUCKETS = 16, 8
_HEADER_V3 = 5 * 4 + 32
_SHAPES = {"W1": (768, HIDDEN), "b1": (HIDDEN,), "W2": (2 * HIDDEN, 1), "b2": (1,)}
_IN_CENTIPAWNS = ("W2", "b2")
FILE_SIZE = 8 + 4 * sum(int(np.prod(shape)) for shape in _SHAPES.values())


def export_v2(network: PerspectiveNetwork, path: str) -> None:
    if network.hidden != HIDDEN:
        raise ValueError(f"version 2 needs {HIDDEN} hidden neurons, got {network.hidden}")
    if network.table is not None or network.buckets != 1:
        raise ValueError("version 2 has no king zones or output buckets")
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


def _layout(hidden: int, zones: int, buckets: int):
    """(dtype, shape) of the version 3 arrays, in file order."""
    return (("<i2", (zones, 768, hidden)), ("<i2", (hidden,)),
            ("<i2", (buckets, 2 * hidden)), ("<i4", (buckets,)))


def export_v3(network: PerspectiveNetwork, path: str) -> None:
    if network.hidden not in HIDDEN_SIZES:
        raise ValueError(f"the engine has {HIDDEN_SIZES} hidden neurons, got {network.hidden}")
    if network.table is None or network.zones > MAX_ZONES or network.buckets > MAX_BUCKETS:
        raise ValueError("version 3 needs a zone table, at most 16 zones and 8 buckets")
    q = quantise(network)
    with open(path, "wb") as f:
        f.write(struct.pack("<5I", MAGIC_HEADER, BUCKETED_VERSION, network.hidden,
                            network.zones, network.buckets))
        f.write(q.table.tobytes())
        for array, (dtype, _) in zip(q[:4], _layout(network.hidden, network.zones,
                                                    network.buckets)):
            f.write(array.astype(dtype).tobytes())


def load_v3(path: str) -> Quantised:
    """The integers of a version 3 file, checked as the engine checks them."""
    with open(path, "rb") as f:
        content = f.read()
    bad = ValueError(f"'{path}' is not a version {BUCKETED_VERSION} weights file")
    if len(content) < _HEADER_V3:
        raise bad
    magic, version, hidden, zones, buckets = struct.unpack_from("<5I", content)
    table = np.frombuffer(content, np.uint8, 32, 20)
    if (magic, version) != (MAGIC_HEADER, BUCKETED_VERSION) or hidden not in HIDDEN_SIZES \
            or not 1 <= zones <= MAX_ZONES or not 1 <= buckets <= MAX_BUCKETS \
            or table.max() >= zones:
        raise bad
    layout = _layout(hidden, zones, buckets)
    size = sum(int(np.prod(shape)) * np.dtype(dtype).itemsize for dtype, shape in layout)
    if len(content) != _HEADER_V3 + size:
        raise bad
    arrays, offset = [], _HEADER_V3
    for dtype, shape in layout:
        count = int(np.prod(shape))
        arrays.append(np.frombuffer(content, dtype, count, offset).reshape(shape))
        offset += count * np.dtype(dtype).itemsize
    return Quantised(*arrays, table)


def export(network: PerspectiveNetwork, path: str) -> None:
    (export_v2 if network.table is None else export_v3)(network, path)


def load(path: str):
    """Either version, as quantised_evaluate takes it."""
    with open(path, "rb") as f:
        header = f.read(8)
    version = struct.unpack("<II", header)[1] if len(header) == 8 else None
    return load_v3(path) if version == BUCKETED_VERSION else load_v2(path)


def main():
    parser = argparse.ArgumentParser(description="Export weights for the engine")
    parser.add_argument("--checkpoint", default="perspective.npz")
    parser.add_argument("--output", default="weights.bin")
    args = parser.parse_args()

    with np.load(args.checkpoint) as data:
        network = network_from(data, xp=np)
    export(network, args.output)
    print(f"[Export] Wrote {os.path.getsize(args.output):,} bytes to '{args.output}'")


if __name__ == "__main__":
    main()
