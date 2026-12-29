"""
export_weights.py — Exports trained NumPy weights to weights.bin for chess-nn-eval.

Binary format (must match network.cpp load() exactly):
  Bytes  0- 3:  uint32  MAGIC_HEADER    = 0x4E4E4556  ("NNEV")
  Bytes  4- 7:  uint32  WEIGHTS_VERSION = 1
  Bytes  8-...  float32 L1 weights (768 x 128 = 98,304 floats, row-major)
  ...           float32 L1 biases  (128 floats)
  ...           float32 L2 weights (128 x 1  = 128 floats)
  ...           float32 L2 bias    (1 float)

Usage:
  python export_weights.py --checkpoint model.npz --output weights.bin
"""

import argparse
import struct
import numpy as np
from nn.model import Network

MAGIC_HEADER    = 0x4E4E4556  # ASCII "NNEV"
WEIGHTS_VERSION = 1


def export(checkpoint_path: str, output_path: str) -> None:
    model = Network()
    model.load_numpy(checkpoint_path)

    with open(output_path, "wb") as f:
        # Header
        f.write(struct.pack("<I", MAGIC_HEADER))
        f.write(struct.pack("<I", WEIGHTS_VERSION))

        # Layer 1: weights (768 x 128) then biases (128)
        f.write(model.W1.astype(np.float32).tobytes())
        f.write(model.b1.astype(np.float32).tobytes())

        # Layer 2: weights (128 x 1) then bias (1)
        f.write(model.W2.astype(np.float32).tobytes())
        f.write(model.b2.astype(np.float32).tobytes())

    expected_bytes = 8 + (768 * 128 + 128 + 128 * 1 + 1) * 4
    actual_bytes   = output_path and __import__("os").path.getsize(output_path)
    print(f"[Export] Wrote {actual_bytes:,} bytes to '{output_path}' "
          f"(expected {expected_bytes:,})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export weights to weights.bin")
    parser.add_argument("--checkpoint", default="model.npz",
                        help="Path to .npz checkpoint (default: model.npz)")
    parser.add_argument("--output", default="weights.bin",
                        help="Output binary file path (default: weights.bin)")
    args = parser.parse_args()
    export(args.checkpoint, args.output)

