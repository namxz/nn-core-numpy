"""
Unit tests for binary weight export.
Verifies contract with C++ engine:
  - Magic header: 0x4E4E4556 ("NNEV")
  - Version: 1
  - Exact file size: 8 + (768*128 + 128 + 128*1 + 1) * 4 = 394,376 bytes
"""

import os
import struct
import unittest

from nn.model import Network
from export_weights import export, MAGIC_HEADER, WEIGHTS_VERSION


class TestExportWeights(unittest.TestCase):

    def setUp(self):
        self.chk_path = "test_model_export.npz"
        self.bin_path = "test_weights.bin"

        # Create dummy model and save checkpoint
        model = Network(seed=42)
        model.save_numpy(self.chk_path)

    def tearDown(self):
        for path in (self.chk_path, self.bin_path):
            if os.path.exists(path):
                os.remove(path)

    def test_export_file_size_and_header(self):
        export(self.chk_path, self.bin_path)

        # 1. Check exact size: 8 bytes header + 98,562 floats * 4 bytes
        expected_size = 8 + (768 * 128 + 128 + 128 * 1 + 1) * 4  # 394,376 bytes
        self.assertEqual(os.path.getsize(self.bin_path), expected_size)

        # 2. Check binary header
        with open(self.bin_path, "rb") as f:
            magic, version = struct.unpack("<II", f.read(8))
            self.assertEqual(magic, MAGIC_HEADER)
            self.assertEqual(version, WEIGHTS_VERSION)


if __name__ == "__main__":
    unittest.main()