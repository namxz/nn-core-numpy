"""
prepare_data.py — Turn Lichess evaluation parquet files into training arrays.

Usage:
  python prepare_data.py data_0000.parquet [more.parquet ...] [--out DIR]
"""

import argparse
import os

import pyarrow as pa

from nn.dataset import prepare


def main():
    parser = argparse.ArgumentParser(description="Prepare Lichess parquet files")
    parser.add_argument("parquet", nargs="+", help="Lichess evaluation parquet file(s)")
    parser.add_argument("--out", default=None,
                        help="Output directory (default: that of the first file)")
    args = parser.parse_args()

    pa.set_cpu_count(4)  # leave the other cores to other jobs
    prepare(args.parquet, args.out or os.path.dirname(os.path.abspath(args.parquet[0])))


if __name__ == "__main__":
    main()
