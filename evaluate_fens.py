"""
evaluate_fens.py — Print "fen<TAB>score" with the engine's integer arithmetic,
to compare against chess-nn-eval.

Usage:
  python evaluate_fens.py --weights weights.bin "<fen>" ["<fen>" ...]
  python evaluate_fens.py --weights weights.bin < fens.txt
"""

import argparse
import sys

from export_perspective import load_v2
from nn.encode import encode_fens
from nn.quantise import quantised_evaluate


def main():
    parser = argparse.ArgumentParser(description="Evaluate FENs")
    parser.add_argument("fens", nargs="*", help="FENs (default: one per line on stdin)")
    parser.add_argument("--weights", default="weights.bin")
    args = parser.parse_args()

    fens = args.fens or [line.strip() for line in sys.stdin if line.strip()]
    if not fens:
        return
    scores = quantised_evaluate(load_v2(args.weights), encode_fens(fens))
    for fen, score in zip(fens, scores):
        print(f"{fen}\t{score}")


if __name__ == "__main__":
    main()
