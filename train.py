"""
train.py — Entry point: load data, train the NN evaluator, export weights.

Training data: Lichess evaluation dataset (CSV format).
  Download from: https://www.kaggle.com/datasets/ronakbadhe/chess-evaluations
  Save to: data/chessData.csv

Expected CSV columns:
  FEN       — board position as FEN string
  Evaluation — Stockfish evaluation (e.g. "+1.23", "-0.45", "#3", "#-7")

Usage:
  python train.py                        # train from scratch
  python train.py --resume model.npz     # resume from checkpoint
  python train.py --epochs 20 --lr 5e-4  # custom hyperparameters
"""

import argparse
import os
import time
import numpy as np

from nn.model import Network
from nn.trainer import Trainer, CP_CLAMP
from nn.features import fen_to_features


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def parse_evaluation(eval_str: str) -> float | None:
    """
    Parses a Stockfish evaluation string into a centipawn float.

    Returns None for positions we skip (e.g. mate-in-N beyond our clamp).
    """
    s = eval_str.strip()
    if s.startswith("#"):
        # Forced mate: use max clamp value with correct sign
        return CP_CLAMP if not s.startswith("#-") else -CP_CLAMP
    try:
        # Stockfish stores pawns (e.g. "+1.23"), convert to centipawns
        return float(s) * 100.0
    except ValueError:
        return None


def load_dataset(csv_path: str, max_rows: int = 2_000_000
                 ) -> tuple[np.ndarray, np.ndarray]:
    """
    Loads a CSV dataset, extracts features and targets.

    Args:
        csv_path: Path to the CSV file.
        max_rows: Cap on positions to load (default 2M — adjust to your RAM).

    Returns:
        (features, targets)
        features: (N, 768) float32
        targets:  (N, 1)   float32  — centipawns, clamped to +-CP_CLAMP
    """
    print(f"[Data] Loading dataset from '{csv_path}' (max {max_rows:,} rows)...")

    features_list = []
    targets_list  = []
    skipped = 0
    loaded  = 0

    with open(csv_path, "r", encoding="utf-8") as f:
        header = f.readline()  # Skip header row

        for line in f:
            if loaded >= max_rows:
                break

            parts = line.strip().split(",")
            if len(parts) < 2:
                continue

            fen      = parts[0].strip()
            eval_str = parts[1].strip()

            cp = parse_evaluation(eval_str)
            if cp is None:
                skipped += 1
                continue

            # Clamp centipawns to suppress huge material imbalances
            cp = max(-CP_CLAMP, min(CP_CLAMP, cp))

            feat = fen_to_features(fen)
            features_list.append(feat)
            targets_list.append(cp)
            loaded += 1

            if loaded % 100_000 == 0:
                print(f"  Loaded {loaded:,} positions...")

    features = np.array(features_list, dtype=np.float32)
    targets  = np.array(targets_list,  dtype=np.float32).reshape(-1, 1)

    print(f"[Data] Loaded {loaded:,} positions, skipped {skipped:,}.")
    return features, targets


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train chess NN evaluator")
    parser.add_argument("--data",       default="data/chessData.csv",
                        help="Path to training CSV (default: data/chessData.csv)")
    parser.add_argument("--max-rows",   type=int, default=2_000_000,
                        help="Max positions to load (default: 2,000,000)")
    parser.add_argument("--epochs",     type=int, default=10,
                        help="Number of training epochs (default: 10)")
    parser.add_argument("--batch-size", type=int, default=1024,
                        help="Mini-batch size (default: 1024)")
    parser.add_argument("--lr",         type=float, default=1e-3,
                        help="Adam learning rate (default: 0.001)")
    parser.add_argument("--resume",     default=None,
                        help="Path to .npz checkpoint to resume from")
    parser.add_argument("--checkpoint", default="model.npz",
                        help="Where to save checkpoints (default: model.npz)")
    parser.add_argument("--output",     default="weights.bin",
                        help="Output binary weights file (default: weights.bin)")
    args = parser.parse_args()

    # --- Model ---
    model = Network()
    if args.resume and os.path.exists(args.resume):
        model.load_numpy(args.resume)

    trainer = Trainer(model, learning_rate=args.lr)

    # --- Data ---
    if not os.path.exists(args.data):
        print(f"[Error] Dataset not found at '{args.data}'.")
        print("  Download from: https://www.kaggle.com/datasets/ronakbadhe/chess-evaluations")
        print("  Save as: data/chessData.csv")
        return

    features, targets = load_dataset(args.data, max_rows=args.max_rows)

    # --- Training ---
    print(f"\n[Train] Starting training: {args.epochs} epochs, "
          f"batch={args.batch_size}, lr={args.lr}")

    for epoch in range(1, args.epochs + 1):
        t0   = time.time()
        loss = trainer.train_epoch(features, targets, batch_size=args.batch_size)
        elapsed = time.time() - t0

        print(f"  Epoch {epoch:3d}/{args.epochs} | "
              f"MSE Loss: {loss:10.2f} | "
              f"RMSE: {loss**0.5:6.2f} cp | "
              f"Time: {elapsed:.1f}s")

        # Save checkpoint after every epoch
        model.save_numpy(args.checkpoint)

    # --- Export ---
    print(f"\n[Export] Exporting weights to '{args.output}'...")
    from export_weights import export
    export(args.checkpoint, args.output)
    print("[Done] Training complete! Copy weights.bin to the chess_nn_eval directory.")


if __name__ == "__main__":
    main()

