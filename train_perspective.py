"""
train_perspective.py — Train the perspective network on prepared arrays.

The data stays on disk (memory-mapped). Positions are grouped into blocks; each
epoch visits the training blocks in a new order, loads a chunk of them into RAM
and shuffles inside the chunk. 1% of the blocks are held out for validation.

Usage:
  python train_perspective.py --data DIR --epochs 30
  python train_perspective.py --data DIR --resume
"""

import argparse
import math
import os
import time

import numpy as np

from nn.backend import asnumpy, get_backend
from nn.perspective import PerspectiveNetwork

BLOCK = 4096


class Adam:
    """The update rule of trainer.py, in place so it also suits the GPU."""

    def __init__(self, network, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.network = network
        self.beta1, self.beta2, self.eps = beta1, beta2, epsilon
        xp = network.xp
        self.m = {k: xp.zeros_like(v) for k, v in network.parameters().items()}
        self.v = {k: xp.zeros_like(v) for k, v in network.parameters().items()}
        self.t = 0

    def step(self, grads: dict, lr: float) -> None:
        self.t += 1
        # Both bias corrections folded into the step size
        rate = lr * math.sqrt(1 - self.beta2 ** self.t) / (1 - self.beta1 ** self.t)
        for key, param in self.network.parameters().items():
            grad, m, v = grads[key], self.m[key], self.v[key]
            m += (1 - self.beta1) * (grad - m)
            v += (1 - self.beta2) * (grad * grad - v)
            param -= rate * m / (self.network.xp.sqrt(v) + self.eps)
        self.network.clip_weights()


def split_blocks(count: int, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """(training blocks, validation blocks, block size) over `count` positions."""
    size = max(1, min(BLOCK, count // 1000))
    order = np.random.default_rng(seed).permutation(math.ceil(count / size))
    held = max(1, len(order) // 100)
    return order[held:], np.sort(order[:held]), size


def rows_of(blocks: np.ndarray, size: int, count: int) -> np.ndarray:
    rows = (blocks[:, None] * size + np.arange(size)).ravel()
    return rows[rows < count]  # the last block may be short


def learning_rate(start: float, end: float, progress: float) -> float:
    """Exponential decay from `start` to `end` as progress goes from 0 to 1."""
    return start * (end / start) ** progress


# What a resumed run must take over: progress, split, shuffle and schedule
STATE_KEYS = ("epoch", "done", "seed", "epochs", "chunk", "count", "batch_size", "lr",
              "lr_final")


def save_checkpoint(path, network, adam, state: dict) -> None:
    arrays = network.numpy_parameters()
    for key in adam.m:
        arrays["m_" + key] = asnumpy(adam.m[key])
        arrays["v_" + key] = asnumpy(adam.v[key])
    # Write aside, then rename: a kill during the write keeps the old file
    with open(path + ".tmp", "wb") as f:
        np.savez(f, t=adam.t, **arrays, **state)
    os.replace(path + ".tmp", path)


def load_checkpoint(path, network, adam) -> dict:
    with np.load(path) as data:
        network.set_parameters(data)
        for key in adam.m:
            adam.m[key] = network.xp.asarray(data["m_" + key])
            adam.v[key] = network.xp.asarray(data["v_" + key])
        adam.t = int(data["t"])
        return {key: data[key].item() for key in STATE_KEYS}


def validation_loss(network, indices, score, batch_size: int) -> float:
    total = 0.0
    for start in range(0, len(score), batch_size):
        part = slice(start, start + batch_size)
        loss, _ = network.loss_and_gradients(indices[part], score[part])
        total += float(loss) * len(score[part])
    return total / len(score)


def train(args) -> None:
    started = time.monotonic()
    xp = get_backend(args.backend)
    indices = np.load(os.path.join(args.data, "indices.npy"), mmap_mode="r")
    score = np.load(os.path.join(args.data, "score.npy"), mmap_mode="r")
    count = len(score)
    if len(indices) != count:
        raise ValueError(f"indices.npy has {len(indices):,} rows, score.npy {count:,}: "
                         "prepare the data again")

    network = PerspectiveNetwork(args.hidden, seed=args.seed, xp=xp)
    adam = Adam(network)
    state = {"epoch": 0, "done": 0, "seed": args.seed, "epochs": args.epochs,
             "chunk": args.chunk, "count": count, "batch_size": args.batch_size,
             "lr": args.lr, "lr_final": args.lr_final}
    if args.resume:
        state = load_checkpoint(args.checkpoint, network, adam)
        if state["count"] != count:
            # Another split would move training positions into the validation set
            raise ValueError(f"the checkpoint was trained on {state['count']:,} positions, "
                             f"not {count:,}")

    batch_size = state["batch_size"]
    blocks, held, size = split_blocks(count, state["seed"])
    held_rows = rows_of(held, size, count)
    val_indices = xp.asarray(indices[held_rows])
    val_score = xp.asarray(score[held_rows])
    train_count = count - len(held_rows)
    print(f"[Train] {train_count:,} training and {len(held_rows):,} validation positions, "
          f"hidden {network.hidden}, {state['epochs']} epochs, {xp.__name__}")

    loss_sum, loss_count, seen = xp.zeros(()), 0, 0
    last_report = time.monotonic()

    def report():
        nonlocal loss_sum, loss_count, seen, last_report
        train_loss = float(loss_sum) / max(1, loss_count)
        rate = seen / max(1e-9, time.monotonic() - last_report)
        print(f"  epoch {state['epoch'] + 1}/{state['epochs']} "
              f"{100 * state['done'] / train_count:5.1f}% | lr {lr:.2e} | "
              f"train {train_loss:.6f} | "
              f"val {validation_loss(network, val_indices, val_score, batch_size):.6f} | "
              f"{rate:,.0f} pos/s", flush=True)
        loss_sum, loss_count, seen = xp.zeros(()), 0, 0
        last_report = time.monotonic()

    lr = state["lr"]
    per_chunk = max(1, state["chunk"] // size)
    while state["epoch"] < state["epochs"]:
        rng = np.random.default_rng((state["seed"], state["epoch"]))
        order = rng.permutation(blocks)
        position = 0  # positions of this epoch before the current chunk
        for first in range(0, len(order), per_chunk):
            rows = rows_of(order[first:first + per_chunk], size, count)
            shuffle = rng.permutation(len(rows))  # drawn even if skipped, for resume
            start, position = position, position + len(rows)
            if position <= state["done"]:
                continue

            # Read in file order (fast on disk), then shuffle in memory
            rows.sort()
            chunk_indices = xp.asarray(indices[rows][shuffle])
            chunk_score = xp.asarray(score[rows][shuffle])
            for at in range(state["done"] - start, len(rows), batch_size):
                batch = chunk_score[at:at + batch_size]
                progress = (state["epoch"] + state["done"] / train_count) / state["epochs"]
                lr = learning_rate(state["lr"], state["lr_final"], progress)
                loss, grads = network.loss_and_gradients(
                    chunk_indices[at:at + batch_size], batch)
                adam.step(grads, lr)

                loss_sum += loss
                loss_count += 1
                seen += len(batch)
                state["done"] += len(batch)

                now = time.monotonic()
                if args.max_seconds and now - started >= args.max_seconds:
                    report()
                    save_checkpoint(args.checkpoint, network, adam, state)
                    print(f"[Train] Time limit reached; saved '{args.checkpoint}'")
                    return
                if now - last_report >= args.report_seconds:
                    report()

        report()
        state["epoch"] += 1
        state["done"] = 0
        save_checkpoint(args.checkpoint, network, adam, state)
    print(f"[Train] Done; saved '{args.checkpoint}'")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the perspective network")
    parser.add_argument("--data", required=True,
                        help="Directory with indices.npy and score.npy")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden", type=int, default=256,
                        help="Accumulator width (weights.bin version 2 needs 256)")
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-final", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk", type=int, default=8_000_000,
                        help="Positions shuffled together in RAM")
    parser.add_argument("--checkpoint", default="perspective.npz")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from --checkpoint; keeps its hidden size, "
                             "seed, epochs, chunk, batch size and learning rates")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Stop and save after this long")
    parser.add_argument("--report-seconds", type=float, default=30)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default=None)
    return parser


def main():
    args = build_parser().parse_args()
    if args.resume:
        with np.load(args.checkpoint) as data:
            args.hidden = data["b1"].size
    train(args)


if __name__ == "__main__":
    main()
