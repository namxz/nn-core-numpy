"""
train_perspective.py — Train the perspective network on prepared arrays.

The data stays on disk (memory-mapped). Positions are grouped into blocks; each
epoch visits the training blocks in a new order, loads a chunk of them into RAM
and shuffles inside the chunk. 1% of the blocks are held out for validation.

A data directory holds indices.npy, score.npy and, optionally, result.npy. With
several directories, shares say how often each is drawn from (by default in
proportion to size), and every chunk mixes them in those proportions.

Usage:
  python train_perspective.py --data DIR --epochs 30
  python train_perspective.py --data DIR:3 OTHER:1 --lambda 0.8 --init old.npz
  python train_perspective.py --data DIR --resume
"""

import argparse
import math
import os
import time

import numpy as np

from nn.backend import asnumpy, get_backend
from nn.perspective import ZONE_TABLES, PerspectiveNetwork, network_from

BLOCK = 4096
NO_RESULT = 255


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


class Source:
    """One data directory, memory-mapped, and its split."""

    def __init__(self, spec: str):
        path, colon, share = spec.rpartition(":")
        if colon:
            self.share = float(share)
            if not self.share > 0:
                raise ValueError(f"the share in '{spec}' must be positive")
        else:
            path, self.share = spec, None
        self.name = os.path.basename(os.path.normpath(path))
        self.indices = np.load(os.path.join(path, "indices.npy"), mmap_mode="r")
        self.score = np.load(os.path.join(path, "score.npy"), mmap_mode="r")
        result = os.path.join(path, "result.npy")
        self.result = np.load(result, mmap_mode="r") if os.path.exists(result) else None
        self.count = len(self.score)
        if len(self.indices) != self.count or (self.result is not None
                                               and len(self.result) != self.count):
            raise ValueError(f"'{path}': indices.npy has {len(self.indices):,} rows, "
                             f"score.npy {self.count:,}: prepare the data again")

    def split(self, seed: int) -> None:
        self.blocks, held, self.size = split_blocks(self.count, seed)
        self.held_rows = rows_of(held, self.size, self.count)

    def read(self, rows: np.ndarray) -> tuple:
        """(indices, score, result) of the given rows."""
        result = (np.full(len(rows), NO_RESULT, np.uint8) if self.result is None
                  else self.result[rows])
        return self.indices[rows], self.score[rows], result


def epoch_plan(sources: list, rng) -> list:
    """
    (source, block) pairs of one epoch, spread so that any stretch holds the
    sources in proportion. Without shares that is every training block once; with
    them the epoch keeps about that length, and a source may repeat or be cut.
    """
    total = sum(s.count - len(s.held_rows) for s in sources)
    shares = sum(s.share or 0 for s in sources)
    plan, keys = [], []
    for number, source in enumerate(sources):
        need = len(source.blocks) if source.share is None else \
            max(1, round(source.share / shares * total / source.size))
        passes = [rng.permutation(source.blocks)
                  for _ in range(math.ceil(need / len(source.blocks)))]
        plan += [(number, block) for block in np.concatenate(passes)[:need]]
        keys.append((np.arange(need) + 0.5) / need)
    return [plan[i] for i in np.argsort(np.concatenate(keys), kind="stable")]


def load_chunk(sources: list, part: list) -> tuple:
    """(indices, score, result) of the blocks in `part`, each source in file order."""
    pieces = []
    for number, source in enumerate(sources):
        blocks = np.array([block for n, block in part if n == number], dtype=np.int64)
        if len(blocks):
            rows = rows_of(blocks, source.size, source.count)
            rows.sort()  # fast on disk
            pieces.append(source.read(rows))
    return tuple(np.concatenate(column) for column in zip(*pieces))


def initialise(network, path: str) -> None:
    """Starts from another checkpoint's weights; missing parts stay as they are."""
    with np.load(path) as data:
        values = {name: data[name] for name in data.files if name in network.names}
        if data["b1"].size != network.hidden:
            raise ValueError(f"'{path}' has {data['b1'].size} hidden neurons, "
                             f"not {network.hidden}")
        if "W1z" in data.files and (network.zones == 1
                                    or not np.array_equal(data["table"], network.table)):
            raise ValueError(f"'{path}' was trained with other king zones")
    if values["b2"].size == 1:  # One output: it starts every bucket
        values["W2"] = np.repeat(values["W2"], network.buckets, axis=1)
        values["b2"] = np.repeat(values["b2"], network.buckets)
    elif values["b2"].size != network.buckets:
        raise ValueError(f"'{path}' has {values['b2'].size} output buckets, "
                         f"not {network.buckets}")
    network.set_parameters({**network.numpy_parameters(), **values})
    network.clip_weights()


# What a resumed run must take over: progress, split, shuffle and schedule
STATE_KEYS = ("epoch", "done", "seed", "epochs", "chunk", "count", "batch_size", "lr",
              "lr_final", "lam", "counts", "shares")
# Absent from checkpoints of earlier versions
STATE_DEFAULTS = {"lam": 1.0, "counts": "", "shares": ""}


def save_checkpoint(path, network, adam, state: dict) -> None:
    arrays = network.numpy_parameters()
    for key in adam.m:
        arrays["m_" + key] = asnumpy(adam.m[key])
        arrays["v_" + key] = asnumpy(adam.v[key])
    if network.table is not None:
        arrays["table"] = network.table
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
        return {key: data[key].item() if key in data.files else STATE_DEFAULTS[key]
                for key in STATE_KEYS}


def validation_loss(network, indices, score, batch_size: int, result=None,
                    lam: float = 1.0) -> float:
    total = 0.0
    for start in range(0, len(score), batch_size):
        part = slice(start, start + batch_size)
        loss, _ = network.loss_and_gradients(
            indices[part], score[part], None if result is None else result[part], lam)
        total += float(loss) * len(score[part])
    return total / len(score)


def new_network(args, xp) -> PerspectiveNetwork:
    if args.format == 2:
        return PerspectiveNetwork(args.hidden, seed=args.seed, xp=xp)
    table = args.zone_table or ZONE_TABLES.get(args.zones)
    if table is None:
        raise ValueError(f"--zones {args.zones} needs --zone-table")
    if min(table) < 0 or max(table) != args.zones - 1:
        raise ValueError(f"--zone-table must name zones 0 to {args.zones - 1}")
    return PerspectiveNetwork(args.hidden, seed=args.seed, xp=xp, table=table,
                              buckets=args.buckets)


def train(args) -> None:
    started = time.monotonic()
    xp = get_backend(args.backend)
    sources = [Source(spec) for spec in args.data]
    if len({source.share is None for source in sources}) > 1:
        raise ValueError("give a share to every --data directory, or to none")
    count = sum(source.count for source in sources)
    if args.resume and args.init:
        raise ValueError("--init starts a new run; it cannot be combined with --resume")

    state = {"epoch": 0, "done": 0, "seed": args.seed, "epochs": args.epochs,
             "chunk": args.chunk, "count": count, "batch_size": args.batch_size,
             "lr": args.lr, "lr_final": args.lr_final, "lam": args.lam,
             "counts": ",".join(str(source.count) for source in sources),
             "shares": ",".join(str(source.share or "") for source in sources)}
    if args.resume:
        with np.load(args.checkpoint) as data:
            network = network_from(data, xp=xp)
    else:
        network = new_network(args, xp)
        if args.init:
            initialise(network, args.init)
    adam = Adam(network)
    if args.resume:
        counts = state["counts"]
        state = load_checkpoint(args.checkpoint, network, adam)
        if state["count"] != count or state["counts"] not in ("", counts):
            # Another split would move training positions into the validation set
            raise ValueError(f"the checkpoint was trained on {state['count']:,} positions "
                             f"({state['counts']}), not {count:,} ({counts})")
        # Shares are part of the sampling, so they come from the checkpoint
        for source, share in zip(sources, state["shares"].split(",")):
            source.share = float(share) if share else None

    batch_size, lam = state["batch_size"], state["lam"]
    for source in sources:
        source.split(state["seed"])
    validation = [[xp.asarray(column) for column in source.read(source.held_rows)]
                  for source in sources]
    weights = [source.share or source.count for source in sources]
    held = sum(len(source.held_rows) for source in sources)
    print(f"[Train] {count - held:,} training and {held:,} validation positions, "
          f"hidden {network.hidden}, zones {network.zones}, buckets {network.buckets}, "
          f"version {2 if network.table is None else 3}, lambda {lam}, "
          f"{state['epochs']} epochs, {xp.__name__}")

    loss_sum, loss_count, seen = xp.zeros(()), 0, 0
    last_report = time.monotonic()

    def report():
        nonlocal loss_sum, loss_count, seen, last_report
        train_loss = float(loss_sum) / max(1, loss_count)
        rate = seen / max(1e-9, time.monotonic() - last_report)
        losses = [validation_loss(network, i, c, batch_size, r, lam) for i, c, r in validation]
        overall = sum(w * loss for w, loss in zip(weights, losses)) / sum(weights)
        each = "" if len(sources) == 1 else " (" + ", ".join(
            f"{source.name} {loss:.6f}" for source, loss in zip(sources, losses)) + ")"
        print(f"  epoch {state['epoch'] + 1}/{state['epochs']} "
              f"{100 * state['done'] / train_count:5.1f}% | lr {lr:.2e} | "
              f"train {train_loss:.6f} | "
              f"val {overall:.6f}{each} | "
              f"{rate:,.0f} pos/s", flush=True)
        loss_sum, loss_count, seen = xp.zeros(()), 0, 0
        last_report = time.monotonic()

    lr = state["lr"]
    size = max(source.size for source in sources)
    per_chunk = max(1, state["chunk"] // size)
    while state["epoch"] < state["epochs"]:
        rng = np.random.default_rng((state["seed"], state["epoch"]))
        plan = epoch_plan(sources, rng)
        train_count = sum(min(sources[n].size, sources[n].count - block * sources[n].size)
                          for n, block in plan)
        position = 0  # positions of this epoch before the current chunk
        for first in range(0, len(plan), per_chunk):
            part = plan[first:first + per_chunk]
            rows = sum(min(sources[n].size, sources[n].count - block * sources[n].size)
                       for n, block in part)
            shuffle = rng.permutation(int(rows))  # drawn even if skipped, for resume
            start, position = position, position + int(rows)
            if position <= state["done"]:
                continue

            # Read in file order, then shuffle in memory
            chunk_indices, chunk_score, chunk_result = (
                xp.asarray(column[shuffle]) for column in load_chunk(sources, part))
            for at in range(state["done"] - start, int(rows), batch_size):
                batch = chunk_score[at:at + batch_size]
                progress = (state["epoch"] + state["done"] / train_count) / state["epochs"]
                lr = learning_rate(state["lr"], state["lr_final"], progress)
                loss, grads = network.loss_and_gradients(
                    chunk_indices[at:at + batch_size], batch,
                    chunk_result[at:at + batch_size], lam)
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
    parser.add_argument("--data", required=True, nargs="+", action="extend",
                        metavar="DIR[:SHARE]",
                        help="Directories with indices.npy, score.npy and optionally result.npy")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden", type=int, default=256,
                        help="Accumulator width (the engine takes 256 or 512)")
    parser.add_argument("--format", type=int, choices=(2, 3), default=3,
                        help="weights.bin version; 2 has no zones, mirroring or buckets")
    parser.add_argument("--zones", type=int, default=4, help="King zones (version 3)")
    parser.add_argument("--zone-table", type=int, nargs=32, default=None, metavar="ZONE",
                        help="Zone by mirrored king square: ranks 1-8, files e-h")
    parser.add_argument("--buckets", type=int, default=8,
                        help="Output buckets by piece count (version 3)")
    parser.add_argument("--lambda", dest="lam", type=float, default=1.0,
                        help="Weight of the score against the game result in the target")
    parser.add_argument("--init", default=None,
                        help="Start from this checkpoint's weights, with a fresh optimiser")
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-final", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk", type=int, default=8_000_000,
                        help="Positions shuffled together in RAM")
    parser.add_argument("--checkpoint", default="perspective.npz")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from --checkpoint; keeps its network, seed, epochs, "
                             "chunk, batch size, learning rates, lambda and shares")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Stop and save after this long")
    parser.add_argument("--report-seconds", type=float, default=30)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default=None)
    return parser


def main():
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
