# nn-core-numpy

> NumPy-only neural network trained to evaluate chess positions from the side-to-move's perspective.
> Weights are exported to `weights.bin` and loaded at runtime by [chess-nn-eval](https://github.com/namxz/chess-nn-eval).

---

## Architecture

```
Input:  768 features  (12 piece types x 64 squares, side-to-move POV)
Hidden: 128 neurons   (ReLU activation)
Output: 1 neuron      (centipawns, side-to-move POV, linear)
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Training Data

Download the Lichess evaluation dataset:
- **Source**: https://www.kaggle.com/datasets/ronakbadhe/chess-evaluations
- **Save as**: `data/chessData.csv`

---

## Training

```bash
# Train from scratch (10 epochs, 2M positions)
python train.py

# Resume from checkpoint
python train.py --resume model.npz

# Custom hyperparameters
python train.py --epochs 20 --lr 5e-4 --batch-size 2048
```

Checkpoints are saved to `model.npz` after every epoch.

---

## Export Weights

```bash
python export_weights.py --checkpoint model.npz --output weights.bin
```

Copy `weights.bin` to the same directory as `chess_nn_eval.exe`.

---

## Perspective network (weights versions 2 and 3)

A second, larger network for tens of millions of positions: both sides' views
share one input layer, the two accumulators pass through a squared clipped ReLU
into one output. Backpropagation is written by hand; the same code runs on NumPy,
or on a CUDA GPU if [CuPy](https://cupy.dev) is installed.

```
input  = 768 features per king zone; each view mirrors the files if its own king is on a-d
output = [act(acc_us), act(acc_them)] @ W2[bucket] + b2[bucket]     act(x) = clip(x, 0, 1)^2
score  = output * 400                               centipawns, side to move
loss   = mean((sigmoid(output) - target)^2)
target = lambda * sigmoid(cp / 400) + (1 - lambda) * result
```

- **Zones** (`--zones`, default 4): the own king's mirrored square picks the input
  weights. With several zones each uses a shared part plus its own (a factoriser).
  `--zone-table` gives 32 other entries (ranks 1-8, files e-h).
- **Buckets** (`--buckets`, default 8): output weights by `(pieces - 2) // 4`.
- **Width** (`--hidden`): the engine takes 256 or 512.
- `--format 2` trains the older network: one zone, no mirroring, one output.

The prepared data does not depend on any of these.

Optional packages: `pip install pyarrow` (Lichess preparation) and `pip install "cupy-cuda13x[ctk]"`
(GPU training; pick the package for your CUDA version). `NN_BACKEND=numpy|cupy` forces a backend.

```bash
# 1a. Parquet -> indices.npy, score.npy (quiet positions, side-to-move scores)
#     Data: https://huggingface.co/datasets/Lichess/chess-position-evaluations (CC0)
python prepare_data.py data/data_0000.parquet --out data/prepared
# 1b. The engine's self-play files -> indices.npy, score.npy, result.npy
python prepare_selfplay.py games.bin [more.bin ...] --out data/selfplay

# 2. Train; --resume continues from the checkpoint, --max-seconds bounds the run
python train_perspective.py --data data/prepared --epochs 30
python train_perspective.py --data data/prepared --resume

# 2b. Fine-tune from a checkpoint (fresh optimiser) on a mix of data: three of
#     every four positions from the first directory, results weighing 30%
python train_perspective.py --data data/prepared:3 data/selfplay:1 --lambda 0.7 \
    --init perspective.npz --checkpoint tuned.npz --epochs 5 --lr 2e-4

# 3. Export for the engine, and print its integer scores for comparison
python export_perspective.py --checkpoint perspective.npz --output weights.bin
python evaluate_fens.py --weights weights.bin "<fen>"
```

Shares apply to all directories or to none (then they follow size). The validation
loss is reported for each directory. Resuming needs the same directories in the
same order.

`weights.bin` is little-endian and starts with `uint32` magic `0x4E4E4556` and the version:

- **Version 2** (`--format 2`): `float32` W1 (768 x 256, row-major), b1 (256), W2 (512), b2 (1).
- **Version 3**: `uint32` H, K, O; 32 bytes of zone table; `int16` w1 (K*768 x H), b1 (H),
  w2 (O x 2H); `int32` b2 (O). Already quantised.

The integer arithmetic the engine must reproduce is defined in [`nn/quantise.py`](nn/quantise.py).

---

## Binary Format (`weights.bin`)

| Offset | Type | Content |
|---|---|---|
| 0 | uint32 | Magic header `0x4E4E4556` ("NNEV") |
| 4 | uint32 | Weights version = 1 |
| 8 | float32 x 98304 | Layer 1 weights (768 x 128) |
| ... | float32 x 128 | Layer 1 biases |
| ... | float32 x 128 | Layer 2 weights (128 x 1) |
| ... | float32 x 1 | Layer 2 bias |
