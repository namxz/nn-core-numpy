# nn-core-numpy

> NumPy-only neural network trained to evaluate chess positions from the side-to-move's perspective.
> Weights are exported to `weights.bin` and loaded at runtime by [chess-nn-eval](https://github.com/kymahns/chess-nn-eval).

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

## Binary Format (`weights.bin`)

| Offset | Type | Content |
|---|---|---|
| 0 | uint32 | Magic header `0x4E4E4556` ("NNEV") |
| 4 | uint32 | Weights version = 1 |
| 8 | float32 x 98304 | Layer 1 weights (768 x 128) |
| ... | float32 x 128 | Layer 1 biases |
| ... | float32 x 128 | Layer 2 weights (128 x 1) |
| ... | float32 x 1 | Layer 2 bias |
