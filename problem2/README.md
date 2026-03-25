# Problem 2: Character-Level Name Generation Using RNN Variants

**Course:** CSL 7640 — Natural Language Understanding  
**Assignment:** 2 | **Institute:** IIT Jodhpur

---

## Overview

This project implements and compares three character-level recurrent models for generating Indian names:

1. **Vanilla RNN** — two-layer RNN with tanh activations (baseline)
2. **Bidirectional LSTM (BLSTM)** — single-layer BiLSTM; generation uses the extracted forward direction
3. **Attention RNN** — RNN cell with Bahdanau additive attention over past hidden states

All models are trained on the same dataset and evaluated on **Novelty Rate** and **Diversity**.

---

## Project Structure

```
nlu_a2_p2/
│
├── TrainingNames.txt          # 1073 Indian names, one per line
│
├── models.py                  # VanillaRNN, BidirectionalLSTM, AttentionRNN
├── dataset.py                 # CharVocab, NameDataset, DataLoader utilities
├── train.py                   # Training loop, novelty and diversity metrics
├── main.py                    # Full pipeline: data -> train -> evaluate -> save
│
├── vanilla_rnn.pt             # Saved weights (created after training)
├── blstm.pt                   # Saved weights (created after training)
├── attention_rnn.pt           # Saved weights (created after training)
│
├── generated_vanillarnn.txt   # 500 generated names — Vanilla RNN
├── generated_blstm.txt        # 500 generated names — BLSTM
├── generated_attentionrnn.txt # 500 generated names — Attention RNN
│
└── report.tex                 # LaTeX report
```

---

## Requirements

- Python 3.8+
- PyTorch 2.0+

Install dependencies:

```bash
pip install torch
```

No other external libraries are needed. Everything is implemented with PyTorch — no gensim, no sklearn.

---

## How to Run

```bash
python main.py
```

This single command runs the entire pipeline:

1. Loads `TrainingNames.txt` and builds the character vocabulary
2. Splits data 90% train / 10% validation
3. Trains all three models sequentially with early stopping
4. Generates 500 names per model at temperature 0.8
5. Prints a comparison table and saves generated names to `.txt` files

Training takes roughly 2–5 minutes on CPU. Early stopping usually kicks in well before epoch 80.

---

## Hyperparameters

All settings live in the `HP` dictionary at the top of `main.py`. Change values there without touching anything else.

| Parameter | Default | Description |
|---|---|---|
| `embed_dim` | 64 | Character embedding size |
| `hidden_size` | 256 | RNN/LSTM hidden units |
| `attn_dim` | 128 | Attention alignment layer size |
| `num_epochs` | 80 | Upper bound; early stopping usually fires first |
| `lr` | 0.001 | Adam learning rate |
| `patience` | 15 | Early stopping patience in epochs |
| `temperature` | 0.8 | Sampling temperature at generation time |
| `num_generate` | 500 | Names generated per model for evaluation |
| `val_split` | 0.10 | Fraction of data held out for validation |

---

## Model Summaries

| Model | Parameters | Layers | Key Design Choice |
|---|---|---|---|
| Vanilla RNN | 223,325 | 2 | tanh activations, gradient clipping |
| BLSTM | 998,493 | 1 (fixed) | BiLSTM training, forward LSTM for inference |
| Attention RNN | 164,829 | 1 | Additive attention over all past hidden states |

> **Why is BLSTM fixed at 1 layer?**  
> In a stacked BiLSTM, layer 1's forward weight matrix is `(4H, 2H)` because it takes concatenated forward+backward outputs from layer 0 as input. The standalone generation LSTM expects `(4H, H)`. That size mismatch makes weight copying impossible. Using one layer means both LSTMs have `weight_ih` of shape `(4H, E)` — identical, so copying is exact.

---

## Results

500 names generated per model, temperature = 0.8:

| Model | Novelty Rate | Diversity | Avg Length (chars) |
|---|---|---|---|
| Vanilla RNN | 0.9297 | 0.9618 | 6.52 |
| BLSTM | 0.9259 | 0.9639 | 6.73 |
| **Attention RNN** | **0.9300** | **0.9680** | 6.45 |

- **Novelty Rate** — fraction of generated names not in the training set (higher = better generalisation)
- **Diversity** — fraction of generated names that are unique (higher = less repetition)

The attention RNN scores best on both metrics despite having the fewest parameters.

---

## Sample Generated Names

| Vanilla RNN | BLSTM | Attention RNN |
|---|---|---|
| Yagani | Prabha | Meetha |
| Sankath | Malesh | Sumendra |
| Shavina | Manjali | Aroshi |
| Bhavan | Ramapari | Rameeth |
| Anashya | Shailajjo | Sarajani |

---

## Evaluation Metrics

Both are computed inside `evaluate_model()` in `train.py`.

**Novelty Rate** — what fraction of generated names are new:

```
Novelty = |{n in G : n not in T}| / |G|
```

**Diversity** — what fraction of generated names are unique:

```
Diversity = |unique(G)| / |G|
```

Both comparisons are case-insensitive.

---

## File Descriptions

**`models.py`**  
Three model classes. Each exposes `forward()` for teacher-forced training and `generate()` for autoregressive inference. `BidirectionalLSTM` additionally exposes `prepare_for_generation()`, which must be called once after training finishes to copy the forward LSTM weights into the inference network.

**`dataset.py`**  
`CharVocab` maps characters to integers with fixed special tokens: `0=<PAD>`, `1=<SOS>`, `2=<EOS>`. `NameDataset` creates `(input, target)` pairs for teacher forcing. `_collate` pads variable-length sequences within each batch so they stack into a tensor.

**`train.py`**  
`train_model()` runs the full training loop — Adam optimiser, ReduceLROnPlateau scheduler (halves lr after 5 stagnant epochs), early stopping (restores best checkpoint). `evaluate_model()` generates names and computes novelty, diversity, and average length.

**`main.py`**  
Ties everything together. Reads data, builds vocab, instantiates models, calls training and evaluation, prints the comparison table, and writes generated name files. The `HP` dict at the top is the single place to adjust any setting.
