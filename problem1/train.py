import json
import random
import logging
import time
from pathlib import Path
from collections import Counter

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger(__name__)

TOKENISED_CORPUS = Path("data/corpus/tokenised.txt")
MODELS_DIR       = Path("data/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_sentences(path):
    """Read tokenised corpus. Each line is one document."""
    sentences = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            tokens = line.strip().split()
            if tokens:
                sentences.append(tokens)
    return sentences


def build_vocab(sentences, min_count=1):
    """
    Build vocabulary and precompute the cumulative noise distribution.

    min_count=1 keeps all words including rare domain terms like 'btech',
    'ug', 'phd' that appear infrequently but matter for the analogy tests.
    """
    counts   = Counter(w for s in sentences for w in s)
    vocab    = {w: i for i, (w, c) in
                enumerate(sorted(counts.items())) if c >= min_count}
    idx2word = {i: w for w, i in vocab.items()}

    freqs      = np.array([counts[idx2word[i]] for i in range(len(vocab))], dtype=float)
    noise      = freqs ** 0.75
    noise      /= noise.sum()
    noise_cdf  = np.cumsum(noise)   # precomputed once here, used in every sample call

    return vocab, idx2word, noise_cdf


def sigmoid(x):
    # Clip to [-6, 6] prevents float overflow in exp for extreme dot products
    return 1.0 / (1.0 + np.exp(-np.clip(x, -6, 6)))


class Word2VecModel:
    """
    Container for trained word vectors and vocabulary metadata.
    Supports cosine similarity, nearest-neighbour lookup, and analogy queries.
    """

    def __init__(self, W, vocab, idx2word, config):
        self.W        = W
        self.vocab    = vocab
        self.idx2word = idx2word
        self.config   = config

        # Normalised rows let cosine similarity reduce to a dot product,
        # which numpy computes much faster via BLAS routines.
        norms       = np.linalg.norm(W, axis=1, keepdims=True)
        self.W_norm = W / (norms + 1e-8)

    def __contains__(self, word):
        return word in self.vocab

    def __len__(self):
        return len(self.vocab)

    def vector(self, word):
        return self.W[self.vocab[word]]

    def similarity(self, w1, w2):
        """Cosine similarity between two words."""
        v1 = self.W_norm[self.vocab[w1]]
        v2 = self.W_norm[self.vocab[w2]]
        return float(np.dot(v1, v2))

    def most_similar(self, word, topn=5):
        """Return topn nearest neighbours by cosine similarity."""
        if word not in self.vocab:
            return []
        vec  = self.W_norm[self.vocab[word]]
        sims = self.W_norm @ vec
        sims[self.vocab[word]] = -1   # exclude the query word itself
        top  = np.argsort(sims)[::-1][:topn]
        return [self.idx2word[i] for i in top]

    def analogy(self, a, b, c):
        """
        Solve  a : b :: c : ?  via vector arithmetic  b - a + c.
        Returns the single best word, excluding the three query words.
        """
        if not all(w in self.vocab for w in (a, b, c)):
            return None
        target = (self.W_norm[self.vocab[b]]
                  - self.W_norm[self.vocab[a]]
                  + self.W_norm[self.vocab[c]])
        target /= (np.linalg.norm(target) + 1e-8)

        sims = self.W_norm @ target
        for w in (a, b, c):
            sims[self.vocab[w]] = -1

        return self.idx2word[int(np.argmax(sims))]

    def save(self, path):
        np.save(str(path) + ".npy", self.W)
        with open(str(path) + ".json", "w") as f:
            json.dump({"vocab": self.vocab, "config": self.config}, f)
        log.info("Model saved: %s", path)

    @classmethod
    def load(cls, path):
        W    = np.load(str(path) + ".npy")
        with open(str(path) + ".json") as f:
            meta = json.load(f)
        vocab    = meta["vocab"]
        idx2word = {int(i): w for w, i in vocab.items()}
        return cls(W, vocab, idx2word, meta["config"])


def _negative_sample(noise_cdf, k, exclude):
    """
    Draw k noise word indices using the precomputed CDF.
    np.searchsorted on a precomputed CDF is O(log V) per sample.
    """
    samples = []
    V = len(noise_cdf)
    while len(samples) < k:
        idx = int(np.searchsorted(noise_cdf, random.random()))
        idx = min(idx, V - 1)
        if idx not in exclude:
            samples.append(idx)
    return samples


def _train_skipgram(W, C, sent, window, neg_k, noise_cdf, lr):
    """
    Skip-gram update for one sentence.
    Random window size per center word — equivalent to weighting closer
    context words more heavily in expectation, as described in the paper.
    """
    n = len(sent)
    for i, center in enumerate(sent):
        win       = random.randint(1, window)
        ctx_range = [j for j in range(max(0, i - win), min(n, i + win + 1))
                     if j != i]

        for j in ctx_range:
            pos     = sent[j]
            neg     = _negative_sample(noise_cdf, neg_k, {center, pos})
            h       = W[center].copy()
            grad_h  = np.zeros_like(h)

            s = sigmoid(h @ C[pos])
            grad_h    += (s - 1.0) * C[pos]
            C[pos]    -= lr * (s - 1.0) * h

            for n_idx in neg:
                s = sigmoid(h @ C[n_idx])
                grad_h      += s * C[n_idx]
                C[n_idx]    -= lr * s * h

            W[center] -= lr * grad_h


def _train_cbow(W, C, sent, window, neg_k, noise_cdf, lr):
    """
    CBOW update for one sentence.
    Hidden layer = mean of context vectors. Gradient flows back equally
    to every context word (standard CBOW formulation).
    """
    n = len(sent)
    for i, center in enumerate(sent):
        win      = random.randint(1, window)
        ctx      = (sent[max(0, i - win):i] +
                    sent[i + 1:min(n, i + win + 1)])
        if not ctx:
            continue

        h      = W[ctx].mean(axis=0)
        neg    = _negative_sample(noise_cdf, neg_k, {center} | set(ctx))
        grad_h = np.zeros_like(h)

        s = sigmoid(h @ C[center])
        grad_h      += (s - 1.0) * C[center]
        C[center]   -= lr * (s - 1.0) * h

        for n_idx in neg:
            s = sigmoid(h @ C[n_idx])
            grad_h     += s * C[n_idx]
            C[n_idx]   -= lr * s * h

        grad_ctx = grad_h / len(ctx)
        for ctx_idx in ctx:
            W[ctx_idx] -= lr * grad_ctx


def train(sentences, sg, embed_dim, window, neg_k, epochs, lr, min_count):
    """
    Train Word2Vec and return a Word2VecModel.
    """
    vocab, idx2word, noise_cdf = build_vocab(sentences, min_count)
    V = len(vocab)
    log.info("Vocab=%d  sg=%d  dim=%d  win=%d  neg=%d", V, sg, embed_dim, window, neg_k)

    W = np.random.uniform(-0.5 / embed_dim, 0.5 / embed_dim, (V, embed_dim))
    C = np.zeros((V, embed_dim))

    # Convert sentences to index lists once; skip single-token sentences
    indexed = []
    for s in sentences:
        idxs = [vocab[w] for w in s if w in vocab]
        if len(idxs) >= 2:
            indexed.append(idxs)

    lr_min = lr / 100.0
    t0     = time.time()

    for epoch in range(epochs):
        random.shuffle(indexed)
        epoch_lr = lr - (lr - lr_min) * (epoch / epochs)

        for sent in indexed:
            if sg == 1:
                _train_skipgram(W, C, sent, window, neg_k, noise_cdf, epoch_lr)
            else:
                _train_cbow(W, C, sent, window, neg_k, noise_cdf, epoch_lr)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            log.info("  epoch %2d/%d  lr=%.5f  elapsed=%.1fs",
                     epoch + 1, epochs, epoch_lr, time.time() - t0)

    config = dict(sg=sg, embed_dim=embed_dim, window=window,
                  neg_k=neg_k, epochs=epochs, lr=lr, min_count=min_count)
    return Word2VecModel(W, vocab, idx2word, config)


def run_experiments(sentences):
    """
    Grid search over hyperparameters for CBOW and Skip-gram.
    Grid covers the three dimensions required by the assignment:
    embedding size, window size, and number of negative samples.
    6 configs × 2 architectures = 12 training runs total.
    """
    # Use common words that reliably appear in the IITJ corpus
    PROBES = [
        ("research", "phd",    "faculty"),
        ("student",  "exam",   "faculty"),
        ("program",  "mtech",  "research"),
    ]

    GRID = [
        dict(embed_dim=50,  window=3, neg_k=5),
        dict(embed_dim=100, window=3, neg_k=5),
        dict(embed_dim=300, window=3, neg_k=5), 
        dict(embed_dim=50,  window=5, neg_k=10),
        dict(embed_dim=100, window=5, neg_k=10),
        dict(embed_dim=300, window=7, neg_k=10),
    ]

    COMMON = dict(epochs=10, lr=0.025, min_count=1)

    all_results = []
    best_models = {}

    for sg, arch in [(0, "CBOW"), (1, "Skip-gram")]:
        best_score = -1
        best_model = None
        best_cfg   = None

        log.info("Architecture: %s", arch)

        for cfg in GRID:
            params = {**cfg, **COMMON}
            log.info("[%s] dim=%d  win=%d  neg=%d",
                     arch, cfg["embed_dim"], cfg["window"], cfg["neg_k"])

            t0      = time.time()
            model   = train(sentences, sg=sg, **params)
            elapsed = round(time.time() - t0, 2)

            score = 0
            for a, b, c in PROBES:
                if all(w in model for w in (a, b, c)):
                    ans = model.analogy(a, b, c)
                    if ans and ans not in (a, b, c):
                        score += 1

            log.info("  analogy_score=%d/%d  vocab=%d  time=%.1fs",
                     score, len(PROBES), len(model), elapsed)

            all_results.append({
                "architecture"   : arch,
                "embed_dim"      : cfg["embed_dim"],
                "window"         : cfg["window"],
                "neg_k"          : cfg["neg_k"],
                "vocab_size"     : len(model),
                "analogy_score"  : score,
                "training_time_s": elapsed,
            })

            if (score > best_score or
                    (score == best_score and
                     cfg["embed_dim"] > (best_cfg or {}).get("embed_dim", 0))):
                best_score = score
                best_model = model
                best_cfg   = cfg

        key = arch.lower().replace("-", "_")
        log.info("Best %s: dim=%d win=%d neg=%d (score=%d)",
                 arch, best_cfg["embed_dim"], best_cfg["window"],
                 best_cfg["neg_k"], best_score)

        best_model.save(MODELS_DIR / f"best_{key}")
        best_models[key] = best_model

    with open(MODELS_DIR / "training_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n=== Hyperparameter Experiment Results ===")
    print(f"{'Architecture':<12} {'Dim':>4} {'Win':>4} {'Neg':>4} "
          f"{'Vocab':>6} {'Score':>6} {'Time(s)':>8}")
    print("-" * 56)
    for r in all_results:
        print(f"{r['architecture']:<12} {r['embed_dim']:>4} {r['window']:>4} "
              f"{r['neg_k']:>4} {r['vocab_size']:>6} {r['analogy_score']:>6} "
              f"{r['training_time_s']:>8.1f}")

    return best_models
if __name__ == "__main__":
    if not TOKENISED_CORPUS.exists():
        raise FileNotFoundError("Run preprocess.py first.")
    sentences = load_sentences(TOKENISED_CORPUS)
    log.info("Loaded %d sentences", len(sentences))
    run_experiments(sentences)
