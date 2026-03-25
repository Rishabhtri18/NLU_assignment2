import json
import logging
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).parent))

from train import Word2VecModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger(__name__)

MODELS_DIR = Path("data/models")
CORPUS_DIR = Path("data/corpus")

# Words required by the assignment (duplicate 'exam' appears in spec — treated as one)
QUERY_WORDS = ["research", "student", "phd", "exam"]

# Analogy experiments. Format: (a, b, c) solves  a : b :: c : ?
# We run these on both models and compare results.
ANALOGIES = [
    ("ug",      "btech",    "pg",       "UG : btech :: PG : ?"),
    ("btech",   "project",  "mtech",    "btech : Project :: mtech : ?"),
    ("student", "exam",     "faculty",  "Student : Exam :: Faculty : ?"),
    ("student", "fellowship", "project", "Student : Fellowship :: Project : ?"),
    ("research","phd",      "teaching", "Research : PhD :: Teaching : ?"),
]

# Word pairs for sanity-checking similarity scores in the report
SANITY_PAIRS = [
    ("research",  "phd"),
    ("student",   "exam"),
    ("faculty",   "professor"),
    ("btech",     "undergraduate"),
    ("mtech",     "postgraduate"),
]


def analyse_model(model, arch_name):
    print(f"\n{'='*50}")
    print(f"  {arch_name}  |  vocab={len(model.vocab)}  dim={model.W.shape[1]}")
    print(f"{'='*50}")

    nn_results    = {}
    analogy_results = {}

    # Nearest neighbours
    print("\nNearest Neighbours (Top 5):")
    for word in QUERY_WORDS:
        if word not in model:
            print(f"  '{word}' — not in vocabulary")
            nn_results[word] = []
            continue
        neighbours = model.most_similar(word, topn=5)
        nn_results[word] = neighbours
        print(f"  {word}: {', '.join(neighbours)}")

    # Analogy experiments
    print("\nAnalogy Experiments:")
    for a, b, c, desc in ANALOGIES:
        if not all(w in model for w in (a, b, c)):
            missing = [w for w in (a, b, c) if w not in model]
            print(f"  {desc}  ->  SKIP (missing: {missing})")
            analogy_results[desc] = None
            continue
        answer = model.analogy(a, b, c)
        print(f"  {desc}  ->  {answer}")
        analogy_results[desc] = answer

    # Word pair similarities (for report discussion)
    print("\nWord Pair Similarities:")
    pair_results = {}
    for w1, w2 in SANITY_PAIRS:
        if w1 in model and w2 in model:
            sim = model.similarity(w1, w2)
            print(f"  {w1} <-> {w2} : {sim:.4f}")
            pair_results[f"{w1}_{w2}"] = round(sim, 4)
        else:
            print(f"  {w1} <-> {w2} : OOV")

    return {
        "nearest_neighbours": nn_results,
        "analogies": analogy_results,
        "pair_similarities": pair_results,
    }


def run_analysis():
    output = {}

    for key, arch in [("cbow", "CBOW"), ("skip_gram", "Skip-gram")]:
        model_path = MODELS_DIR / f"best_{key}"
        npy_path   = Path(str(model_path) + ".npy")

        if not npy_path.exists():
            print(f"\n[{arch}] Model not found — run train.py first.")
            continue

        model  = Word2VecModel.load(model_path)
        result = analyse_model(model, arch)
        output[arch] = result

    # Save structured results for the report
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CORPUS_DIR / "semantic_analysis.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    log.info("Results saved: %s", out_path)

    return output


if __name__ == "__main__":
    run_analysis()
