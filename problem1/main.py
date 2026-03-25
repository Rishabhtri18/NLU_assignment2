
import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------
# Argument parsing
# ---------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="IIT Jodhpur Word Embeddings — NLU Assignment 2, Problem 1"
    )
    parser.add_argument(
        "--scrape",
        action="store_true",
        help="Run live scraper to collect data from iitj.ac.in before processing.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip model training and use previously saved models.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        default=True,
        help="(Default) Use generated demo corpus instead of live scraping.",
    )
    return parser.parse_args()


# ------------------
# Pipeline steps
# ------------------
def step0_collect_data(use_scraper: bool) -> None:
    """Collect raw text data: either scrape live or generate demo corpus."""
    if use_scraper:
        log.info("STEP 0: Running web scraper …")
        from scraper import IITJScraper
        scraper = IITJScraper()
        summary = scraper.run()
        log.info("Scraping complete: %s", summary)
    else:
        log.info("STEP 0: Generating demo corpus (replace with real data for submission) …")
        from generate_demo_corpus import generate_demo_corpus
        generate_demo_corpus()


def step1_preprocess() -> dict:
    """Preprocess raw corpus and compute statistics."""
    log.info("STEP 1: Preprocessing corpus …")
    from preprocess import preprocess_corpus
    stats = preprocess_corpus()

    # Print a clean summary to console
    print("\n" + "=" * 55)
    print("  CORPUS STATISTICS")
    print("=" * 55)
    print(f"  Source files      : {stats['num_source_files']}")
    print(f"  Documents         : {stats['num_documents']}")
    print(f"  Total tokens      : {stats['num_tokens']:,}")
    print(f"  Vocabulary size   : {stats['vocabulary_size']:,}")
    print(f"  Avg tokens/doc    : {stats['avg_tokens_per_doc']}")
    print("\n  Top 15 content words:")
    for word, count in stats["top_50_words"][:15]:
        bar = "█" * min(count, 40)
        print(f"    {word:<18} {count:>4}  {bar}")

    return stats


def step2_train_models(skip: bool) -> None:
    """Train CBOW and Skip-gram models (or load saved ones if skip=True)."""
    if skip:
        log.info("STEP 2: Skipping training (--skip-train flag set).")
        models_path = Path("data/models")
        cbow_exists  = (models_path / "best_cbow.model").exists()
        sg_exists    = (models_path / "best_skip_gram.model").exists()
        if not (cbow_exists and sg_exists):
            log.error("No saved models found! Remove --skip-train or run training first.")
            sys.exit(1)
        return

    log.info("STEP 2: Training Word2Vec models …")
    from train import train_all
    train_all()


def step3_analyse() -> None:
    """Run semantic analysis on trained models."""
    log.info("STEP 3: Running semantic analysis …")
    from analyze import run_analysis
    run_analysis()


def step4_visualise() -> None:
    """Generate PCA and t-SNE visualisation plots."""
    log.info("STEP 4: Generating visualisations …")
    from visualize import visualise_all
    visualise_all()


# -----------------------
# Deliverables summary
# -----------------------
def print_deliverables() -> None:
    """List all output files produced by the pipeline."""
    deliverables = {
        "Source Code": [
            "scraper.py",
            "preprocess.py",
            "train.py",
            "analyze.py",
            "visualize.py",
            "main.py",
        ],
        "Corpus Files": [
            "data/raw/*.txt          (raw scraped text, one file per source)",
            "data/corpus/corpus.txt  (cleaned plain-text corpus)",
            "data/corpus/tokenised.txt  (tokenised corpus, one doc/line)",
            "data/corpus/stats.json  (corpus statistics)",
            "data/corpus/semantic_analysis.json  (analysis results)",
        ],
        "Plots": [
            "data/plots/wordcloud.png",
            "data/plots/cbow_pca.png",
            "data/plots/cbow_tsne.png",
            "data/plots/skipgram_pca.png",
            "data/plots/skipgram_tsne.png",
            "data/plots/comparison_pca.png",
        ],
        "Models": [
            "data/models/best_cbow.model",
            "data/models/best_skip_gram.model",
            "data/models/training_results.json",
        ],
    }

    print("\n" + "=" * 55)
    print("  DELIVERABLES GENERATED")
    print("=" * 55)
    for category, items in deliverables.items():
        print(f"\n  {category}:")
        for item in items:
            path  = Path(item.split()[0])
            exists = "✓" if path.exists() else "✗"
            print(f"    {exists}  {item}")


# ---------------
# Entry point
# ---------------
if __name__ == "__main__":
    args = parse_args()

    print("\n" + "#" * 60)
    print("  IIT Jodhpur NLU Assignment 2  —  Problem 1")
    print("  Word Embeddings Pipeline")
    print("#" * 60)

    step0_collect_data(use_scraper=args.scrape)
    step1_preprocess()
    step2_train_models(skip=args.skip_train)
    step3_analyse()
    step4_visualise()
    print_deliverables()

    print("\n Pipeline complete.\n")
