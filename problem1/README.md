# NLU Assignment 2 — Problem 1: Word Embeddings from IIT Jodhpur Data

**Course:** CSL 7640 — Natural Language Understanding  
**Institute:** IIT Jodhpur

---

## Overview

This project trains Word2Vec models (CBOW and Skip-gram with negative sampling)
on text scraped from the IIT Jodhpur website and analyzes the semantic structure
of the learned embeddings. Both models are implemented from scratch using NumPy —
no Gensim or ML library is used for training.

---

## Project Structure

```
.
├── scraper.py          # Selenium-based BFS crawler for iitj.ac.in
├── preprocess.py       # Text cleaning, tokenization, corpus statistics
├── train.py            # Word2Vec (CBOW + Skip-gram) from scratch using NumPy
├── analyze.py          # Nearest neighbours, analogy experiments, similarity
├── visualize.py        # PCA and t-SNE plots of word embedding clusters
├── main.py             # End-to-end pipeline runner
├── requirements.txt    # Python dependencies
│
├── data/
│   ├── raw/            # Scraped .txt files (one per source page)
│   ├── corpus/
│   │   ├── corpus.txt              # Cleaned plain-text corpus
│   │   ├── tokenised.txt           # One tokenised document per line
│   │   ├── stats.json              # Corpus statistics
│   │   └── semantic_analysis.json  # Analysis results
│   ├── models/
│   │   ├── best_cbow.npy           # CBOW embedding matrix
│   │   ├── best_cbow.json          # CBOW vocab + hyperparameters
│   │   ├── best_skip_gram.npy      # Skip-gram embedding matrix
│   │   ├── best_skip_gram.json     # Skip-gram vocab + hyperparameters
│   │   └── training_results.json   # Grid search results table
│   └── plots/
│       ├── wordcloud.png
│       ├── cbow_pca.png
│       ├── cbow_tsne.png
│       ├── skip_gram_pca.png
│       ├── skip_gram_tsne.png
│       └── comparison_pca.png
```

---

## Requirements

- Python 3.8+
- Google Chrome (for Selenium scraper)
- ~500 MB disk space

Install dependencies:

```bash
pip install -r requirements.txt
```

Download NLTK resources (one-time):

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

**Windows SSL issue:** If the NLTK download fails with an SSL path error, first run:

```bash
set SSLKEYLOGFILE=
```

Then retry the download command above.

---

## Running the Pipeline

### Option A — Run everything at once

```bash
python main.py
```

This runs all steps in order: scraping → preprocessing → training → analysis → visualization.

### Option B — Run steps individually

```bash
# Step 1: Scrape iitj.ac.in (requires Chrome + internet, ~25 min)
python scraper.py

# Step 2: Clean corpus and compute statistics
python preprocess.py

# Step 3: Train CBOW and Skip-gram models (grid search)
python train.py

# Step 4: Nearest neighbours + analogy experiments
python analyze.py

# Step 5: PCA and t-SNE visualizations
python visualize.py
```

---

## Scraper Details

The scraper uses Selenium with headless Chrome to handle JavaScript-rendered pages.
It runs seven independent BFS crawls — one per section — so each crawl stays
focused on relevant content and does not drift into unrelated parts of the site.

| Section               | Seed URLs                               | Max Pages |
|-----------------------|-----------------------------------------|-----------|
| Departments           | `/m/Index/main-departments`             | 35        |
| Academic Programs     | `/m/Index/main-programs`                | 28        |
| Academic Regulations  | `/Institute-Repository`                 | 22        |
| Faculty Profiles      | `/main/en/faculty-members`              | 32        |
| Research              | `/aiot-fab-facility`, `/crf`, `/dia`    | 28        |
| Announcements         | `/main/en/all-announcement`, `/news`    | 28        |
| Course Syllabus       | Program/admission pages                 | 20        |

Expected output: ~150 pages, ~35,000 tokens after preprocessing.

---

## Model Details

Both models are implemented from scratch in `train.py` using only NumPy.

- **Architecture:** Two weight matrices W (input) and C (output), both of shape `(vocab_size × embed_dim)`
- **Training objective:** Negative sampling — for each positive pair, k noise words are drawn from a unigram^0.75 distribution
- **CBOW:** Averages context embeddings → predicts center word
- **Skip-gram:** Center embedding → predicts each context word independently
- **Learning rate:** Linearly decayed from `lr` to `lr/100` over epochs

### Hyperparameter Grid

| embed\_dim | window | neg\_k | epochs | lr    |
|-----------|--------|--------|--------|-------|
| 50        | 3      | 5      | 10     | 0.025 |
| 100       | 3      | 5      | 10     | 0.025 |
| 200       | 3      | 5      | 10     | 0.025 |
| 50        | 5      | 10     | 10     | 0.025 |
| 100       | 5      | 10     | 10     | 0.025 |
| 200       | 7      | 10     | 10     | 0.025 |

Best model per architecture is selected by analogy score, with embedding dimension
used as tiebreaker. Results are saved to `data/models/training_results.json`.

---

## Corpus Statistics (example from a full scrape run)

| Metric              | Value   |
|---------------------|---------|
| Source files        | 100     |
| Documents           | ~250    |
| Total tokens        | ~35,000 |
| Vocabulary size     | ~4,400  |
| Avg tokens/document | ~140    |

---

## Notes

- The scraper requires a working Chrome installation. Run `google-chrome --version` to verify.
- If Chrome is not available, generate a demo corpus instead: `python generate_demo_corpus.py`
- Hindi/Devanagari text is filtered automatically during preprocessing via a non-ASCII regex.
- Words appearing fewer than 1 time are still included (`min_count=1`) to preserve rare domain terms like `btech`, `ug`, `pg` that are needed for analogy experiments.
