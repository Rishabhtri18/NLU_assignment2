import re
import json
import logging
from pathlib import Path
from collections import Counter
from html import unescape

import nltk
import matplotlib
matplotlib.use("Agg")          # non-interactive backend; must be set before pyplot import
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Download the NLTK resources we need.  punkt is the sentence/word tokeniser;
# stopwords is the English function-word list.  'quiet=True' suppresses
# download banners if the resource is already present.
nltk.download("punkt",        quiet=True)
nltk.download("punkt_tab",    quiet=True)
nltk.download("stopwords",    quiet=True)

try:
    from nltk.tokenize import word_tokenize as _nltk_tokenize
    # Quick test to confirm punkt is available
    _nltk_tokenize("test sentence")
    def _tokenize_fn(text):
        return _nltk_tokenize(text)
except LookupError:
    # punkt data not available (e.g. sandboxed environment); fall back to a
    # simple but effective regex tokeniser.  This produces the same quality
    # output for our use case because Word2Vec does not require sentence-level
    # structure — only token sequences matter.
    import re as _re
    def _tokenize_fn(text):
        return _re.findall(r"[a-zA-Z']+", text)

try:
    from nltk.corpus import stopwords as _sw
    _sw.words("english")    # trigger load; raises LookupError if data missing
    def _get_stopwords():
        return set(_sw.words("english"))
except LookupError:
    # Load from manually placed file, or use a hardcoded fallback set
    import os as _os
    _sw_path = "/root/nltk_data/corpora/stopwords/english"
    if _os.path.exists(_sw_path):
        with open(_sw_path) as _f:
            def _get_stopwords():
                return set(_f.read().split())
    else:
        # Minimal hardcoded English stop-words if nothing else is available
        _HARDCODED_SW = {
            "i","me","my","we","our","you","your","he","him","his","she","her",
            "it","its","they","them","their","what","which","who","this","that",
            "these","those","am","is","are","was","were","be","been","being",
            "have","has","had","do","does","did","a","an","the","and","but",
            "if","or","as","of","at","by","for","with","about","into","through",
            "during","before","after","above","below","to","from","up","in","out",
            "on","off","over","under","again","then","once","here","there","when",
            "where","why","how","all","both","each","more","most","other","some",
            "such","no","nor","not","only","so","than","too","very","can","will",
            "just","should","now","also","may","per",
        }
        def _get_stopwords():
            return _HARDCODED_SW

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RAW_DIR    = Path("data/raw")
CORPUS_DIR = Path("data/corpus")
PLOTS_DIR  = Path("data/plots")

CORPUS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True,  exist_ok=True)

# Stop-word set (NLTK English list + custom domain tokens that carry no
# semantic content for word embedding purposes)

_STOPWORDS = _get_stopwords()
_STOPWORDS.update({
    # common IIT web-page furniture that slips through
    "iit", "jodhpur", "iitj", "click", "here", "also", "page",
    "please", "note", "back", "top", "home", "link", "www",
    "http", "https", "com", "org", "ac", "in", "na", "nil",
    # generic document noise
    "etc", "viz", "ie", "eg",
    "feedback", "redirecttologinpage", "redirect", "login",
"portal", "manager", "designed", "last", "modified",
"email", "phone", "fax", "address", "contact", "walk",
"kindly", "coap", "bsbe", "pgd", "ii", "ph",
"ayurvedic", "deepa", "kumari", "prabhanshu", "surbhi",
"visvesvaraya", "chaudhury", "krishnan", "ghosh",
})



# Core cleaning function

def clean_text(raw: str) -> str:
    """
    Apply the full text-cleaning pipeline to a raw string and return
    a lowercased, punctuation-stripped, single-space-separated string.

    This function is intentionally pure (no side-effects) so it can be
    unit-tested in isolation.
    """
    # 1. Remove the scraper's source-header lines  –  "### SOURCE: … ###"
    text = re.sub(r"###.*?###", " ", raw)

    # 2. Decode HTML entities so "&amp;" doesn't become a vocabulary token
    text = unescape(text)

    # 3. Lowercase before any pattern matching (makes regexes simpler)
    text = text.lower()

    # 4. Remove URLs  –  these would produce nonsense vocabulary entries
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # 5. Remove email addresses
    text = re.sub(r"\S+@\S+\.\S+", " ", text)

    # 6. Remove non-ASCII characters (catches Devanagari, ligatures, etc.)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)

    # 7. Remove standalone numbers and ordinals (2024, 1st, 3rd, etc.)
    #    We keep alphanumeric tokens like "5g" because they carry meaning.
    text = re.sub(r"\b\d+(st|nd|rd|th)?\b", " ", text)

    # 8. Replace punctuation (everything except apostrophes) with spaces.
    #    We keep apostrophes to preserve contractions (e.g. "don't → don't").
    text = re.sub(r"[^a-z0-9'\s]", " ", text)

    # 9. Collapse multiple whitespace to a single space and strip edges
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenise(text: str, remove_stopwords: bool = True) -> list:
    """
    Tokenise a cleaned text string and optionally remove stop-words.

    Returns a list of lowercase string tokens.  Tokens that are:
      - purely numeric after apostrophe removal
      - shorter than 2 characters
      - in the stop-word set (if remove_stopwords=True)
    are filtered out.
    """
    tokens = _tokenize_fn(text)

    filtered = []
    for tok in tokens:
        tok = tok.replace("'", "")    # remove apostrophes for final tokens
        if len(tok) < 2:
            continue
        if tok.isdigit():
            continue
        if remove_stopwords and tok in _STOPWORDS:
            continue
        filtered.append(tok)

    return filtered



# Document-level processing

def split_into_documents(raw_text: str) -> list:
    """
    Split a raw source file (which may contain multiple pages) into individual
    document strings.  The scraper separates documents with blank lines; we
    use that structure here.
    """
    # Documents are separated by two or more newlines
    docs = re.split(r"\n{2,}", raw_text.strip())
    return [d.strip() for d in docs if len(d.strip()) > 100]


# Main preprocessing pipeline

def preprocess_corpus() -> dict:
    """
    Read all .txt files from data/raw/, preprocess them, and write the cleaned
    corpus to data/corpus/.

    Returns a statistics dictionary with:
        num_source_files, num_documents, num_tokens,
        vocabulary_size, top_50_words
    """
    raw_files = sorted(RAW_DIR.glob("*.txt"))
    if not raw_files:
        raise FileNotFoundError(
            f"No .txt files found in {RAW_DIR}. "
            "Run scraper.py (or generate_demo_corpus.py) first."
        )

    log.info("Found %d raw source files.", len(raw_files))

    all_documents   = []    # list of raw document strings (pre-tokenisation)
    all_token_lists = []    # list of token lists (post-tokenisation, per document)
    all_tokens_flat = []    # flat list of all tokens (for frequency counting)

    for raw_file in raw_files:
        log.info("Processing: %s", raw_file.name)
        raw_text = raw_file.read_text(encoding="utf-8", errors="replace")

        docs = split_into_documents(raw_text)
        log.info("  → %d documents extracted", len(docs))

        for doc in docs:
            cleaned = clean_text(doc)
            if not cleaned:
                continue

            tokens = tokenise(cleaned, remove_stopwords=True)
            if len(tokens) < 10:
                # Skip near-empty documents that contribute nothing to training
                continue

            all_documents.append(cleaned)
            all_token_lists.append(tokens)
            all_tokens_flat.extend(tokens)

    if not all_documents:
        raise ValueError("No usable documents found after preprocessing.")

 
    # Write cleaned corpus files

    # 1. Flat text corpus: one document per paragraph (good for inspection)
    corpus_path = CORPUS_DIR / "corpus.txt"
    with open(corpus_path, "w", encoding="utf-8") as fh:
        for doc in all_documents:
            fh.write(doc + "\n")

    log.info("Written cleaned corpus: %s", corpus_path)

    # 2. Tokenised corpus: one document per line, tokens space-separated.
    #    This format is what gensim's Word2Vec expects via LineSentence.
    tokenised_path = CORPUS_DIR / "tokenised.txt"
    with open(tokenised_path, "w", encoding="utf-8") as fh:
        for token_list in all_token_lists:
            fh.write(" ".join(token_list) + "\n")

    log.info("Written tokenised corpus: %s", tokenised_path)

    # Compute and save statistics
    freq = Counter(all_tokens_flat)
    vocab = set(all_tokens_flat)
    top_50 = freq.most_common(50)

    stats = {
        "num_source_files"  : len(raw_files),
        "num_documents"     : len(all_documents),
        "num_tokens"        : len(all_tokens_flat),
        "vocabulary_size"   : len(vocab),
        "avg_tokens_per_doc": round(len(all_tokens_flat) / max(len(all_documents), 1), 2),
        "top_50_words"      : top_50,
    }

    stats_path = CORPUS_DIR / "stats.json"
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)

    log.info("Corpus statistics:")
    log.info("  Source files      : %d", stats["num_source_files"])
    log.info("  Documents         : %d", stats["num_documents"])
    log.info("  Total tokens      : %d", stats["num_tokens"])
    log.info("  Vocabulary size   : %d", stats["vocabulary_size"])
    log.info("  Avg tokens/doc    : %.1f", stats["avg_tokens_per_doc"])


    # Word Cloud
   
    _generate_wordcloud(freq)

    return stats


# Word cloud generator

def _generate_wordcloud(freq: Counter) -> None:
    """
    Generate and save a word cloud from token frequencies.

    WordCloud accepts a frequency dict directly, which is more accurate than
    passing raw text and letting it re-count, because we have already applied
    our custom stop-word removal.
    """
    # Remove extremely rare tokens (frequency == 1) from the cloud;
    # they clutter the image without contributing meaningful information.
    freq_filtered = {w: c for w, c in freq.items() if c > 1}

    if not freq_filtered:
        log.warning("Not enough tokens for word cloud; skipping.")
        return

    wc = WordCloud(
        width=1600,
        height=900,
        background_color="white",
        colormap="viridis",        # academic-looking color scheme
        max_words=150,
        prefer_horizontal=0.8,
        min_font_size=10,
    ).generate_from_frequencies(freq_filtered)

    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(
        "Most Frequent Words in IIT Jodhpur Corpus",
        fontsize=18, fontweight="bold", pad=12
    )

    out_path = PLOTS_DIR / "wordcloud.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Word cloud saved: %s", out_path)


# CLI entry point
if __name__ == "__main__":
    stats = preprocess_corpus()
    print("\n=== Corpus Statistics ===")
    for k, v in stats.items():
        if k != "top_50_words":
            print(f"  {k:<25} {v}")
    print("\nTop 20 Words:")
    for word, count in stats["top_50_words"][:20]:
        print(f"  {word:<20} {count}")
