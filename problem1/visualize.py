import sys
import logging
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Load our custom model class — no gensim involved
sys.path.insert(0, str(Path(__file__).parent))
from train import Word2VecModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger(__name__)

MODELS_DIR = Path("data/models")
PLOTS_DIR  = Path("data/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Domain words grouped by semantic role.
# These are chosen to cover the main topics in the IITJ corpus so we can
# see whether the model separates them into coherent regions.
WORD_CLUSTERS = {
    "programmes"    : ["btech", "mtech", "phd", "msc", "ug", "pg", "doctoral"],
    "academic_roles": ["student", "faculty", "professor", "researcher", "supervisor"],
    "assessments"   : ["exam", "examination", "thesis", "project", "assignment"],
    "research"      : ["research", "publication", "journal", "conference", "grant"],
    "departments"   : ["computer", "electrical", "mechanical", "physics", "mathematics"],
    "processes"     : ["registration", "admission", "semester", "curriculum", "credits"],
}

CLUSTER_COLORS = {
    "programmes"    : "#e41a1c",
    "academic_roles": "#377eb8",
    "assessments"   : "#4daf4a",
    "research"      : "#ff7f00",
    "departments"   : "#984ea3",
    "processes"     : "#a65628",
}


def get_word_vectors(model, clusters):
    """Pull vectors for every word that actually exists in the model vocab."""
    vectors, labels, colors, groups = [], [], [], []
    for cluster, words in clusters.items():
        color = CLUSTER_COLORS[cluster]
        for word in words:
            if word in model:
                vectors.append(model.vector(word))
                labels.append(word)
                colors.append(color)
                groups.append(cluster)
    if not vectors:
        return None, [], [], []
    return np.array(vectors), labels, colors, groups


def reduce_pca(vectors, n=2):
    return PCA(n_components=n, random_state=42).fit_transform(vectors)


def reduce_tsne(vectors):
    # Pre-reduce with PCA when vectors are high-dimensional.
    # t-SNE perplexity must be less than the number of samples.
    if vectors.shape[1] > 50:
        n_components = min(50, vectors.shape[0] - 1)
        vectors = reduce_pca(vectors, n=n_components)

    perp = min(5.0, max(2.0, vectors.shape[0] / 3.0))
    tsne = TSNE(
        n_components=2,
        perplexity=perp,
        max_iter=1000,
        learning_rate="auto",
        init="pca",
        random_state=42,
    )
    return tsne.fit_transform(vectors)


def scatter_plot(coords, labels, colors, groups, title, out_path, axis_label):
    fig, ax = plt.subplots(figsize=(14, 9))

    ax.scatter(
        coords[:, 0], coords[:, 1],
        c=colors, s=90, alpha=0.85,
        edgecolors="white", linewidths=0.5, zorder=3,
    )
    for word, x, y in zip(labels, coords[:, 0], coords[:, 1]):
        ax.annotate(word, xy=(x, y), xytext=(5, 4),
                    textcoords="offset points", fontsize=8.5)

    # One legend entry per cluster
    seen = {}
    for grp, col in zip(groups, colors):
        seen.setdefault(grp, col)
    handles = [Line2D([0], [0], marker="o", color="w",
                      markerfacecolor=c, markersize=9, label=g)
               for g, c in seen.items()]
    ax.legend(handles=handles, loc="upper left", fontsize=9,
              framealpha=0.85, title="Cluster")

    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel(f"{axis_label} 1", fontsize=10)
    ax.set_ylabel(f"{axis_label} 2", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: %s", out_path)


def comparison_plot(cbow_data, sg_data, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    for ax, (coords, labels, colors, _), arch in zip(
        axes, [cbow_data, sg_data], ["CBOW", "Skip-gram"]
    ):
        ax.scatter(coords[:, 0], coords[:, 1],
                   c=colors, s=80, alpha=0.85,
                   edgecolors="white", linewidths=0.5, zorder=3)
        for word, x, y in zip(labels, coords[:, 0], coords[:, 1]):
            ax.annotate(word, xy=(x, y), xytext=(4, 3),
                        textcoords="offset points", fontsize=8)
        ax.set_title(f"PCA — {arch}", fontsize=13, fontweight="bold")
        ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)

    # Shared legend at the bottom
    seen = {}
    for grp, col in zip(cbow_data[3], cbow_data[2]):
        seen.setdefault(grp, col)
    handles = [Line2D([0], [0], marker="o", color="w",
                      markerfacecolor=c, markersize=9, label=g)
               for g, c in seen.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(seen),
               fontsize=9, framealpha=0.9, title="Cluster")

    fig.suptitle("CBOW vs Skip-gram: Word Embedding Clusters (PCA)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: %s", out_path)


def visualise_all():
    pca_data = {}  # stores (coords, labels, colors, groups) per arch for comparison plot

    for key, arch in [("cbow", "CBOW"), ("skip_gram", "Skip-gram")]:
        model_path = MODELS_DIR / f"best_{key}"
        npy_file   = Path(str(model_path) + ".npy")

        if not npy_file.exists():
            log.warning("Model not found: %s.npy — run train.py first", model_path)
            continue

        model = Word2VecModel.load(model_path)
        log.info("[%s] loaded — vocab=%d  dim=%d", arch, len(model), model.W.shape[1])

        vectors, labels, colors, groups = get_word_vectors(model, WORD_CLUSTERS)
        if vectors is None or len(vectors) < 4:
            log.warning("[%s] Too few words found in vocab — skipping", arch)
            continue

        log.info("[%s] plotting %d words across %d clusters",
                 arch, len(labels), len(WORD_CLUSTERS))

        safe = key  # e.g. "cbow" or "skip_gram"

        pca_coords = reduce_pca(vectors)
        scatter_plot(pca_coords, labels, colors, groups,
                     f"PCA — {arch}", PLOTS_DIR / f"{safe}_pca.png", "PC")

        tsne_coords = reduce_tsne(vectors)
        scatter_plot(tsne_coords, labels, colors, groups,
                     f"t-SNE — {arch}", PLOTS_DIR / f"{safe}_tsne.png", "t-SNE dim")

        pca_data[key] = (pca_coords, labels, colors, groups)

    if "cbow" in pca_data and "skip_gram" in pca_data:
        comparison_plot(
            pca_data["cbow"],
            pca_data["skip_gram"],
            PLOTS_DIR / "comparison_pca.png",
        )

    log.info("Done.")


if __name__ == "__main__":
    visualise_all()
