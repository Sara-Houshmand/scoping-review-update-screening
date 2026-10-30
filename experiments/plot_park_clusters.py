"""
Figure: park Excluded clusters before and after undersampling (stage 6, 2025 update model).
Rebuilds the exact training partition of the paper_update run, so the numbers match its metrics.json.

    python plot_park_clusters.py
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.manifold import TSNE

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "adaptive"
SHARED = HERE / "runs" / "park"
OUT = HERE / "analysis"

sys.path.insert(0, str(PKG))
os.chdir(PKG)
import config as C
from screening import pipeline

C.PREPARED_PATH = SHARED / "prepared.xlsx"
C.GLOVE_CACHE = SHARED / "glove_vectors.npz"
C.PARAPHRASE_PATH = SHARED / "paraphrases.xlsx"

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def top_words(texts, labels, n=8):
    """Words most over-represented in each cluster relative to the whole Excluded class."""
    vec = CountVectorizer(stop_words="english", min_df=5, token_pattern=r"(?u)\b[a-z][a-z]{2,}\b")
    counts = vec.fit_transform(texts)
    vocab = np.array(vec.get_feature_names_out())
    total = np.asarray(counts.sum(axis=0)).ravel() + 1
    out = {}
    for c in np.unique(labels):
        sub = np.asarray(counts[labels == c].sum(axis=0)).ravel()
        score = (sub / sub.sum()) * np.log((sub + 1) / total * len(labels) / (labels == c).sum() + 1)
        best = np.argsort(score)[::-1][:n]
        out[c] = list(zip(vocab[best], score[best] / score[best].max()))
    return out


def word_block(ax, x, y, words, color):
    for i, (w, s) in enumerate(words):
        ax.text(x, y - i * 0.042, w, transform=ax.transAxes, color=color, fontsize=7 + 9 * s,
                fontweight="bold" if s > 0.6 else "normal", ha="left", va="top")


def main():
    # python plot_park_clusters.py time80  -> training set of the temporal 80/20 test
    temporal = len(sys.argv) > 1 and sys.argv[1] == "time80"
    year = json.loads((SHARED / "time80_split.json").read_text())["cutoff_year"] if temporal else 2025
    suffix = "_time80" if temporal else ""
    dev, _, X = pipeline.load_data(C, year)
    labels = dev["label"].to_numpy()
    fit, _ = pipeline.validation_split(labels, np.arange(len(dev)), C, C.BASE_SEED)
    train, X_train = dev.iloc[fit].reset_index(drop=True), X[fit]
    y = train["label"].to_numpy()
    pos = np.where(y == 1)[0]
    para = pipeline.load_paraphrases(C, True)
    n_para = int(para["record_id"].isin(set(train["record_id"].iloc[pos])).sum())
    n_pos_final = pipeline.planned_positive_count(len(pos), "paraphrase", C, n_para)
    us = pipeline.undersample_training(train, X_train, "spectral", n_pos_final, C, C.BASE_SEED)
    r = us.result

    N, kept, near = len(us.neg_v), int(r.keep.sum()), int(r.near.sum())
    print(f"K = {us.cluster_info['n_clusters']}, kNN k = {us.cluster_info['n_neighbors']}, tau = {r.tau:.4f}")
    print(f"Excluded training records N = {N}; within tau = {near} ({100 * near / N:.1f}%)")
    print(f"retained n = {kept} ({100 * kept / N:.1f}%), hard negatives = {int((r.keep & r.near).sum())}")
    print(f"Included training records = {len(us.pos_v)} (+{n_para} paraphrases), budget = {r.budget}")
    print("cluster sizes", r.cluster_sizes, "near", r.near_per_cluster, "kept", r.kept_per_cluster)

    emb = TSNE(n_components=2, perplexity=40, init="pca", random_state=0).fit_transform(
        np.vstack([X_train[us.neg_v], X_train[us.pos_v]]))
    neg_xy, pos_xy = emb[:N], emb[N:]
    words = top_words(train["combined"].iloc[us.neg_v].tolist(), us.clusters)

    fig, axes = plt.subplots(2, 1, figsize=(8, 12))
    for ax, mask, title in [(axes[0], np.ones(N, bool), f"Before undersampling: {N} Excluded"),
                            (axes[1], r.keep, f"After undersampling: {kept} Excluded retained")]:
        for c in np.unique(us.clusters):
            m = mask & (us.clusters == c)
            ax.scatter(*neg_xy[m].T, s=8, alpha=0.6, color=COLORS[c],
                       label=f"Cluster {c} (n = {r.cluster_sizes[c]}, retained {r.kept_per_cluster[c]})")
        ax.scatter(*pos_xy.T, s=45, marker="s", color="yellow", edgecolor="black", linewidth=0.8,
                   label="Included articles", zorder=3)
        ax.set_title(title)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    xs = np.linspace(0.0, 0.75, len(words))
    for (c, w), x in zip(words.items(), xs):
        word_block(axes[0], x, 1.36, w[:6], COLORS[c])
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8, frameon=True)
    axes[0].annotate("Undersampling", xy=(0.5, -0.16), xytext=(0.5, -0.02), xycoords="axes fraction",
                     ha="center", va="bottom", fontsize=11, fontweight="bold", color="#1f3a68",
                     arrowprops=dict(arrowstyle="simple,head_width=1.5,tail_width=0.7", color="#e07020"))
    fig.subplots_adjust(top=0.78, hspace=0.35)
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"park_clusters_undersampling{suffix}.{ext}", dpi=300, bbox_inches="tight")
    print(OUT / f"park_clusters_undersampling{suffix}.png")


if __name__ == "__main__":
    main()
