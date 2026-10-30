"""
Step 5 (optional) - clustering and undersampling figure.

    python 05_plot_clusters.py                  # seed 42 training partition, spectral clustering
    python 05_plot_clusters.py --method kmeans

t-SNE map of the Excluded training records coloured by cluster, before and after undersampling,
with the Included records as yellow squares; plus a per-cluster table (size, distance to the
Included class, records kept, auto DAF weight, top keywords) to help describe the clusters.

Writes outputs/figures/clusters_tsne_<method>.png and cluster_summary_<method>.csv.
"""
import argparse
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

import config as C
from screening import embeddings, pipeline, undersampling


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=C.BASE_SEED)
    ap.add_argument("--method", choices=["spectral", "kmeans"], default=C.STAGES[C.FINAL_STAGE]["undersampler"])
    args = ap.parse_args()

    dev, _, X = pipeline.load_data(C, C.UPDATE_FROM_YEAR)
    tr, _ = pipeline.split_indices(dev["label"].to_numpy(), C.TRAIN_FRAC, args.seed)
    train_df, X_train = dev.iloc[tr].reset_index(drop=True), X[tr]

    # undersampling budget as in the final stage
    oversampler = C.STAGES[C.FINAL_STAGE]["oversampler"]
    n_pos = int(train_df["label"].sum())
    n_para = None
    if oversampler == "paraphrase":
        paraphrases = pipeline.load_paraphrases(C, required=False)
        if paraphrases is not None:
            n_para = int(paraphrases["record_id"].isin(set(train_df["record_id"])).sum())
    n_pos_final = pipeline.planned_positive_count(n_pos, oversampler, C, n_para)
    us = pipeline.undersample_training(train_df, X_train, args.method, n_pos_final, C, args.seed)
    res, clusters = us.result, us.clusters
    n_clusters = int(clusters.max()) + 1

    # per-cluster summary
    preprocess = embeddings.TextPreprocessor()
    weights = undersampling.daf_cluster_weights(res.distance, clusters, n_clusters, C.DAF_MAX_WEIGHT)
    texts = train_df["combined"].to_numpy()[us.neg_v]
    rows = []
    for c in range(n_clusters):
        members = clusters == c
        words = Counter(w for t in texts[members] for w in preprocess(t) if len(w) > 2 and not w.isdigit())
        rows.append({
            "cluster": c,
            "size": int(members.sum()),
            "median_distance_to_included": round(float(np.median(res.distance[members])), 3),
            "near_included": res.risk.get(c, 0),
            "kept": res.kept_per_cluster.get(c, 0),
            "kept_pct": round(100 * res.kept_per_cluster.get(c, 0) / max(1, members.sum()), 1),
            "auto_daf_weight": round(float(weights[c]), 2),
            "top_keywords": ", ".join(w for w, _ in words.most_common(10)),
        })
    summary = pd.DataFrame(rows)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(C.FIGURES_DIR / f"cluster_summary_{args.method}.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nKept {int(res.keep.sum())} of {len(res.keep)} Excluded training records (budget {us.keep_n})")

    # t-SNE of Included + Excluded training records
    points = np.concatenate([us.pos_v, us.neg_v])
    xy = TSNE(n_components=2, perplexity=min(30, len(points) - 1), init="pca",
              random_state=args.seed).fit_transform(X_train[points])
    inc_xy, exc_xy = xy[:len(us.pos_v)], xy[len(us.pos_v):]

    fig, axes = plt.subplots(2, 1, figsize=(14, 20))
    panels = [(np.ones(len(exc_xy), bool), "Before undersampling"), (res.keep, "After undersampling")]
    for ax, (shown, title) in zip(axes, panels):
        for c in range(n_clusters):
            sel = shown & (clusters == c)
            ax.scatter(exc_xy[sel, 0], exc_xy[sel, 1], s=14, alpha=0.5, label=f"Cluster {c} (n={int(sel.sum())})")
        ax.scatter(inc_xy[:, 0], inc_xy[:, 1], c="yellow", s=60, marker="s", edgecolors="black",
                   linewidths=0.8, label=f"Included articles (n={len(inc_xy)})")
        ax.set_title(f"{title} - {args.method} clustering of GloVe embeddings", fontsize=18)
        ax.set_xlabel("t-SNE component 1", fontsize=14)
        ax.set_ylabel("t-SNE component 2", fontsize=14)
        ax.legend(fontsize=12)
    fig.tight_layout()
    path = C.FIGURES_DIR / f"clusters_tsne_{args.method}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
