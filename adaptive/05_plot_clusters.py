"""
Step 5 (optional) - Figure 3: the adaptive clustering and undersampling, plus a report
of every value the adaptive rules chose for one training partition (no BERT needed).

    python 05_plot_clusters.py                  # seed 42 training partition, spectral clustering
    python 05_plot_clusters.py --method kmeans

Writes outputs/figures/clusters_tsne_<method>.png and cluster_summary_<method>.csv.
"""
import argparse
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

import config as C
from screening import adaptive, embeddings, pipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=C.BASE_SEED)
    ap.add_argument("--method", choices=["spectral", "kmeans"], default=C.STAGES[C.FINAL_STAGE]["undersampler"])
    args = ap.parse_args()

    dev, _, X = pipeline.load_data(C, C.UPDATE_FROM_YEAR)
    tr, _ = pipeline.split_indices(dev["label"].to_numpy(), C.TRAIN_FRAC, args.seed)
    train_df, X_train = dev.iloc[tr].reset_index(drop=True), X[tr]

    # balance floor of the budget as in the final stage
    oversampler = C.STAGES[C.FINAL_STAGE]["oversampler"]
    n_pos = int(train_df["label"].sum())
    n_para = None
    if oversampler == "paraphrase":
        paraphrases = pipeline.load_paraphrases(C, required=False)
        if paraphrases is not None:
            n_para = int(paraphrases["record_id"].isin(set(train_df["record_id"])).sum())
    n_pos_final = pipeline.planned_positive_count(n_pos, oversampler, C, n_para)
    us = pipeline.undersample_training(train_df, X_train, args.method, n_pos_final, C, args.seed)
    res, clusters, info = us.result, us.clusters, us.cluster_info
    n_clusters = info["n_clusters"]
    weights = pipeline.cluster_weights(us)

    print(f"Training partition (seed {args.seed}): {n_pos} Included, {len(us.neg_v)} Excluded with a GloVe vector")
    if args.method == "spectral":
        print(f"kNN graph: k = {info['n_neighbors']} (smallest k >= ln n giving a connected graph)")
        print(f"Smallest Laplacian eigenvalues: {info['laplacian_eigenvalues']}")
    else:
        print(f"Silhouette by K: {info['silhouette']}")
    print(f"K = {n_clusters}")
    print(f"tau (median Included-to-Included nearest distance) = {res.tau:.4f}")
    print(f"Excluded inside the Included region: {int(res.near.sum())} of {len(res.near)} "
          f"({100 * res.near.mean():.1f}%)")
    print(f"Budget = max(Included after oversampling {n_pos_final}, inside-region {int(res.near.sum())}) "
          f"= {res.budget}; kept {int(res.keep.sum())}")

    preprocess = embeddings.TextPreprocessor()
    texts = train_df["combined"].to_numpy()[us.neg_v]
    rows = []
    for c in range(n_clusters):
        members = clusters == c
        words = Counter(w for t in texts[members] for w in preprocess(t) if len(w) > 2 and not w.isdigit())
        rows.append({
            "cluster": c,
            "size": int(members.sum()),
            "inside_included_region": res.near_per_cluster.get(c, 0),
            "inside_pct": round(100 * res.near_per_cluster.get(c, 0) / max(1, members.sum()), 1),
            "median_distance_to_included": round(float(np.median(res.distance[members])), 3),
            "kept": res.kept_per_cluster.get(c, 0),
            "kept_pct": round(100 * res.kept_per_cluster.get(c, 0) / max(1, members.sum()), 1),
            "daf_weight": round(float(weights[c]), 3),
            "top_keywords": ", ".join(w for w, _ in words.most_common(10)),
        })
    summary = pd.DataFrame(rows)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(C.FIGURES_DIR / f"cluster_summary_{args.method}.csv", index=False)
    print()
    print(summary.to_string(index=False))

    y_final = np.r_[np.ones(n_pos_final), np.zeros(int(res.keep.sum()))]
    print(f"\nFocal gamma for this training set = ln(1 + IR) = {adaptive.focal_gamma(y_final):.3f}")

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
        ax.set_title(f"{title} - {args.method} clustering of GloVe embeddings (K={n_clusters})", fontsize=18)
        ax.set_xlabel("t-SNE component 1", fontsize=14)
        ax.set_ylabel("t-SNE component 2", fontsize=14)
        ax.legend(fontsize=12)
    fig.tight_layout()
    path = C.FIGURES_DIR / f"clusters_tsne_{args.method}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
