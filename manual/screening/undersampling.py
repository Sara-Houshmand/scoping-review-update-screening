"""
Semantic clustering of the Excluded class and cluster-aware undersampling
(paper Sections 2.1 and 2.6; ported from undersampling/cluster_based_undersampling.ipynb).
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans, SpectralClustering


def cluster(X, method, n_clusters, seed):
    """Cluster ids 0..K-1 for the rows of X (K-means baseline or spectral clustering)."""
    n_clusters = min(n_clusters, len(X))
    if method == "kmeans":
        algo = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    elif method == "spectral":
        algo = SpectralClustering(
            n_clusters=n_clusters, affinity="nearest_neighbors", n_neighbors=min(10, len(X) - 1),
            assign_labels="kmeans", random_state=seed,
        )
    else:
        raise ValueError(f"Unknown undersampler '{method}' (use 'kmeans' or 'spectral')")
    return algo.fit_predict(X)


@dataclass
class UndersampleResult:
    keep: np.ndarray            # bool mask over the Excluded records
    distance: np.ndarray        # each Excluded record's distance to its nearest Included record
    cluster_sizes: dict
    risk: dict                  # Excluded records near the Included class, per cluster
    kept_per_cluster: dict
    rare_clusters: list
    big_clusters: list
    biggest_cluster: int


def _rebalance(k, target, sizes, risk, min_keep):
    """Shift the per-cluster quotas so they add up to exactly `target`."""
    k = dict(k)
    diff = sum(k.values()) - target
    if diff > 0:
        # too many: trim low-risk (then bigger) clusters first
        for c in sorted(k, key=lambda c: (risk[c], -sizes[c])):
            drop = min(max(0, k[c] - min_keep), diff)
            k[c] -= drop
            diff -= drop
            if diff <= 0:
                break
    elif diff < 0:
        # too few: top up high-risk (then bigger) clusters first
        need = -diff
        for c in sorted(k, key=lambda c: (-risk[c], -sizes[c])):
            add = min(sizes[c] - k[c], need)
            k[c] += add
            need -= add
            if need <= 0:
                break
    return k


def undersample(neg_X, pos_X, clusters, keep_n, *, dist_percentile, base_min_keep_frac, rare_q,
                rare_min_frac, big_q, cap_biggest_frac, cap_other_big_frac, close_frac, min_keep, seed):
    """
    Choose which Excluded records to keep.

    Rule 1 (distance risk): the budget is shared out in proportion to how many of a cluster's
    records lie near the Included class. Rule 2 (rarity/size): rare clusters keep a minimum share,
    big clusters are capped. Quotas are then rebalanced to hit keep_n exactly. Inside each cluster
    the closest records to the Included class are kept first, plus a random share for diversity.
    """
    keep_n = int(min(keep_n, len(neg_X)))
    dist = cdist(neg_X, pos_X, metric="euclidean").min(axis=1)
    ids = [int(c) for c in np.unique(clusters)]
    sizes = {c: int((clusters == c).sum()) for c in ids}

    near = dist <= np.percentile(dist, dist_percentile)
    risk = {c: int((near & (clusters == c)).sum()) for c in ids}
    total_risk = max(1, sum(risk.values()))

    size_arr = np.array([sizes[c] for c in ids], dtype=float)
    rare_thresh = np.quantile(size_arr, rare_q)
    big_thresh = np.quantile(size_arr, big_q)
    rare = [c for c in ids if sizes[c] <= rare_thresh]
    big = [c for c in ids if sizes[c] >= big_thresh]
    biggest = max(ids, key=lambda c: sizes[c])

    k = {}
    for c in ids:
        n_c = sizes[c]
        k_prop = int(risk[c] / total_risk * keep_n)
        if c in rare:
            k_floor = max(min_keep, int(np.ceil(n_c * rare_min_frac)))
        else:
            k_floor = max(min_keep, int(np.floor(n_c * base_min_keep_frac)))
        k_c = max(k_prop, k_floor)
        if c == biggest:
            k_c = min(k_c, max(min_keep, int(np.ceil(n_c * cap_biggest_frac))))
        elif c in big:
            k_c = min(k_c, max(min_keep, int(np.ceil(n_c * cap_other_big_frac))))
        k[c] = min(k_c, n_c)
    k = _rebalance(k, keep_n, sizes, risk, min_keep)

    rng = np.random.RandomState(seed)
    keep = np.zeros(len(neg_X), dtype=bool)
    for c in ids:
        members = np.where(clusters == c)[0]
        members = members[np.argsort(dist[members], kind="stable")]
        k_close = int(np.floor(close_frac * k[c]))
        keep[members[:k_close]] = True                      # hard negatives closest to Included
        k_rand = k[c] - k_close
        if k_rand > 0:                                      # random draw from the rest, for diversity
            keep[rng.choice(members[k_close:], size=k_rand, replace=False)] = True

    return UndersampleResult(keep, dist, sizes, risk, k, rare, big, biggest)


def daf_cluster_weights(distance, clusters, n_clusters, max_weight):
    """
    "auto" DAF weights: 1.0 for the cluster whose Excluded records are farthest (median distance)
    from the Included class, rising linearly to max_weight for the closest cluster.
    """
    med = np.array([
        np.median(distance[clusters == c]) if np.any(clusters == c) else np.nan
        for c in range(n_clusters)
    ])
    lo, hi = np.nanmin(med), np.nanmax(med)
    if not np.isfinite(hi - lo) or hi - lo < 1e-12:
        return np.ones(n_clusters, dtype=np.float32)
    weights = 1.0 + (max_weight - 1.0) * (hi - med) / (hi - lo)
    return np.nan_to_num(weights, nan=1.0).astype(np.float32)
