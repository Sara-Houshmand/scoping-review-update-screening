"""
Adaptive semantic clustering and cluster-aware undersampling of the Excluded class.

Paper Sections 2.1 and 2.6:

  * K       eigengap of the normalised graph Laplacian (spectral) or best silhouette (k-means).
  * graph   smallest k >= ceil(ln n) that leaves the kNN graph connected (von Luxburg, 2007).
  * tau     median distance from an Included record to its nearest other Included record.
            An Excluded record within tau of an Included record lies inside the Included region
            (a hard negative). If both classes came from the same distribution about half of the
            Excluded records would qualify, so the share that does measures class overlap.
  * budget  keep every hard negative; if they are fewer than the Included records (after
            oversampling), top up to class balance.
  * top-up  background records drawn at random with square-root allocation across clusters:
            big generic clusters are represented but cannot dominate, small ones are not lost.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import identity
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import silhouette_score
from sklearn.neighbors import kneighbors_graph


def connected_knn_affinity(X):
    """Symmetrised kNN connectivity graph for the smallest k >= ceil(ln n) that is connected."""
    n = len(X)
    k = min(n - 1, max(2, math.ceil(math.log(n))))
    while True:
        conn = kneighbors_graph(X, k, include_self=True)
        affinity = 0.5 * (conn + conn.T)
        if k >= n - 1 or connected_components(affinity, directed=False)[0] == 1:
            return affinity, k
        k += 1


def eigengap(affinity, k_min, k_max, seed=0, dense_limit=3000):
    """K = position of the largest gap among the smallest eigenvalues of the normalised Laplacian."""
    n = affinity.shape[0]
    k_max = min(k_max, n - 2)
    lap = laplacian(affinity, normed=True)
    if n <= dense_limit:
        dense = lap.toarray() if hasattr(lap, "toarray") else np.asarray(lap)
        vals = eigh(dense, eigvals_only=True, subset_by_index=[0, k_max])
    else:
        # large graphs: smallest eigenvalues of L = 1 - largest of (I - L), where Lanczos converges fast
        v0 = np.random.RandomState(seed).uniform(-1, 1, n)
        mu = eigsh(identity(n, format="csr") - lap, k=k_max + 1, which="LA", v0=v0, return_eigenvectors=False)
        vals = np.sort(1.0 - mu)
    ks = np.arange(k_min, k_max + 1)
    return int(ks[np.argmax(vals[ks] - vals[ks - 1])]), vals


def cluster(X, method, k_range, seed):
    """Cluster ids 0..K-1 plus a record of how K (and the graph) were chosen."""
    if method == "spectral":
        affinity, n_neighbors = connected_knn_affinity(X)
        k, vals = eigengap(affinity, *k_range, seed=seed)
        labels = SpectralClustering(n_clusters=k, affinity="precomputed", assign_labels="kmeans",
                                    random_state=seed).fit_predict(affinity)
        return labels, dict(method=method, n_clusters=k, n_neighbors=n_neighbors,
                            laplacian_eigenvalues=[round(float(v), 4) for v in vals])
    if method == "kmeans":
        scores, best = {}, None
        for k in range(k_range[0], min(k_range[1], len(X) - 1) + 1):
            labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
            sample = min(len(X), 5000)              # silhouette is O(n^2): score a fixed random sample
            scores[k] = round(float(silhouette_score(X, labels, sample_size=sample, random_state=seed)), 4)
            if best is None or scores[k] > scores[best[0]]:
                best = (k, labels)
        return best[1], dict(method=method, n_clusters=best[0], silhouette=scores)
    raise ValueError(f"Unknown undersampler '{method}' (use 'kmeans' or 'spectral')")


@dataclass
class UndersampleResult:
    keep: np.ndarray            # bool mask over the Excluded records
    distance: np.ndarray        # each Excluded record's distance to its nearest Included record
    near: np.ndarray            # inside the Included region (distance <= tau)
    tau: float
    budget: int
    cluster_sizes: dict
    near_per_cluster: dict
    kept_per_cluster: dict


def included_spacing(pos_X):
    """tau: median distance from an Included record to its nearest other Included record."""
    d = cdist(pos_X, pos_X)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


def undersample(neg_X, pos_X, clusters, n_pos_final, seed, selection="adaptive"):
    """
    selection: "adaptive" (the method) or, for ablations, "random" (keep the same number of
    Excluded records as the adaptive rule, chosen uniformly at random) and "none" (no
    undersampling: keep every Excluded record).
    """
    dist = cdist(neg_X, pos_X, metric="euclidean").min(axis=1)
    tau = included_spacing(pos_X) if len(pos_X) > 1 else float(np.median(dist))
    near = dist <= tau
    budget = int(min(len(neg_X), max(n_pos_final, int(near.sum()))))
    ids = [int(c) for c in np.unique(clusters)]

    if selection == "none":
        keep = np.ones(len(neg_X), dtype=bool)
        budget = len(neg_X)
    elif selection == "random":
        keep = np.zeros(len(neg_X), dtype=bool)
        keep[np.random.RandomState(seed).choice(len(neg_X), size=budget, replace=False)] = True
    elif selection == "adaptive":
        keep = near.copy()
        for c in ids:                                       # every cluster keeps at least its closest record
            members = np.where(clusters == c)[0]
            if not keep[members].any():
                keep[members[np.argmin(dist[members])]] = True

        need = budget - int(keep.sum())
        if need > 0:                                        # background top-up, square-root allocation
            pool = np.where(~keep)[0]
            pool_sizes = np.bincount(clusters[pool], minlength=int(clusters.max()) + 1)
            w = 1.0 / np.sqrt(pool_sizes[clusters[pool]])
            keep[np.random.RandomState(seed).choice(pool, size=need, replace=False, p=w / w.sum())] = True
    else:
        raise ValueError(f"Unknown undersampling selection '{selection}' (adaptive, random or none)")

    return UndersampleResult(
        keep=keep, distance=dist, near=near, tau=tau, budget=budget,
        cluster_sizes={c: int((clusters == c).sum()) for c in ids},
        near_per_cluster={c: int((near & (clusters == c)).sum()) for c in ids},
        kept_per_cluster={c: int((keep & (clusters == c)).sum()) for c in ids},
    )
