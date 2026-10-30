"""
Data-driven settings for the DAF loss, training length, screening thresholds, input length and
SMOTE (paper Sections 2.3, 2.4, 2.6 and 2.8).
"""
import math
from statistics import NormalDist

import numpy as np


def focal_gamma(labels):
    """
    gamma = ln(1 + IR), IR = majority / minority count of the final training set: focusing grows
    with the imbalance the loss actually sees. IR = 1 gives ln 2 = 0.69.
    """
    labels = np.asarray(labels)
    n1 = int((labels == 1).sum())
    n0 = len(labels) - n1
    return float(math.log1p(max(n0, n1) / max(1, min(n0, n1))))


def daf_cluster_weights(near, clusters, keep, n_clusters):
    """
    DAF weight of cluster c = Laplace-smoothed share of its Excluded records lying inside the
    Included region, (near_c + 1) / (n_c + 2) - how ambiguous that semantic region is - divided by
    its mean over the kept Excluded training records. The mean Excluded weight is therefore 1:
    DAF redistributes weight among Excluded records and the class weights alpha keep their meaning.
    """
    share = np.array([
        ((near & (clusters == c)).sum() + 1) / ((clusters == c).sum() + 2) for c in range(n_clusters)
    ], dtype=np.float64)
    return (share / share[clusters[keep]].mean()).astype(np.float32)


def smote_k(n_minority):
    """SMOTE neighbours: ceil(ln n), the same scale rule as the clustering kNN graph."""
    return max(1, math.ceil(math.log(max(2, n_minority))))


def max_len(tokenizer, texts, cap=512, quantile=99, multiple=32):
    """Shortest length (a multiple of 32, at most 512) that keeps 99% of the texts untruncated."""
    lengths = [len(ids) for ids in tokenizer(list(texts), truncation=False, verbose=False)["input_ids"]]
    n = math.ceil(np.percentile(lengths, quantile) / multiple) * multiple
    return int(min(cap, max(multiple, n)))


def recall_threshold(logits, labels, target_recall, nonparametric_min=10):
    """
    Logit t such that target_recall of the Included records are expected to score >= t.
    With >= nonparametric_min Included: the empirical quantile (largest t that keeps the target
    share of the validation Included records). With fewer: mean - z * SD of the Included logits
    (normal approximation), which uses every Included record instead of just the lowest one.
    """
    pos = np.sort(np.asarray(logits, dtype=np.float64)[np.asarray(labels) == 1])
    if len(pos) >= nonparametric_min:
        return float(pos[int(math.floor((1 - target_recall) * len(pos)))])
    if len(pos) < 2:
        return float(pos.min())
    z = NormalDist().inv_cdf(target_recall)
    return float(min(pos.min(), pos.mean() - z * pos.std(ddof=1)))


def focal_loss(logits, labels, alpha, gamma):
    """Class-weighted binary focal loss on numpy arrays (validation-loss epoch selection)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    ce = np.where(y == 1, np.logaddexp(0, -z), np.logaddexp(0, z))
    pt = np.exp(-ce)
    a = np.where(y == 1, alpha[1], alpha[0])
    return float(np.mean(a * (1 - pt) ** gamma * ce))


def specificity_at_recall(logits, labels, target_recall):
    """Excluded recall at the cut that keeps target_recall of the Included records (epoch selection)."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    t = recall_threshold(logits, labels, target_recall)
    return float((logits[labels == 0] < t).mean())


def screening_thresholds(logits, labels, target_recall, target_precision, nonparametric_min=10):
    """
    Thresholds on the logit, from validation predictions:
      decision    binary Included/Excluded cut keeping target_recall of Included (recall_threshold)
      exclude_at  auto-exclude at or below this (just under `decision`), so about
                  1 - target_recall of the Included records are auto-excluded
      include_at  auto-include at or above this: the lowest cut whose auto-included records reach
                  target_precision (inf when no cut does); never below `decision`
    """
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    t = recall_threshold(logits, labels, target_recall, nonparametric_min)
    order = np.argsort(-logits)
    precision = np.cumsum(labels[order] == 1) / np.arange(1, len(order) + 1)
    reached = np.where(precision >= target_precision)[0]
    u = float(logits[order][reached.max()]) if len(reached) else float("inf")
    return dict(decision=t, exclude_at=float(np.nextafter(t, -np.inf)), include_at=max(u, t))
