"""Focal loss and the Distribution-Aware Focal (DAF) loss (paper Section 2.3, Eqs. 2-3)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary focal loss with per-class weights alpha = [alpha0 (Excluded), alpha1 (Included)]."""

    def __init__(self, alpha=(1.0, 1.0), gamma=2.0, reduction="mean"):
        super().__init__()
        alpha = torch.as_tensor(alpha, dtype=torch.float32)
        if alpha.numel() != 2:
            raise ValueError("alpha must have exactly 2 elements: [alpha0, alpha1]")
        if reduction not in ("none", "mean", "sum"):
            raise ValueError("reduction must be one of: 'none', 'mean', 'sum'")
        self.register_buffer("alpha", alpha)
        self.gamma = float(gamma)
        self.reduction = reduction

    def per_sample(self, logits, targets):
        logits = logits.view(-1)
        targets = targets.view(-1).to(logits.dtype)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")  # -log(pt)
        pt = torch.exp(-ce)
        alpha_t = self.alpha[1] * targets + self.alpha[0] * (1.0 - targets)
        return alpha_t * (1.0 - pt).pow(self.gamma) * ce

    def reduce(self, loss):
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

    def forward(self, logits, targets, clusters=None):
        return self.reduce(self.per_sample(logits, targets))


class DAFLoss(FocalLoss):
    """Focal loss whose Excluded samples are also weighted by their semantic cluster's weight."""

    def __init__(self, alpha, cluster_weights, gamma=2.0, reduction="mean"):
        super().__init__(alpha, gamma, reduction)
        self.register_buffer("cluster_weights", torch.as_tensor(cluster_weights, dtype=torch.float32))

    def forward(self, logits, targets, clusters):
        loss = self.per_sample(logits, targets)
        targets = targets.view(-1).to(loss.dtype)
        clusters = clusters.view(-1).to(loss.device).long()
        n_weights = self.cluster_weights.numel()
        bad = (targets == 0) & ((clusters < 0) | (clusters >= n_weights))
        if bad.any():
            raise IndexError(f"Excluded sample with cluster id outside 0..{n_weights - 1}")
        weight = self.cluster_weights[clusters.clamp(0, n_weights - 1)].to(loss.dtype)
        return self.reduce(loss * torch.where(targets == 0, weight, torch.ones_like(weight)))


def class_alpha(labels):
    """[alpha0, alpha1] = [share of Included, share of Excluded]: the rarer class gets the larger weight."""
    labels = np.asarray(labels)
    n1 = float((labels == 1).sum())
    return [n1 / len(labels), 1.0 - n1 / len(labels)]
