"""Loss functions for the structural variance-head modification."""
import math
import torch

LOG2PI = math.log(2.0 * math.pi)


def beta_nll_loss(mu, logvar, target, beta=0.5, reduction="sum"):
    """beta-NLL (Seitzer et al. 2022, arXiv:2203.09168).

    Per-element Gaussian NLL reweighted by a DETACHED var**beta so that
    high-variance regions are not down-weighted into collapse.
      beta=0 -> plain Gaussian NLL; beta=1 -> ~MSE-balanced gradient.
    Inputs are [.., D] tensors; returns a scalar (sum to match the repo's
    other losses, which use reduction='sum' and are normalized by frames).
    """
    var = torch.exp(logvar)
    nll = 0.5 * (LOG2PI + logvar + (target - mu) ** 2 / var)
    weight = var.detach() ** beta
    out = weight * nll
    if reduction == "sum":
        return out.sum()
    if reduction == "mean":
        return out.mean()
    return out
