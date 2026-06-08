"""Loss functions for the structural variance-head modification."""
import math
import torch

LOG2PI = math.log(2.0 * math.pi)


def nig_loss(gamma, nu, alpha, beta, target, lam=0.01, reduction="sum"):
    """Deep Evidential Regression NIG loss (Amini et al. 2020, arXiv:1910.02600;
    used by BELLE arXiv:2510.24372 as a richer per-frame head than MELLE's Gaussian).

    Predicts a Normal-Inverse-Gamma over (mu, sigma^2): gamma=mean, nu>0, alpha>1, beta>0.
    Marginal predictive is Student-t. Aleatoric var = beta/(alpha-1).
      L = NLL(Student-t) + lam * |y - gamma| * (2*nu + alpha)   (evidence regularizer)
    Caller must pass already-positive nu/alpha(>1)/beta. Returns a scalar (sum to match
    the repo's other losses, which use reduction='sum' and are normalized by frames).
    Computed in fp32 for AMP stability (lgamma/log are fp16-overflow-prone).
    """
    gamma = gamma.float(); nu = nu.float(); alpha = alpha.float(); beta = beta.float(); target = target.float()
    om = 2.0 * beta * (1.0 + nu)
    nll = (0.5 * torch.log(math.pi / nu)
           - alpha * torch.log(om)
           + (alpha + 0.5) * torch.log(nu * (target - gamma) ** 2 + om)
           + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5))
    reg = torch.abs(target - gamma) * (2.0 * nu + alpha)
    out = nll + lam * reg
    if reduction == "sum":
        return out.sum()
    if reduction == "mean":
        return out.mean()
    return out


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
