import math
import torch
import torch.nn.functional as F
from eval.losses import nig_loss


def _params(shape, seed=0):
    torch.manual_seed(seed)
    gamma = torch.randn(shape, requires_grad=True)
    nu = (F.softplus(torch.randn(shape)) + 1e-4).detach().requires_grad_(True)
    alpha = (F.softplus(torch.randn(shape)) + 1.0 + 1e-4).detach().requires_grad_(True)
    beta = (F.softplus(torch.randn(shape)) + 1e-4).detach().requires_grad_(True)
    return gamma, nu, alpha, beta


def test_finite_and_scalar():
    g, nu, a, b = _params((50, 80))
    y = torch.randn(50, 80)
    loss = nig_loss(g, nu, a, b, y)
    assert loss.dim() == 0 and torch.isfinite(loss)


def test_gradient_flows_to_all_params():
    g, nu, a, b = _params((20, 80))
    y = torch.randn(20, 80)
    nig_loss(g, nu, a, b, y).backward()
    for t in (g, nu, a, b):
        assert t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0


def test_lower_when_mean_matches_target():
    # loss should be lower when gamma is close to the target than far from it
    n = 200
    y = 2.0 * torch.ones(n, 80)
    nu = torch.ones(n, 80); a = 2.0 * torch.ones(n, 80); b = torch.ones(n, 80)
    good = nig_loss(2.0 * torch.ones(n, 80), nu, a, b, y)
    bad = nig_loss(torch.zeros(n, 80), nu, a, b, y)
    assert good < bad


def test_reductions():
    g, nu, a, b = _params((10, 80))
    y = torch.randn(10, 80)
    s = nig_loss(g, nu, a, b, y, reduction="sum")
    m = nig_loss(g, nu, a, b, y, reduction="mean")
    assert torch.isclose(s, m * (10 * 80), rtol=1e-4)
