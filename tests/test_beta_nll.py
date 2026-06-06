import torch
from eval.losses import beta_nll_loss

def test_beta0_equals_plain_nll_sum():
    torch.manual_seed(0)
    mu = torch.randn(100, 80); y = torch.randn(100, 80)
    logvar = torch.zeros(100, 80)  # var=1
    var = torch.ones_like(logvar)
    plain = (0.5 * (torch.log(2*torch.pi*var) + (y-mu)**2/var)).sum()
    got = beta_nll_loss(mu, logvar, y, beta=0.0)
    assert torch.allclose(got, plain, atol=1e-4)

def test_optimum_at_var_equals_sq_error():
    # beta-NLL keeps the per-element optimum at var = (y-mu)^2: the detached
    # var**beta weight rescales gradient magnitude but NOT the optimum location.
    # (Note: it does NOT make the calibrated loss VALUE smaller -- the weight
    # inflates high-variance terms -- so we test the stationary point, not value.)
    torch.manual_seed(1)
    mu = torch.zeros(200, 80); y = 3.0 * torch.ones(200, 80)
    sq = (y - mu) ** 2
    lv_opt = torch.log(sq).clone().requires_grad_(True)
    beta_nll_loss(mu, lv_opt, y, beta=0.5).backward()
    grad_at_opt = lv_opt.grad.abs().mean()
    lv_wrong = torch.zeros_like(mu).requires_grad_(True)  # var=1 << 9
    beta_nll_loss(mu, lv_wrong, y, beta=0.5).backward()
    grad_at_wrong = lv_wrong.grad.abs().mean()
    assert grad_at_opt < 1e-4              # near-stationary at calibrated variance
    assert grad_at_wrong > grad_at_opt     # and driven away from a wrong variance

def test_beta0_plain_nll_value_minimized_at_calibration():
    # For plain NLL (beta=0, weight=1) the loss VALUE is lower when var matches error.
    torch.manual_seed(1)
    mu = torch.zeros(200, 80); y = 3.0 * torch.ones(200, 80)
    good = beta_nll_loss(mu, torch.log(((y-mu)**2)+1e-6), y, beta=0.0)
    bad = beta_nll_loss(mu, torch.zeros_like(mu), y, beta=0.0)
    assert good < bad

def test_gradient_flows_to_logvar():
    mu = torch.randn(10, 80); y = torch.randn(10, 80)
    logvar = torch.zeros(10, 80, requires_grad=True)
    loss = beta_nll_loss(mu, logvar, y, beta=0.5)
    loss.backward()
    assert logvar.grad is not None and logvar.grad.abs().sum() > 0

def test_beta_weight_is_detached():
    mu = torch.randn(10, 80); y = torch.randn(10, 80)
    logvar = torch.zeros(10, 80, requires_grad=True)
    loss = beta_nll_loss(mu, logvar, y, beta=1.0)
    loss.backward()  # must not error; weight var**beta is detached
    assert torch.isfinite(logvar.grad).all()
