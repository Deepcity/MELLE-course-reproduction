import numpy as np
from eval.metrics_lib import (
    gv_ratio, frame_variability, sample_diversity, mel_l2,
    ence, reliability_bins, pearson, spearman, align_len,
)

def test_align_len_truncates_to_min():
    a = np.zeros((10, 80)); b = np.zeros((7, 80))
    aa, bb = align_len(a, b)
    assert aa.shape == (7, 80) and bb.shape == (7, 80)

def test_gv_ratio_identity_is_one():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((100, 80))
    assert abs(gv_ratio(x, x) - 1.0) < 1e-6

def test_gv_ratio_flat_gen_is_zero():
    rng = np.random.default_rng(0)
    gt = rng.standard_normal((100, 80))
    gen = np.zeros((100, 80))
    assert gv_ratio(gen, gt) < 1e-6

def test_frame_variability_constant_is_zero():
    x = np.ones((50, 80))
    assert frame_variability(x) == 0.0

def test_mel_l2_zero_for_identical():
    x = np.random.default_rng(1).standard_normal((30, 80))
    assert mel_l2(x, x) < 1e-9

def test_sample_diversity_zero_for_identical_set():
    x = np.ones((20, 80))
    assert sample_diversity([x, x, x]) < 1e-9

def test_pearson_matches_numpy():
    rng = np.random.default_rng(2)
    a = rng.standard_normal(200); b = 2*a + 0.1*rng.standard_normal(200)
    r = pearson(a, b)
    assert abs(r - np.corrcoef(a, b)[0, 1]) < 1e-9

def test_spearman_monotone_is_one():
    a = np.arange(50.0); b = np.exp(a/10)
    assert spearman(a, b) > 0.999

def test_ence_perfectly_calibrated_is_small():
    rng = np.random.default_rng(3)
    var = rng.uniform(0.01, 1.0, size=5000)
    sq_err = var.copy()
    assert ence(var, sq_err, n_bins=10) < 0.05

def test_ence_overconfident_is_large():
    rng = np.random.default_rng(4)
    var = rng.uniform(0.01, 0.05, size=5000)
    sq_err = var * 10.0
    assert ence(var, sq_err, n_bins=10) > 0.5

def test_reliability_bins_shapes():
    var = np.linspace(0.01, 1.0, 1000)
    sq = var * 1.5
    centers, observed, counts = reliability_bins(var, sq, n_bins=10)
    assert len(centers) == len(observed) == len(counts) == 10
