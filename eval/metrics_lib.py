"""Zero-dependency metrics for the uncertainty-head study (numpy only)."""
import numpy as np

LOG2PI = float(np.log(2.0 * np.pi))


def align_len(*arrays):
    """Truncate a set of [T, D] arrays to their common minimum length T."""
    t = min(a.shape[0] for a in arrays)
    return tuple(a[:t] for a in arrays)


def gv_ratio(gen_mel, gt_mel):
    """Global-variance ratio (over-smoothing): mean_bin Var_t(gen)/Var_t(gt)."""
    gen, gt = align_len(np.asarray(gen_mel), np.asarray(gt_mel))
    vg = gen.var(axis=0)
    vt = gt.var(axis=0)
    mask = vt > 1e-8
    return float((vg[mask] / vt[mask]).mean()) if mask.any() else 0.0


def frame_variability(mel):
    """Mean L1 of consecutive frame differences (dynamics)."""
    m = np.asarray(mel)
    if m.shape[0] < 2:
        return 0.0
    return float(np.abs(np.diff(m, axis=0)).mean())


def mel_l2(gen_mel, gt_mel):
    """Mean squared error between length-aligned mels."""
    gen, gt = align_len(np.asarray(gen_mel), np.asarray(gt_mel))
    return float(((gen - gt) ** 2).mean())


def sample_diversity(mels):
    """Mean pairwise L2 across N length-aligned stochastic samples."""
    arrs = align_len(*[np.asarray(m) for m in mels])
    n = len(arrs)
    if n < 2:
        return 0.0
    tot, cnt = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            tot += float(np.sqrt(((arrs[i] - arrs[j]) ** 2).mean()))
            cnt += 1
    return tot / cnt


def self_nll(mu, logvar, z):
    """Mean Gaussian NLL of drawn sample z under predicted (mu, logvar)."""
    mu, logvar, z = np.asarray(mu), np.asarray(logvar), np.asarray(z)
    var = np.exp(logvar)
    return float((0.5 * (LOG2PI + logvar + (z - mu) ** 2 / var)).mean())


def _bin_edges(x, n_bins):
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(x, qs)
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    return edges


def reliability_bins(pred_var, sq_err, n_bins=15):
    """Equal-count bins by predicted variance; return (RMV, RMSE, counts) per bin."""
    pv = np.asarray(pred_var).ravel()
    se = np.asarray(sq_err).ravel()
    edges = _bin_edges(pv, n_bins)
    idx = np.digitize(pv, edges) - 1
    idx = np.clip(idx, 0, n_bins - 1)
    rmv, rmse, counts = [], [], []
    for b in range(n_bins):
        m = idx == b
        c = int(m.sum())
        counts.append(c)
        if c == 0:
            rmv.append(np.nan); rmse.append(np.nan); continue
        rmv.append(float(np.sqrt(pv[m].mean())))
        rmse.append(float(np.sqrt(se[m].mean())))
    return np.array(rmv), np.array(rmse), np.array(counts)


def ence(pred_var, sq_err, n_bins=15):
    """Expected Normalized Calibration Error (Levi et al. 2019)."""
    rmv, rmse, counts = reliability_bins(pred_var, sq_err, n_bins)
    valid = (counts > 0) & (rmv > 1e-12)
    if not valid.any():
        return float("nan")
    return float((np.abs(rmv[valid] - rmse[valid]) / rmv[valid]).mean())


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1])


def _rankdata(x):
    x = np.asarray(x, float)
    order = x.argsort()
    ranks = np.empty(len(x), float)
    ranks[order] = np.arange(len(x), dtype=float)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).ravel()
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks)
    avg = sums / counts
    return avg[inv]


def spearman(a, b):
    return pearson(_rankdata(a), _rankdata(b))


def bootstrap_ci(a, b, stat_fn=pearson, n=1000, alpha=0.05, seed=0):
    """Bootstrap CI for a paired statistic (e.g. correlation)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    m = len(a)
    stats = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        stats[i] = stat_fn(a[idx], b[idx])
    lo = float(np.quantile(stats, alpha / 2))
    hi = float(np.quantile(stats, 1 - alpha / 2))
    return float(stat_fn(a, b)), lo, hi
