"""Generate richer comparative figures for the report from existing results."""
import json, re, os
import numpy as np
from eval.plotstyle import C_GAUSS, C_BETANLL, C_RELEASED, C_IDEAL, C_ORACLE, OKABE_ITO, RELIABILITY_KW
import matplotlib.pyplot as plt

FIG = "report/figs"; RES = "report/results"
os.makedirs(FIG, exist_ok=True)
LOGRE = re.compile(r"Epoch/Step \d+/(\d+) \| Loss: ([-\d.]+) \| L1: ([-\d.]+) \| L2: ([-\d.]+) \| LogVar: ([-\d.]+) \| BCE: ([-\d.]+)")


def parse_log(path):
    # A log file may contain MULTIPLE appended run attempts (the logger appends on
    # relaunch with the same exp_name), so the step counter resets to a low value.
    # Split into monotonic runs and keep the LONGEST (the full successful run) to
    # avoid a spurious closed loop when the step axis jumps backward.
    runs, cur, prev = [], [], -1
    for ln in open(path, encoding="utf-8", errors="ignore"):
        m = LOGRE.search(ln)
        if not m:
            continue
        step = int(m.group(1))
        if step < prev:                       # backward jump => a new run started
            if cur:
                runs.append(cur)
            cur = []
        cur.append((step, float(m.group(2)), float(m.group(3)),
                    float(m.group(4)), float(m.group(5)), float(m.group(6))))
        prev = step
    if cur:
        runs.append(cur)
    run = max(runs, key=len) if runs else []
    a = np.array(run, dtype=float).reshape(-1, 6)
    return dict(step=a[:, 0], loss=a[:, 1], l1=a[:, 2], l2=a[:, 3], var=a[:, 4], bce=a[:, 5])


def jload(p):
    return json.load(open(p))


# ---- Fig E1: training loss curves (matched pair) ----
def fig_loss():
    g = parse_log("quick_exp/matched_clean100_gaussian_6k/logs/training.log")
    b = parse_log("quick_exp/matched_clean100_betanll_6k/logs/training.log")
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for key, t in zip(["loss", "l1", "var"], ["total loss", "L1 (recon)", "variance term"]):
        i = ["loss", "l1", "var"].index(key)
        ax[i].plot(g["step"], g[key], label="Gaussian-rerun", color=C_GAUSS)
        ax[i].plot(b["step"], b[key], label="beta-NLL", color=C_BETANLL)
        ax[i].set_xlabel("step"); ax[i].set_title(t); ax[i].legend(); ax[i].grid(alpha=.3)
    fig.suptitle("Training curves: matched pair (batch_frames=40000, 6k steps)")
    fig.tight_layout(); fig.savefig(f"{FIG}/train_curves.png", dpi=160); plt.close(fig)


# ---- Fig E2: ENCE + overconfidence comparison bars ----
def fig_ence():
    items = [("Baseline\n(50k, gaussian)", "calib_baseline_step50000.json"),
             ("Gauss-rerun\n(6k)", "calib_gauss_rerun_step6000.json"),
             ("beta-NLL\n(6k, ours)", "calib_betanll_step6000.json")]
    labels, ences, over = [], [], []
    for lab, f in items:
        d = jload(f"{RES}/{f}"); labels.append(lab); ences.append(d["ence"])
        over.append(d["sq_err_mean"] / d["pred_var_mean"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    c = [C_RELEASED, C_GAUSS, C_BETANLL]
    ax[0].bar(labels, ences, color=c); ax[0].set_ylabel("ENCE (lower = better calibrated)"); ax[0].set_title("Calibration error")
    for i, v in enumerate(ences): ax[0].text(i, v, f"{v:.2f}", ha="center", va="bottom")
    ax[1].bar(labels, over, color=c); ax[1].set_ylabel("overconfidence  (sq_err / pred_var)"); ax[1].set_title("Overconfidence factor (1 = calibrated)")
    ax[1].axhline(1.0, ls="--", color="k", alpha=.5)
    for i, v in enumerate(over): ax[1].text(i, v, f"{v:.0f}x", ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(f"{FIG}/ence_comparison.png", dpi=160); plt.close(fig)


# ---- Fig E3: predicted logvar distribution ----
def fig_logvar_hist():
    dr = np.load(f"{RES}/dump_released.npz"); dg = np.load(f"{RES}/dump_gauss.npz"); db = np.load(f"{RES}/dump_betanll.npz")
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(-7, 2, 80)
    ax.hist(dr["logvar"], bins=bins, density=True, alpha=.5, label="baseline-50k (gaussian)", color=C_RELEASED)
    ax.hist(dg["logvar"], bins=bins, density=True, alpha=.5, label="gauss-rerun-6k", color=C_GAUSS)
    ax.hist(db["logvar"], bins=bins, density=True, alpha=.5, label="beta-NLL-6k (ours)", color=C_BETANLL)
    ax.set_xlabel("predicted logvar"); ax.set_ylabel("density")
    ax.set_title("Predicted log-variance distribution (collapsed spike vs expressive spread)")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/logvar_hist.png", dpi=160); plt.close(fig)


# ---- Fig E4: predicted std vs realized abs-error density (calibration scatter) ----
def fig_var_vs_error():
    dg = np.load(f"{RES}/dump_gauss.npz"); db = np.load(f"{RES}/dump_betanll.npz")
    fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for k, (d, name) in enumerate([(dg, "Gauss-rerun (6k)"), (db, "beta-NLL (6k, ours)")]):
        ps = np.exp(0.5 * d["logvar"]); ae = np.sqrt(d["sq_err"])
        hb = ax[k].hexbin(ps, ae, gridsize=50, bins="log", cmap="viridis",
                          extent=(0, 1.2, 0, 2.5))
        lim = 1.2; ax[k].plot([0, lim], [0, lim], "--", color=C_IDEAL, label="ideal (calibrated)")
        ax[k].set_xlim(0, 1.2); ax[k].set_ylim(0, 2.5)
        ax[k].set_xlabel("predicted std = exp(0.5*logvar)"); ax[k].set_title(name); ax[k].legend(loc="upper right")
    ax[0].set_ylabel("realized |error| = sqrt((y-mu)^2)")
    fig.colorbar(hb, ax=ax, label="log10 count", shrink=.8)
    fig.suptitle("Per-frame calibration: predicted std vs realized error (points should hug the red line)")
    fig.savefig(f"{FIG}/var_vs_error.png", dpi=160); plt.close(fig)


# ---- Fig E5: temperature-sweep overlay (beta-NLL vs gauss) ----
def fig_temp_overlay():
    b = jload(f"{RES}/a1_betanll.json")["temps"]; g = jload(f"{RES}/a1_gauss.json")["temps"]
    temps = sorted([float(t) for t in b], key=float)
    keys = [("gv_ratio", "GV-ratio (->1 = less over-smoothed)"), ("frame_var", "frame-to-frame variability"), ("diversity", "N-sample diversity")]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for i, (k, title) in enumerate(keys):
        ax[i].plot(temps, [g[str(t)][k] for t in temps], "o-", label="Gaussian-rerun", color=C_GAUSS)
        ax[i].plot(temps, [b[str(t)][k] for t in temps], "s-", label="beta-NLL (ours)", color=C_BETANLL)
        ax[i].set_xlabel("sampling temperature"); ax[i].set_title(title); ax[i].legend(); ax[i].grid(alpha=.3)
    fig.suptitle("Global temperature sweep: beta-NLL has a wider, more effective control range")
    fig.tight_layout(); fig.savefig(f"{FIG}/temp_overlay.png", dpi=160); plt.close(fig)


# ---- Fig E6: A2 self-confidence comparison (correlation + best-of-N) ----
def fig_a2():
    b = jload(f"{RES}/a2_betanll.json"); g = jload(f"{RES}/a2_gauss.json")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    models = ["Gauss-rerun", "beta-NLL"]
    pe = [g["pearson"], b["pearson"]]; sp = [g["spearman"], b["spearman"]]
    x = np.arange(2); w = .35
    ax[0].bar(x - w/2, pe, w, label="Pearson", color=OKABE_ITO["purple"])
    ax[0].bar(x + w/2, sp, w, label="Spearman", color=OKABE_ITO["skyblue"])
    ax[0].set_xticks(x); ax[0].set_xticklabels(models); ax[0].set_ylim(0, 1)
    ax[0].set_title("Self-confidence vs error correlation (cross-utterance, n=50)"); ax[0].legend()
    for i, v in enumerate(pe): ax[0].text(i - w/2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    for i, v in enumerate(sp): ax[0].text(i + w/2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    sel = ["random", "self-NLL", "oracle"]
    gx = [g["mel_l2_random"], g["mel_l2_selected"], g["mel_l2_oracle"]]
    bx = [b["mel_l2_random"], b["mel_l2_selected"], b["mel_l2_oracle"]]
    xx = np.arange(3)
    ax[1].bar(xx - w/2, gx, w, label="Gauss-rerun", color=C_GAUSS)
    ax[1].bar(xx + w/2, bx, w, label="beta-NLL", color=C_BETANLL)
    ax[1].set_xticks(xx); ax[1].set_xticklabels(sel); ax[1].set_ylabel("mean mel-L2 (lower better)")
    ax[1].set_title("best-of-N selector (within-utterance)"); ax[1].legend()
    fig.tight_layout(); fig.savefig(f"{FIG}/a2_compare.png", dpi=160); plt.close(fig)


# ---- Fig E0: baseline-only reliability (50k-step gaussian), for the diagnosis section ----
def fig_baseline_reliability():
    d = jload(f"{RES}/calib_baseline_step50000.json"); r = d["reliability"]
    rmv = np.array(r["rmv"], float); rmse = np.array(r["rmse"], float)
    ok = np.isfinite(rmv) & np.isfinite(rmse)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(rmv[ok], rmse[ok], color=C_RELEASED, label=f'baseline-50k (ENCE={d["ence"]:.2f})', **RELIABILITY_KW)
    lim = max(rmv[ok].max(), rmse[ok].max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", alpha=.5, label="ideal (calibrated)")
    ax.set_xlabel("RMV (sqrt predicted variance)"); ax.set_ylabel("RMSE (sqrt observed error)")
    ax.set_title("Baseline reliability (50k-step gaussian): far below ideal = overconfident")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/reliability_baseline.png", dpi=160); plt.close(fig)


# ---- Fig E7: calibration-over-training, gaussian vs beta-NLL (post full-training) ----
def fig_calib_trajectory_compare():
    import glob, re
    fig, ax = plt.subplots(figsize=(6.5, 4.5)); plotted = False
    for head, color, marker in [("gauss", C_GAUSS, "o"), ("betanll", C_BETANLL, "s")]:
        files = sorted(glob.glob(f"{RES}/calib_full_{head}_step*.json"),
                       key=lambda p: int(re.search(r"step(\d+)", p).group(1)))
        if not files:
            continue
        steps = [int(re.search(r"step(\d+)", f).group(1)) for f in files]
        ences = [jload(f)["ence"] for f in files]
        ax.plot(steps, ences, marker + "-", color=color, label=f"{head} head"); plotted = True
    if not plotted:
        plt.close(fig); print("calib_trajectory_compare: no calib_full_* json yet, skipped"); return
    ax.set_xlabel("training step"); ax.set_ylabel("ENCE (lower = better calibrated)")
    ax.set_title("Calibration over full training: does the structural fix STAY calibrated?")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{FIG}/calib_trajectory_compare.png", dpi=160); plt.close(fig)
    print("calib_trajectory_compare written")


if __name__ == "__main__":
    fig_baseline_reliability(); fig_loss(); fig_ence(); fig_logvar_hist(); fig_var_vs_error(); fig_temp_overlay(); fig_a2()
    fig_calib_trajectory_compare()
    print("extra figures written")
