"""960h 3-head calibration bake-off figures: Gaussian (MELLE) vs beta-NLL (ours) vs NIG (BELLE/国模).
Gracefully skips heads whose result files are not present yet."""
import json, os
import numpy as np
from eval.plotstyle import C_GAUSS, C_BETANLL, C_IDEAL, OKABE_ITO, RELIABILITY_KW
import matplotlib.pyplot as plt

RES, FIG = "report/results", "report/figs"
C_NIG = OKABE_ITO["purple"]
HEADS = [  # (key, tag, label, color)
    ("gauss", "Gaussian (MELLE)", C_GAUSS),
    ("betanll", "beta-NLL (ours)", C_BETANLL),
    ("nig", "NIG (BELLE)", C_NIG),
]


def _calib(key):
    p = f"{RES}/calib_960_{key}_step10000.json"
    return json.load(open(p)) if os.path.exists(p) else None


def _dump(key):
    p = f"{RES}/dump_960_{key}.npz"
    return np.load(p) if os.path.exists(p) else None


def fig_reliability():
    fig, ax = plt.subplots(figsize=(5.2, 5.2)); n = 0
    lim = 0.0
    for key, lab, col in HEADS:
        d = _calib(key)
        if not d:
            continue
        r = d["reliability"]; rmv = np.array(r["rmv"], float); rmse = np.array(r["rmse"], float)
        ok = np.isfinite(rmv) & np.isfinite(rmse)
        ax.plot(rmv[ok], rmse[ok], color=col, label=f'{lab}  ENCE={d["ence"]:.2f}', **RELIABILITY_KW); n += 1
        lim = max(lim, np.nanmax(rmv[ok]), np.nanmax(rmse[ok]))
    if not n:
        plt.close(fig); return
    ax.plot([0, lim], [0, lim], "--", color=C_IDEAL, alpha=.6, label="ideal (calibrated)")
    ax.set_xlabel("RMV  (sqrt predicted variance)"); ax.set_ylabel("RMSE  (sqrt observed error)")
    ax.set_title("960h bake-off: reliability (closer to diagonal = better)"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{FIG}/bakeoff960_reliability.png", dpi=200); plt.close(fig)


def fig_ence_overconf():
    rows = [(lab, col, _calib(key)) for key, lab, col in HEADS]
    rows = [(lab, col, d) for lab, col, d in rows if d]
    if not rows:
        return
    labs = [r[0] for r in rows]; cols = [r[1] for r in rows]
    ence = [r[2]["ence"] for r in rows]
    over = [r[2]["sq_err_mean"] / r[2]["pred_var_mean"] for r in rows]
    spear = [r[2]["utt_spearman"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for a, vals, title, fmt in [(ax[0], ence, "ENCE\n(lower = better)", "{:.2f}"),
                                (ax[1], over, "overconfidence = sq_err / pred_var\n(1 = calibrated)", "{:.0f}x"),
                                (ax[2], spear, "utterance self-conf vs error\n(Spearman, higher = better)", "{:.2f}")]:
        a.bar(labs, vals, color=cols)
        for i, v in enumerate(vals):
            a.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=11)
        a.set_title(title); a.tick_params(axis="x", labelrotation=12)
    ax[1].axhline(1.0, ls="--", color=C_IDEAL, alpha=.5)
    fig.suptitle("960h 3-head calibration bake-off (matched 10k steps)")
    fig.tight_layout(); fig.savefig(f"{FIG}/bakeoff960_ence.png", dpi=200); plt.close(fig)


def fig_logvar_hist():
    fig, ax = plt.subplots(figsize=(7, 4.2)); n = 0
    bins = np.linspace(-7, 3, 90)
    for key, lab, col in HEADS:
        d = _dump(key)
        if d is None:
            continue
        ax.hist(d["logvar"], bins=bins, density=True, alpha=.5, color=col, label=lab); n += 1
    if not n:
        plt.close(fig); return
    ax.set_xlabel("predicted logvar"); ax.set_ylabel("density")
    ax.set_title("960h: predicted log-variance distribution"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{FIG}/bakeoff960_logvar.png", dpi=200); plt.close(fig)


def fig_var_vs_error():
    avail = [(key, lab, col) for key, lab, col in HEADS if _dump(key) is not None]
    if not avail:
        return
    fig, ax = plt.subplots(1, len(avail), figsize=(5.0 * len(avail), 4.8), sharex=True, sharey=True, squeeze=False)
    ax = ax[0]
    hb = None
    for k, (key, lab, col) in enumerate(avail):
        d = _dump(key); ps = np.exp(0.5 * d["logvar"]); ae = np.sqrt(d["sq_err"])
        hb = ax[k].hexbin(ps, ae, gridsize=50, bins="log", cmap="viridis", extent=(0, 1.3, 0, 2.5))
        ax[k].plot([0, 1.3], [0, 1.3], "--", color=OKABE_ITO["vermillion"], label="ideal")
        ax[k].set_xlim(0, 1.3); ax[k].set_ylim(0, 2.5)
        ax[k].set_xlabel("predicted std"); ax[k].set_title(lab); ax[k].legend(loc="upper right")
    ax[0].set_ylabel("realized |error|")
    if hb is not None:
        fig.colorbar(hb, ax=ax, label="log10 count", shrink=.8)
    fig.suptitle("960h per-frame calibration: predicted std vs realized error (hug the red line)")
    fig.savefig(f"{FIG}/bakeoff960_varerr.png", dpi=200); plt.close(fig)


def fig_a2():
    rows = []
    for key, lab, col in HEADS:
        p = f"{RES}/a2_960{key}.json"
        if os.path.exists(p):
            rows.append((lab, col, json.load(open(p))))
    if not rows:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    labs = [r[0] for r in rows]; cols = [r[1] for r in rows]
    sp = [r[2]["spearman"] for r in rows]
    ax[0].bar(labs, sp, color=cols)
    for i, v in enumerate(sp):
        ax[0].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=11)
    ax[0].set_ylim(0, 1); ax[0].set_title("free-running self-conf vs error (Spearman)"); ax[0].tick_params(axis="x", labelrotation=12)
    w = 0.8 / 3
    xs = np.arange(len(rows))
    for j, sel in enumerate(["mel_l2_random", "mel_l2_selected", "mel_l2_oracle"]):
        ax[1].bar(xs + (j - 1) * w, [r[2][sel] for r in rows], w,
                  label={"mel_l2_random": "random", "mel_l2_selected": "self-NLL", "mel_l2_oracle": "oracle"}[sel],
                  color=[C_IDEAL, None, OKABE_ITO["green"]][j] or "none", edgecolor="k")
    ax[1].set_xticks(xs); ax[1].set_xticklabels(labs, rotation=12); ax[1].set_ylabel("mean mel-L2 (lower better)")
    ax[1].set_title("best-of-N selector"); ax[1].legend()
    fig.tight_layout(); fig.savefig(f"{FIG}/bakeoff960_a2.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    fig_reliability(); fig_ence_overconf(); fig_logvar_hist(); fig_var_vs_error(); fig_a2()
    print("bake-off figures written:", [f for f in os.listdir(FIG) if f.startswith("bakeoff960")])
