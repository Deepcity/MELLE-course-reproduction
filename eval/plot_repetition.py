"""Figures for the repetition/looping probe (report intro hook).
English labels only (the plot font is Arial/Liberation Sans, no CJK glyphs)."""
import json, os
import numpy as np
from eval.plotstyle import OKABE_ITO
import matplotlib.pyplot as plt

RES, FIG = "report/results", "report/figs"
C_PHRASE = OKABE_ITO["vermillion"]   # common-phrase (loop-prone)
C_CTRL = OKABE_ITO["blue"]           # control


def load():
    return [r for r in json.load(open(f"{RES}/repetition_probe.json")) if "error" not in r]


def agg(recs, group, temp):
    s = [r for r in recs if r["group"] == group and r["temp"] == temp]
    if not s:
        return None
    return dict(n=len(s),
                hit_max=float(np.mean([r["hit_max"] for r in s])),
                repeat=float(np.mean([r["repeat_peak"] for r in s])),
                length=float(np.mean([r["length"] for r in s])),
                mel_l2=float(np.mean([r["mel_l2"] for r in s])))


def fig_temperature(recs):
    temps = sorted({r["temp"] for r in recs if r["group"].startswith("test")})
    ph = [agg(recs, "test_phrase", t) for t in temps]
    ct = [agg(recs, "test_ctrl", t) for t in temps]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    ax[0].plot(temps, [x["repeat"] for x in ph], "o-", color=C_PHRASE, label="common-phrase")
    ax[0].plot(temps, [x["repeat"] for x in ct], "s--", color=C_CTRL, label="control")
    ax[0].set_ylabel("mel self-repeat peak (higher = more looping)")
    ax[0].set_xlabel("sampling temperature"); ax[0].set_title("Mel repetition strength vs temperature")
    ax[1].plot(temps, [x["hit_max"] for x in ph], "o-", color=C_PHRASE, label="common-phrase")
    ax[1].plot(temps, [x["hit_max"] for x in ct], "s--", color=C_CTRL, label="control")
    ax[1].set_ylabel("never-stopped rate (ran full gen budget)"); ax[1].set_ylim(-0.03, 1.03)
    ax[1].set_xlabel("sampling temperature"); ax[1].set_title("Runaway (never-stops) rate")
    for a in ax:
        a.legend()
    fig.suptitle("50k-step baseline: lower temperature -> more repetition (injected noise breaks the loop)")
    fig.tight_layout(); fig.savefig(f"{FIG}/rep_temperature.png", dpi=200); plt.close(fig)


def fig_train_vs_test(recs):
    groups = ["test_phrase", "test_ctrl", "train_phrase", "train_ctrl"]
    labs = ["test\nphrase", "test\nctrl", "train\nphrase", "train\nctrl"]
    cols = [C_PHRASE, C_CTRL, OKABE_ITO["orange"], OKABE_ITO["skyblue"]]
    a10 = [agg(recs, g, 1.0) for g in groups]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for k, (key, title) in enumerate([("hit_max", "never-stopped rate"),
                                      ("repeat", "repeat_peak (repetition strength)"),
                                      ("mel_l2", "mel L2 to GT (rough quality proxy)")]):
        vals = [(x[key] if x else 0) for x in a10]
        ax[k].bar(labs, vals, color=cols)
        for i, v in enumerate(vals):
            ax[k].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
        ax[k].set_title(title)
    fig.suptitle("Temperature 1.0: in-domain (train) vs unseen (test), common-phrase vs control")
    fig.tight_layout(); fig.savefig(f"{FIG}/rep_train_vs_test.png", dpi=200); plt.close(fig)


def fig_spectrograms():
    lp, cp = f"{RES}/rep_example_loop.npy", f"{RES}/rep_example_clean.npy"
    if not (os.path.exists(lp) and os.path.exists(cp)):
        return
    loop, clean = np.load(lp), np.load(cp)
    meta = json.load(open(f"{RES}/rep_examples_meta.json")) if os.path.exists(f"{RES}/rep_examples_meta.json") else {}
    fig, ax = plt.subplots(2, 1, figsize=(11, 6))
    for a, mel in [(ax[0], loop), (ax[1], clean)]:
        im = a.imshow(mel.T, aspect="auto", origin="lower", cmap="magma", interpolation="nearest")
        a.set_ylabel("mel bin"); fig.colorbar(im, ax=a, shrink=.8)
    ax[0].set_title(f"looping example (repeat_peak={meta.get('loop_peak', float('nan')):.2f}): note the repeated vertical blocks")
    ax[1].set_title(f"clean example (repeat_peak={meta.get('clean_peak', float('nan')):.2f})")
    ax[1].set_xlabel("frame")
    fig.suptitle("Generated mel spectrogram: looping vs clean (50k-step baseline)")
    fig.tight_layout(); fig.savefig(f"{FIG}/rep_spectrogram.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    recs = load()
    print(f"{len(recs)} valid records")
    fig_temperature(recs); fig_train_vs_test(recs); fig_spectrograms()
    for g in ["test_phrase", "test_ctrl", "train_phrase", "train_ctrl"]:
        for t in sorted({r["temp"] for r in recs if r["group"] == g}):
            x = agg(recs, g, t)
            print(f"{g:13s} t={t}: n={x['n']} never_stop={x['hit_max']:.2f} repeat={x['repeat']:.2f} len={x['length']:.0f} mel_l2={x['mel_l2']:.2f}")
