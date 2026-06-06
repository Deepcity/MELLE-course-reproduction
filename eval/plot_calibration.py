import json, argparse
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import re


def reliability(ax, path, label):
    d = json.load(open(path)); r = d["reliability"]
    rmv = np.array(r["rmv"], float); rmse = np.array(r["rmse"], float)
    ok = np.isfinite(rmv) & np.isfinite(rmse)
    ax.plot(rmv[ok], rmse[ok], "o-", label=f'{label} (ENCE={d["ence"]:.2f})')


ap = argparse.ArgumentParser()
ap.add_argument("--baseline", required=True); ap.add_argument("--betanll", default=None)
ap.add_argument("--traj", nargs="+", default=[]); ap.add_argument("--outdir", default="report/figs")
a = ap.parse_args()

fig, ax = plt.subplots(figsize=(5, 5))
reliability(ax, a.baseline, "Gaussian (baseline)")
if a.betanll:
    reliability(ax, a.betanll, "beta-NLL (ours)")
lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
ax.plot([0, lim], [0, lim], "k--", alpha=.5, label="ideal")
ax.set_xlabel("RMV  (sqrt predicted variance)"); ax.set_ylabel("RMSE (sqrt observed error)")
ax.set_title("Reliability diagram"); ax.legend()
fig.tight_layout(); fig.savefig(f"{a.outdir}/reliability_before_after.png", dpi=160)

if a.traj:
    steps, ences, stds = [], [], []
    for p in a.traj:
        d = json.load(open(p))
        steps.append(int(re.search(r"step(\d+)", p).group(1)))
        ences.append(d["ence"]); stds.append(d["logvar_std"])
    order = np.argsort(steps); steps = np.array(steps)[order]
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.plot(steps, np.array(ences)[order], "o-", color="tab:blue", label="ENCE")
    ax2.set_xlabel("training step"); ax2.set_ylabel("ENCE", color="tab:blue")
    ax2.set_title("Calibration trajectory (5k -> 50k)")
    ax2b = ax2.twinx(); ax2b.plot(steps, np.array(stds)[order], "s--", color="tab:red", label="logvar std")
    ax2b.set_ylabel("logvar std", color="tab:red")
    fig2.tight_layout(); fig2.savefig(f"{a.outdir}/ence_trajectory.png", dpi=160)
print("figures written")
