"""Shared figure style for the report.

- Font: Arial (falls back to Liberation Sans on Linux — metric/shape-compatible
  Arial substitute, so figures render in the Arial look without the proprietary file).
- Slightly larger font sizes for print legibility.
- Colors: Okabe-Ito colorblind-safe palette (the publication-standard scientific
  palette used widely at ICASSP / INTERSPEECH / ICML / NeurIPS).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.titlesize": 16,
    "axes.linewidth": 1.1,
    "lines.linewidth": 2.2,
    "lines.markersize": 6.5,
    "grid.alpha": 0.3,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "mathtext.fontset": "dejavusans",
})

# Okabe-Ito colorblind-safe palette
OKABE_ITO = {
    "black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9",
    "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
    "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F",
}

# Consistent role -> color mapping used across all report figures
C_GAUSS = OKABE_ITO["orange"]       # gaussian (baseline) head
C_BETANLL = OKABE_ITO["blue"]       # beta-NLL (ours) head
C_RELEASED = OKABE_ITO["grey"]      # the 50k-step gaussian baseline
C_IDEAL = OKABE_ITO["black"]        # ideal / reference line
C_ORACLE = OKABE_ITO["green"]       # oracle upper bound
PALETTE = [OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["green"],
           OKABE_ITO["vermillion"], OKABE_ITO["purple"], OKABE_ITO["skyblue"]]

# Shared marker/line style for reliability-diagram polylines (RMV vs RMSE).
# The baseline (gaussian) bins collapse into a tight low-RMV cluster; large solid
# markers blob together and hide the connecting line. Small hollow markers keep
# overlapping points distinct and let the whole polyline stay visible. Used by
# every reliability figure so they stay synchronized.
RELIABILITY_KW = dict(marker="o", markersize=4, markerfacecolor="white",
                      markeredgewidth=1.3, linewidth=1.7)
