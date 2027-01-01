"""Render a two-panel comparison from the two Erbil result directories."""

import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
import numpy as np

linear, neural = map(Path, sys.argv[1:3])
methods = ["fedavg_10r", "fedavg_40r", "fedavg_200r"]
def scores(path, name, size):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([np.mean([float(r[k]) for r in rows if r[name]==m]) for m in methods]) for k in ("MAE_kWh",size)}
a=scores(linear/"erbil_scores.csv","model","estimated_weight_bytes")
c=scores(neural/"lstm_runs.csv","method","estimated_bytes")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
fig.subplots_adjust(left=0.09, right=0.97, top=0.79, bottom=0.21, wspace=0.32)
fig.suptitle(
    "Daily household forecasts in Erbil", x=0.03, ha="left", fontsize=16, weight="bold"
)
x = np.arange(3)
for ax, title in zip(
    axes,
    ["Mean absolute error (kWh per home-day)", "Estimated model payload (MB per run)"],
):
    ax.set_title(title, loc="left", fontsize=11, pad=14)
    ax.set_xticks(x, ["10 rounds", "40 rounds", "200 rounds"])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color="#dce3e8")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
for data, label, col, shift, key in [
    (a, "Linear autoregression", "#126c76", -0.18, "estimated_weight_bytes"),
    (c, "LSTM (three-seed mean)", "#ac4820", 0.18, "estimated_bytes"),
]:
    axes[0].plot(x, data["MAE_kWh"], "o-", color=col, label=label)
    for i, v in enumerate(data["MAE_kWh"]):
        axes[0].annotate(
            f"{v:.3f}",
            (i, v),
            xytext=(0, 10 if shift > 0 else -17),
            textcoords="offset points",
            ha="center",
            color=col,
        )
    bars = axes[1].bar(x + shift, data[key] / 1e6, 0.34, color=col)
    axes[1].bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
axes[0].set_ylim(5.22, max(c["MAE_kWh"]) + 0.23)
axes[0].set_xlim(-0.35, 2.35)
axes[1].set_ylim(0, 8)
fig.legend(loc="lower center", ncol=2, frameon=False)
fig.savefig(neural / "Erbil_comparison.png", dpi=250)
fig.savefig(neural / "Erbil_comparison.pdf")
