# Generate mass-penalty report figures from the saved JSON training logs.
# Expects results_masspenalty/data/*.json from sensor_grid_search.py; writes PNGs + PDFs to report_figs/.

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

DATA = Path("results_masspenalty/data")
OUT  = Path("report_figs")
OUT.mkdir(exist_ok=True)

# (file stem, legend label, colour)
CONFIGS = [
    ("tau1_inf__tau2_0",   r"$\tau_1=\infty,\ \tau_2=0$ (Standard)",            "#1f77b4"),
    ("tau1_1__tau2_0",     r"$\tau_1=1,\ \tau_2=0$ (Row-relaxed)",              "#ff7f0e"),
    ("tau1_inf__tau2_1",   r"$\tau_1=\infty,\ \tau_2=1$ (Column-constrained)",  "#2ca02c"),
    ("tau1_1__tau2_1",     r"$\tau_1=1,\ \tau_2=1$ (Fully unbalanced)",         "#d62728"),
    ("tau1_inf__tau2_inf", r"$\tau_1=\infty,\ \tau_2=\infty$ (Sinkformer)",     "#9467bd"),
]

hist = {}
for stem, _, _ in CONFIGS:
    hist[stem] = json.load(open(DATA / f"{stem}.json"))

GRID = dict(linestyle="--", alpha=0.6)

# Figure 1: total attention mass + mass-penalty loss
fig, axes = plt.subplots(1, 2, figsize=(6.7 * 2, 5))

for stem, label, col in CONFIGS:
    d = hist[stem]
    axes[0].plot(d["step"], d["total_attention_mass"], color=col, label=label, lw=1.4)
axes[0].axhline(64, color="grey", ls=":", lw=1.2)
axes[0].set_ylim(62, 66)
axes[0].set_title("Total attention mass during training")
axes[0].set_xlabel("Training Steps")
axes[0].set_ylabel("Total attention mass")
axes[0].grid(True, **GRID)
axes[0].legend(fontsize=8, loc="upper right")

for stem, label, col in CONFIGS:
    d = hist[stem]
    penalty = np.array(d["train_mass_penalty"], dtype=float)
    penalty[penalty <= 0] = np.nan
    axes[1].plot(d["step"], penalty, color=col, label=label, lw=1.4)
axes[1].set_yscale("log")
axes[1].set_title("Training mass-penalty term $\\lambda(\\bar m-n)^2$")
axes[1].set_xlabel("Training Steps")
axes[1].set_ylabel("Mass-penalty loss")
axes[1].grid(True, **GRID)
axes[1].legend(fontsize=8, loc="upper right")

fig.tight_layout()
fig.savefig(OUT / "massp_mass_loss.png", dpi=150, bbox_inches="tight")
fig.savefig(OUT / "massp_mass_loss.pdf", bbox_inches="tight")
plt.close(fig)

# Figure 2: noisy/clean row ratio + column ratio
fig, axes = plt.subplots(1, 2, figsize=(6.7 * 2, 5))

for stem, label, col in CONFIGS:
    d = hist[stem]
    axes[0].plot(d["step"], d["norm_ratio"], color=col, label=label, lw=1.4)
axes[0].axhline(1.0, color="black", ls=":", lw=1.0)
axes[0].set_title("Row ratio (queries): noisy / clean")
axes[0].set_xlabel("Training Steps")
axes[0].set_ylabel(r"$\langle r\rangle_{\sigma=1.0}/\langle r\rangle_{\sigma=0.1}$")
axes[0].grid(True, **GRID)
axes[0].legend(fontsize=8, loc="upper left")

for stem, label, col in CONFIGS:
    d = hist[stem]
    axes[1].plot(d["step"], d["col_norm_ratio"], color=col, label=label, lw=1.4)
axes[1].axhline(1.0, color="black", ls=":", lw=1.0)
axes[1].set_title("Column ratio (keys): noisy / clean")
axes[1].set_xlabel("Training Steps")
axes[1].set_ylabel(r"$\langle c\rangle_{\sigma=1.0}/\langle c\rangle_{\sigma=0.1}$")
axes[1].grid(True, **GRID)
axes[1].legend(fontsize=8, loc="upper right")

fig.tight_layout()
fig.savefig(OUT / "massp_ratios.png", dpi=150, bbox_inches="tight")
fig.savefig(OUT / "massp_ratios.pdf", bbox_inches="tight")
plt.close(fig)

print("done")
for p in sorted(OUT.glob("massp_*")):
    print(p)
