# Generate QK-norm report figures from the saved JSON training logs.
# Expects results_qknorm/data/*.json; writes PNGs + PDFs to report_figs/.

import json
from pathlib import Path
import matplotlib.pyplot as plt

DATA = Path("results_qknorm/data")
OUT  = Path("report_figs")
OUT.mkdir(exist_ok=True)

# (file stem, legend label, colour)
CONFIGS = [
    ("tau1_0__tau2_0",    r"$\tau_1=0,\ \tau_2=0$ (Fully unconstrained)", "#1f77b4"),
    ("tau1_0p1__tau2_0",  r"$\tau_1=0.1,\ \tau_2=0$ (Row-relaxed)",       "#2ca02c"),
    ("tau1_1__tau2_0",    r"$\tau_1=1,\ \tau_2=0$ (Row-relaxed)",         "#ff7f0e"),
    ("tau1_1__tau2_1",    r"$\tau_1=1,\ \tau_2=1$ (Fully unbalanced)",    "#d62728"),
    ("tau1_1__tau2_5",    r"$\tau_1=1,\ \tau_2=5$ (Column-constrained)",  "#9467bd"),
    ("tau1_1__tau2_inf",  r"$\tau_1=1,\ \tau_2=\infty$ (Strict column)",  "#8c564b"),
]

hist = {}
for stem, _, _ in CONFIGS:
    hist[stem] = json.load(open(DATA / f"{stem}.json"))

GRID = dict(linestyle="--", alpha=0.6)

# Figure 1: learned scale g + total attention mass
fig, axes = plt.subplots(1, 2, figsize=(6.7 * 2, 5))

for stem, label, col in CONFIGS:
    d = hist[stem]
    axes[0].plot(d["step"], d["qk_scale_mean"], color=col, label=label, lw=1.4)
axes[0].set_title("Learned QK scale $g$ during training")
axes[0].set_xlabel("Training Steps")
axes[0].set_ylabel(r"Mean learned scale $g=\exp(\log g)$")
axes[0].grid(True, **GRID)
axes[0].legend(fontsize=8, loc="lower right")

for stem, label, col in CONFIGS:
    d = hist[stem]
    axes[1].plot(d["step"], d["total_attention_mass"], color=col, label=label, lw=1.4)
axes[1].axhline(64, color="grey", ls=":", lw=1.2)
axes[1].text(axes[1].get_xlim()[1] * 0.62, 64 * 1.15,
             "unit mass $n=64$", color="grey", fontsize=9)
axes[1].set_yscale("log")
axes[1].set_title("Total attention mass during training")
axes[1].set_xlabel("Training Steps")
axes[1].set_ylabel("Total attention mass")
axes[1].grid(True, **GRID)
axes[1].legend(fontsize=8, loc="upper right")

fig.tight_layout()
fig.savefig(OUT / "qknorm_scale_mass.png", dpi=150, bbox_inches="tight")
fig.savefig(OUT / "qknorm_scale_mass.pdf", bbox_inches="tight")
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
fig.savefig(OUT / "qknorm_ratios.png", dpi=150, bbox_inches="tight")
fig.savefig(OUT / "qknorm_ratios.pdf", bbox_inches="tight")
plt.close(fig)

print("done")
for p in sorted(OUT.glob("*")):
    print(p)
