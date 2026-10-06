"""Publication figure style: serif fonts embedded as TrueType, colorblind-safe palette,
95% CI bands across seeds, PDF + PNG output."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .stats import mean_ci

PALETTE = {"sim": "#0072B2", "audit": "#E69F00", "ball_noise": "#009E73",
           "ball_fit": "#56B4E9", "ball_safe": "#D55E00", "model_direct": "#CC79A7",
           "online": "#000000", "empirical": "#555555"}
LABELS = {"sim": "Simulator-only", "audit": "Anchor audit", "ball_noise": "Noise-aware ball",
          "ball_fit": "Fitted-noise ball (audit)", "ball_safe": "Safe ball",
          "model_direct": "Device-model direct", "online": "Online (device-measured)",
          "empirical": "Empirical (PGD)"}
TASK_LABELS = {"mnist_3v8": "MNIST 3 vs 8", "mnist_358": "MNIST {3,5,8}",
               "fashion_sn_ab": "Fashion Sneaker vs Boot", "fashion_p_c": "Fashion Pullover vs Coat",
               "digits_3v8": "Digits 3 vs 8", "digits_358": "Digits {3,5,8}"}
DEVICE_LABELS = {"structured_cal": "Structured (calibrated)", "aer": "Aer FakeBrisbane"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif",
                                           "TeX Gyre Pagella", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "lines.linewidth": 1.4, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embedded TrueType, no Type 3 fonts
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
WIDTH = 6.8   # inches, two-column journal text width; single panel ~3.3


def band(ax, x, per_seed_matrix, color, label=None, ls="-", marker=None):
    """per_seed_matrix: (n_seeds, len(x)); plots mean with a 95% t-CI band."""
    M = np.asarray(per_seed_matrix, float)
    stats = [mean_ci(M[:, j]) for j in range(M.shape[1])]
    m = np.array([s[0] for s in stats])
    lo = np.array([s[1] for s in stats])
    hi = np.array([s[2] for s in stats])
    if np.nanmin(M) >= 0:                      # non-negative quantities: clip the band at 0
        lo = np.maximum(lo, 0.0)
    ax.plot(x, m, color=color, label=label, ls=ls, marker=marker, ms=3)
    if M.shape[0] > 1:
        ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
    return m


def annotate_p(ax, x0, x1, y, p, text=None):
    from .stats import stars
    ax.plot([x0, x0, x1, x1], [y * 0.98, y, y, y * 0.98], color="k", lw=0.6)
    ax.text((x0 + x1) / 2, y, text or stars(p), ha="center", va="bottom", fontsize=7)


def top_legend(fig, ax, ncol=3, space=0.84):
    """Shared legend above all panels without overlapping titles."""
    h, l = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, space))
    fig.legend(h, l, ncol=ncol, loc="upper center", bbox_to_anchor=(0.5, 1.0))


def save(fig, store, name):
    for ext in ("pdf", "png"):
        fig.savefig(store.path("figures", f"{name}.{ext}"), dpi=300)
    plt.close(fig)
