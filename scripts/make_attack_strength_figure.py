"""Redraw the complementary-attack figure (Appendix, no QPU) from the archived per-point table.

    python scripts/make_attack_strength_figure.py --data figure_data/attack_figure_data.csv
    # writes paper/figures/attack_strength_readable_summary.{pdf,png}

The table (QCert_reproducibility.zip: figure_data/attack_figure_data.csv) holds, per task, seed,
target, budget level and input, the PGD and ensemble counterexample radii (inf = none found).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qtcert.plots import TASK_LABELS, WIDTH

REPO = Path(__file__).resolve().parents[1]
TASK_COLORS = {"mnist_3v8": "#7B3294", "fashion_sn_ab": "#00879E"}     # non-mode categories
TARGETS = {"simulator": ("Ideal simulator", "-"), "marrakesh_proxy": ("Affine proxy", "--")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(REPO / "paper" / "figures"))
    a = ap.parse_args()
    d = pd.read_csv(a.data)
    d = d[d.clean_correct.astype(str) == "True"]
    final = d[d.level == d.level.max()]
    paired = final[np.isfinite(final.U_PGD) & np.isfinite(final.U_ensemble) & (final.U_PGD > 0)]
    shorten = 100 * (1 - paired.U_ensemble / paired.U_PGD)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.3), gridspec_kw=dict(width_ratios=[1.6, 1]))
    grid = np.linspace(0, 25, 251)
    for task, col in TASK_COLORS.items():
        for target, (tlab, ls) in TARGETS.items():
            s = shorten[(paired.task == task) & (paired.target == target)].to_numpy()
            ax1.plot(grid, [(s >= g).mean() for g in grid], color=col, ls=ls, lw=1.3,
                     label=f"{TASK_LABELS[task]}, {tlab.lower()}")
    med = float(np.median(shorten))
    ax1.axvline(med, color="#888888", ls=":", lw=0.8)
    ax1.text(med + 0.4, 0.93, f"median {med:.2f}%", fontsize=7, color="#555555", va="top")
    ax1.set_xlabel("Shortening relative to PGD (%)")
    ax1.set_ylabel("Fraction of paired successes")
    ax1.set_xlim(0, 25); ax1.set_ylim(0, 1.0)
    ax1.legend(fontsize=6.5, loc="center right")
    ax1.set_title("(a) Distance gain over PGD", fontsize=8)

    lv = d.groupby("level").agg(budget=("cumulative_gradient_calls", "first"),
                                found=("U_ensemble", lambda u: int(np.isfinite(u).sum())))
    x = np.arange(len(lv))
    bars = ax2.bar(x, lv.found, width=0.55, color="#555555")
    for b, v in zip(bars, lv.found):
        ax2.text(b.get_x() + b.get_width() / 2, v + 60, f"{v:,}", ha="center", va="bottom", fontsize=7)
    ax2.set_xticks(x, [f"{b:,}" for b in lv.budget])
    ax2.set_xlabel("Gradient evaluations per point")
    ax2.set_ylabel("Counterexamples found")
    ax2.set_ylim(0, lv.found.max() * 1.18)
    ax2.set_title("(b) Budget convergence", fontsize=8)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.0)
    out = Path(a.out)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"attack_strength_readable_summary.{ext}", dpi=300)
    plt.close(fig)
    print(f"paired={len(paired)} median={shorten.median():.2f}% >5%={(shorten > 5).sum()} >10%={(shorten > 10).sum()}",
          "found per level:", list(lv.found))


if __name__ == "__main__":
    main()
