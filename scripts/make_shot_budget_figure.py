"""Redraw the analytically sufficient future-shot budget figure (Appendix, no QPU).

    python scripts/make_shot_budget_figure.py
    # writes paper/figures/sufficient_future_shot_budget.{pdf,png}
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qtcert.plots import PALETTE

REPO = Path(__file__).resolve().parents[1]
Q, N_CLEAN, DELTA = 4, 4096, 0.05


def sufficient_future_shots(q=Q, n_clean=N_CLEAN, delta=DELTA):
    """Smallest N_t with s_m(N_clean) + s_m(N_t) <= 2 s_v(N_clean) (vector pad s_v, scalar-margin pad s_m)."""
    s_v = math.sqrt(q) * math.sqrt(2 * math.log(4 * q / delta) / n_clean)
    s_m = math.sqrt(q) * math.sqrt(2 * math.log(4 / delta) / n_clean)
    return math.ceil(2 * q * math.log(4 / delta) / (2 * s_v - s_m) ** 2)


def main():
    n_t = sufficient_future_shots()
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    bars = ax.bar(["Vector bound", "Scalar-margin bound"], [N_CLEAN, n_t], width=0.55,
                  color=["#bdbdbd", PALETTE["online"]])
    for b, v in zip(bars, [N_CLEAN, n_t]):
        ax.text(b.get_x() + b.get_width() / 2, v + 60, f"{v:,}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Future shots per query")
    ax.set_ylim(0, N_CLEAN * 1.15)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    out = REPO / "paper" / "figures"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"sufficient_future_shot_budget.{ext}", dpi=300)
    plt.close(fig)
    print(f"N_t = {n_t} ({100 * (1 - n_t / N_CLEAN):.1f}% fewer); wrote", out / "sufficient_future_shot_budget.pdf")


if __name__ == "__main__":
    main()
