"""Recover plotted values from the published vector figures and redraw Figs. 2 to 4 (no QPU).

The raw E1/E2 CSVs live only in the Drive results directory. When they are not available
locally, the plotted means and 95% seed intervals can be read back exactly from the vector
paths of the previously published PDFs (matplotlib writes them at full float precision).
This script decodes them, writes the values to paper/figures/data/, and redraws the two
figures with the layout fixes of scripts/make_revision_figures.py (unclipped y label,
wrapped task names, legend that fits).

    python scripts/recover_figure_data.py --src paper-downloads/final/figures
    # writes paper/figures/E2_pgd_vs_online.{pdf,png}, E7_tightening_bars.{pdf,png}
    #        paper/figures/data/E2_pgd_vs_online.csv, E7_tightening_bars.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf

from qtcert.plots import LABELS, PALETTE, TASK_LABELS, WIDTH

REPO = Path(__file__).resolve().parents[1]
TASKS = ["fashion_p_c", "fashion_sn_ab", "mnist_358", "mnist_3v8"]
FORMULATIONS = [("general_perlogit", "General encoder + per-logit"),
                ("general_pairwise", "General encoder + pairwise"),
                ("pure_perlogit", "Product encoder + per-logit"),
                ("pure_pairwise", "Product encoder + pairwise")]
BAR_COLORS = ("#c9d6e3", "#8fb0cf", "#4f86b8", "#1f5a92")
EPS = [0.01, 0.02, 0.04, 0.06, 0.08]
SERIES = {(0.0, 0.0, 0.0): "online", (0.0, 0.45, 0.7): "sim", (0.33, 0.33, 0.33): "empirical"}
MODE_COLORS = {(0.0, 0.45, 0.7): "sim", (0.8, 0.47, 0.65): "model_direct", (0.0, 0.0, 0.0): "online",
               (0.9, 0.62, 0.0): "audit", (0.0, 0.62, 0.45): "ball_noise", (0.84, 0.37, 0.0): "ball_safe"}
MODES = ("sim", "model_direct", "online", "audit", "ball_noise", "ball_safe")
EPS_GRID = np.linspace(0, 0.12, 49)


def _lines(page):
    """Yield (type, colour, x0, y0, x1, y1) for every single straight segment."""
    for d in page.get_drawings():
        its = d["items"]
        if len(its) == 1 and its[0][0] == "l":
            a, b = its[0][1], its[0][2]
            yield d["type"], tuple(round(c, 2) for c in (d.get("color") or ())), a.x, a.y, b.x, b.y


def decode_bars(pdf):
    page = pymupdf.open(pdf)[0]
    grid = sorted({round(y0, 2) for t, c, x0, y0, x1, y1 in _lines(page)
                   if t == "s" and c and c[0] > 0.85 and abs(y0 - y1) < 1e-6})
    zero, step = grid[-1], (grid[-1] - grid[0]) / (len(grid) - 1)       # gridlines every 0.025
    val = lambda y: (zero - y) / step * 0.025
    bars = []
    for d in page.get_drawings():
        f = d.get("fill")
        if d["type"] == "f" and f and len(d["items"]) == 1 and f != (1.0, 1.0, 1.0) \
                and abs(d["rect"].y1 - zero) < 0.05:
            bars.append((d["rect"].x0, d["rect"].x1, val(d["rect"].y0)))
    bars.sort()
    whiskers = [(x0, min(y0, y1), max(y0, y1)) for t, c, x0, y0, x1, y1 in _lines(page)
                if t == "s" and c == (0.0, 0.0, 0.0) and abs(x0 - x1) < 1e-6 and max(y0, y1) < zero - 0.1]
    rows = []
    for i, (x0, x1, m) in enumerate(bars):
        xc = (x0 + x1) / 2
        _, top, bot = min(whiskers, key=lambda w: abs(w[0] - xc))
        t, k = divmod(i, 4)                        # left to right: four formulations per task
        rows.append(dict(task=TASKS[t], form=FORMULATIONS[k][0], mean=m, lo=val(bot), hi=val(top)))
    return pd.DataFrame(rows)


def decode_pgd(pdf):
    page = pymupdf.open(pdf)[0]
    segs = list(_lines(page))
    axes = sorted({round(x0, 2) for t, c, x0, y0, x1, y1 in segs
                   if c == (0.0, 0.0, 0.0) and abs(x0 - x1) < 1e-6 and abs(y0 - y1) > 50})
    grid = sorted({round(y0, 2) for t, c, x0, y0, x1, y1 in segs if c == (0.9, 0.9, 0.9)})
    y0g, y1g = grid[-1], grid[0]                      # gridlines at 0.0 and 1.0
    val = lambda y: (y0g - y) / (y0g - y1g)
    rows = []
    for d in page.get_drawings():
        its = d["items"]
        col = tuple(round(c, 2) for c in (d.get("color") or ()))
        if d["type"] == "s" and len(its) >= 4 and col in SERIES:
            pts = [its[0][1]] + [i[2] for i in its]
            panel = max(i for i, a in enumerate(axes) if a <= pts[0].x + 1e-6)
            for e, p in zip(EPS, pts):
                bar = min((s for s in segs if s[1] == col and abs(s[2] - s[4]) < 1e-6 and abs(s[2] - p.x) < 0.05
                           and abs(s[3] - s[5]) < 40), key=lambda s: abs((s[3] + s[5]) / 2 - p.y))
                rows.append(dict(task=TASKS[panel], series=SERIES[col], eps=e, mean=val(p.y),
                                 lo=val(max(bar[3], bar[5])), hi=val(min(bar[3], bar[5]))))
    return pd.DataFrame(rows)


def decode_means(pdf):
    """Fig. 2: ten-seed mean certified accuracy on a 49-point radius grid, six modes per panel."""
    page = pymupdf.open(pdf)[0]
    segs = list(_lines(page))
    axes = sorted({round(x0, 2) for t, c, x0, y0, x1, y1 in segs
                   if c == (0.0, 0.0, 0.0) and abs(x0 - x1) < 1e-6 and abs(y0 - y1) > 50})
    grid = sorted({round(y0, 2) for t, c, x0, y0, x1, y1 in segs if c == (0.9, 0.9, 0.9)})
    zero, one = grid[-1], grid[0]                     # gridlines every 0.25 from 0.0 to 1.0
    rows = []
    for d in page.get_drawings():
        its = d["items"]
        col = tuple(round(c, 2) for c in (d.get("color") or ()))
        if d["type"] != "s" or col not in MODE_COLORS or its[0][1].x < axes[0]:
            continue
        if col == (0.0, 0.0, 0.0) and len(its) < 10:  # black axis spines, not the online curve
            continue
        pts = [its[0][1]] + [i[2] for i in its]
        if pts[0].y < one - 5:                        # legend handles sit above the axes
            continue
        panel = max(i for i, a in enumerate(axes) if a <= pts[0].x + 1e-6)
        xs, ys = np.array([p.x for p in pts]), np.array([p.y for p in pts])
        # matplotlib drops collinear vertices; interpolate back onto the 49-point radius grid
        e = (xs - xs[0]) / (xs[-1] - xs[0]) * EPS_GRID[-1]
        ca = np.clip(np.interp(EPS_GRID, e, (zero - ys) / (zero - one)), 0.0, 1.0)
        rows += [dict(task=TASKS[panel], mode=MODE_COLORS[col], eps=x, cert_acc=v) for x, v in zip(EPS_GRID, ca)]
    return pd.DataFrame(rows)


def plot_means(M, out):
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.2), sharey=True)
    for ax, task in zip(axes, TASKS):
        for mode in MODES:
            g = M[(M.task == task) & (M["mode"] == mode)].sort_values("eps")
            ls = {"ball_noise": (0, (4, 2)), "ball_safe": (2, (4, 2))}.get(mode, "-")
            ax.plot(g.eps, g.cert_acc, color=PALETTE[mode], lw=1.5, ls=ls, label=LABELS[mode])
        ax.set_title(TASK_LABELS[task], fontsize=8)
        ax.set_xlabel(r"$\ell_2$ radius $\varepsilon$")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    axes[0].set_ylabel("Certified accuracy")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7)
    _save(fig, out, "E1_certified_accuracy_means")


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def plot_pgd(D, out):
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.1), sharey=True)
    style = {"online": dict(marker="o", ms=3, ls="-", label=f"Certified: {LABELS['online']}"),
             "sim": dict(marker="o", ms=3, ls="-", label=f"Certified: {LABELS['sim']}"),
             "empirical": dict(marker="^", ms=4, ls="--", label="Empirical: PGD robust accuracy")}
    for ax, task in zip(axes, TASKS):
        for key in ("online", "sim", "empirical"):
            g = D[(D.task == task) & (D.series == key)].sort_values("eps")
            ax.errorbar(g.eps, g["mean"], yerr=[g["mean"] - g.lo, g.hi - g["mean"]], color=PALETTE[key],
                        lw=1.2, capsize=2, **style[key])
        ax.set_title(TASK_LABELS[task], fontsize=8)
        ax.set_xlabel(r"$\ell_2$ radius $\varepsilon$")
        ax.set_xticks([0.02, 0.04, 0.06, 0.08])
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    axes[0].set_ylabel("Accuracy")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7)
    _save(fig, out, "E2_pgd_vs_online")


def plot_bars(R, out):
    x = np.arange(len(TASKS))
    w = 0.8 / len(FORMULATIONS)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.5))
    for k, ((key, lab), c) in enumerate(zip(FORMULATIONS, BAR_COLORS)):
        r = R[R.form == key].set_index("task").loc[TASKS]
        ax.bar(x + (k - 1.5) * w, r["mean"], w * 0.92, color=c, label=lab, edgecolor="#9aa9b8", lw=0.3,
               yerr=[r["mean"] - r.lo, r.hi - r["mean"]], capsize=2, error_kw=dict(lw=0.8))
    base = R[R.form == "general_perlogit"].set_index("task")["mean"]
    best = R[R.form == "pure_pairwise"].set_index("task")
    for i, t in enumerate(TASKS):
        ax.text(x[i] + 1.5 * w, best.loc[t, "hi"] + 0.004, f"{best.loc[t, 'mean'] / base[t]:.2f}$\\times$",
                ha="center", va="bottom", fontsize=7)
    short = {"fashion_p_c": "Fashion P/C", "fashion_sn_ab": "Fashion Sn/AB", "mnist_358": "MNIST {3,5,8}", "mnist_3v8": "MNIST 3v8"}
    ax.set_xticks(x, [short[t] for t in TASKS], fontsize=8)
    ax.set_ylabel("Simulator cACR")
    ax.set_ylim(0, R.hi.max() * 1.15)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.legend(ncol=2, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _save(fig, out, "E7_tightening_bars")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(REPO / "paper-downloads" / "final" / "figures"))
    ap.add_argument("--out", default=str(REPO / "paper" / "figures"))
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    R = decode_bars(src / "E7_tightening_bars.pdf")
    D = decode_pgd(src / "E2_pgd_vs_online.pdf")
    R.to_csv(out / "data" / "E7_tightening_bars.csv", index=False, float_format="%.5f")
    D.to_csv(out / "data" / "E2_pgd_vs_online.csv", index=False, float_format="%.5f")
    M = decode_means(src / "E1_certified_accuracy_means.pdf")
    M.to_csv(out / "data" / "E1_certified_accuracy_means.csv", index=False, float_format="%.5f")
    print(R.round(4).to_string(index=False))
    plot_means(M, out)
    plot_bars(R, out)
    plot_pgd(D, out)


if __name__ == "__main__":
    main()
