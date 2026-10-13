"""Regenerate the IBM Marrakesh figures of the paper from the archived results (no QPU).

    python scripts/make_ibm_figures.py            # writes paper/figures/IBM_*.pdf/.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qtcert.plots import PALETTE, TASK_LABELS, WIDTH

REPO = Path(__file__).resolve().parents[1]
HW = REPO / "results" / "ibm_marrakesh_20260929"
FV = HW / "final_validation"
OUT = REPO / "paper" / "figures"
TASKS = ("mnist_3v8", "fashion_sn_ab")
INK, MUTED = "#222222", "#888888"


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def _acr(g, r, c):
    return float(np.mean(g[r].to_numpy(float) * g[c].to_numpy(float)))


# One colour rule for every figure in the paper (qtcert.plots.PALETTE):
#   simulator = blue, online device-measured certificate = black (filled: general-K, hollow: product-K),
#   anchor audit = orange, empirical attacks / counterexamples = gray.
SIM, ONLINE, AUDIT, ATTACK = PALETTE["sim"], PALETTE["online"], PALETTE["audit"], PALETTE["empirical"]


def _style(ax):
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def acr_hierarchy():
    C = pd.read_csv(HW / "stage1_certificates.csv")
    online = lambda g: _acr(g, "r_online__pure_pairwise", "correct_online")
    # (label, colour, filled?, value)
    modes = [("Simulator", SIM, True, lambda g: _acr(g, "r_sim__pure_pairwise", "correct")),
             ("Anchor audit", AUDIT, True, lambda g: _acr(g, "r_audit__pure_pairwise", "correct")),
             ("Online product-$K$", ONLINE, False, online),
             ("Online general-$K$", ONLINE, True, lambda g: online(g) / 2)]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharey=False)
    for ax, task in zip(axes, TASKS):
        g = C[C.task == task]
        for k, (lab, col, filled, f) in enumerate(modes):
            per = [f(s) for _, s in g.groupby("seed")]
            ax.scatter([k] * len(per), per, s=18, facecolor=col if filled else "white", edgecolor=col,
                       alpha=0.6, lw=1, zorder=2)
            ax.scatter([k], [f(g)], s=60, marker="D", facecolor=col if filled else "white", edgecolor=col,
                       lw=1.6, zorder=3)
        ax.set_xticks(range(len(modes)), [m[0] for m in modes], rotation=20, ha="right")
        ax.set_title(TASK_LABELS[task])
        ax.set_ylim(bottom=0)
        _style(ax)
    axes[0].set_ylabel("Correctness-inclusive ACR")
    _save(fig, "IBM_final_ACR_hierarchy")


def sandwich():
    Rp = pd.read_csv(FV / "replay_20261006" / "replay_summary.csv")
    # (task, seed, point, general-K lower bound, confirmed attack radius); checked by verify_paper_claims.py
    rows = [("mnist_3v8", 0, 711, 0.0468, 0.990), ("fashion_sn_ab", 2, 555, 0.0616, 0.804)]
    fig, ax = plt.subplots(figsize=(WIDTH / 2 + 0.4, 1.9))
    for y, (task, seed, point, lo, up) in enumerate(rows):
        ax.plot([lo, up], [y, y], color="#bbbbbb", lw=2, solid_capstyle="round", zorder=1)
        ax.scatter([lo], [y], s=60, color=ONLINE, zorder=3, label="General-$K$ lower bound (Sep 29)" if y == 0 else None)
        ax.scatter([2 * lo], [y], s=60, facecolor="white", edgecolor=ONLINE, lw=1.5, zorder=3,
                   label="Product-$K$ lower bound (Sep 29)" if y == 0 else None)
        rp = Rp[(Rp.task == task) & (Rp.seed == seed) & (Rp.point == point)].rdev_lower_general.iloc[0]
        ax.scatter([rp], [y + 0.18], s=40, marker="v", facecolor="white", edgecolor=ONLINE, lw=1.2, zorder=3,
                   label="Oct 6 lower-bound replay (diagnostic)" if y == 0 else None)
        ax.scatter([up], [y], s=70, marker="X", color=ATTACK, zorder=3,
                   label="Confirmed attack, Sep 29 (upper)" if y == 0 else None)
        ax.annotate(f"{up / lo:.1f}$\\times$", ((lo * up) ** 0.5, y - 0.28), ha="center", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_yticks(range(len(rows)), [TASK_LABELS[r[0]] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlabel(r"Expected-device robustness radius $r^\star_{\mathrm{dev}}$ ($\ell_2$, log scale)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=2)
    _save(fig, "IBM_confirmed_empirical_sandwich")


def replay_drift():
    Rp = pd.read_csv(FV / "replay_20261006" / "replay_summary.csv")
    lab = [f"{'MNIST' if t.startswith('mnist') else 'Fashion'} s{s}" for t, s in zip(Rp.task, Rp.seed)]
    y = np.arange(len(Rp))
    fig, ax = plt.subplots(figsize=(WIDTH / 2 + 0.4, 2.3))
    ax.axvspan(-1, 1, color="#f0f0f0", zorder=0)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.scatter(Rp.m_pre_shift / Rp.m_pre_band, y + 0.12, s=36, color=ONLINE, label="Clean margin", zorder=3)
    ax.scatter(Rp.attack_margin_shift / Rp.attack_margin_band, y - 0.12, s=40, marker="X",
               color=ATTACK, label="Attack margin", zorder=3)
    ax.set_yticks(y, lab)
    ax.set_xlim(-1.15, 1.15)
    ax.set_xlabel("Margin shift, Sep 29 $\\to$ Oct 6 (fraction of no-drift band)")
    ax.text(0.98, len(Rp) - 0.45, "no-drift band", ha="right", fontsize=7, color=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    _save(fig, "IBM_replay_drift")


def replay_margin_stability():
    C = pd.read_csv(FV / "final_clean_margin_confirmation.csv").sort_values(["task", "seed"])
    lab = [f"{'M' if t.startswith('mnist') else 'F'}-s{s}" for t, s in zip(C.task, C.seed)]
    x = np.arange(len(C))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.0))
    ax.plot(np.c_[x - 0.12, x + 0.12].T, np.c_[C.pre_margin_lower, C.post_margin_lower].T, color="#bbbbbb", lw=1, zorder=1)
    ax.scatter(x - 0.12, C.pre_margin_lower, s=36, color=ONLINE, zorder=3, label="PRE lower bound")
    ax.scatter(x + 0.12, C.post_margin_lower, s=36, facecolor="white", edgecolor=ONLINE, lw=1.4, zorder=3,
               label="POST lower bound")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, lab)
    ax.set_ylabel("99% lower pairwise margin")
    ax.set_ylim(bottom=-0.1)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    _save(fig, "IBM_replay_margin_stability")


def architecture_attack():
    A = pd.read_csv(REPO / "results" / "followup" / "architecture_attack_radii_raw.csv")
    A = A[A.online_radius > 0]
    order = [(t, q, L) for t in ("fashion_sn_ab", "mnist_3v8") for q in (4, 6, 8) for L in (2, 4)]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.8, 2.4))
    cap = A.max_radius.max()
    for i, (t, q, L) in enumerate(order):
        g = A[(A.task == t) & (A.q == q) & (A.L == L)]
        if not len(g):
            continue
        ax.scatter(i, g.online_radius.median(), s=40, color=ONLINE, zorder=3,
                   label="Median positive online certificate" if i == 0 else None)
        found = g[g.attack_found.astype(bool)]
        if len(found):
            ax.scatter(i, found.attack_radius.median(), s=60, marker="X", color=ATTACK, zorder=3,
                       label="Median attack radius when found" if "fx" not in locals() else None)
            fx = True
        else:
            ax.scatter(i, cap, s=40, marker="^", facecolor="white", edgecolor=ATTACK, lw=1.3, zorder=3,
                       label=f"No positive-certified attack found $\\leq$ {cap:g}" if "nx" not in locals() else None)
            nx = True
    ax.set_yscale("log")
    ax.set_xticks(range(len(order)), [f"{'F' if t.startswith('fashion') else 'M'} {q}x{L}" for t, q, L in order],
                  rotation=40, ha="right", fontsize=7)
    ax.set_ylabel(r"$\ell_2$ radius (PCA space, log)")
    _style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3)
    _save(fig, "E9_certificate_vs_empirical_attack_radius")


if __name__ == "__main__":
    acr_hierarchy()
    sandwich()
    replay_drift()
    replay_margin_stability()
    architecture_attack()
