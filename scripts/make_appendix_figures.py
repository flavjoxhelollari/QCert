"""Redraw the appendix figures in the paper's shared colour code (no QPU).

Certificate modes keep their colours everywhere (qtcert.plots.PALETTE): simulator blue, device-model
pink, online black, anchor audit orange, noise-aware ball green, safe ball vermillion, attacks gray.
Things that are *not* certificate modes (anchor strategies, device models) use a separate,
colour-blind-checked palette plus distinct markers/line styles, so they are never mistaken for a mode.
Heatmaps use a single-hue ramp in the colour of the mode they show.

    python scripts/make_appendix_figures.py --root /content/drive/MyDrive/QTCERT_RESULTS
    # writes paper/figures/E6_alpha_shots_heatmap.pdf, E4_anchors_fashion_structured.pdf,
    #        E5_noise_sweep_fashion.pdf, drift_diagnostics.pdf
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from qtcert.plots import LABELS, PALETTE, WIDTH
from qtcert.stats import mean_ci

REPO = Path(__file__).resolve().parents[1]
# Non-mode categories (validated: lightness, chroma, CVD and contrast checks pass on white).
CONTEXT = {"boundary": ("#7B3294", "o", "-"), "coverage": ("#A6611A", "s", "--"), "random": ("#00879E", "^", ":"),
           "aer": ("#7B3294", "o", None), "structured_cal": ("#A6611A", "s", None)}
DEVICE_LABELS = {"aer": "Aer FakeBrisbane", "structured_cal": "Structured (calibrated)"}
MODES = ("sim", "model_direct", "online", "audit", "ball_noise", "ball_safe")


def _read(root, sub):
    files = sorted((root / "raw" / sub).glob("*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def _save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def _style(ax):
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def _band(ax, x, M, color, label, marker="o", ls="-"):
    st = [mean_ci(M[:, j]) for j in range(M.shape[1])]
    m = np.array([s[0] for s in st]); lo = np.array([s[1] for s in st]); hi = np.array([s[2] for s in st])
    ax.plot(x, m, color=color, marker=marker, ms=3.5, lw=1.4, ls=ls, label=label)
    if M.shape[0] > 1:
        ax.fill_between(x, np.maximum(lo, 0), hi, color=color, alpha=0.15, lw=0)


def _metric(df, mode):
    """Prefer the conditional cACR the paper's appendix reports; fall back to ACR."""
    return f"cacr_{mode}" if f"cacr_{mode}" in df else f"acr_{mode}"


def heatmap(root, out, eps_ref):
    h = _read(root, "E6_heat")
    if not len(h):
        return print("no raw/E6_heat; skipping heatmap")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
    for ax, mode in zip(axes, ("audit", "online")):
        col = PALETTE[mode] if mode != "online" else "#000000"
        cmap = LinearSegmentedColormap.from_list(mode, ["#ffffff", col])
        P = h.pivot_table(index="alpha", columns="shots", values=f"cert_{mode}", aggfunc="mean")
        vmax = max(1e-9, np.nanmax(P.values))
        im = ax.imshow(P.values, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
        ax.set_xticks(range(P.shape[1]), P.columns)
        ax.set_yticks(range(P.shape[0]), [f"{a:.2f}" for a in P.index])
        for i in range(P.shape[0]):
            for j in range(P.shape[1]):
                v = P.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                        color="w" if v > 0.6 * vmax else "#222222")
        ax.set_xlabel("Shots $N$"); ax.set_ylabel(r"$\alpha$")
        ax.set_title(f"Cert@{eps_ref:g}: {LABELS[mode]}", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    _save(fig, out, "E6_alpha_shots_heatmap")


def anchors(root, out, task, device):
    df = _read(root, "E4")
    df = df[(df.task == task) & (df.device == device)] if len(df) else df
    if not len(df):
        return print(f"no raw/E4 for {task}/{device}; skipping anchors")
    ms = np.sort(df.n_anchors_req.unique())
    panels = [("rho_median", r"median coverage $\rho_A$"),
              (_metric(df, "audit"), "cACR anchor audit"),
              (_metric(df, "ball_noise"), "cACR noise-aware ball")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2))
    for strat in ("boundary", "coverage", "random"):
        g = df[df.strategy == strat]
        if not len(g):
            continue
        c, mk, ls = CONTEXT[strat]
        for ax, (val, _) in zip(axes, panels):
            P = g.pivot_table(index="seed", columns="n_anchors_req", values=val, aggfunc="mean").reindex(columns=ms)
            _band(ax, ms, P.values, c, f"{strat} anchors", mk, ls)
    for ax, (_, lab) in zip(axes, panels):
        ax.set_xscale("log", base=2); ax.set_xlabel("Anchors |A|"); ax.set_ylabel(lab, fontsize=8)
        _style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7)
    _save(fig, out, "E4_anchors_fashion_structured")


def noise(root, out, task):
    df = _read(root, "E5")
    df = df[df.task == task] if len(df) else df
    if not len(df):
        return print(f"no raw/E5 for {task}; skipping noise sweep")
    es, ps = np.sort(df.readout.unique()), np.sort(df.p_layer.unique())
    fig, axes = plt.subplots(1, len(es), figsize=(WIDTH, 2.2), sharey=True, squeeze=False)
    for ax, e in zip(axes[0], es):
        g = df[df.readout == e]
        for mode in MODES:
            col = _metric(g, mode)
            if col not in g or g[col].isna().all():
                continue
            ls = {"ball_noise": (0, (4, 2)), "ball_safe": (2, (4, 2))}.get(mode, "-")
            P = g.pivot_table(index="seed", columns="p_layer", values=col, aggfunc="mean").reindex(columns=ps)
            _band(ax, ps, P.values, PALETTE[mode], LABELS[mode], "o", ls)
        ax.set_xscale("symlog", linthresh=1e-3)
        ax.set_title(f"readout error {e:g}", fontsize=8)
        _style(ax)
    axes[0, 0].set_ylabel("cACR")
    fig.supxlabel("Depolarizing rate per layer $p$", fontsize=8, y=0.02)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.03, 1, 0.82))
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7)
    _save(fig, out, "E5_noise_sweep_fashion")


def drift(root, out):
    df = _read(root, "E1_summary")
    if not len(df):
        return print("no raw/E1_summary; skipping drift diagnostics")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
    p = df.pivot_table(index=["task", "seed", "strategy"], columns="device", values="g_hat").dropna()
    if {"aer", "structured_cal"} <= set(p.columns):
        axes[0].scatter(p["structured_cal"], p["aer"], s=12, facecolor="white", edgecolor=PALETTE["audit"], lw=1)
        lim = [0, max(p.max().max(), 1e-3) * 1.1]
        axes[0].plot(lim, lim, color="#888888", ls=":", lw=0.8)
        axes[0].set_xlabel(r"$\hat g$ structured (calibrated) model")
        axes[0].set_ylabel(r"$\hat g$ Aer FakeBrisbane")
    g = df[df.strategy == "coverage"]
    for dev, gg in g.groupby("device"):
        c, mk, _ = CONTEXT.get(dev, ("#444444", "o", None))
        axes[1].scatter(gg.kappa_decl, gg.kappa_fit, s=12, marker=mk, color=c, alpha=0.8, label=DEVICE_LABELS.get(dev, dev))
    lim = [0, max(g.kappa_fit.max(), g.kappa_decl.max()) * 1.1]
    axes[1].plot(lim, lim, color="#888888", ls=":", lw=0.8)
    axes[1].set_xlabel(r"declared $\kappa$ (calibration)")
    axes[1].set_ylabel(r"fitted $\kappa$ (anchors, audit)")
    axes[1].legend(fontsize=7, frameon=False)
    for ax in axes:
        _style(ax)
    fig.tight_layout()
    _save(fig, out, "drift_diagnostics")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="results directory of the simulation suite")
    ap.add_argument("--out", default=str(REPO / "paper" / "figures"))
    ap.add_argument("--task", default="fashion_sn_ab", help="task shown in the anchor and noise figures")
    ap.add_argument("--device", default="structured_cal")
    ap.add_argument("--eps-ref", type=float, default=0.02)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    heatmap(root, out, a.eps_ref)
    anchors(root, out, a.task, a.device)
    noise(root, out, a.task)
    drift(root, out)


if __name__ == "__main__":
    main()
