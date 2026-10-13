"""Redraw Fig. 2 and Fig. 3 of the manuscript from the archived simulation results (no QPU).

Follows the Oct-2026 co-author review:
  * Fig. 2  -> seed-mean certified-accuracy curves only (no overlapping CI bands, no PGD markers);
  * Fig. 2b -> the empirical PGD check moved to its own figure, next to the online certificate;
  * Fig. 3  -> the analytical-tightening comparison as grouped bars instead of lines;
  * Fig. 5  -> shot scaling redrawn in the shared colours (online = black, anchor audit = orange).

    python scripts/make_revision_figures.py --root /content/drive/MyDrive/QTCERT_RESULTS
    # writes paper/figures/E1_certified_accuracy_means.pdf, E2_pgd_vs_online.pdf, E7_tightening_bars.pdf,
    #        E3_shot_scaling_<task>.pdf

Reads only raw/E1/*.csv and raw/E2_empirical/*.csv, so it works on both the pre- and post-audit
result layouts and never touches the results directory's config lock.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qtcert.certify import certified_curves
from qtcert.plots import LABELS, PALETTE, TASK_LABELS, WIDTH
from qtcert.stats import mean_ci

REPO = Path(__file__).resolve().parents[1]
MODES = ("sim", "model_direct", "online", "audit", "ball_noise", "ball_safe")
FORMULATIONS = [("general_perlogit", "General encoder\n+ per-logit"),
                ("general_pairwise", "General encoder\n+ pairwise"),
                ("pure_perlogit", "Product encoder\n+ per-logit"),
                ("pure_pairwise", "Product encoder\n+ pairwise")]
BAR_COLORS = ("#c9d6e3", "#8fb0cf", "#4f86b8", "#1f5a92")   # one sequential hue, light -> dark


def _read(root: Path, sub: str) -> pd.DataFrame:
    files = sorted((root / "raw" / sub).glob("*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def _tasks(df):
    order = ["fashion_p_c", "fashion_sn_ab", "mnist_358", "mnist_3v8", "digits_358", "digits_3v8"]
    return [t for t in order if t in set(df.task)] + sorted(set(df.task) - set(order))


def fig2_means(E1, eps, out, device, strategy):
    sub = E1[(E1.device == device) & (E1.strategy == strategy)]
    tasks = _tasks(sub)
    fig, axes = plt.subplots(1, len(tasks), figsize=(WIDTH, 2.1), sharey=True, squeeze=False)
    for ax, task in zip(axes[0], tasks):
        st = sub[sub.task == task]
        for mode in MODES:
            M = [pd.DataFrame(certified_curves(g, eps, [mode])).cert_acc.to_numpy()
                 for _, g in st.groupby("seed")]
            M = [m for m in M if len(m)]
            if M:
                # the two propagated balls are both ~0; dash them so neither hides the other
                ls = {"ball_noise": (0, (4, 2)), "ball_safe": (2, (4, 2))}.get(mode, "-")
                ax.plot(eps, np.mean(M, axis=0), color=PALETTE[mode], lw=1.6, ls=ls, label=LABELS[mode])
        ax.set_title(TASK_LABELS.get(task, task), fontsize=8)
        ax.set_xlabel(r"$\ell_2$ radius $\varepsilon$")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Certified accuracy")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.legend(h, l, ncol=len(l), loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7)
    _save(fig, out, "E1_certified_accuracy_means")


def fig2b_attack(E1, E2e, out, device, strategy):
    if not len(E2e):
        print("no raw/E2_empirical results; skipping the PGD figure")
        return
    sub = E1[(E1.device == device) & (E1.strategy == strategy)]
    tasks = _tasks(sub)
    fig, axes = plt.subplots(1, len(tasks), figsize=(WIDTH, 2.0), sharey=True, squeeze=False)
    for ax, task in zip(axes[0], tasks):
        e = E2e[(E2e.task == task) & (E2e.target == device)]
        grid = np.sort(e.eps.unique())
        for mode, key in (("online", "online"), ("sim", "sim")):
            M = [pd.DataFrame(certified_curves(g, grid, [mode])).cert_acc.to_numpy()
                 for _, g in sub[sub.task == task].groupby("seed")]
            st = [mean_ci(np.array(M)[:, j]) for j in range(len(grid))]
            ax.errorbar(grid, [s[0] for s in st], yerr=[[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]],
                        color=PALETTE[key], marker="o", ms=3, lw=1.2, capsize=2, label=f"Certified: {LABELS[key]}")
        st = [mean_ci(g.robust_acc.to_numpy()) for _, g in e.groupby("eps")]
        ax.errorbar(grid, [s[0] for s in st], yerr=[[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]],
                    color=PALETTE["empirical"], marker="^", ms=4, lw=1.2, capsize=2, ls="--",
                    label="Empirical: PGD robust accuracy")
        ax.set_title(TASK_LABELS.get(task, task), fontsize=8)
        ax.set_xlabel(r"$\ell_2$ radius $\varepsilon$")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Accuracy")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7)
    _save(fig, out, "E2_pgd_vs_online")


def fig3_bars(E1, out, device, strategy):
    # Simulator radii do not depend on the device model; use one device/strategy to count each point once.
    sub = E1[(E1.device == device) & (E1.strategy == strategy) & (E1.correct == 1)]
    tasks = _tasks(sub)
    rows = []
    for task in tasks:
        for key, _ in FORMULATIONS:
            per_seed = sub[sub.task == task].groupby("seed")[f"r_sim__{key}"].mean().to_numpy()
            m, lo, hi, _ = mean_ci(per_seed)
            rows.append(dict(task=task, form=key, mean=m, lo=max(lo, 0.0) if np.isfinite(lo) else m,
                             hi=hi if np.isfinite(hi) else m))
    R = pd.DataFrame(rows)
    R.to_csv(out / "E7_tightening_bars.csv", index=False)
    x = np.arange(len(tasks))
    w = 0.8 / len(FORMULATIONS)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    for k, ((key, lab), c) in enumerate(zip(FORMULATIONS, BAR_COLORS)):
        r = R[R.form == key].set_index("task").loc[tasks]
        ax.bar(x + (k - 1.5) * w, r["mean"], w * 0.92, color=c, label=lab.replace("\n", " "),
               yerr=[r["mean"] - r["lo"], r["hi"] - r["mean"]], capsize=2, error_kw=dict(lw=0.8))
    base = R[R.form == "general_perlogit"].set_index("task")["mean"]
    best = R[R.form == "pure_pairwise"].set_index("task")
    for i, t in enumerate(tasks):
        ax.text(x[i] + 1.5 * w, best.loc[t, "hi"] + 0.004, f"{best.loc[t, 'mean'] / base[t]:.2f}$\\times$",
                ha="center", va="bottom", fontsize=7)
    wrap = lambda t: TASK_LABELS.get(t, t).replace(" vs ", "\nvs ")
    ax.set_xticks(x, [wrap(t) for t in tasks], fontsize=8)
    ax.set_ylabel("Simulator cACR")
    ax.set_ylim(0, None)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=4, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    _save(fig, out, "E7_tightening_bars")


def fig5_shots(E3, out, device, strategy):
    """Shot scaling (paper Fig. 5): conditional online and anchor-audit radius vs N, one file per task."""
    if not len(E3):
        print("no raw/E3 results; skipping the shot-scaling figure")
        return
    from qtcert.plots import band
    sub = E3[(E3.device == device) & (E3.strategy == strategy)]
    for task, g in sub.groupby("task"):
        Ns = np.sort(g.shots.unique())
        fig, ax = plt.subplots(figsize=(WIDTH / 2, 2.3))
        for mode in ("online", "audit"):
            col = f"cacr_{mode}"
            if col not in g or g[col].isna().all():
                continue
            P = g.pivot_table(index="seed", columns="shots", values=col, aggfunc="mean").reindex(columns=Ns)
            band(ax, Ns, P.values, PALETTE[mode], LABELS[mode], marker="o")
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ns, [f"{n // 1024}k" if n >= 1024 else str(n) for n in Ns], fontsize=7)
        ax.set_xlabel("Shots per query $N$")
        ax.set_ylabel("cACR")
        ax.set_ylim(bottom=0)
        ax.set_title(TASK_LABELS.get(task, task), fontsize=8)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        _save(fig, out, f"E3_shot_scaling_{task}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="results directory of the simulation suite")
    ap.add_argument("--out", default=str(REPO / "paper" / "figures"))
    ap.add_argument("--device", default="structured_cal")
    ap.add_argument("--strategy", default="boundary")
    ap.add_argument("--eps-max", type=float, default=0.12)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    E1 = _read(root, "E1")
    if not len(E1):
        raise SystemExit(f"no raw/E1 results under {root}")
    eps = np.linspace(0, a.eps_max, 49)
    fig2_means(E1, eps, out, a.device, a.strategy)
    fig2b_attack(E1, _read(root, "E2_empirical"), out, a.device, a.strategy)
    fig3_bars(E1, out, a.device, a.strategy)
    fig5_shots(_read(root, "E3"), out, a.device, a.strategy)


if __name__ == "__main__":
    main()
