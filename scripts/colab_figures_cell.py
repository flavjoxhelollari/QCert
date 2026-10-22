# ==== QCert: regenerate Fig. 2, Fig. 3 and Fig. 4 from the raw Drive results (no QPU) ====
# Paste this whole cell into Colab and run it. It mounts Drive, reads
#   MyDrive/QTCERT_RESULTS/raw/E1/*.csv            (Fig. 2, Fig. 3 certified curves, Fig. 4)
#   MyDrive/QTCERT_RESULTS/raw/E2_empirical/*.csv  (Fig. 3 PGD curves)
# and writes PDF + PNG files to MyDrive/QTCERT_RESULTS/figures_final/, then downloads a zip.
# Upload the PDFs to Overleaf's figures/ folder; the file names match the manuscript.
import os, glob, math, shutil
import numpy as np, pandas as pd, scipy.stats as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from google.colab import drive, files
    drive.mount("/content/drive")
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

ROOT = os.environ.get("QTCERT_ROOT", "/content/drive/MyDrive/QTCERT_RESULTS")
OUT = os.path.join(ROOT, "figures_final")
DEVICE, STRATEGY, EPS_MAX = "structured_cal", "boundary", 0.12
os.makedirs(OUT, exist_ok=True)

# ---- shared style (same as qtcert/plots.py) ----
PALETTE = {"sim": "#0072B2", "audit": "#E69F00", "ball_noise": "#009E73", "ball_safe": "#D55E00",
           "model_direct": "#CC79A7", "online": "#000000", "empirical": "#555555"}
LABELS = {"sim": "Simulator-only", "audit": "Anchor audit", "ball_noise": "Noise-aware ball",
          "ball_safe": "Safe ball", "model_direct": "Device-model direct",
          "online": "Online (device-measured)"}
TASK_LABELS = {"fashion_p_c": "Fashion Pullover vs Coat", "fashion_sn_ab": "Fashion Sneaker vs Boot",
               "mnist_358": "MNIST {3,5,8}", "mnist_3v8": "MNIST 3 vs 8"}
TASK_ORDER = ["fashion_p_c", "fashion_sn_ab", "mnist_358", "mnist_3v8"]
MODES = ("sim", "model_direct", "online", "audit", "ball_noise", "ball_safe")
CORRECT_COL = {"model_direct": "correct_dev_model", "online": "correct_online"}
FORMULATIONS = [("general_perlogit", "General encoder + per-logit"),
                ("general_pairwise", "General encoder + pairwise"),
                ("pure_perlogit", "Product encoder + per-logit"),
                ("pure_pairwise", "Product encoder + pairwise")]
BAR_COLORS = ("#c9d6e3", "#8fb0cf", "#4f86b8", "#1f5a92")
WIDTH = 6.8
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Libertinus Serif", "TeX Gyre Pagella", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def read(sub):
    fs = sorted(glob.glob(os.path.join(ROOT, "raw", sub, "*.csv")))
    print(f"raw/{sub}: {len(fs)} files")
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def mean_ci(x, level=0.95):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 2:
        m = x.mean() if n else np.nan
        return m, m, m
    h = st.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return x.mean(), x.mean() - h, x.mean() + h


def cert_acc(df, mode, grid):
    """Correctness-inclusive certified accuracy CA(eps) of one seed (pure_pairwise radii)."""
    col = f"r_{mode}__pure_pairwise"
    if col not in df:
        return None
    corr = df[CORRECT_COL.get(mode, "correct")].to_numpy() == 1
    r = df[col].to_numpy()
    return np.array([np.mean(corr & (r > e)) for e in grid])


def tasks(df):
    return [t for t in TASK_ORDER if t in set(df.task)] + sorted(set(df.task) - set(TASK_ORDER))


def wrap(name):
    return name.replace(" vs ", "\nvs ") if len(name) > 14 else name


def style(ax):
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".pdf"))


E1 = read("E1")
assert len(E1), f"no raw/E1 CSVs under {ROOT}"
E2e = read("E2_empirical")
sub = E1[(E1.device == DEVICE) & (E1.strategy == STRATEGY)]
T = tasks(sub)

# ---- Fig. 2: certified accuracy vs radius, ten-seed means ----
eps = np.linspace(0, EPS_MAX, 49)
fig, axes = plt.subplots(1, len(T), figsize=(WIDTH, 2.2), sharey=True, squeeze=False)
for ax, t in zip(axes[0], T):
    for mode in MODES:
        M = [c for _, g in sub[sub.task == t].groupby("seed") if (c := cert_acc(g, mode, eps)) is not None]
        if M:
            ls = {"ball_noise": (0, (4, 2)), "ball_safe": (2, (4, 2))}.get(mode, "-")
            ax.plot(eps, np.mean(M, axis=0), color=PALETTE[mode], lw=1.5, ls=ls, label=LABELS[mode])
    ax.set_title(TASK_LABELS.get(t, t)); ax.set_xlabel(r"$\ell_2$ radius $\varepsilon$")
    ax.set_ylim(-0.02, 1.02); style(ax)
axes[0, 0].set_ylabel("Certified accuracy")
h, l = axes[0, 0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0, 1, 0.84))
fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
save(fig, "E1_certified_accuracy_means")

# ---- Fig. 3: certified (online, simulator) vs empirical PGD robust accuracy ----
if len(E2e):
    fig, axes = plt.subplots(1, len(T), figsize=(WIDTH, 2.2), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], T):
        e = E2e[(E2e.task == t) & (E2e.target == DEVICE)]
        grid = np.sort(e.eps.unique())
        for mode in ("online", "sim"):
            M = np.array([cert_acc(g, mode, grid) for _, g in sub[sub.task == t].groupby("seed")])
            s = [mean_ci(M[:, j]) for j in range(len(grid))]
            m = np.array([v[0] for v in s])
            ax.errorbar(grid, m, yerr=[m - [v[1] for v in s], [v[2] for v in s] - m], color=PALETTE[mode],
                        marker="o", ms=3, lw=1.2, capsize=2, label=f"Certified: {LABELS[mode]}")
        s = [mean_ci(g.robust_acc.to_numpy()) for _, g in e.groupby("eps")]
        m = np.array([v[0] for v in s])
        ax.errorbar(grid, m, yerr=[m - [v[1] for v in s], [v[2] for v in s] - m], color=PALETTE["empirical"],
                    marker="^", ms=4, lw=1.2, capsize=2, ls="--", label="Empirical: PGD robust accuracy")
        ax.set_title(TASK_LABELS.get(t, t)); ax.set_xlabel(r"$\ell_2$ radius $\varepsilon$")
        ax.set_ylim(-0.02, 1.02); style(ax)
    axes[0, 0].set_ylabel("Accuracy")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "E2_pgd_vs_online")
else:
    print("no raw/E2_empirical: Fig. 3 skipped")

# ---- Fig. 4: analytical tightening, grouped bars of conditional simulator radius ----
cor = sub[sub.correct == 1]
rows = []
for t in T:
    for key, _ in FORMULATIONS:
        m, lo, hi = mean_ci(cor[cor.task == t].groupby("seed")[f"r_sim__{key}"].mean().to_numpy())
        rows.append(dict(task=t, form=key, mean=m, lo=max(lo, 0.0), hi=hi))
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "E7_tightening_bars.csv"), index=False)
x, w = np.arange(len(T)), 0.8 / len(FORMULATIONS)
fig, ax = plt.subplots(figsize=(WIDTH, 2.5))
for k, ((key, lab), c) in enumerate(zip(FORMULATIONS, BAR_COLORS)):
    r = R[R.form == key].set_index("task").loc[T]
    ax.bar(x + (k - 1.5) * w, r["mean"], w * 0.92, color=c, label=lab, edgecolor="#9aa9b8", lw=0.3,
           yerr=[r["mean"] - r.lo, r.hi - r["mean"]], capsize=2, error_kw=dict(lw=0.8))
base = R[R.form == "general_perlogit"].set_index("task")["mean"]
best = R[R.form == "pure_pairwise"].set_index("task")
for i, t in enumerate(T):
    ax.text(x[i] + 1.5 * w, best.loc[t, "hi"] + 0.004, f"{best.loc[t, 'mean'] / base[t]:.2f}$\\times$",
            ha="center", va="bottom", fontsize=7)
SHORT = {"fashion_p_c": "Fashion P/C", "fashion_sn_ab": "Fashion Sn/AB", "mnist_358": "MNIST {3,5,8}", "mnist_3v8": "MNIST 3v8"}
ax.set_xticks(x, [SHORT.get(t, t) for t in T], fontsize=8)
ax.set_ylabel("Simulator cACR"); ax.set_ylim(0, R.hi.max() * 1.15); style(ax)
ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "E7_tightening_bars")
print(R.round(4).to_string(index=False))

# ---- bundle ----
zip_path = shutil.make_archive(os.path.join("/content" if IN_COLAB else ROOT, "qcert_figures_final"), "zip", OUT)
print("zip:", zip_path)
if IN_COLAB:
    files.download(zip_path)
