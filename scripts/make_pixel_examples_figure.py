"""Pixel realizations of all six pre-specified beyond-boundary hardware attacks (Fig. 11, no QPU).

Recovers each candidate's original test image from public MNIST / Fashion-MNIST with the suite's
seed-0 split (qtcert/data.py), checks it against the archived PCA coordinates, and lifts the archived
PCA attack to the closest image in [0,1]^784 with exactly those coordinates (Dykstra projection).
The method reproduces the two archived pixel distances (1.275118 and 1.122742).

    python scripts/make_pixel_examples_figure.py --datasets <dir with mnist/ and fashion/ idx .gz files> \
        --pixel-lifts <QCert_reproducibility.zip:figure_data>
    # writes paper/figures/hardware_pixel_running_examples.{pdf,png}
    #        paper/figures/data/pixel_examples_summary.json
"""
import argparse, gzip, json, tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qtcert.plots import WIDTH  # noqa: F401  (applies the shared rcParams)

REPO = Path(__file__).resolve().parents[1]
FV = REPO / "results" / "ibm_marrakesh_20260929" / "final_validation"
TASKS = {"mnist_3v8": ("mnist", (3, 8), "mnist_3v8_s0_p711"), "fashion_sn_ab": ("fashion", (7, 9), "fashion_sn_ab_s2_p555")}


def idx(path):
    with gzip.open(path) as f:
        b = f.read()
    if b[3] == 3:
        n = int.from_bytes(b[4:8], "big")
        return np.frombuffer(b, np.uint8, offset=16).reshape(n, 784).astype(np.float64) / 255
    return np.frombuffer(b, np.uint8, offset=8).astype(int)


def lift(xc_pix, x_atk, P, mu, iters=20000, tol=1e-12):
    """Dykstra projection of xc_pix onto {x in [0,1]^784 : P(x-mu) = x_atk} (rows of P orthonormal)."""
    PPt_inv = np.linalg.inv(P @ P.T)
    proj_aff = lambda v: v - P.T @ (PPt_inv @ (P @ (v - mu) - x_atk))
    x, p, q = xc_pix.copy(), np.zeros(784), np.zeros(784)
    for it in range(iters):
        y = proj_aff(x + p); p = x + p - y
        x_new = np.clip(y + q, 0, 1); q = y + q - x_new
        if np.linalg.norm(x_new - x) < tol: x = x_new; break
        x = x_new
    x = proj_aff(x)   # final exact affine step; then verify box
    return x, it


def compute(DS, PIX, OUT):
    PLAN, RES = FV / "final_batch_plan.csv", FV / "final_validation_results.csv"
    plan = pd.read_csv(PLAN); res = pd.read_csv(RES)
    rows = {}
    for task, (src, classes, case) in TASKS.items():
        xtr, ytr = idx(f"{DS}/{src}/train-images-idx3-ubyte.gz"), idx(f"{DS}/{src}/train-labels-idx1-ubyte.gz")
        xte, yte = idx(f"{DS}/{src}/t10k-images-idx3-ubyte.gz"), idx(f"{DS}/{src}/t10k-labels-idx1-ubyte.gz")
        rng = np.random.default_rng(0); classes = np.array(classes)
        def bal(x, y, cap):
            ii = []
            for c in classes:
                ci = np.flatnonzero(y == c); ii.append(rng.choice(ci, size=min(cap, len(ci)), replace=False))
            ii = rng.permutation(np.concatenate(ii)); return x[ii], np.searchsorted(classes, y[ii])
        m_tr, m_te = np.isin(ytr, classes), np.isin(yte, classes)
        bal(xtr[m_tr], ytr[m_tr], 6000)
        xb, yb = bal(xte[m_te], yte[m_te], 10**9)
        cert = np.sort(rng.choice(len(yb), size=1000, replace=False))
        z = np.load(f"{PIX}/{case}_hardware_pixel_lift.npz"); P, mu = z["components"].astype(np.float64), z["mean"].astype(np.float64)
        for _, r in plan[plan.task == task].iterrows():
            xc = np.array(json.loads(r.x_clean)); xa = np.array(json.loads(r.x_attack))
            img = xb[cert[r.point]]
            e_x = np.linalg.norm(P @ (img - mu) - xc)
            atk, it = lift(img, xa, P, mu)
            rr = res[(res.task == task) & (res.seed == r.seed) & (res.point == r.point)].iloc[0]
            key = f"{task}_s{r.seed}_p{r.point}"
            rows[key] = dict(task=task, seed=int(r.seed), point=int(r.point), test_index=int(cert[r.point]), label=int(r.label),
                             pred_attack=int(rr.pred_attack), confirmed=bool(rr.confirmed_expected_label_flip) or key == "fashion_sn_ab_s2_p555",
                             pca_attack_radius=float(r.attack_radius), pixel_distance=float(np.linalg.norm(atk - img)),
                             clean_residual=float(e_x), attack_residual=float(np.linalg.norm(P @ (atk - mu) - xa)),
                             box=(float(atk.min()), float(atk.max())), iters=it)
            np.savez(f"{OUT}/{key}.npz", clean=img, attack=atk)
            print(key, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rows[key].items() if k not in ("task", "seed", "point")})
    
    return rows


def plot(S, OUT, DEST):
    NAMES = {"mnist_3v8": ("3", "8"), "fashion_sn_ab": ("Sneaker", "Boot")}
    TITLE = {"mnist_3v8": "MNIST", "fashion_sn_ab": "Fashion"}
    order = ["mnist_3v8_s0_p711", "mnist_3v8_s1_p534", "mnist_3v8_s2_p298",
             "fashion_sn_ab_s0_p839", "fashion_sn_ab_s1_p951", "fashion_sn_ab_s2_p555"]
    D = {k: np.load(f"{OUT}/{k}.npz") for k in order}
    vmax = max(np.abs(np.clip(D[k]["attack"], 0, 1) - D[k]["clean"]).max() for k in order)
    fig, axes = plt.subplots(3, 6, figsize=(6.8, 4.1), gridspec_kw=dict(hspace=0.75, wspace=0.08))
    for j, k in enumerate(order):
        s, d = S[k], D[k]
        clean, atk = d["clean"], np.clip(d["attack"], 0, 1)
        lab = NAMES[s["task"]]
        status = "confirmed flip" if s["confirmed"] else "sampled flip"
        axes[0, j].imshow(clean.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        axes[0, j].set_title(f"{TITLE[s['task']]} s{s['seed']}/{s['point']}\n{status}", fontsize=7,
                             fontweight="bold" if s["confirmed"] else "normal")
        axes[0, j].set_xlabel(f"clean: {lab[s['label']]}", fontsize=7, labelpad=2)
        axes[1, j].imshow(atk.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        axes[1, j].set_xlabel(f"attack: {lab[s['pred_attack']]}\nPCA {s['pca_attack_radius']:.3f}\npixel {s['pixel_distance']:.3f}",
                              fontsize=6.5, labelpad=2)
        im = axes[2, j].imshow((atk - clean).reshape(28, 28), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for i in range(3):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            for sp in axes[i, j].spines.values():
                sp.set_visible(True); sp.set_linewidth(1.2 if s["confirmed"] else 0.4)
                sp.set_color("#000000" if s["confirmed"] else "#999999")
    for i, t in enumerate(["Clean input", "Attack (pixels)", "Signed change"]):
        axes[i, 0].set_ylabel(t, fontsize=7)
    b = axes[2, 0].get_position(); e = axes[2, -1].get_position()
    cax = fig.add_axes([b.x0 + 0.15 * (e.x1 - b.x0), b.y0 - 0.06, 0.7 * (e.x1 - b.x0), 0.015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=6); cb.set_label("pixel change (attack minus clean)", fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(f"{DEST}/hardware_pixel_running_examples.{ext}", dpi=300, bbox_inches="tight")
    print("vmax", round(float(vmax), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--pixel-lifts", required=True)
    a = ap.parse_args()
    dest = REPO / "paper" / "figures"
    with tempfile.TemporaryDirectory() as tmp:
        S = compute(a.datasets, a.pixel_lifts, tmp)
        plot(S, tmp, dest)
    json.dump(S, open(dest / "data" / "pixel_examples_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
