"""Datasets, balanced splits and PCA features (cached on Drive per task)."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

TASKS = {
    "mnist_3v8":     ("mnist",   (3, 8)),
    "mnist_358":     ("mnist",   (3, 5, 8)),
    "fashion_sn_ab": ("fashion", (7, 9)),   # Sneaker vs Ankle boot
    "fashion_p_c":   ("fashion", (2, 4)),   # Pullover vs Coat
    "digits_3v8":    ("digits",  (3, 8)),   # smoke test only (sklearn, no download)
    "digits_358":    ("digits",  (3, 5, 8)),
}


def _raw(source: str, cache_dir: str):
    if source == "digits":
        from sklearn.datasets import load_digits
        d = load_digits()
        x, y = d.data.astype(np.float32) / 16.0, d.target
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(y))
        cut = int(0.7 * len(y))
        tr, te = perm[:cut], perm[cut:]
        return x[tr], y[tr], x[te], y[te]
    import torchvision
    cls = torchvision.datasets.MNIST if source == "mnist" else torchvision.datasets.FashionMNIST
    tr = cls(cache_dir, train=True, download=True)
    te = cls(cache_dir, train=False, download=True)
    f = lambda ds: (ds.data.numpy().reshape(len(ds.data), -1).astype(np.float32) / 255.0,
                    ds.targets.numpy())
    xtr, ytr = f(tr)
    xte, yte = f(te)
    return xtr, ytr, xte, yte


def _balanced(x, y, classes, per_class, rng):
    idx = []
    for c in classes:
        ci = np.flatnonzero(y == c)
        idx.append(rng.choice(ci, size=min(per_class, len(ci)), replace=False))
    idx = rng.permutation(np.concatenate(idx))
    return x[idx], np.searchsorted(classes, y[idx])


def load_task(task: str, cfg, store) -> dict:
    """PCA features in raw PCA coordinates of [0,1] images; eps is l2 in this space.

    The split is fixed (seed 0) for all model seeds; seeds vary initialization
    and batch order only.  Cached as an .npz on Drive.
    """
    cache = store.path("cache", f"data_{task}_d{cfg.pca_dim}.npz")
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    source, classes = TASKS[task]
    classes = np.array(classes)
    xtr, ytr, xte, yte = _raw(source, cfg.data_cache)
    rng = np.random.default_rng(0)
    m_tr, m_te = np.isin(ytr, classes), np.isin(yte, classes)
    xtr, ytr = _balanced(xtr[m_tr], ytr[m_tr], classes, cfg.train_per_class_cap, rng)
    xte, yte = _balanced(xte[m_te], yte[m_te], classes, 10 ** 9, rng)
    n_val = min(cfg.n_val, len(ytr) // 5)
    xva, yva, xtr, ytr = xtr[:n_val], ytr[:n_val], xtr[n_val:], ytr[n_val:]
    pca = PCA(n_components=cfg.pca_dim, random_state=0).fit(xtr)
    out = dict(Xtr=pca.transform(xtr).astype(np.float32), ytr=ytr,
               Xva=pca.transform(xva).astype(np.float32), yva=yva,
               Xte=pca.transform(xte).astype(np.float32), yte=yte,
               classes=classes, explained_var=pca.explained_variance_ratio_)
    cert_idx = rng.choice(len(yte), size=min(cfg.n_cert, len(yte)), replace=False)
    out["cert_idx"] = np.sort(cert_idx)
    np.savez(cache, **out)
    return out
