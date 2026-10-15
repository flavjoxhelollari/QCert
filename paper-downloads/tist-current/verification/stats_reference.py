"""Statistics.  The experimental unit is the model seed: every test below is run on
per-seed summaries (never on pooled test points, which are not independent)."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from scipy import stats as st


def mean_ci(x, level=0.95):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan, n
    h = st.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return m, m - h, m + h, n


def bootstrap_ci(x, stat=np.mean, n_boot=10000, level=0.95, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = [stat(rng.choice(x, len(x), replace=True)) for _ in range(n_boot)]
    return tuple(np.quantile(bs, [(1 - level) / 2, (1 + level) / 2]))


def signflip_p(d, n_mc=200000, seed=0):
    """Two-sided paired sign-flip permutation test on differences d (exact for n <= 20)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return np.nan
    obs = abs(d.mean())
    if n <= 20:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], size=(n_mc, n))
    null = np.abs((signs * d).mean(1))
    return float(np.mean(null >= obs - 1e-15))


def paired(a, b, label_a="A", label_b="B"):
    """Paired comparison of per-seed values a and b (same seeds, same order)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = a - b
    m, lo, hi, n = mean_ci(d)
    try:
        w = st.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue
    except ValueError:
        w = np.nan
    sd = d.std(ddof=1) if n > 1 else np.nan
    ratio = a.mean() / b.mean() if b.mean() != 0 else np.nan
    rlo, rhi = bootstrap_ci(np.arange(n), stat=lambda i: a[i.astype(int)].mean() / max(b[i.astype(int)].mean(), 1e-300)) \
        if n > 1 else (np.nan, np.nan)
    return dict(A=label_a, B=label_b, n=n, mean_A=a.mean() if n else np.nan,
                mean_B=b.mean() if n else np.nan, diff=m, diff_lo=lo, diff_hi=hi,
                ratio=ratio, ratio_lo=rlo, ratio_hi=rhi,
                cohen_dz=m / sd if sd and sd > 0 else np.nan,
                p_signflip=signflip_p(d), p_wilcoxon=w,
                sign_consistency=float(np.mean(np.sign(d) == np.sign(m))) if n else np.nan)


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(idx):
        run = max(run, min(1.0, (m - rank) * p[ok][i]))
        adj[i] = run
    out[ok] = adj
    return out


def add_holm(df, col="p_signflip", group=None):
    df = df.copy()
    if group is None:
        df[col + "_holm"] = holm(df[col].to_numpy())
    else:
        df[col + "_holm"] = np.nan
        for _, g in df.groupby(group):
            df.loc[g.index, col + "_holm"] = holm(g[col].to_numpy())
    return df


def clopper_pearson(k, n, level=0.95):
    if n == 0:
        return np.nan, np.nan
    a = 1 - level
    lo = 0.0 if k == 0 else st.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else st.beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def stars(p):
    if not np.isfinite(p):
        return "n/a"
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."


def seed_table(df, group_cols, value_cols):
    """Mean and 95% t-CI across seeds for each group."""
    rows = []
    for key, g in df.groupby(list(group_cols)):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(group_cols, key))
        for v in value_cols:
            m, lo, hi, n = mean_ci(g[v])
            r.update({f"{v}_mean": m, f"{v}_lo": lo, f"{v}_hi": hi})
        r["n_seeds"] = g["seed"].nunique() if "seed" in g else len(g)
        rows.append(r)
    return pd.DataFrame(rows)


def to_latex(df: pd.DataFrame, path, caption="", label="", float_fmt="{:.4g}"):
    body = df.to_latex(index=False, escape=True,
                       float_format=lambda v: float_fmt.format(v) if np.isfinite(v) else "--")
    tex = ("\\begin{table}[t]\n\\centering\n\\small\n"
           f"\\caption{{{caption}}}\n\\label{{{label}}}\n{body}\\end{{table}}\n")
    with open(path, "w") as f:
        f.write(tex)
