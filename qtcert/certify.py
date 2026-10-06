"""Transfer-aware margin certificates.

Notation (all feature-space quantities are l2 norms on the q-vector of <Z>):
  K_in   = L_M * eta * L_enc * L_phi   sensitivity of z_sim to the input (eta = 1, sound)
  s_test = sqrt(q) sqrt(2 ln(4q/beta) / N)            test-time Hoeffding pad (prob. beta/2)
  s_cal  = sqrt(q) sqrt(2 ln(4q|A|/beta) / N_cal)     calibration pad (prob. beta/2)
  T0     = g_hat + s_cal,  g_hat = max_a ||z_dev_hat(a) - z_sim(a)||
  rho(x) = min_a ||x - a||                            anchor coverage
  Ldf    = feature-space drift sensitivity. In general Ldf <= K_sim + K_dev.
             0                  anchor audit (NOT a ball certificate)
             K_sim + K_dev      conservative transfer when both Lipschitz constants are justified
             kappa K_sim        structured device z_dev = A z_sim + c,
                                kappa = ||A-I||_2 (formal for that declared model)
Online (device-measured) certificate: the measured estimate z_dev_hat(x) replaces anchors.
The theorem uses an explicit deployed-map sensitivity K_dev and optional time-drift charge tau:
  eps*_online = min_j (m_dev_j / c_j - s_x - s_test - tau) / K_dev.
The clean-query pad is charged once; for Q future test queries, the test-shot failure budget is
divided by Q. Product- and state-independent general encoder constants are both reported.
For competitor j of the simulator label y, the margin m_j = F_y - F_j can move by at most
c_j * ||Delta z|| with c_j = ||w_y - w_j|| (pairwise) or 2 max_k ||w_k|| (per-logit, paper).
Certified radius:
  eps* = min_j (m_j / c_j - s_test - T0 - Ldf rho) / (K_in + Ldf),  abstain if <= 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

SAFETY = 1.0 + 1e-9          # relative inflation of every computed norm (float rounding)
CORRECT_COL = {"model_direct": "correct_dev_model", "online": "correct_online"}
LABEL_COL = {"model_direct": "y_dev_model", "online": "y_online"}


@dataclass
class Constants:
    q: int
    alpha: float
    L_phi: float
    L_M: float
    L_enc_pure: float
    L_enc_general: float
    L_g: float
    W: np.ndarray
    b: np.ndarray

    def K_in(self, enc: str = "pure") -> float:
        l_enc = self.L_enc_pure if enc == "pure" else self.L_enc_general
        return self.L_M * 1.0 * l_enc * self.L_phi


def constants(model) -> Constants:
    """Spectral norms from a float64 SVD (exact up to rounding, never power iteration)."""
    w_phi = model.front.weight.detach().double()
    l_phi = float(torch.linalg.svdvals(w_phi)[0]) * SAFETY
    q, alpha = model.q, abs(model.alpha)
    W = model.head.weight.detach().double().numpy()
    b = model.head.bias.detach().double().numpy()
    l_g = float(np.max(np.linalg.norm(W, axis=1))) * SAFETY
    return Constants(q=q, alpha=alpha, L_phi=l_phi, L_M=2.0 * math.sqrt(q),
                     L_enc_pure=alpha / 2.0, L_enc_general=alpha * math.sqrt(q) / 2.0,
                     L_g=l_g, W=W, b=b)


def hoeffding_pad(q: int, shots: int, beta: float, n_estimates: int = 1) -> float:
    """l2 pad on a q-vector of <Z> estimates, simultaneous over n_estimates vectors,
    failure probability beta/2 (the other beta/2 is reserved for the other phase)."""
    return math.sqrt(q) * math.sqrt(2.0 * math.log(4.0 * q * n_estimates / beta) / shots)

def query_test_pad(q: int, shots: int, beta: float, n_queries: int = 1) -> float:
    """Test-query pad when one certificate must cover ``n_queries`` future fresh-shot queries.

    The total failure budget ``beta`` is split in half: beta/2 for the clean query (or
    calibration phase) and beta/2 across the future test queries.  A union bound therefore
    gives beta/(2Q) per future test query.  Q=1 reproduces :func:`hoeffding_pad`.
    """
    qn = max(int(n_queries), 1)
    return math.sqrt(q) * math.sqrt(2.0 * math.log(4.0 * q * qn / beta) / shots)


def online_radius(m, c, K_dev: float, s_x: float, s_test: float, tau: float = 0.0):
    """Device-measured online radius with explicit deployed sensitivity and stationarity charge."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(c > 0, m / c, np.inf)
    eps = (ratio - s_x - s_test - float(tau)) / float(K_dev)
    return np.maximum(eps.min(axis=1), 0.0)


def margins_and_weights(logits: np.ndarray, W: np.ndarray, per_logit: bool, L_g: float):
    """m[i, j] = F_y - F_j (inf at j = y) and the matching coefficients c[i, j]."""
    n, k = logits.shape
    y = logits.argmax(1)
    m = logits[np.arange(n), y][:, None] - logits
    m[np.arange(n), y] = np.inf
    if per_logit:
        c = np.full((n, k), 2.0 * L_g)
    else:
        diff = W[y][:, None, :] - W[None, :, :]                  # (n, k, q)
        c = np.linalg.norm(diff, axis=2) * SAFETY
    c[np.arange(n), y] = 1.0
    return y, m, c


def radius(m, c, K_in, s_test, T0, Ldf, rho):
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(c > 0, m / c, np.inf)
    num = ratio - s_test - T0 - Ldf * rho[:, None]
    eps = num / (K_in + Ldf)
    return np.maximum(eps.min(axis=1), 0.0)


def kappa_fit(z_sim_a: np.ndarray, z_dev_a: np.ndarray) -> float:
    """Empirical structured-model fit z_dev ~ a z_sim + c per qubit on the anchors (audit only)."""
    ks = []
    for i in range(z_sim_a.shape[1]):
        x = z_sim_a[:, i]
        if len(x) < 3 or np.var(x) < 1e-6:
            continue
        a_hat, _ = np.polyfit(x, z_dev_a[:, i], 1)
        ks.append(abs(1.0 - a_hat))
    return float(max(ks)) if ks else float("nan")


def certify(model, X: np.ndarray, y_true: np.ndarray, anchors: np.ndarray,
            z_dev_anchor_hat: np.ndarray, shots_test: int, shots_cal: int, beta: float,
            kappa_decl: float | None = None, structured=None, eps_ref: float | None = None,
            z_dev_x_hat: np.ndarray | None = None, shots_x: int | None = None,
            online_tau: float = 0.0, online_query_count: int = 1):
    """Per-point certified radii for every mode and bound variant.

    Returns (DataFrame-ready dict of columns, dict of scalar diagnostics).
    """
    cst = constants(model)
    q = cst.q
    with torch.no_grad():
        Xt = torch.tensor(X, dtype=torch.float64)
        z = model.features(Xt).numpy()
        logits = z @ cst.W.T + cst.b
        z_a = model.features(torch.tensor(anchors, dtype=torch.float64)).numpy()
    s_test = query_test_pad(q, shots_test, beta, online_query_count)
    s_cal = hoeffding_pad(q, shots_cal, beta, len(anchors))
    g_hat = float(np.max(np.linalg.norm(z_dev_anchor_hat - z_a, axis=1)))
    T0 = g_hat + s_cal
    rho = np.min(np.linalg.norm(X[:, None, :] - anchors[None, :, :], axis=2), axis=1)
    k_fit = kappa_fit(z_a, z_dev_anchor_hat)

    cols = dict(idx=np.arange(len(X)), y_true=y_true, rho=rho)
    diag = dict(L_phi=cst.L_phi, L_g=cst.L_g, K_in_pure=cst.K_in("pure"),
                K_in_general=cst.K_in("general"), s_test=s_test, s_cal=s_cal,
                g_hat=g_hat, T0=T0, kappa_decl=kappa_decl, kappa_fit=k_fit,
                n_anchors=len(anchors), rho_mean=float(rho.mean()),
                rho_median=float(np.median(rho)), rho_max=float(rho.max()))

    for enc in ("pure", "general"):
        K = cst.K_in(enc)
        for margin_mode in ("pairwise", "perlogit"):
            y, m, c = margins_and_weights(logits, cst.W, margin_mode == "perlogit", cst.L_g)
            v = f"{enc}_{margin_mode}"
            cols["y_sim"] = y
            cols["correct"] = (y == y_true).astype(int)
            cols["margin"] = np.min(m, axis=1)
            cols[f"r_sim__{v}"] = radius(m, c, K, s_test, 0.0, 0.0, rho)
            cols[f"r_audit__{v}"] = radius(m, c, K, s_test, T0, 0.0, rho)
            if v in ("pure_pairwise", "general_perlogit"):
                # Backward-compatible safe-transfer instantiation.  For the primary product
                # simulator bound, the conservative deployed companion is K_dev=K_general;
                # using K_dev=K_pure remains available as the tighter conditional case.
                K_dev_safe = cst.K_in("general") if v == "pure_pairwise" else cst.K_in("general")
                Ldf_safe = K + K_dev_safe
                cols[f"r_ball_safe__{v}"] = radius(m, c, K, s_test, T0, Ldf_safe, rho)
            if v == "pure_pairwise":
                if kappa_decl is not None:
                    cols[f"r_ball_noise__{v}"] = radius(m, c, K, s_test, T0, kappa_decl * K, rho)
                if np.isfinite(k_fit):
                    cols[f"r_ball_fit__{v}"] = radius(m, c, K, s_test, T0, k_fit * K, rho)
                if eps_ref is not None:
                    for mode, Ldf in (("audit", 0.0), ("ball_noise", (kappa_decl or 0.0) * K)):
                        cols[f"bind_{mode}"] = binding_term(m, c, K, s_test, T0, Ldf, rho, eps_ref)

    if z_dev_x_hat is not None:
        # The clean prediction query is charged once.  ``s_test`` above may be larger when the
        # same certificate is intended to cover Q>1 future fresh-shot queries.
        s_x = hoeffding_pad(q, shots_x or shots_test, beta, 1)
        logits_o = z_dev_x_hat @ cst.W.T + cst.b
        y_o, m_o, c_o = margins_and_weights(logits_o, cst.W, False, cst.L_g)
        cols["y_online"] = y_o
        cols["correct_online"] = (y_o == y_true).astype(int)
        cols["r_online__pure_pairwise"] = online_radius(
            m_o, c_o, cst.K_in("pure"), s_x, s_test, tau=online_tau)
        cols["r_online__general_pairwise"] = online_radius(
            m_o, c_o, cst.K_in("general"), s_x, s_test, tau=online_tau)
        diag["s_x"] = s_x
        diag["online_tau"] = float(online_tau)
        diag["online_query_count"] = int(online_query_count)
        diag["online_acc"] = float(np.mean(y_o == y_true))

    if structured is not None:
        ga = structured.gamma * structured.a
        diag["structured_max_abs_gain"] = float(np.max(np.abs(ga)))
        diag["structured_contractive"] = bool(np.max(np.abs(ga)) <= 1.0 + 1e-12)
        zd = z * ga + structured.c
        logits_d = zd @ cst.W.T + cst.b
        y_d, m_d, c_d = margins_and_weights(logits_d, cst.W, False, cst.L_g)
        diff = cst.W[y_d][:, None, :] - cst.W[None, :, :]
        c_in = np.linalg.norm(diff * ga[None, None, :], axis=2) * SAFETY
        c_in[np.arange(len(X)), y_d] = 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            num = np.where(c_d > 0, m_d - c_d * s_test, np.inf)
            eps = np.where(c_in > 0, num / (c_in * cst.K_in("pure")), np.inf)
        cols["y_dev_model"] = y_d
        cols["correct_dev_model"] = (y_d == y_true).astype(int)
        cols["r_model_direct__pure_pairwise"] = np.maximum(eps.min(axis=1), 0.0)
    return cols, diag


def binding_term(m, c, K_in, s_test, T0, Ldf, rho, eps):
    """Which budget blocks certification at radius eps (for the worst competitor)."""
    n = m.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(c > 0, m / c, np.inf)
    j = np.argmin((ratio - s_test - T0 - Ldf * rho[:, None]) / (K_in + Ldf), axis=1)
    rr = ratio[np.arange(n), j]
    comp = np.stack([np.full(n, K_in * eps), np.full(n, s_test), np.full(n, T0),
                     Ldf * (rho + eps)], axis=1)
    names = np.array(["input", "shot", "anchor_drift", "drift_propagation"])
    ok = rr > comp.sum(1)
    out = np.where(ok, "certified", names[np.argmax(comp, axis=1)])
    return out


def certified_curves(df, eps_grid, modes, variant="pure_pairwise"):
    """Certified accuracy and certified-stable fraction (among correct) vs eps."""
    rows = []
    for mode in modes:
        col = f"r_{mode}__{variant}"
        if col not in df:
            continue
        corr = df[CORRECT_COL.get(mode, "correct")]
        r = df[col].to_numpy()
        for e in eps_grid:
            cert = (corr.to_numpy() == 1) & (r > e)
            rows.append(dict(mode=mode, eps=float(e), cert_acc=float(cert.mean()),
                             cert_stable=float(cert.sum() / max(corr.sum(), 1))))
    return rows
