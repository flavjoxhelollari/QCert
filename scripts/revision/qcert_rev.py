"""Revision analyses for "Certified Robustness for Hybrid Quantum Models on Noisy Hardware".

Every function reads the frozen artifacts of the original study (checkpoints, archived hardware
measurements, submitted-circuit audits) and writes its results as CSV files under OUT.
Nothing here changes a stored artifact.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from qtcert.certify import constants, hoeffding_pad, margins_and_weights, query_test_pad, radius
from qtcert.model import build_model

BETA, N_SHOTS, Q = 0.05, 4096, 4
HW_TASKS, HW_SEEDS = ("mnist_3v8", "fashion_sn_ab"), (0, 1, 2)


# ----------------------------------------------------------------------------- paths / IO
class Paths:
    def __init__(self, results_root: str, out_root: str):
        self.root = Path(results_root)
        self.out = Path(out_root)
        self.out.mkdir(parents=True, exist_ok=True)
        self.ckpt = self.root / "checkpoints"
        self.hw = self.root / "hardware" if (self.root / "hardware").is_dir() else self.root

    def hardware_runs(self):
        """{name: folder} for every archived hardware run with stage-1 results."""
        runs = {}
        for d in sorted(self.hw.glob("*")):
            if (d / "stage1_results").is_dir():
                runs[d.name] = d
        return runs

    def save(self, df: pd.DataFrame, name: str) -> Path:
        p = self.out / name
        df.to_csv(p, index=False)
        return p


def load_model(paths: Paths, task: str, seed: int, q: int = 4, L: int = 2, alpha: float = 1.0):
    f = paths.ckpt / f"{task}__s{seed}__q{q}_L{L}__a{alpha:.4f}.pt"
    blob = torch.load(f, map_location="cpu", weights_only=True)
    m = build_model(blob["config"]).double()
    m.load_state_dict(blob["state"])
    return m.eval()


def _vec(col) -> np.ndarray:
    return np.array([json.loads(v) for v in col], dtype=np.float64)


def stage_points(run_dir: Path, stage: int, task: str, seed: int) -> pd.DataFrame | None:
    f = run_dir / f"stage{stage}_results" / f"{task}__s{seed}.csv"
    return pd.read_csv(f) if f.exists() else None


def run_models(run_dir: Path):
    """(task, seed) pairs that were executed in a hardware run."""
    summary = run_dir / "stage1_certificates.csv"
    if summary.exists():
        cert = pd.read_csv(summary)
        return sorted({(t, int(s)) for t, s in zip(cert.task, cert.seed)})
    pairs = set()
    for f in (run_dir / "stage1_results").glob("*.csv"):
        df = pd.read_csv(f, usecols=["task", "seed"])
        pairs.update((t, int(s)) for t, s in zip(df.task, df.seed))
    return sorted(pairs)


# ----------------------------------------------------------------------------- A1 spectral norm
def rigorous_sigma_max(W: np.ndarray) -> tuple[float, float]:
    """Exact-rational proof that ||W||_2 <= t.

    The float64 entries are converted exactly to rationals.  t^2 I - W W^T is shown positive
    definite by exact Gaussian elimination (all pivots > 0), so every singular value of W is
    below t.  Returns (t, float64 sigma_max)."""
    s = float(np.linalg.svd(W, compute_uv=False)[0])
    Wf = [[Fraction(float(v)) for v in r] for r in W]
    n, d = len(Wf), len(Wf[0])
    G = [[sum(Wf[i][k] * Wf[j][k] for k in range(d)) for j in range(n)] for i in range(n)]
    for rel in (1e-12, 1e-10, 1e-8, 1e-6):
        t = s * (1 + rel)
        T = Fraction(t) ** 2
        A = [[(T if i == j else Fraction(0)) - G[i][j] for j in range(n)] for i in range(n)]
        ok = True
        for k in range(n):
            if A[k][k] <= 0:
                ok = False
                break
            for i in range(k + 1, n):
                f = A[i][k] / A[k][k]
                for j in range(k, n):
                    A[i][j] -= f * A[k][j]
        if ok:
            return t, s
    raise RuntimeError("no certified bound found")


def a1_spectral(paths: Paths) -> pd.DataFrame:
    rows = []
    for f in sorted(paths.ckpt.glob("*__q*_L*__a*.pt")):
        m = re.match(r"(.+)__s(\d+)__q(\d+)_L(\d+)__a([\d.]+)\.pt", f.name)
        if not m:
            continue
        task, seed, q, L, a = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), float(m.group(5))
        model = load_model(paths, task, seed, q, L, a)
        used = constants(model).L_phi
        t, s = rigorous_sigma_max(model.front.weight.detach().double().numpy())
        rows.append(dict(task=task, seed=seed, q=q, L=L, alpha=a, sigma_float64=s,
                         certified_upper=t, L_phi_used=used, used_is_certified_upper=bool(used >= t),
                         max_radius_change_if_replaced=max(0.0, t / used - 1.0)))
    df = pd.DataFrame(rows)
    paths.save(df, "A1_spectral_norm_certified.csv")
    return df


# ----------------------------------------------------------------------------- A2 ISA replay
def _isa_z(audit: pd.DataFrame, x_angles: np.ndarray, w: np.ndarray) -> np.ndarray:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    phys = sorted({q for qs in audit.qubits for q in json.loads(qs)})
    loc = {p: i for i, p in enumerate(phys)}
    qc, meas = QuantumCircuit(len(phys)), []
    for _, r in audit.iterrows():
        qs = [loc[q] for q in json.loads(r.qubits)]
        g = r.gate
        if g == "sx":
            qc.sx(qs[0])
        elif g == "x":
            qc.x(qs[0])
        elif g == "rz":
            expr = str(r.params).replace("x[", "X[").replace("w[", "Wt[")
            qc.rz(float(eval(expr, {"X": x_angles, "Wt": w, "math": math, "__builtins__": {}})), qs[0])
        elif g == "cz":
            qc.cz(*qs)
        elif g == "ecr":
            qc.ecr(*qs)
        elif g == "measure":
            meas.append(qs[0])
        elif g in ("barrier", "delay", "id"):
            continue
        else:
            raise ValueError(f"unsupported ISA gate {g}")
    p = np.abs(Statevector(qc).data) ** 2
    idx = np.arange(p.size)
    return np.array([np.sum(p * (1 - 2 * ((idx >> m) & 1))) for m in meas])  # clbit i = i-th measure


def a2_isa_replay(paths: Paths) -> pd.DataFrame:
    """Noiseless execution of the submitted ISA circuits vs the trained logical model."""
    rows = []
    for run, d in paths.hardware_runs().items():
        for f in sorted((d / "audit").glob("stage*_circuit0_parameter_audit.csv")):
            stage, task, seed = re.match(r"stage(\d)_(.+)__s(\d+)_circuit0", f.name).groups()
            stage, seed = int(stage), int(seed)
            pts = stage_points(d, stage, task, seed)
            if pts is None:
                continue
            model = load_model(paths, task, seed)
            audit = pd.read_csv(f)
            X = _vec(pts.x)
            with torch.no_grad():
                ang = model.encoder_angles(torch.tensor(X)).numpy()
                zl = model.features(torch.tensor(X)).numpy()
            W, b = model.head.weight.detach().double().numpy(), model.head.bias.detach().double().numpy()
            w = model.circuit_weights().double().numpy()
            zi = np.array([_isa_z(audit, a, w) for a in ang])
            li, ll = zi @ W.T + b, zl @ W.T + b
            rows.append(dict(run=run, stage=stage, task=task, seed=seed, n_inputs=len(X),
                             n_param_x=int(audit.has_encoder_x.sum()),
                             max_abs_feature_diff=float(np.abs(zi - zl).max()),
                             max_abs_logit_diff=float(np.abs(li - ll).max()),
                             label_agreement=float((li.argmax(1) == ll.argmax(1)).mean())))
    df = pd.DataFrame(rows)
    paths.save(df, "A2_isa_noiseless_replay.csv")
    return df


# ----------------------------------------------------------------------------- A3 stress norms
def a3_stress_norms(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Achieved perturbation norm of every hardware stress query relative to the primary
    general-state radius and the conditional product-state radius."""
    rows = []
    for run, d in paths.hardware_runs().items():
        cert = pd.read_csv(d / "stage1_certificates.csv")
        for task, seed in run_models(d):
            s1, s2 = stage_points(d, 1, task, seed), stage_points(d, 2, task, seed)
            if s1 is None or s2 is None:
                continue
            s1 = s1[s1.role == "clean"]
            c = cert[(cert.task == task) & (cert.seed == seed)]
            for _, r in s2[s2.role.str.contains("online")].iterrows():
                x0 = np.array(json.loads(s1[s1.point == r.point].x.iloc[0]))
                x1 = np.array(json.loads(r.x))
                cc = c[c.point == r.point].iloc[0]
                r_prod = float(cc.r_online__pure_pairwise)
                r_gen = float(cc.r_online__general_pairwise) if "r_online__general_pairwise" in cc else r_prod / math.sqrt(Q)
                rows.append(dict(run=run, task=task, seed=seed, point=int(r.point),
                                 achieved=float(np.linalg.norm(x1 - x0)), r_prod=r_prod, r_gen=r_gen,
                                 label_ref=int(cc.y_online), label_attack=_label_from_z(paths, task, seed, r)))
    df = pd.DataFrame(rows)
    df["ratio_general"] = df.achieved / df.r_gen
    df["ratio_product"] = df.achieved / df.r_prod
    summ = df.groupby(["run", "task"]).agg(
        n=("achieved", "size"), inside_general=("ratio_general", lambda v: int((v < 1).sum())),
        inside_product=("ratio_product", lambda v: int((v < 1).sum())),
        min_ratio_general=("ratio_general", "min"), median_ratio_general=("ratio_general", "median"),
        max_ratio_product=("ratio_product", "max"),
        label_changes=("label_attack", lambda v: int((v != df.loc[v.index, "label_ref"]).sum()))).reset_index()
    paths.save(df, "A3_stress_query_norms.csv")
    paths.save(summ, "A3_stress_query_norms_summary.csv")
    return df, summ


def _label_from_z(paths, task, seed, row) -> int:
    model = load_model(paths, task, seed)
    z = np.array([row[f"z{i}"] for i in range(Q)])
    W, b = model.head.weight.detach().double().numpy(), model.head.bias.detach().double().numpy()
    return int(np.argmax(W @ z + b))


# ----------------------------------------------------------------------------- A4 offline per-anchor
def offline_terms(model, X, A, zA_hat, kappa, shots=N_SHOTS, beta=BETA):
    """Max-discrepancy (paper) and per-anchor offline radii plus the budget decomposition."""
    X, A, zA_hat = (np.asarray(v, dtype=np.float64) for v in (X, A, zA_hat))
    cst = constants(model)
    with torch.no_grad():
        z = model.features(torch.tensor(X)).numpy()
        zsA = model.features(torch.tensor(A)).numpy()
    logits = z @ cst.W.T + cst.b
    y, m, cc = margins_and_weights(logits, cst.W, False, cst.L_g)
    ratio = np.where(cc > 0, m / cc, np.inf)
    s_test, s_cal = query_test_pad(Q, shots, beta, 1), hoeffding_pad(Q, shots, beta, len(A))
    dA = np.linalg.norm(zA_hat - zsA, axis=1)
    T0 = dA.max() + s_cal
    dist = np.linalg.norm(X[:, None, :] - A[None, :, :], axis=2)
    rho = dist.min(1)
    K, Kg = cst.K_in("pure"), cst.K_in("general")
    out = {}
    for name, Ldf in (("safe", K + Kg), ("noise_aware", kappa * K)):
        r_max = radius(m, cc, K, s_test, T0, Ldf, rho)
        Bx = np.min(dA[None, :] + s_cal + Ldf * dist, axis=1)
        r_pa = np.maximum(((ratio - s_test - Bx[:, None]) / (K + Ldf)).min(1), 0.0)
        ia = np.argmin(dA[None, :] + s_cal + Ldf * dist, axis=1)
        out[name] = pd.DataFrame(dict(y=y, margin_over_c=ratio.min(1), s_test=s_test, s_cal=s_cal,
                                      g_hat=dA.max(), d_best=dA[ia], Ldf=Ldf, rho=rho,
                                      Ldf_dist_best=Ldf * dist[np.arange(len(X)), ia],
                                      r_offline_max=r_max, r_offline_peranchor=r_pa))
    return out


def a4_offline_peranchor_hardware(paths: Paths) -> pd.DataFrame:
    rows = []
    for run, d in paths.hardware_runs().items():
        cert = pd.read_csv(d / "stage1_certificates.csv")
        for task, seed in run_models(d):
            g = stage_points(d, 1, task, seed)
            if g is None:
                continue
            model = load_model(paths, task, seed)
            a, c = g[g.role == "anchor_coverage"], g[g.role == "clean"]
            cs = cert[(cert.task == task) & (cert.seed == seed)].sort_values("idx")
            kappa = float(cs.diag_kappa_decl.iloc[0])
            res = offline_terms(model, _vec(c.x), _vec(a.x), a[[f"z{i}" for i in range(Q)]].to_numpy(), kappa)
            ok = np.allclose(res["safe"].r_offline_max.to_numpy(), cs.r_ball_safe__pure_pairwise.to_numpy(), atol=1e-9)
            for variant, df in res.items():
                df = df.assign(run=run, task=task, seed=seed, point=c.point.to_numpy(),
                               correct=(df.y.to_numpy() == c.label.to_numpy()).astype(int),
                               variant=variant, reproduces_archived=ok)
                rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    paths.save(df, "A4_offline_peranchor_hardware.csv")
    summ = df.groupby(["run", "task", "variant"]).apply(lambda g: pd.Series(dict(
        n=len(g), acr_max=(g.r_offline_max * g.correct).mean(),
        acr_peranchor=(g.r_offline_peranchor * g.correct).mean(),
        positive_max=int((g.r_offline_max > 0).sum()), positive_peranchor=int((g.r_offline_peranchor > 0).sum()),
        mean_margin_over_c=g.margin_over_c.mean(), s_test=g.s_test.iloc[0], s_cal=g.s_cal.iloc[0],
        mean_d_best=g.d_best.mean(), mean_Ldf_dist=g.Ldf_dist_best.mean(),
        reproduces_archived=bool(g.reproduces_archived.all())))).reset_index()
    paths.save(summ, "A4_offline_peranchor_hardware_summary.csv")
    return summ


# ----------------------------------------------------------------------------- local Lipschitz
def _local_jac_factor(model, x: np.ndarray, r: float) -> np.ndarray:
    W = model.front.weight.detach().double().numpy()
    bvec = model.front.bias.detach().double().numpy()
    h = W @ x + bvec
    rad = r * np.linalg.norm(W, axis=1) * (1 + 1e-12)
    lo, hi = h - rad, h + rad
    hmin = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
    dmax = np.minimum(1.0, (1.0 - np.tanh(hmin) ** 2) * (1 + 1e-12))
    return dmax[:, None] * W


def local_L_phi(model, x: np.ndarray, r: float, certified: bool = False) -> float:
    """Bound on sup ||J_phi||_2 over B_2(x, r).  J_phi = diag(tanh'(h)) W_phi, each
    pre-activation h_i moves by at most r ||W_phi,i||_2 on the ball, and |tanh'| is
    maximized at the point of each interval closest to zero.  With certified=True the
    spectral norm is proven by exact rational arithmetic (rigorous_sigma_max)."""
    M = _local_jac_factor(model, x, r)
    if certified:
        return rigorous_sigma_max(M)[0]
    return float(np.linalg.svd(M, compute_uv=False)[0] * (1 + 1e-9))


def local_radius(model, x, numer: float, k_factor: float, r_hi: float = 5.0, iters: int = 50) -> float:
    """Largest r with numer > k_factor * L_phi_local(x, r) * r.  The map r -> k L(r) r is
    increasing, so every r' below the returned value is certified.  The final value is
    re-checked with the exact-rational spectral bound."""
    if numer <= 0:
        return 0.0
    f = lambda r, cert=False: numer - k_factor * local_L_phi(model, x, r, cert) * r
    lo, hi = 0.0, r_hi
    if f(hi) > 0:
        lo = hi
    else:
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0:
                lo = mid
            else:
                hi = mid
    while lo > 0 and f(lo, True) <= 0:      # certified re-check
        lo *= 1 - 1e-6
    return lo


# ----------------------------------------------------------------------------- A5 binary margin + local
def binary_margin_radius(model, z_hat, n_x, n_t, enc="general", beta=BETA):
    cst = constants(model)
    logits = z_hat @ cst.W.T + cst.b
    y = int(np.argmax(logits))
    j = 1 - y
    w = cst.W[y] - cst.W[j]
    c = np.linalg.norm(w)
    a = np.linalg.norm(w, 1) / c
    m = logits[y] - logits[j]
    s = lambda n: a * math.sqrt(2 * math.log(4 / beta) / n)
    K = cst.K_in(enc)
    numer = m / c - s(n_x) - s(n_t)
    return y, max(numer / (a / math.sqrt(Q) * K), 0.0), numer, a


def a5_hardware_certificates(paths: Paths) -> pd.DataFrame:
    """Per hardware clean query: vector online radius (paper), binary-margin radius (Cor. 4),
    and both with the sound local front-end Lipschitz bound.  Same shots, same budget."""
    rows = []
    for run, d in paths.hardware_runs().items():
        for task, seed in run_models(d):
            g = stage_points(d, 1, task, seed)
            if g is None:
                continue
            model = load_model(paths, task, seed)
            cst = constants(model)
            c = g[g.role == "clean"]
            X, Z = _vec(c.x), c[[f"z{i}" for i in range(Q)]].to_numpy()
            s_x = hoeffding_pad(Q, N_SHOTS, BETA, 1)
            s_t = query_test_pad(Q, N_SHOTS, BETA, 1)
            for i in range(len(X)):
                logits = Z[i] @ cst.W.T + cst.b
                y, m, cc = margins_and_weights(logits[None], cst.W, False, cst.L_g)
                numer = float(np.min(np.where(cc > 0, m / cc, np.inf)) - s_x - s_t)
                r_vec = max(numer / cst.K_in("general"), 0.0)
                kfac_vec = cst.K_in("general") / cst.L_phi
                r_vec_loc = local_radius(model, X[i], numer, kfac_vec)
                yb, r_mar, numer_m, a = binary_margin_radius(model, Z[i], N_SHOTS, N_SHOTS)
                kfac_mar = a / math.sqrt(Q) * cst.K_in("general") / cst.L_phi
                r_mar_loc = local_radius(model, X[i], numer_m, kfac_mar)
                rows.append(dict(run=run, task=task, seed=seed, point=int(c.point.iloc[i]),
                                 correct=int(y[0] == c.label.iloc[i]), r_vector=r_vec,
                                 r_vector_local=r_vec_loc, r_margin=r_mar, r_margin_local=r_mar_loc))
    df = pd.DataFrame(rows)
    paths.save(df, "A5_hardware_certificates_local.csv")
    cols = ["r_vector", "r_vector_local", "r_margin", "r_margin_local"]
    summ = df.groupby(["run", "task"]).apply(lambda g: pd.Series(
        {f"ACR_{k}": (g[k] * g.correct).mean() for k in cols} |
        {f"pos_{k}": int(((g[k] > 0) & (g.correct == 1)).sum()) for k in cols})).reset_index()
    paths.save(summ, "A5_hardware_certificates_local_summary.csv")
    return summ


def a6_confirmed_attack_brackets(paths: Paths) -> pd.DataFrame:
    """Lower endpoints of the two confirmed-attack brackets with the global and the local
    front-end bound (general state constant, clean bound only, as in Corollary 3)."""
    d = paths.hw / "ibm_marrakesh_20260929" / "final_validation"
    plan = pd.read_csv(d / "final_batch_plan.csv")
    clean = pd.read_csv(d / "final_clean_margin_confirmation.csv")
    res = pd.read_csv(d / "final_validation_results.csv")
    hs = pd.read_csv(d / "fashion_highshot_confirmation" / "fashion_highshot_confirmation.csv")
    rows = []
    for task, seed, point, src in (("mnist_3v8", 0, 711, "initial"), ("fashion_sn_ab", 2, 555, "highshot")):
        model = load_model(paths, task, seed)
        cst = constants(model)
        pr = plan[(plan.task == task) & (plan.seed == seed) & (plan.point == point)].iloc[0]
        x = np.array(json.loads(pr.x_clean))
        if src == "initial":
            cl = clean[(clean.task == task) & (clean.seed == seed) & (clean.point == point)].iloc[0]
            rr = res[(res.task == task) & (res.seed == seed) & (res.point == point)].iloc[0]
            m_lower, c_yj, att = float(cl.pre_margin_lower), float(rr.c_yj), float(rr.attack_radius)
        else:
            rr = hs.iloc[0]
            m_lower, c_yj, att = float(rr.clean_margin_lower), float(rr.c_yj), float(rr.attack_radius)
        numer = m_lower / c_yj
        r_glob = numer / cst.K_in("general")
        r_loc = local_radius(model, x, numer, cst.K_in("general") / cst.L_phi)
        rows.append(dict(task=task, seed=seed, point=point, attack_radius=att, lower_global=r_glob,
                         lower_local=r_loc, ratio_global=att / r_glob, ratio_local=att / r_loc))
    df = pd.DataFrame(rows)
    paths.save(df, "A6_confirmed_attack_brackets_local.csv")
    return df


# ============================================================================= PART B (simulation)
def cert_points(suite, task, n_max=None):
    data = suite.data(task)
    X = data["Xte"][data["cert_idx"]].astype(np.float64)
    y = data["yte"][data["cert_idx"]]
    return (X, y) if n_max is None else (X[:n_max], y[:n_max])


def _sample_noiseless(model, X, shots, rng):
    with torch.no_grad():
        p = model.probs(torch.tensor(X)).numpy()
    p = np.clip(p, 0, None)
    p /= p.sum(1, keepdims=True)
    idx = np.arange(p.shape[1])
    sign = np.stack([1 - 2 * ((idx >> i) & 1) for i in range(model.q)], axis=1)
    return np.stack([rng.multinomial(shots, pk) @ sign / shots for pk in p])


def _online(model, Z, shots, enc="pure", beta=BETA):
    cst = constants(model)
    lg = Z @ cst.W.T + cst.b
    y, m, cc = margins_and_weights(lg, cst.W, False, cst.L_g)
    s = hoeffding_pad(model.q, shots, beta, 1) + query_test_pad(model.q, shots, beta, 1)
    num = np.min(np.where(cc > 0, m / cc, np.inf), 1) - s
    return y, np.maximum(num / cst.K_in(enc), 0.0)


def margin_certificate(model, Z, shots, enc="pure", beta=BETA):
    """Binary / multiclass joint-readout margin certificate (Cor. 4 and Remark 4)."""
    cst = constants(model)
    C = cst.W.shape[0]
    lg = Z @ cst.W.T + cst.b
    y = lg.argmax(1)
    L_enc = cst.L_enc_pure if enc == "pure" else cst.L_enc_general
    pc = math.log(4 * math.comb(C, 2) / beta)
    pf = math.log(4 * (C - 1) / beta)
    r = np.full(len(Z), np.inf)
    for j in range(C):
        w = cst.W[y] - cst.W[j]                       # (n, q)
        c = np.linalg.norm(w, axis=1)
        mask = (j != y) & (c > 0)
        a = np.where(c > 0, np.abs(w).sum(1) / np.where(c > 0, c, 1), 0)
        m = lg[np.arange(len(Z)), y] - lg[:, j]
        num = m / np.where(c > 0, c, 1) - a * (math.sqrt(2 * pc / shots) + math.sqrt(2 * pf / shots))
        rj = num / (2 * a * L_enc * cst.L_phi + (~mask))
        r = np.where(mask, np.minimum(r, rj), r)
    return y, np.maximum(r, 0.0)


def b1_four_targets(paths, points_fn, dev, tasks, seeds, shots=N_SHOTS, online_z_fn=None):
    """Matched comparison of the four prediction targets on identical inputs.

    T1 exact noiseless simulator   (deterministic margin, product constant)
    T2 sampled noiseless simulator (online certificate on noiseless shots)
    T3 exact affine device model   (deterministic margin through A, product constant)
    T4 sampled affine device model (online certificate; paper's online mode)
    T4m joint-readout margin certificate on the same T4 shots (Cor. 4 / Remark 4)."""
    rows = []
    for task in tasks:
        for seed in seeds:
            model = load_model(paths, task, seed)
            cst = constants(model)
            X, y_true = points_fn(task, seed)
            Xt = torch.tensor(X)
            with torch.no_grad():
                z = model.features(Xt).numpy()
                probs = model.probs(Xt)
            rng = np.random.default_rng(10_000 + seed)
            # T1
            y1, m1, c1 = margins_and_weights(z @ cst.W.T + cst.b, cst.W, False, cst.L_g)
            r1 = np.maximum(np.min(np.where(c1 > 0, m1 / c1, np.inf), 1) / cst.K_in("pure"), 0)
            # T2
            y2, r2 = _online(model, _sample_noiseless(model, X, shots, rng), shots)
            # T3
            ga = dev.gamma * dev.a
            zd = z * ga + dev.c
            lgd = zd @ cst.W.T + cst.b
            y3, m3, c3 = margins_and_weights(lgd, cst.W, False, cst.L_g)
            diff = cst.W[y3][:, None, :] - cst.W[None, :, :]
            cin = np.linalg.norm(diff * ga[None, None, :], axis=2)
            cin[np.arange(len(X)), y3] = 1.0
            r3 = np.maximum(np.min(np.where(cin > 0, m3 / np.where(cin > 0, cin, 1), np.inf), 1) / cst.K_in("pure"), 0)
            # T4 (identical shots to the paper when the cached online features are available)
            Z4 = online_z_fn(task, seed, model, X) if online_z_fn else dev.sample_z(probs, shots, rng)
            y4, r4 = _online(model, Z4, shots)
            y4m, r4m = margin_certificate(model, Z4, shots)
            for k in range(len(X)):
                rows.append(dict(task=task, seed=seed, i=k, y=int(y_true[k]),
                                 y1=int(y1[k]), r1=r1[k], y2=int(y2[k]), r2=r2[k], y3=int(y3[k]), r3=r3[k],
                                 y4=int(y4[k]), r4=r4[k], y4m=int(y4m[k]), r4m=r4m[k]))
    df = pd.DataFrame(rows)
    paths.save(df, "B1_four_targets_raw.csv")
    out = []
    for (task, seed), g in df.groupby(["task", "seed"]):
        ok = {t: (g[f"y{t}"] == g.y) for t in ("1", "2", "3", "4")}
        matched = ok["1"] & ok["2"] & ok["3"] & ok["4"]
        r = dict(task=task, seed=seed, n=len(g), n_matched=int(matched.sum()))
        for t in ("1", "2", "3", "4", "4m"):
            corr = (g[f"y{t}"] == g.y)
            r[f"ACR_T{t}"] = float((g[f"r{t}"] * corr).mean())
            r[f"matched_mean_T{t}"] = float(g.loc[matched, f"r{t}"].mean())
        out.append(r)
    summ = pd.DataFrame(out)
    agg = summ.groupby("task").mean(numeric_only=True).drop(columns="seed").reset_index()
    for a, b, name in (("T2", "T1", "sampling_cost_noiseless"), ("T3", "T1", "noise_cost_expected"),
                       ("T4", "T3", "sampling_cost_noisy"), ("T4", "T1", "total"), ("T4m", "T4", "margin_gain")):
        agg[f"matched_ratio_{name}"] = agg[f"matched_mean_{a}"] / agg[f"matched_mean_{b}"]
    paths.save(summ, "B1_four_targets_by_seed.csv")
    paths.save(agg, "B1_four_targets_summary.csv")
    return agg


def b2_adaptive_montecarlo(paths, points_fn, dev, tasks, seeds, n_inputs=100, reps=200,
                           rho_grid=(0.999, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0), shots=N_SHOTS, enc="pure", seed0=0):
    """Monte Carlo of the theorem's protocol on the affine device model (exact joint sampling).

    For each input and repetition: fresh clean shots -> observed label and radius R(O);
    if R(O) > 0 the adversary runs PGD on the expected device margin of the OBSERVED label
    inside rho * R(O); fresh shots at the chosen point decide a label change.
    rho = 0.999 is the guaranteed regime (joint failure <= delta); larger rho probes slack."""
    from qtcert.attacks import pgd_l2, structured_logit_fn
    from scipy.stats import beta as Beta
    rows = []
    for task in tasks:
        for seed in seeds:
            model = load_model(paths, task, seed)
            lf = structured_logit_fn(model, dev)
            X, _ = points_fn(task, seed)
            X = X[:n_inputs]
            rng = np.random.default_rng(seed0 + 97 * seed)
            for k in range(len(X)):
                xk = np.repeat(X[k:k + 1], reps, 0)
                with torch.no_grad():
                    pk = model.probs(torch.tensor(xk))
                O = dev.sample_z(pk, shots, rng)
                yhat, R = _online(model, O, shots, enc)
                issued = R > 0
                for rho in rho_grid:
                    rad = np.where(issued, rho * R, 0.0)
                    xa = xk.copy()
                    if issued.any():
                        xa_i, _ = pgd_l2(lf, xk[issued], yhat[issued], rad[issued], steps=60, restarts=2,
                                         seed=int(rng.integers(1 << 30)))
                        xa[issued] = xa_i
                    with torch.no_grad():
                        pa = model.probs(torch.tensor(xa))
                    Zt = dev.sample_z(pa, shots, rng)
                    cst = constants(model)
                    yt = (Zt @ cst.W.T + cst.b).argmax(1)
                    fail = issued & (yt != yhat)
                    rows.append(dict(task=task, seed=seed, i=k, rho=rho, reps=reps,
                                     issued=int(issued.sum()), joint_fail=int(fail.sum())))
    df = pd.DataFrame(rows)
    paths.save(df, "B2_adaptive_montecarlo_raw.csv")
    g = df.groupby(["task", "rho"]).agg(trials=("reps", "sum"), issued=("issued", "sum"),
                                        joint_fail=("joint_fail", "sum")).reset_index()
    g["issuance_rate"] = g.issued / g.trials
    g["joint_failure_rate"] = g.joint_fail / g.trials
    g["joint_failure_cp95_upper"] = [Beta.ppf(0.95, f + 1, n - f) if f < n else 1.0
                                     for f, n in zip(g.joint_fail, g.trials)]
    g["failure_given_issued"] = g.joint_fail / g.issued.clip(lower=1)
    g["guarantee_delta"] = BETA
    paths.save(g, "B2_adaptive_montecarlo_summary.csv")
    return g


def min_adv_distance(logit_fn, X, y, r_max=6.0, rounds=14, steps=100, restarts=6, seed=0):
    """Upper bound on the distance to the decision boundary: PGD + bisection on the radius."""
    from qtcert.attacks import pgd_l2
    lo, hi = np.zeros(len(X)), np.full(len(X), r_max)
    _, mg = pgd_l2(logit_fn, X, y, hi, steps=steps, restarts=restarts, seed=seed)
    found = mg < 0
    for t in range(rounds):
        mid = (lo + hi) / 2
        _, mg = pgd_l2(logit_fn, X, y, mid, steps=steps, restarts=restarts, seed=seed + t + 1)
        f = mg < 0
        hi, lo = np.where(f, mid, hi), np.where(f, lo, mid)
    return np.where(found, hi, np.inf)


def b3_tightness(paths, points_fn, tasks, seeds, n_inputs=200):
    """Certified radius (global and sound local front-end bound) vs the distance of the
    nearest adversarial example found, on the exact ideal simulator."""
    rows = []
    for task in tasks:
        for seed in seeds:
            model = load_model(paths, task, seed)
            cst = constants(model)
            X, y_true = points_fn(task, seed)
            X, y_true = X[:n_inputs], y_true[:n_inputs]
            with torch.no_grad():
                lg = model(torch.tensor(X)).numpy()
            y, m, cc = margins_and_weights(lg, cst.W, False, cst.L_g)
            numer = np.min(np.where(cc > 0, m / cc, np.inf), 1)
            r_glob = numer / cst.K_in("pure")
            kf = cst.K_in("pure") / cst.L_phi
            r_loc = np.array([local_radius(model, X[i], numer[i], kf) for i in range(len(X))])
            r_up = min_adv_distance(model, X, y, seed=seed)
            for i in range(len(X)):
                rows.append(dict(task=task, seed=seed, i=i, correct=int(y[i] == y_true[i]),
                                 r_global=r_glob[i], r_local=r_loc[i], r_attack=r_up[i]))
    df = pd.DataFrame(rows)
    df["violation"] = df.r_local > df.r_attack + 1e-9
    paths.save(df, "B3_tightness_raw.csv")
    f = df[np.isfinite(df.r_attack) & (df.correct == 1) & (df.r_global > 0)]
    summ = f.groupby("task").apply(lambda g: pd.Series(dict(
        n=len(g), violations=int(g.violation.sum()),
        median_attack_over_global=np.median(g.r_attack / g.r_global),
        median_attack_over_local=np.median(g.r_attack / g.r_local),
        median_local_over_global=np.median(g.r_local / g.r_global),
        share_of_log_gap_closed_by_local=np.median(np.log(g.r_local / g.r_global) / np.log(g.r_attack / g.r_global)),
        attack_not_found=int((~np.isfinite(df[df.task == g.name].r_attack)).sum())))).reset_index()
    paths.save(summ, "B3_tightness_summary.csv")
    return summ


def b4_offline_peranchor_sim(paths, suite, tasks, seeds, device="structured_cal", strategy="boundary",
                             n_anchors=12, shots=N_SHOTS):
    """Per-anchor offline bound on the main simulation setting (same anchors and shots as E1)."""
    from qtcert.experiments import _seed
    rows = []
    for task in tasks:
        for seed in seeds:
            data = suite.data(task)
            model, _ = suite.model(task, seed)
            dev_obj, decl = suite.device(device, 4, 2)
            A, _ = suite.anchors(model, data, strategy, n_anchors, seed)
            kind = "aer" if device == "aer" else "structured"
            zA = suite.measure(kind, dev_obj, model, A, shots, _seed("anchor-shots", task, seed, device, strategy, shots))
            X = data["Xte"][data["cert_idx"]].astype(np.float64)
            y_true = data["yte"][data["cert_idx"]]
            res = offline_terms(model, X, A, zA, decl.kappa, shots)
            for variant, df in res.items():
                c = (df.y.to_numpy() == y_true).astype(int)
                rows.append(dict(task=task, seed=seed, device=device, variant=variant,
                                 acr_max=float((df.r_offline_max * c).mean()),
                                 acr_peranchor=float((df.r_offline_peranchor * c).mean()),
                                 frac_positive_max=float((df.r_offline_max > 0).mean()),
                                 frac_positive_peranchor=float((df.r_offline_peranchor > 0).mean()),
                                 mean_margin_over_c=float(df.margin_over_c.mean()),
                                 s_test=float(df.s_test.iloc[0]), s_cal=float(df.s_cal.iloc[0]),
                                 mean_d_best=float(df.d_best.mean()), mean_Ldf_dist=float(df.Ldf_dist_best.mean())))
    df = pd.DataFrame(rows)
    paths.save(df, "B4_offline_peranchor_sim_by_seed.csv")
    summ = df.groupby(["task", "variant"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    paths.save(summ, "B4_offline_peranchor_sim_summary.csv")
    return summ


# ============================================================================= PART C (hardware)
def ibm_backend(backend_name, instance=None, channel="ibm_quantum_platform", fake=False):
    """(service, backend). fake=True uses the local fake backend of the same name (Aer)."""
    if fake:
        from qiskit_ibm_runtime import fake_provider
        cls = "Fake" + backend_name.replace("ibm_", "").capitalize()
        return None, getattr(fake_provider, cls)()
    from qtcert.hardware import load_token
    try:
        from qiskit_ibm_runtime import IBMQuantumComputeService as Service
    except ImportError:
        from qiskit_ibm_runtime import QiskitRuntimeService as Service
    service = Service(channel=channel, token=load_token(), instance=instance)
    return service, service.backend(backend_name)


def _sampler(backend):
    try:
        from qiskit_ibm_runtime.executor_sampler import Sampler
    except ImportError:
        from qiskit_ibm_runtime import SamplerV2 as Sampler
    s = Sampler(mode=backend)
    for path, val in (("dynamical_decoupling.enable", False), ("twirling.enable_gates", False),
                      ("twirling.enable_measure", False)):
        try:
            obj = s.options
            *head, last = path.split(".")
            for h in head:
                obj = getattr(obj, h)
            setattr(obj, last, val)
        except Exception:
            pass
    return s


class HardwareSession:
    """Template transpiled once per backend (same as the original runs: q=4, L=2, seed 0)."""

    def __init__(self, paths, backend, service=None, tag="revision"):
        from qtcert.devices import calibration_snapshot, calibration_structured_params, transpile_template
        self.paths, self.backend, self.service = paths, backend, service
        self.isa, self.enc, self.w, self.layout = transpile_template(4, 2, backend, seed=0)
        self.snap = calibration_snapshot(backend, self.isa, self.layout)
        self.proxy = calibration_structured_params(self.snap, 4, 2)
        self.dir = paths.out / f"hw_{tag}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / f"calibration_{pd.Timestamp.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(self.snap))
        self.params = list(self.isa.parameters)

    def values(self, model, X):
        from qtcert.qiskit_bridge import binding
        with torch.no_grad():
            ang = model.encoder_angles(torch.tensor(X)).numpy()
        wts = model.circuit_weights().double().numpy()
        return np.array([[binding(self.enc, self.w, a, wts)[p] for p in self.params] for a in ang])

    def submit(self, model, X, shots, dry_run=True):
        n = len(X)
        print(f"  {n} circuits x {shots} shots = {n * shots / 1e6:.3f} M shots")
        if dry_run:
            return None
        job = _sampler(self.backend).run([(self.isa, self.values(model, X))], shots=shots)
        self._local_jobs = getattr(self, "_local_jobs", {})
        if self.service is None:                      # local fake backend: keep the handle
            self._local_jobs[job.job_id()] = job
        return job

    def fetch_z(self, job_or_id, n):
        from qtcert.qiskit_bridge import counts_to_z
        if isinstance(job_or_id, str):
            local = getattr(self, "_local_jobs", {})
            job = local[job_or_id] if job_or_id in local else self.service.job(job_or_id)
        else:
            job = job_or_id
        bit = job.result()[0].data.meas
        return np.array([counts_to_z(bit.get_counts(loc=i), 4) for i in range(n)])


def previously_used_points(paths, task, seed):
    used = set()
    for run, d in paths.hardware_runs().items():
        for st in (1, 2):
            g = stage_points(d, st, task, seed)
            if g is not None:
                used |= set(int(p) for p in g.point)
    return used


def c1_plan(paths, suite, models, n_per_model=20, seed0=2026):
    """Prespecified fresh clean inputs (never used on hardware before)."""
    rows = []
    for task, seed in models:
        X, y = cert_points(suite, task)
        used = previously_used_points(paths, task, seed)
        cand = np.array([i for i in range(len(X)) if i not in used])
        rng = np.random.default_rng(seed0 + 1000 * seed + (0 if task.startswith("mnist") else 1))
        pick = rng.choice(cand, size=min(n_per_model, len(cand)), replace=False)
        for i in pick:
            rows.append(dict(task=task, seed=seed, point=int(i), label=int(y[i]), x=json.dumps(X[i].tolist())))
    plan = pd.DataFrame(rows)
    return plan


def c1_attack_plan(hs, plan_clean, z_clean, rho_grid=(0.999,), n_random=2, shots=N_SHOTS):
    """After the clean job: general-state online radius from the fresh clean shots, then PGD on
    the calibration proxy at rho * r_gen (primary rho = 0.999) plus random directions."""
    from qtcert.attacks import pgd_l2, sphere_points, structured_logit_fn
    rows = []
    plan_clean = plan_clean.reset_index(drop=True)
    for (task, seed), g in plan_clean.groupby(["task", "seed"]):
        model = load_model(hs.paths, task, seed)
        Z = z_clean[g.index.to_numpy()]
        yhat, rg = _online(model, Z, shots, enc="general")
        X = _vec(g.x)
        lf = structured_logit_fn(model, hs.proxy)
        for rho in rho_grid:
            ok = rg > 0
            if not ok.any():
                continue
            xa, pm = pgd_l2(lf, X[ok], yhat[ok], rho * rg[ok], steps=80, restarts=6, seed=7)
            for xi, pi, gi, yi, ri in zip(xa, pm, g.point.to_numpy()[ok], yhat[ok], rg[ok]):
                rows.append(dict(task=task, seed=seed, point=int(gi), y_obs=int(yi), r_gen=float(ri), rho=rho,
                                 kind="pgd_proxy", proxy_margin=float(pi), x=json.dumps(xi.tolist())))
        if n_random:
            ok = rg > 0
            sp = sphere_points(X[ok], 0.999 * rg[ok], n_random, seed=11)
            for k, (gi, yi, ri) in enumerate(zip(g.point.to_numpy()[ok], yhat[ok], rg[ok])):
                for xi in sp[k]:
                    rows.append(dict(task=task, seed=seed, point=int(gi), y_obs=int(yi), r_gen=float(ri), rho=0.999,
                                     kind="random", proxy_margin=np.nan, x=json.dumps(xi.tolist())))
    return pd.DataFrame(rows)


def c1_analyze(hs, plan_clean, z_clean, attack_plan, z_attack):
    from scipy.stats import beta as Beta
    rows = []
    attack_plan = attack_plan.reset_index(drop=True)
    for (task, seed), g in attack_plan.groupby(["task", "seed"]):
        model = load_model(hs.paths, task, seed)
        cst = constants(model)
        yt = (z_attack[g.index.to_numpy()] @ cst.W.T + cst.b).argmax(1)
        rows.append(g.assign(y_attack=yt, changed=(yt != g.y_obs.to_numpy()).astype(int)))
    df = pd.concat(rows)
    hs.paths.save(df, f"{hs.dir.name}_C1_attacks.csv")
    n_clean = len(plan_clean)
    summ = df.groupby(["task", "kind", "rho"]).agg(queries=("changed", "size"), changes=("changed", "sum")).reset_index()
    summ["cp95_upper_change_rate"] = [Beta.ppf(0.95, c + 1, n - c) if c < n else 1.0 for c, n in zip(summ.changes, summ.queries)]
    summ["clean_queries_total"] = n_clean
    hs.paths.save(summ, f"{hs.dir.name}_C1_summary.csv")
    return summ


def c2_plan(paths, suite, models, n_points=6, distances=(0.05, 0.1, 0.2, 0.4), n_clean_repeats=4, seed0=77):
    """Sensitivity diagnostic: pairs (x, x + d u) along the steepest direction of the logical
    model's features and a random direction, plus interleaved repeats of each clean input."""
    rows = []
    for task, seed in models:
        model = load_model(paths, task, seed)
        X, _ = cert_points(suite, task)
        used = previously_used_points(paths, task, seed)
        cand = np.array([i for i in range(len(X)) if i not in used])
        rng = np.random.default_rng(seed0 + seed)
        for i in rng.choice(cand, n_points, replace=False):
            x = X[i]
            xt = torch.tensor(x[None], requires_grad=True)
            J = torch.autograd.functional.jacobian(lambda v: model.features(v)[0], xt)[:, 0, :].numpy()
            u_grad = np.linalg.svd(J)[2][0]
            u_rand = rng.normal(size=x.size); u_rand /= np.linalg.norm(u_rand)
            for rep in range(n_clean_repeats):
                rows.append(dict(task=task, seed=seed, point=int(i), kind="clean", d=0.0, rep=rep, x=json.dumps(x.tolist())))
            for kind, u in (("steepest", u_grad), ("random", u_rand)):
                for d in distances:
                    rows.append(dict(task=task, seed=seed, point=int(i), kind=kind, d=d, rep=0,
                                     x=json.dumps((x + d * u).tolist())))
    plan = pd.DataFrame(rows)
    # interleave: shuffle order within each model so clean repeats are spread over the job
    return plan.sample(frac=1, random_state=1).reset_index(drop=True)


def c2_analyze(hs, plan, z, shots, beta=BETA):
    """B_obs = [||z(x)-z(x')|| - s - s']_+ with a Bonferroni budget over all pairs; a pair with
    B_obs > K d is statistical evidence against the sensitivity bound K."""
    rows, drift = [], []
    plan = plan.reset_index(drop=True).assign(**{f"z{i}": z[:, i] for i in range(4)})
    n_pairs = int((plan.kind != "clean").sum())
    s = hoeffding_pad(4, shots, beta / n_pairs, 1)          # each side, budget beta/(2 n_pairs) per estimate
    for (task, seed, point), g in plan.groupby(["task", "seed", "point"]):
        model = load_model(hs.paths, task, seed)
        cst = constants(model)
        zc = g[g.kind == "clean"][[f"z{i}" for i in range(4)]].to_numpy()
        zc_mean = zc.mean(0)
        drift.append(dict(task=task, seed=seed, point=point, max_repeat_dist=float(
            max(np.linalg.norm(a - b) for a in zc for b in zc))))
        for _, r in g[g.kind != "clean"].iterrows():
            zp = np.array([r[f"z{i}"] for i in range(4)])
            dist = float(np.linalg.norm(zp - zc[0]))
            b_obs = max(dist - 2 * s, 0.0)
            rows.append(dict(task=task, seed=seed, point=point, kind=r.kind, d=r.d, feature_dist=dist,
                             B_obs=b_obs, K_prod_d=cst.K_in("pure") * r.d, K_gen_d=cst.K_in("general") * r.d,
                             evidence_against_prod=b_obs > cst.K_in("pure") * r.d,
                             evidence_against_gen=b_obs > cst.K_in("general") * r.d,
                             empirical_ratio=dist / r.d, K_prod=cst.K_in("pure"), K_gen=cst.K_in("general")))
    df, dr = pd.DataFrame(rows), pd.DataFrame(drift)
    hs.paths.save(df, f"{hs.dir.name}_C2_sensitivity.csv")
    hs.paths.save(dr, f"{hs.dir.name}_C2_clean_repeats.csv")
    return df.groupby(["task", "kind", "d"]).agg(pairs=("B_obs", "size"), max_feature_dist=("feature_dist", "max"),
                                                 max_B_obs=("B_obs", "max"), K_prod_d=("K_prod_d", "mean"),
                                                 K_gen_d=("K_gen_d", "mean"),
                                                 evidence_against_prod=("evidence_against_prod", "sum"),
                                                 evidence_against_gen=("evidence_against_gen", "sum")).reset_index(), dr
