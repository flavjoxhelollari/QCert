"""Interval-arithmetic verification of the hardware certificates (global and local front-end constants).

For every archived Stage-1 clean query and every reported radius r, it checks rigorously that
    Gamma_lo > k_hi * L_hi(x, r) * r,
where Gamma_lo is a guaranteed lower bound on the certificate numerator, k_hi an upper bound on the
circuit factor, and L_hi an upper bound on the local (or global) front-end constant.
  * Inputs are exact: measured features are multiples of 1/4096, inputs and weights are binary64.
  * Logs, square roots, norms and tanh are evaluated in outward-rounded interval arithmetic (mpmath.iv).
  * Spectral norms are bounded by an exact rational test: t^2 I - M M^T positive definite.
Radii that fail are shrunk by bisection on the rigorous predicate; the deficit is reported.
"""
import sys, json, math
from fractions import Fraction as Fr
import numpy as np, pandas as pd, torch
from mpmath import iv
iv.prec = 120
sys.path.insert(0, sys.argv[1])                       # repo root (qtcert)
sys.path.insert(0, sys.argv[2])                       # folder with qcert_rev.py
import qcert_rev as R

ROOT, A5 = sys.argv[3], sys.argv[4]
P = R.Paths(ROOT, "/tmp/rig_out")
Q, N, DELTA = 4, 4096, Fr(1, 20)

def F(v):  # exact rational of a binary64
    return Fr(float(v))
def ivF(fr):
    return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)

# Read interval endpoints without conversion through the 53-bit mp context.
# The bracket verifier executes this same helper block.
from qtcert.verification import lower as exact_lower, upper as exact_upper

def lo(x): return x if isinstance(x, Fr) else exact_lower(x)
def hi(x): return x if isinstance(x, Fr) else exact_upper(x)

def spectral_upper(Mfr):
    """Exact rational t with ||M||_2 <= t."""
    Mf = np.array([[float(v) for v in r] for r in Mfr])
    s = float(np.linalg.svd(Mf, compute_uv=False)[0])
    n = len(Mfr); G = [[sum(Mfr[i][k] * Mfr[j][k] for k in range(len(Mfr[0]))) for j in range(n)] for i in range(n)]
    for rel in (1e-13, 1e-11, 1e-9, 1e-7, 1e-5):
        t = Fr(s * (1 + rel)) + Fr(1, 10**30); T = t * t
        A = [[(T if i == j else 0) - G[i][j] for j in range(n)] for i in range(n)]
        ok = True
        for k in range(n):
            if A[k][k] <= 0: ok = False; break
            for i in range(k + 1, n):
                f = A[i][k] / A[k][k]
                for j in range(k, n): A[i][j] -= f * A[k][j]
        if ok: return t
    raise RuntimeError("spectral bound failed")

def pad_vec():   # s(q,N,1;delta/2) = sqrt(2q ln(4q/delta)/N), clean and future identical
    return iv.sqrt(2 * Q * iv.log(iv.mpf(4 * Q) / (iv.mpf(1) / 20)) / N)
def pad_mar(a):  # a * sqrt(2 ln(4/delta)/N)
    return a * iv.sqrt(2 * iv.log(iv.mpf(4) / (iv.mpf(1) / 20)) / N)

def dfactor_upper(h, eta):
    """upper bound of 1 - tanh^2 over [|h|-eta]_+ (|h|, eta intervals)."""
    absh_lo = Fr(0) if (h.a <= 0 <= h.b) else min(abs(lo(h)), abs(hi(h)))
    hm = max(Fr(0), absh_lo - hi(eta))
    e = iv.exp(2 * ivF(hm)); d = 4 * e / (e + 1) ** 2
    return min(Fr(1), hi(d))

def L_upper(Wphi, bphi, x, r, local=True):
    rows = len(Wphi)
    if not local:
        M = Wphi
    else:
        M = []
        for i in range(rows):
            h = sum((ivF(Wphi[i][k]) * ivF(x[k]) for k in range(len(x))), ivF(bphi[i]))
            eta = ivF(r) * iv.sqrt(sum(ivF(w) ** 2 for w in Wphi[i]))
            d = dfactor_upper(h, eta)
            M.append([d * w for w in Wphi[i]])
    return spectral_upper(M)

def certified(numer_lo, k_hi, Wphi, bphi, x, r, local):
    if r <= 0: return True
    return numer_lo > k_hi * L_upper(Wphi, bphi, x, r, local) * r

def largest_certified(numer_lo, k_hi, Wphi, bphi, x, r, local):
    if certified(numer_lo, k_hi, Wphi, bphi, x, r, local): return r
    a, b = Fr(0), r
    for _ in range(40):
        m = (a + b) / 2
        if certified(numer_lo, k_hi, Wphi, bphi, x, m, local): a = m
        else: b = m
    return a

a5 = pd.read_csv(A5)
a5 = a5[~a5.run.str.startswith("sim_")]
rows = []
for (run, task, seed), g in a5.groupby(["run", "task", "seed"]):
    m = R.load_model(P, task, seed)
    Wphi = [[F(v) for v in r] for r in m.front.weight.detach().double().numpy()]
    bphi = [F(v) for v in m.front.bias.detach().double().numpy()]
    W = [[F(v) for v in r] for r in m.head.weight.detach().double().numpy()]
    b = [F(v) for v in m.head.bias.detach().double().numpy()]
    st = R.stage_points(P.hw / run, 1, task, int(seed)); st = st[st.role == "clean"].set_index("point")
    sv = pad_vec()
    for _, row in g.iterrows():
        s = st.loc[int(row.point)]
        x = [F(v) for v in json.loads(s.x)]
        z = [F(s[f"z{i}"]) for i in range(Q)]
        assert all((zi * N).denominator == 1 for zi in z)
        lg = [sum(W[c][i] * z[i] for i in range(Q)) + b[c] for c in range(len(W))]
        y = max(range(len(lg)), key=lambda c: (lg[c], -c)); j = 1 - y
        w = [W[y][i] - W[j][i] for i in range(Q)]; mgn = lg[y] - lg[j]          # exact
        c = iv.sqrt(sum(ivF(v) ** 2 for v in w)); a = ivF(sum(abs(v) for v in w)) / c
        num_vec = ivF(mgn) / c - 2 * sv
        num_mar = ivF(mgn) / c - 2 * pad_mar(a)
        k_vec = Fr(4)                                   # |alpha| q, general state
        k_mar = hi(2 * a)                                # (a/sqrt q) * |alpha| q
        out = dict(run=run, task=task, seed=int(seed), point=int(row.point), correct=int(row.correct))
        for name, num, k, local in (("r_vector", num_vec, k_vec, False), ("r_vector_local", num_vec, k_vec, True),
                                    ("r_margin", num_mar, k_mar, False), ("r_margin_local", num_mar, k_mar, True)):
            rep = F(row[name]); nlo = lo(num)
            if rep > 0 and nlo <= 0:
                ok = False; rv = Fr(0)
            else:
                rv = largest_certified(nlo, k, Wphi, bphi, x, rep, local) if rep > 0 else Fr(0)
                ok = (rv == rep)
            out[name] = float(rep); out[name + "_verified"] = float(rv); out[name + "_ok"] = ok
        rows.append(out)
df = pd.DataFrame(rows); df.to_csv("rigorous_hardware_certificates.csv", index=False)
names = ["r_vector", "r_vector_local", "r_margin", "r_margin_local"]
summ = df.groupby(["run", "task"]).apply(lambda g: pd.Series(
    {f"ok_{n}": f"{int(g[n + '_ok'].sum())}/{len(g)}" for n in names} |
    {f"ACR_{n}": (g[n] * g.correct).mean() for n in names} |
    {f"ACRver_{n}": (g[n + '_verified'] * g.correct).mean() for n in names} |
    {f"maxrel_{n}": float(np.max(np.where(g[n] > 0, 1 - g[n + '_verified'] / np.where(g[n] > 0, g[n], 1), 0))) for n in names}))
pd.set_option("display.width", 250); print(summ.to_string())
summ.to_csv("rigorous_hardware_certificates_summary.csv")
all_ok = bool(df[[n + "_ok" for n in names]].values.all())
print("ALL REPORTED RADII CERTIFIED" if all_ok else "SOME RADII FAILED")
sys.exit(0 if all_ok else 1)
