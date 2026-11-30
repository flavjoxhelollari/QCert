"""Classical baselines on the same eight PCA features, splits, and certification inputs.

linear : softmax regression; its l2 robustness radius is exact, min_j m_yj / ||w_y - w_j||.
tanh4  : the classical front end of the hybrid model, tanh(W_phi x + b) with 4 units, followed
         by a linear head (the quantum layer removed); certified radius
         min_j m_yj / (||w_y - w_j|| * ||W_phi||_2), the same Lipschitz-margin argument.
Training follows the hybrid protocol: Adam (lr 0.02), cosine annealing over 40 epochs,
batch 128, early stopping with patience 6 and tolerance 1e-5 on validation loss.
"""
import sys, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy import stats as st

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
TASKS = ("fashion_p_c", "fashion_sn_ab", "mnist_358", "mnist_3v8")

def make(kind, d, k):
    return nn.Linear(d, k) if kind == "linear" else nn.Sequential(nn.Linear(d, 4), nn.Tanh(), nn.Linear(4, k))

def train(kind, D, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    k = len(D["classes"]); m = make(kind, D["Xtr"].shape[1], k)
    opt = torch.optim.Adam(m.parameters(), lr=0.02)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    xtr, ytr = torch.tensor(D["Xtr"], dtype=torch.float32), torch.tensor(D["ytr"], dtype=torch.long)
    xva, yva = torch.tensor(D["Xva"], dtype=torch.float32), torch.tensor(D["yva"], dtype=torch.long)
    g = torch.Generator().manual_seed(seed); best, state, bad = np.inf, None, 0
    for ep in range(40):
        m.train(); perm = torch.randperm(len(ytr), generator=g)
        for s in range(0, len(perm), 128):
            b = perm[s:s + 128]; loss = F.cross_entropy(m(xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step(); m.eval()
        with torch.no_grad(): lv = F.cross_entropy(m(xva), yva).item()
        if lv < best - 1e-5: best, bad, state = lv, 0, {a: v.clone() for a, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 6: break
    m.load_state_dict(state); return m.double().eval()

def radii(kind, m, X):
    with torch.no_grad(): lg = m(torch.tensor(X)).numpy()
    head = m if kind == "linear" else m[2]
    W = head.weight.detach().numpy()
    L = 1.0 if kind == "linear" else float(np.linalg.svd(m[0].weight.detach().numpy(), compute_uv=False)[0])
    y = lg.argmax(1); r = np.full(len(X), np.inf)
    for j in range(W.shape[0]):
        c = np.linalg.norm(W[y] - W[j], axis=1); ok = (j != y) & (c > 0)
        rj = (lg[np.arange(len(X)), y] - lg[:, j]) / np.where(ok, c * L, 1)
        r = np.where(ok, np.minimum(r, rj), r)
    return y, np.maximum(r, 0)

rows = []
for task in TASKS:
    D = dict(np.load(f"{DATA}/data_{task}_d8.npz"))
    X = D["Xte"][D["cert_idx"]].astype(np.float64); yt = D["yte"][D["cert_idx"]]
    for kind in ("linear", "tanh4"):
        for seed in range(10):
            y, r = radii(kind, train(kind, D, seed), X); c = (y == yt)
            rows.append(dict(task=task, model=kind, seed=seed, acc=c.mean(), acr=(r * c).mean()))
df = pd.DataFrame(rows); df.to_csv("classical_baselines_by_seed.csv", index=False)
def ci(v): return st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
s = df.groupby(["task", "model"]).agg(acc=("acc", "mean"), acr=("acr", "mean"), acr_hw=("acr", ci)).reset_index()
s.to_csv("classical_baselines_summary.csv", index=False); print(s.to_string())
