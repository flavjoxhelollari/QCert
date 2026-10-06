"""l2 PGD on a margin loss with per-sample radii, plus random sphere probes."""
from __future__ import annotations

import numpy as np
import torch


def margin(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    true = logits.gather(1, y[:, None]).squeeze(1)
    other = logits.clone()
    other.scatter_(1, y[:, None], -np.inf)
    return true - other.max(1).values


def pgd_l2(logit_fn, x0: np.ndarray, y: np.ndarray, radius: np.ndarray,
           steps: int = 60, restarts: int = 4, seed: int = 0):
    """Minimize the margin of label y inside B_2(x0, radius). Returns (x_adv, margin)."""
    g = torch.Generator().manual_seed(seed)
    x0t = torch.tensor(x0, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.long)
    r = torch.tensor(radius, dtype=torch.float64)[:, None]
    with torch.no_grad():
        best_m = margin(logit_fn(x0t), yt)
    best_x = x0t.clone()
    step = 2.5 * r / steps
    n, d = x0t.shape
    for _ in range(restarts):
        u = torch.randn(n, d, generator=g, dtype=torch.float64)
        u = u / u.norm(dim=1, keepdim=True)
        delta = u * r * torch.rand(n, 1, generator=g, dtype=torch.float64) ** (1.0 / d)
        for _ in range(steps):
            delta.requires_grad_(True)
            mg = margin(logit_fn(x0t + delta), yt)
            grad, = torch.autograd.grad(mg.sum(), delta)
            with torch.no_grad():
                delta = delta - step * grad / (grad.norm(dim=1, keepdim=True) + 1e-12)
                nrm = delta.norm(dim=1, keepdim=True)
                delta = delta * torch.clamp(r / (nrm + 1e-18), max=1.0)
                mg = margin(logit_fn(x0t + delta), yt)
                better = mg < best_m
                best_m = torch.where(better, mg, best_m)
                best_x[better] = (x0t + delta)[better]
    return best_x.numpy(), best_m.numpy()


def sphere_points(x0: np.ndarray, radius: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, d = x0.shape
    u = rng.normal(size=(n, k, d))
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    return x0[:, None, :] + u * radius[:, None, None]


def structured_logit_fn(model, structured):
    ga = torch.tensor(structured.gamma * structured.a, dtype=torch.float64)
    c = torch.tensor(structured.c, dtype=torch.float64)
    return lambda x: model.head(model.features(x) * ga + c)
