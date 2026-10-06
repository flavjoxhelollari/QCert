"""Training with early stopping; checkpoints are saved to Drive and reused."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from .model import HybridQML, build_model


def device_auto():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ckpt_name(task, seed, q, n_layers, alpha):
    return f"{task}__s{seed}__q{q}_L{n_layers}__a{alpha:.4f}.pt"


def train_model(data: dict, q: int, n_layers: int, alpha: float, seed: int, cfg) -> tuple:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device_auto()
    k = len(data["classes"])
    model = HybridQML(data["Xtr"].shape[1], q, n_layers, k, alpha).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    xtr = torch.tensor(data["Xtr"], device=dev)
    ytr = torch.tensor(data["ytr"], device=dev, dtype=torch.long)
    xva = torch.tensor(data["Xva"], device=dev)
    yva = torch.tensor(data["yva"], device=dev, dtype=torch.long)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, bad, hist = np.inf, None, 0, []
    t0 = time.time()
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(len(ytr), generator=gen).to(dev)
        for s in range(0, len(perm), cfg.batch_size):
            b = perm[s:s + cfg.batch_size]
            loss = F.cross_entropy(model(xtr[b]), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            lv = F.cross_entropy(model(xva), yva).item()
            av = (model(xva).argmax(1) == yva).float().mean().item()
        hist.append(dict(epoch=ep, val_loss=lv, val_acc=av))
        if lv < best - 1e-5:
            best, bad = lv, 0
            best_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model = model.cpu().double().eval()
    with torch.no_grad():
        xte = torch.tensor(data["Xte"], dtype=torch.float64)
        acc = (model(xte).argmax(1).numpy() == data["yte"]).mean()
    meta = dict(test_acc=float(acc), best_val_loss=float(best), epochs_run=len(hist),
                train_seconds=time.time() - t0)
    return model, meta, hist


def get_model(task, seed, q, n_layers, alpha, cfg, store, data):
    """Load a checkpoint if present, otherwise train and save it."""
    name = ckpt_name(task, seed, q, n_layers, alpha)
    path = store.path("checkpoints", name)
    if path.exists():
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(blob["config"]).double()
        model.load_state_dict(blob["state"])
        return model.eval(), blob["meta"]
    model, meta, hist = train_model(data, q, n_layers, alpha, seed, cfg)
    meta.update(task=task, seed=seed, q=q, n_layers=n_layers, alpha=alpha)
    torch.save(dict(config=model.config(), state=model.state_dict(), meta=meta, history=hist),
               str(path) + ".tmp")
    import os
    os.replace(str(path) + ".tmp", path)
    store.log(f"trained {name}: test_acc={meta['test_acc']:.4f} epochs={meta['epochs_run']} "
              f"({meta['train_seconds']:.0f}s)")
    return model, meta
