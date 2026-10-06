"""GPU-only architecture attack-radius diagnostic. NO IBM/QPU calls.

Uses frozen E9 checkpoints and cached PCA data in QTCERT_RESULTS. For each architecture and seed,
recomputes the structured-calibrated online certificate (simulation only), selects clean-correct
points, and estimates the smallest structured-proxy PGD radius by vectorized bisection.

This script aborts if an expected checkpoint is missing; it never trains a replacement model.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
import torch

from qtcert.config import SuiteConfig
from qtcert.experiments import Suite
from qtcert.attacks import pgd_l2, structured_logit_fn
from qtcert.model import build_model
from qtcert.train import ckpt_name


def _seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2**31)


def load_frozen_model(suite: Suite, task: str, seed: int, q: int, L: int):
    c = suite.cfg
    name = ckpt_name(task, seed, q, L, c.main_alpha)
    path = suite.store.path("checkpoints", name)
    if not path.exists():
        raise FileNotFoundError(
            f"Frozen checkpoint missing: {path}. Aborting rather than training a replacement."
        )
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(blob["config"]).double().eval()
    model.load_state_dict(blob["state"])
    return model, blob["meta"]


def estimate_min_radius(fn, X, labels, max_radius, rounds, steps, restarts, seed):
    n = len(X)
    if n == 0:
        return np.array([]), np.array([], dtype=bool), np.array([])

    # First establish which points the attack can flip at the maximum search radius.
    rmax = np.full(n, max_radius, dtype=float)
    _, mmax = pgd_l2(fn, X, labels, rmax, steps=steps, restarts=restarts, seed=seed)
    found = mmax < 0

    lo = np.zeros(n, dtype=float)
    hi = np.full(n, max_radius, dtype=float)
    hi[~found] = np.nan

    # Vectorized bisection only for points with a found attack at max_radius.
    active = np.flatnonzero(found)
    for b in range(rounds):
        if len(active) == 0:
            break
        mid = 0.5 * (lo[active] + hi[active])
        _, mm = pgd_l2(fn, X[active], labels[active], mid,
                       steps=steps, restarts=restarts,
                       seed=_seed(seed, "bisect", b))
        succ = mm < 0
        hi[active[succ]] = mid[succ]
        lo[active[~succ]] = mid[~succ]

    return hi, found, mmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="results directory holding the frozen E9 checkpoints")
    ap.add_argument("--points-per-seed", type=int, default=30)
    ap.add_argument("--max-radius", type=float, default=0.50)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--restarts", type=int, default=2)
    args = ap.parse_args()

    cfg = SuiteConfig(root=args.root)
    suite = Suite(cfg)
    out_dir = suite.store.path("followup")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for task in cfg.e9_tasks:
        data = suite.data(task)
        Xall = data["Xte"][data["cert_idx"]]
        yall = data["yte"][data["cert_idx"]]
        for seed in cfg.seeds:
            for q, L in cfg.e9_archs:
                model, meta = load_frozen_model(suite, task, int(seed), int(q), int(L))
                decl = suite.structured_cal(q, L)

                # Recompute the same structured-device online certificate in simulation only.
                _, cdf, diag, _ = suite.certify_unit(
                    task, int(seed), "structured_cal", "coverage", cfg.n_anchors,
                    cfg.shots, q=q, L=L, online=True
                )

                fn = structured_logit_fn(model, decl)
                with torch.no_grad():
                    expected_pred = fn(torch.tensor(Xall, dtype=torch.float64)).argmax(1).numpy()

                # Require both sampled online clean correctness and expected structured correctness.
                eligible = np.flatnonzero(
                    (cdf["correct_online"].to_numpy(dtype=int) == 1)
                    & (expected_pred == yall)
                )
                rng = np.random.default_rng(_seed("arch-radius", task, seed, q, L))
                if len(eligible) > args.points_per_seed:
                    eligible = rng.choice(eligible, args.points_per_seed, replace=False)

                X = Xall[eligible]
                labels = expected_pred[eligible]
                rcert = cdf.loc[eligible, "r_online__pure_pairwise"].to_numpy(dtype=float)

                rattack, found, mmax = estimate_min_radius(
                    fn, X, labels, args.max_radius, args.rounds,
                    args.steps, args.restarts,
                    _seed("arch-pgd", task, seed, q, L)
                )

                for j, idx in enumerate(eligible):
                    rows.append(dict(
                        task=task, seed=int(seed), q=int(q), L=int(L), point=int(idx),
                        test_acc=float(meta["test_acc"]),
                        online_radius=float(rcert[j]),
                        attack_found=bool(found[j]),
                        attack_radius=float(rattack[j]) if np.isfinite(rattack[j]) else np.nan,
                        max_radius=float(args.max_radius),
                        margin_at_max=float(mmax[j]),
                        ratio_attack_to_cert=(float(rattack[j] / rcert[j])
                                              if np.isfinite(rattack[j]) and rcert[j] > 0 else np.nan),
                    ))
                print(task, seed, (q, L), "points", len(eligible), "found", int(found.sum()))

    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / "architecture_attack_radii_raw.csv", index=False)

    # Seed is the statistical unit: summarize each seed first, then architecture.
    seed_summary = (raw.groupby(["task", "seed", "q", "L"], as_index=False)
                    .agg(n_points=("point", "size"),
                         attack_found_fraction=("attack_found", "mean"),
                         median_attack_radius=("attack_radius", "median"),
                         mean_attack_radius=("attack_radius", "mean"),
                         mean_online_radius=("online_radius", "mean"),
                         median_ratio_attack_to_cert=("ratio_attack_to_cert", "median")))
    seed_summary.to_csv(out_dir / "architecture_attack_radii_by_seed.csv", index=False)

    arch = (seed_summary.groupby(["task", "q", "L"], as_index=False)
            .agg(n_seeds=("seed", "nunique"),
                 mean_attack_found_fraction=("attack_found_fraction", "mean"),
                 mean_seed_median_attack_radius=("median_attack_radius", "mean"),
                 mean_seed_online_radius=("mean_online_radius", "mean"),
                 mean_seed_ratio=("median_ratio_attack_to_cert", "mean")))
    arch.to_csv(out_dir / "architecture_attack_radii_summary.csv", index=False)
    print("\nSaved:", out_dir)
    print(arch.to_string(index=False))


if __name__ == "__main__":
    main()
