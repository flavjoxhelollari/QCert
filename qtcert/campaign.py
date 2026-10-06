"""Follow-up hardware campaign requested in review (Oct 2026).

Three extensions of the Stage 1/2 protocol, all reusing :class:`qtcert.hardware.HardwareRun`:

* ``cross_backend`` - the unchanged protocol on a second IBM processor (device generality);
* ``scale``         - more seeds and all four tasks on the original backend (statistical power);
* ``drift``         - Stage 1 repeated in several calibration windows, tested
                      against the finite-shot null (temporal stability beyond one window).

The pure functions below are hardware-free and unit-tested; the CLI is
``scripts/run_campaign.py``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

ALL_TASKS = ("mnist_3v8", "fashion_sn_ab", "fashion_p_c", "mnist_358")


@dataclass(frozen=True)
class Arm:
    name: str
    tasks: tuple
    seeds: tuple
    note: str


ARMS = {
    "cross_backend": Arm("cross_backend", ("mnist_3v8", "fashion_sn_ab"), (0, 1, 2),
                         "same tasks/seeds as the paper, different processor"),
    "scale": Arm("scale", ALL_TASKS, tuple(range(10)),
                 "all four simulation tasks, all ten seeds"),
    "drift": Arm("drift", ("mnist_3v8", "fashion_sn_ab"), (0, 1, 2),
                 "full Stage 1, repeated in separate calibration windows"),
}


def configure(cfg, arm: Arm, shots: int | None = None):
    """Point the hardware fields of a loaded config at one campaign arm.

    Done after the suite is opened so the results directory's scientific-config lock (E0-E9)
    is untouched: hardware fields only select which frozen checkpoints are queried.
    """
    cfg.hw_tasks, cfg.hw_seeds = tuple(arm.tasks), tuple(arm.seeds)
    if shots:
        cfg.hw_shots = int(shots)
    return cfg


def circuit_budget(n_models: int, n_anchors: int, n_clean: int, shots: int) -> dict:
    """Stage-1 cost: two anchor strategies plus clean points per model."""
    circ = n_models * (2 * n_anchors + n_clean)
    return dict(models=n_models, circuits=circ, shots_total=circ * shots)


# ---------------------------------------------------------------- drift between windows
def window_pad(q: int, shots: int, delta: float, n_tests: int) -> float:
    """Half-width such that, with no drift, |z_w,i - z_w',i| <= pad for all coordinates and
    all tested points simultaneously with probability >= 1 - delta.

    Each window's coordinate estimate is within sqrt(2 ln(4 q n / delta) / N) of its mean
    (Hoeffding, two-sided, Bonferroni over q coordinates, n points and both windows), so the
    difference of two windows is within twice that.
    """
    return 2.0 * math.sqrt(2.0 * math.log(4.0 * q * n_tests / delta) / shots)


def drift_test(windows: dict[str, pd.DataFrame], q: int, shots: int, delta: float = 0.01) -> pd.DataFrame:
    """Compare clean-query expectation vectors across calibration windows.

    ``windows`` maps a window tag to its concatenated ``stage1_results`` frame (columns
    task, seed, role, point, z0..z{q-1}).  Every window is compared with the first.
    Returns one row per (window, task, seed, point) with the max coordinate shift, the
    simultaneous no-drift pad, and whether the shift exceeds it.
    """
    zc = [f"z{i}" for i in range(q)]
    keys = ["task", "seed", "point"]
    tags = list(windows)
    if len(tags) < 2:
        raise ValueError("need at least two windows")
    clean = {t: w[w["role"] == "clean"].set_index(keys)[zc] for t, w in windows.items()}
    ref_tag, ref = tags[0], clean[tags[0]]
    rows = []
    n_tests = len(ref) * (len(tags) - 1)
    pad = window_pad(q, shots, delta, n_tests)
    for t in tags[1:]:
        common = ref.index.intersection(clean[t].index)
        d = (clean[t].loc[common] - ref.loc[common]).abs().max(axis=1)
        for k, v in d.items():
            rows.append(dict(zip(keys, k), ref=ref_tag, window=t, max_abs_shift=float(v),
                             pad=pad, exceeds=bool(v > pad)))
    return pd.DataFrame(rows)


def label_agreement(certs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Online-label agreement and online-radius spread across windows/backends per task."""
    frames = []
    for tag, C in certs.items():
        frames.append(C[["task", "seed", "point", "y_online", "r_online__pure_pairwise"]]
                      .assign(window=tag))
    A = pd.concat(frames)
    g = A.groupby(["task", "seed", "point"])
    per = pd.DataFrame(dict(agree=g["y_online"].nunique() == 1,
                            r_range=g["r_online__pure_pairwise"].max()
                            - g["r_online__pure_pairwise"].min())).reset_index()
    return (per.groupby("task")
            .agg(points=("agree", "size"), label_agreement=("agree", "mean"),
                 mean_radius_range=("r_range", "mean"))
            .reset_index())


# ---------------------------------------------------------------- campaign summary + LaTeX
def summarize_run(tag: str, backend: str, acr: pd.DataFrame, val_by_seed: pd.DataFrame | None) -> pd.DataFrame:
    """One row per task from a run's ``hardware_acr_corrected.csv`` and stage-2 by-seed file."""
    out = acr.copy()
    out.insert(0, "backend", backend)
    out.insert(0, "tag", tag)
    if val_by_seed is not None and len(val_by_seed):
        V = val_by_seed[val_by_seed["mode"] == "online"].copy()
        V["violations"] = (V["n"] * V["violation_rate"]).round().astype(int)
        v = V.groupby("task").agg(stress_queries=("n", "sum"),
                                  stress_violations=("violations", "sum")).reset_index()
        out = out.merge(v, on="task", how="left")
    return out


def latex_rows(summary: pd.DataFrame, cols: list[str], fmt: str = "{:.4f}") -> str:
    """Rows for the campaign table in ``paper/generated/campaign_table.tex``."""
    lines = []
    for _, r in summary.iterrows():
        cells = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, (float, np.floating)) and not np.isnan(v):
                cells.append(fmt.format(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            else:
                cells.append(str(v).replace("_", r"\_"))
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)
