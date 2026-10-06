"""Suite configuration.  Every experiment reads its grid from SuiteConfig."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class SuiteConfig:
    # ---- storage ------------------------------------------------------------
    # Storage paths are excluded from hash(); the original Colab run used
    # root="/content/drive/MyDrive/QTCERT_RESULTS", data_cache="/content/qtcert_data".
    root: str = "results/run"
    data_cache: str = "data"                            # local (fast) dataset download dir
    smoke: bool = False                                 # tiny grid on sklearn digits

    # ---- tasks and seeds -----------------------------------------------------
    tasks: tuple = ("mnist_3v8", "fashion_sn_ab", "fashion_p_c", "mnist_358")
    seeds: tuple = tuple(range(10))                     # 10 seeds -> exact paired tests reach p < 0.01
    pca_dim: int = 8
    n_val: int = 1000                                   # held-out pool: anchors + early stopping
    n_cert: int = 1000                                  # test points certified per model
    train_per_class_cap: int = 6000

    # ---- architecture and training ------------------------------------------
    main_q: int = 4
    main_layers: int = 2
    main_alpha: float = 1.0
    epochs: int = 40
    patience: int = 6
    batch_size: int = 128
    lr: float = 0.02

    # ---- certification --------------------------------------------------------
    beta: float = 0.05                                  # total failure probability
    shots: int = 4096                                   # calibration and test shots
    n_anchors: int = 12
    anchor_strategies: tuple = ("boundary", "coverage")
    eps_grid: tuple = tuple(np.round(np.linspace(0.0, 0.12, 49), 5))
    eps_ref: float = 0.02                               # reference radius for Cert@eps tables
    devices: tuple = ("structured_cal", "aer")          # realistic proxy = Aer FakeBrisbane
    fake_backend: str = "FakeBrisbane"
    aer_max_qubits: int = 6                             # q=8 routes to 12 active qubits (slow)

    # ---- experiment grids --------------------------------------------------
    e2_points: int = 150                                # certified points validated per model
    e2_random_dirs: int = 8
    e2_attack_points: int = 200                         # points for empirical robust-accuracy curves
    e2_eps: tuple = (0.01, 0.02, 0.04, 0.06, 0.08)
    pgd_steps: int = 60
    pgd_restarts: int = 4
    e3_shots: tuple = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
    e4_tasks: tuple = ("mnist_3v8", "fashion_sn_ab")
    e4_counts: tuple = (4, 8, 12, 24, 48, 96)
    e4_strategies: tuple = ("boundary", "random", "coverage")
    e5_p_layer: tuple = (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)
    e5_readout: tuple = (0.0, 0.01, 0.02, 0.05)
    e6_tasks: tuple = ("mnist_3v8",)
    e6_alphas: tuple = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, float(np.pi / 2))
    e6_heat_shots: tuple = (256, 1024, 4096, 16384)
    e9_tasks: tuple = ("mnist_3v8", "fashion_sn_ab")
    e9_archs: tuple = ((4, 2), (4, 4), (6, 2), (6, 4), (8, 2), (8, 4))

    # ---- hardware (separate notebook) ------------------------------------------
    hw_tasks: tuple = ("mnist_3v8", "fashion_sn_ab")
    hw_seeds: tuple = (0, 1, 2)
    hw_val_points: int = 20
    hw_shots: int = 4096

    def hash(self) -> str:
        d = asdict(self)
        d.pop("root"); d.pop("data_cache")
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


def smoke_config(root: str, data_cache: str = "data") -> SuiteConfig:
    """Minutes-scale end-to-end check on sklearn digits (no downloads)."""
    return SuiteConfig(
        root=root, data_cache=data_cache, smoke=True,
        tasks=("digits_3v8", "digits_358"), seeds=(0, 1, 2), n_val=120, n_cert=80,
        epochs=8, patience=3, e2_points=20, e2_random_dirs=3, e2_attack_points=30,
        e2_eps=(0.05, 0.1), pgd_steps=15, pgd_restarts=2,
        e3_shots=(512, 4096), e4_tasks=("digits_3v8",), e4_counts=(4, 12),
        e5_p_layer=(0.0, 0.01), e5_readout=(0.0, 0.02), e6_tasks=("digits_3v8",),
        e6_alphas=(0.5, 1.0), e6_heat_shots=(512, 4096), e9_tasks=("digits_3v8",),
        e9_archs=((4, 2), (6, 2)), eps_grid=tuple(np.round(np.linspace(0, 0.3, 16), 4)),
        eps_ref=0.05, hw_tasks=("digits_3v8",), hw_seeds=(0,), hw_val_points=4)
