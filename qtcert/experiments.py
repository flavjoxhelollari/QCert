"""Experiment units E0-E9.  Every unit writes one file and is skipped if the file exists,
so a disconnected Colab session resumes exactly where it stopped."""
from __future__ import annotations

import time
import traceback
import zlib

import numpy as np
import pandas as pd
import torch

from .attacks import pgd_l2, sphere_points, structured_logit_fn
from .certify import CORRECT_COL, LABEL_COL, certify, hoeffding_pad
from .devices import (AerDevice, StructuredDevice, calibration_snapshot,
                      calibration_structured_params, get_fake_backend, transpile_template)
from .storage import Store
from .train import get_model

MODES = ("sim", "audit", "ball_noise", "ball_fit", "ball_safe", "model_direct", "online")


def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


class Suite:
    def __init__(self, cfg):
        self.cfg = cfg
        self.store = Store(cfg.root)
        self._data, self._aer, self._cal = {}, {}, {}

    # ------------------------------------------------------------------ resources
    def data(self, task):
        if task not in self._data:
            from .data import load_task
            self._data[task] = load_task(task, self.cfg, self.store)
        return self._data[task]

    def model(self, task, seed, q=None, L=None, alpha=None):
        c = self.cfg
        q, L = q or c.main_q, L or c.main_layers
        alpha = c.main_alpha if alpha is None else alpha
        return get_model(task, seed, q, L, alpha, c, self.store, self.data(task))

    def calibration(self, q, L):
        """Transpiled layout + calibration snapshot of the fake backend (cheap, cached)."""
        key = (q, L)
        if key not in self._cal:
            if q <= self.cfg.aer_max_qubits:
                aer = self.aer(q, L)
                self._cal[key] = aer.snapshot
            else:
                be = get_fake_backend(self.cfg.fake_backend)
                isa, _, _, layout = transpile_template(q, L, be, seed=0)
                self._cal[key] = calibration_snapshot(be, isa, layout)
        return self._cal[key]

    def structured_cal(self, q, L) -> StructuredDevice:
        return calibration_structured_params(self.calibration(q, L), q, L)

    def aer(self, q, L):
        if q > self.cfg.aer_max_qubits:
            return None
        key = (q, L)
        if key not in self._aer:
            self._aer[key] = AerDevice(q, L, self.cfg.fake_backend, seed=0)
            self.store.log(f"Aer device q={q} L={L}: layout={self._aer[key].layout} "
                           f"active={self._aer[key].active_qubits} method={self._aer[key].method}")
        return self._aer[key]

    def measure(self, device: str, dev_obj, model, X, shots, seed):
        """Finite-shot device estimates of the per-qubit <Z> vector at inputs X."""
        Xt = torch.tensor(X, dtype=torch.float64)
        with torch.no_grad():
            if device == "aer":
                ang = model.encoder_angles(Xt).numpy()
                return dev_obj.sample_z(ang, model.circuit_weights().numpy(), shots, seed=seed)
            probs = model.probs(Xt)
        return dev_obj.sample_z(probs, shots, np.random.default_rng(seed))

    def device(self, device, q, L):
        """(device object used for measurement, declared structured model)."""
        cal = self.structured_cal(q, L)
        if device == "structured_cal":
            return cal, cal
        if device == "aer":
            return self.aer(q, L), cal
        raise ValueError(device)

    # ------------------------------------------------------------------ anchors
    def anchors(self, model, data, strategy, m, seed):
        pool = data["Xva"]
        rng = np.random.default_rng(_seed("anchors", strategy, m, seed))
        m = min(m, len(pool))
        if strategy == "random":
            idx = rng.choice(len(pool), m, replace=False)
        elif strategy == "boundary":
            with torch.no_grad():
                lg = model(torch.tensor(pool, dtype=torch.float64)).numpy()
            s = np.sort(lg, axis=1)
            idx = np.argsort(s[:, -1] - s[:, -2])[:m]
        elif strategy == "coverage":           # greedy k-center (farthest point)
            idx = [int(rng.integers(len(pool)))]
            d = np.linalg.norm(pool - pool[idx[0]], axis=1)
            for _ in range(m - 1):
                j = int(np.argmax(d))
                idx.append(j)
                d = np.minimum(d, np.linalg.norm(pool - pool[j], axis=1))
            idx = np.array(idx)
        else:
            raise ValueError(strategy)
        return pool[idx], np.asarray(idx)

    # ----------------------------------------------------------------- core unit
    def online_features(self, task, seed, device, dev_obj, model, X, shots, q, L, alpha):
        """Device estimates at the certified test points themselves (cached on Drive)."""
        a = self.cfg.main_alpha if alpha is None else alpha
        name = f"{task}__s{seed}__{device}__q{q}_L{L}_a{a:.4f}__N{shots}.npy"
        p = self.store.path("cache", "zdev_x", name)
        if p.exists():
            return np.load(p)
        z = self.measure("aer" if device == "aer" else "structured", dev_obj, model, X, shots,
                         _seed("online", task, seed, device, shots))
        np.save(p, z)
        return z

    def certify_unit(self, task, seed, device, strategy, n_anchors, shots, q=None, L=None,
                     alpha=None, structured_override=None, online=True):
        c = self.cfg
        q, L = q or c.main_q, L or c.main_layers
        data = self.data(task)
        model, meta = self.model(task, seed, q, L, alpha)
        if structured_override is not None:
            dev_obj = decl = structured_override
            device_kind = "structured"
        else:
            dev_obj, decl = self.device(device, q, L)
            device_kind = device
        A, a_idx = self.anchors(model, data, strategy, n_anchors, seed)
        zA = self.measure(device_kind if device_kind == "aer" else "structured", dev_obj, model, A,
                          shots, _seed("anchor-shots", task, seed, device, strategy, shots))
        X = data["Xte"][data["cert_idx"]]
        y = data["yte"][data["cert_idx"]]
        zx = None
        if online and structured_override is None:
            zx = self.online_features(task, seed, device, dev_obj, model, X, shots, q, L, alpha)
        elif online:
            zx = self.measure("structured", dev_obj, model, X, shots,
                              _seed("online", task, seed, dev_obj.describe()))
        cols, diag = certify(model, X, y, A, zA, shots, shots, c.beta,
                             kappa_decl=decl.kappa, structured=decl, eps_ref=c.eps_ref,
                             z_dev_x_hat=zx, shots_x=shots)
        diag.update(test_acc=meta["test_acc"], gamma_decl=decl.gamma, anchor_idx=a_idx.tolist())
        return model, pd.DataFrame(cols), diag, A

    def summary_row(self, df, diag, **keys):
        c = self.cfg
        r = dict(keys)
        r.update({k: v for k, v in diag.items() if not isinstance(v, (list, np.ndarray))})
        r["cert_set_acc"] = df["correct"].mean()
        for mode in MODES:
            col = f"r_{mode}__pure_pairwise"
            if col not in df:
                continue
            corr = df[CORRECT_COL.get(mode, "correct")]
            rr = df[col].to_numpy()
            cm = corr.to_numpy(dtype=bool)
            # Primary ACR uses the full evaluation-set denominator; a clean-misclassified point
            # contributes zero.  cACR is retained explicitly for geometry-only diagnostics.
            r[f"acr_{mode}"] = float(np.mean(rr * cm))
            r[f"cacr_{mode}"] = float(rr[cm].mean()) if cm.sum() else 0.0
            r[f"cert_{mode}"] = float((cm & (rr > c.eps_ref)).mean())
            r[f"nonzero_{mode}"] = float((cm & (rr > 0)).mean())
        for v in ("general_perlogit", "pure_perlogit", "general_pairwise"):
            for mode in ("sim", "audit", "ball_safe"):
                col = f"r_{mode}__{v}"
                if col in df:
                    cm = df.correct.to_numpy(dtype=bool)
                    rr = df[col].to_numpy(dtype=float)
                    r[f"acr_{mode}__{v}"] = float(np.mean(rr * cm))
                    r[f"cacr_{mode}__{v}"] = float(rr[cm].mean()) if cm.sum() else 0.0
        return r

    # ================================================================== E0
    def E0(self):
        """Semantic equivalence (torch vs Qiskit), device-model consistency, and
        empirical coverage of the Hoeffding pad."""
        s = self.store
        if s.exists("raw", "E0_equivalence.csv"):
            return
        from .model import HybridQML
        from .qiskit_bridge import binding, build_circuit, counts_to_z, exact_z
        from qiskit_aer import AerSimulator
        rows, rng = [], np.random.default_rng(0)
        torch.manual_seed(0)
        for q in (2, 4, 6, 8):
            for L in (1, 2, 4):
                m = HybridQML(self.cfg.pca_dim, q, L, 2, alpha=1.0).double()
                X = torch.randn(8, self.cfg.pca_dim, dtype=torch.float64)
                with torch.no_grad():
                    zt = m.features(X).numpy()
                    ang = m.encoder_angles(X).numpy()
                qc, enc, w = build_circuit(q, L, measure=False)
                wt = m.circuit_weights().numpy()
                err = max(np.abs(exact_z(qc, binding(enc, w, ang[b], wt), q) - zt[b]).max()
                          for b in range(len(X)))
                rows.append(dict(check="torch_vs_qiskit_statevector", q=q, L=L, max_abs_err=err,
                                 passed=bool(err < 1e-9)))
        # Aer ideal sampling agrees with exact expectations within the Hoeffding pad
        for q in (4, 6):
            m = HybridQML(self.cfg.pca_dim, q, 2, 2).double()
            qm, enc, w = build_circuit(q, 2, measure=True)
            X = torch.randn(20, self.cfg.pca_dim, dtype=torch.float64)
            with torch.no_grad():
                zt, ang = m.features(X).numpy(), m.encoder_angles(X).numpy()
            circs = [qm.assign_parameters(binding(enc, w, ang[b], m.circuit_weights().numpy()))
                     for b in range(len(X))]
            res = AerSimulator().run(circs, shots=4096, seed_simulator=1).result()
            za = np.array([counts_to_z(res.get_counts(k), q) for k in range(len(X))])
            dev = np.linalg.norm(za - zt, axis=1)
            pad = hoeffding_pad(q, 4096, self.cfg.beta)
            rows.append(dict(check="aer_ideal_sampling_within_pad", q=q, L=2,
                             max_abs_err=float(dev.max()), pad=pad, passed=bool(dev.max() <= pad)))
        # structured device: analytic vs joint-distribution implementation
        m = HybridQML(self.cfg.pca_dim, 4, 2, 2).double()
        dv = StructuredDevice(4, 2, 0.02, e0=[0.01, 0.02, 0.03, 0.0], e1=[0.04, 0.0, 0.01, 0.02])
        X = torch.randn(50, self.cfg.pca_dim, dtype=torch.float64)
        with torch.no_grad():
            p, z = m.probs(X), m.features(X)
            err = float((dv.expected_z(z) - dv.noisy_probs(p) @ m.zsign.double()).abs().max())
        rows.append(dict(check="structured_analytic_vs_joint", q=4, L=2, max_abs_err=err,
                         passed=bool(err < 1e-12)))
        s.save_csv(pd.DataFrame(rows), "raw", "E0_equivalence.csv")
        # Hoeffding coverage: fraction of repetitions with ||z_hat - z|| <= pad (should be >= 1 - beta/2)
        cov = []
        for shots in (128, 512, 2048, 8192):
            with torch.no_grad():
                p = m.probs(X[:10])
                z = dv.expected_z(m.features(X[:10])).numpy()
            pad = hoeffding_pad(4, shots, self.cfg.beta)
            hits = []
            for rep in range(200):
                zh = dv.sample_z(p, shots, np.random.default_rng(rep))
                hits.append(np.linalg.norm(zh - z, axis=1) <= pad)
            h = np.array(hits)
            cov.append(dict(shots=shots, pad=pad, coverage=float(h.mean()),
                            nominal=1 - self.cfg.beta / 2,
                            mean_error=float(np.mean([np.linalg.norm(dv.sample_z(p, shots, np.random.default_rng(999 + r)) - z, axis=1).mean() for r in range(20)]))))
        s.save_csv(pd.DataFrame(cov), "raw", "E0_hoeffding_coverage.csv")
        s.log("E0 done")

    # ================================================================== E1
    def E1(self):
        """Main results: every task x seed x device x anchor strategy, per-point radii."""
        c = self.cfg
        for task in c.tasks:
            for seed in c.seeds:
                for device in c.devices:
                    for strat in c.anchor_strategies:
                        name = f"{task}__s{seed}__{device}__{strat}.csv"
                        if self.store.exists("raw", "E1", name):
                            continue
                        t0 = time.time()
                        _, df, diag, _ = self.certify_unit(task, seed, device, strat,
                                                          c.n_anchors, c.shots)
                        df.insert(0, "task", task); df.insert(1, "seed", seed)
                        df.insert(2, "device", device); df.insert(3, "strategy", strat)
                        self.store.save_csv(df, "raw", "E1", name)
                        self.store.save_csv(pd.DataFrame([self.summary_row(
                            df, diag, task=task, seed=seed, device=device, strategy=strat)]),
                            "raw", "E1_summary", name)
                        self.store.save_json(diag, "raw", "E1_diag", name.replace(".csv", ".json"))
                        self.store.log(f"E1 {name} ({time.time() - t0:.1f}s)")

    # ================================================================== E2
    def E2(self):
        """Soundness validation: attack certified points at their certified radius on the
        device and check label preservation; plus empirical robust accuracy curves."""
        c = self.cfg
        strat = "coverage"
        for task in c.tasks:
            for seed in c.seeds:
                model, _ = self.model(task, seed)
                data = self.data(task)
                X = data["Xte"][data["cert_idx"]].astype(np.float64)
                for device in c.devices:
                    name = f"{task}__s{seed}__{device}.csv"
                    if self.store.exists("raw", "E2", name):
                        continue
                    t0 = time.time()
                    e1 = self.store.load_csv("raw", "E1", f"{task}__s{seed}__{device}__{strat}.csv")
                    dev_obj, decl = self.device(device, c.main_q, c.main_layers)
                    f_dev = structured_logit_fn(model, decl)
                    rows, adv_store = [], {}
                    for mode in ("audit", "ball_noise", "ball_fit", "ball_safe", "model_direct", "online"):
                        col = f"r_{mode}__pure_pairwise"
                        if col not in e1:
                            continue
                        lab_col = LABEL_COL.get(mode, "y_sim")
                        cand = e1.index[(e1[col] > 0)].to_numpy()
                        if len(cand) == 0:
                            rows.append(dict(task=task, seed=seed, device=device, mode=mode,
                                             idx=-1, radius=0.0))
                            continue
                        rng = np.random.default_rng(_seed("E2", task, seed, device, mode))
                        pick = rng.choice(cand, min(c.e2_points, len(cand)), replace=False)
                        r = e1.loc[pick, col].to_numpy() * 0.999
                        yl = e1.loc[pick, lab_col].to_numpy()
                        xa, ma = pgd_l2(f_dev, X[pick], yl, r, c.pgd_steps, c.pgd_restarts,
                                        seed=_seed("pgd", task, seed, mode))
                        sph = sphere_points(X[pick], r, c.e2_random_dirs,
                                            seed=_seed("sph", task, seed, mode))
                        probe = np.concatenate([xa[:, None, :], sph], axis=1)     # (n, 1+k, d)
                        flat = probe.reshape(-1, X.shape[1])
                        with torch.no_grad():
                            lg_exact = f_dev(torch.tensor(flat)).numpy()
                        ok_exact = (lg_exact.argmax(1).reshape(len(pick), -1) == yl[:, None])
                        # finite-shot device labels at the attacked point
                        zhat = self.measure("aer" if device == "aer" else "structured", dev_obj,
                                             model, xa, c.shots, _seed("E2shots", task, seed, mode))
                        cst_W = model.head.weight.detach().double().numpy()
                        cst_b = model.head.bias.detach().double().numpy()
                        ok_shot = (zhat @ cst_W.T + cst_b).argmax(1) == yl
                        for k, i in enumerate(pick):
                            rows.append(dict(task=task, seed=seed, device=device, mode=mode,
                                             idx=int(i), radius=float(r[k]),
                                             attack_margin_model=float(ma[k]),
                                             ok_model_exact_attack=bool(ok_exact[k, 0]),
                                             ok_model_exact_all=bool(ok_exact[k].all()),
                                             ok_device_shots_attack=bool(ok_shot[k])))
                        if mode in ("ball_noise", "online"):
                            adv_store.update({f"{mode}_idx": pick, f"{mode}_x_adv": xa,
                                              f"{mode}_radius": r, f"{mode}_label": yl})
                    self.store.save_csv(pd.DataFrame(rows), "raw", "E2", name)
                    if adv_store:
                        np.savez(self.store.path("cache", "e2_adv", name.replace(".csv", ".npz")),
                                 **adv_store)
                    self.store.log(f"E2 {name} ({time.time() - t0:.1f}s)")
                # empirical robust accuracy (upper bound on true robust accuracy)
                name = f"{task}__s{seed}.csv"
                if not self.store.exists("raw", "E2_empirical", name):
                    y = data["yte"][data["cert_idx"]]
                    rng = np.random.default_rng(_seed("E2emp", task, seed))
                    pick = rng.choice(len(X), min(c.e2_attack_points, len(X)), replace=False)
                    rows = []
                    decl = self.structured_cal(c.main_q, c.main_layers)
                    fns = {"sim": lambda x: model(x), "structured_cal": structured_logit_fn(model, decl)}
                    for target, fn in fns.items():
                        with torch.no_grad():
                            clean = fn(torch.tensor(X[pick])).argmax(1).numpy() == y[pick]
                        for eps in c.e2_eps:
                            _, mg = pgd_l2(fn, X[pick], y[pick], np.full(len(pick), eps),
                                           c.pgd_steps, c.pgd_restarts, seed=_seed("emp", eps))
                            rows.append(dict(task=task, seed=seed, target=target, eps=eps,
                                             robust_acc=float(np.mean(clean & (mg > 0))),
                                             clean_acc=float(clean.mean())))
                    self.store.save_csv(pd.DataFrame(rows), "raw", "E2_empirical", name)

    # ================================================================== E3
    def E3(self):
        """Shot-budget sweep: pads decay as 1/sqrt(N); drift floor remains."""
        c = self.cfg
        for task in c.tasks:
            for seed in c.seeds:
                for device in c.devices:
                    for strat in c.anchor_strategies:
                        for N in c.e3_shots:
                            name = f"{task}__s{seed}__{device}__{strat}__N{N}.csv"
                            if self.store.exists("raw", "E3", name):
                                continue
                            _, df, diag, _ = self.certify_unit(task, seed, device, strat,
                                                               c.n_anchors, N,
                                                               online=(device != "aer"))
                            self.store.save_csv(pd.DataFrame([self.summary_row(
                                df, diag, task=task, seed=seed, device=device, strategy=strat,
                                shots=N)]), "raw", "E3", name)
                self.store.log(f"E3 {task} s{seed} done")

    # ================================================================== E4
    def E4(self):
        """Anchor count and selection strategy: coverage drives the ball certificates."""
        c = self.cfg
        for task in c.e4_tasks:
            for seed in c.seeds:
                for device in c.devices:
                    for strat in c.e4_strategies:
                        for m in c.e4_counts:
                            name = f"{task}__s{seed}__{device}__{strat}__m{m}.csv"
                            if self.store.exists("raw", "E4", name):
                                continue
                            _, df, diag, _ = self.certify_unit(task, seed, device, strat, m, c.shots,
                                                               online=(device != "aer"))
                            self.store.save_csv(pd.DataFrame([self.summary_row(
                                df, diag, task=task, seed=seed, device=device, strategy=strat,
                                n_anchors_req=m)]), "raw", "E4", name)
                self.store.log(f"E4 {task} s{seed} done")

    # ================================================================== E5
    def E5(self):
        """Controlled noise sweep on the structured device (ground truth known)."""
        c = self.cfg
        for task in c.tasks:
            for seed in c.seeds:
                for p in c.e5_p_layer:
                    for e in c.e5_readout:
                        name = f"{task}__s{seed}__p{p}__e{e}.csv"
                        if self.store.exists("raw", "E5", name):
                            continue
                        dv = StructuredDevice(c.main_q, c.main_layers, p_layer=p,
                                               e0=np.full(c.main_q, e), e1=np.full(c.main_q, e),
                                               name="structured_sweep")
                        _, df, diag, _ = self.certify_unit(task, seed, "structured_sweep",
                                                           "coverage", c.n_anchors, c.shots,
                                                           structured_override=dv)
                        self.store.save_csv(pd.DataFrame([self.summary_row(
                            df, diag, task=task, seed=seed, p_layer=p, readout=e,
                            kappa_true=dv.kappa)]), "raw", "E5", name)
                self.store.log(f"E5 {task} s{seed} done")

    # ================================================================== E6
    def E6(self):
        """Encoder angle scale: accuracy-certificate trade-off and the alpha x N map."""
        c = self.cfg
        for task in c.e6_tasks:
            for seed in c.seeds:
                for alpha in c.e6_alphas:
                    for device in c.devices:
                        name = f"{task}__s{seed}__a{alpha:.4f}__{device}.csv"
                        if not self.store.exists("raw", "E6", name):
                            _, df, diag, _ = self.certify_unit(task, seed, device, "coverage",
                                                               c.n_anchors, c.shots, alpha=alpha,
                                                               online=(device != "aer"))
                            self.store.save_csv(pd.DataFrame([self.summary_row(
                                df, diag, task=task, seed=seed, alpha=alpha, device=device)]),
                                "raw", "E6", name)
                    for N in c.e6_heat_shots:
                        name = f"{task}__s{seed}__a{alpha:.4f}__N{N}.csv"
                        if not self.store.exists("raw", "E6_heat", name):
                            _, df, diag, _ = self.certify_unit(task, seed, "structured_cal",
                                                               "coverage", c.n_anchors, N, alpha=alpha)
                            self.store.save_csv(pd.DataFrame([self.summary_row(
                                df, diag, task=task, seed=seed, alpha=alpha, shots=N)]),
                                "raw", "E6_heat", name)
                self.store.log(f"E6 {task} s{seed} done")

    # ================================================================== E9
    def E9(self):
        """Width and depth scaling (Aer only where the routed circuit stays small)."""
        c = self.cfg
        for task in c.e9_tasks:
            for seed in c.seeds:
                for (q, L) in c.e9_archs:
                    for device in c.devices:
                        if device == "aer" and q > c.aer_max_qubits:
                            continue
                        name = f"{task}__s{seed}__q{q}_L{L}__{device}.csv"
                        if self.store.exists("raw", "E9", name):
                            continue
                        _, df, diag, _ = self.certify_unit(task, seed, device, "coverage",
                                                           c.n_anchors, c.shots, q=q, L=L,
                                                           online=(device != "aer"))
                        self.store.save_csv(pd.DataFrame([self.summary_row(
                            df, diag, task=task, seed=seed, q=q, L=L, device=device)]),
                            "raw", "E9", name)
                self.store.log(f"E9 {task} s{seed} done")

    # ================================================================= runner
    def run(self, experiments=("E0", "E1", "E2", "E3", "E4", "E5", "E6", "E9"), strict=False):
        self.store.write_manifest(self.cfg, dict(experiments=list(experiments)))
        for e in experiments:
            t0 = time.time()
            self.store.log(f"==== {e} start")
            try:
                getattr(self, e)()
            except Exception as ex:
                self.store.log(f"!!!! {e} failed: {ex!r}")
                with open(self.store.path("logs", "errors.log"), "a") as f:
                    f.write(traceback.format_exc() + "\n")
                if strict:
                    raise
            self.store.log(f"==== {e} finished in {(time.time() - t0) / 60:.1f} min")
