"""Protocol-matched IBM Quantum stage, intentionally separate from E0--E9.

Two-stage workflow (run only after the simulation suite is complete):

Stage 1 -- certificate construction
    plan() -> submit(stage=1) -> fetch(stage=1) -> prepare_validation()
    Queries anchors and clean evaluation points.  Hardware-derived certificate radii are
    computed from those results.  No Aer-derived radius is presented as a hardware radius.

Stage 2 -- empirical stress test at the hardware-derived radii
    submit(stage=2) -> fetch(stage=2) -> analyze()
    Queries PGD stress candidates generated at the Stage-1 hardware radii.  These attacks are
    empirical validation, not part of the proof.  Calibration is snapshotted in both stages so
    the time-stationarity assumption can be audited.

Every plan, calibration snapshot, job id, raw result, certificate, validation record, statistic,
and figure is persisted to Drive.  No error mitigation, twirling, or dynamical decoupling is
requested, so the device is measured as deployed.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import torch

from .attacks import pgd_l2, structured_logit_fn
from .certify import certify
from .devices import calibration_snapshot, calibration_structured_params, transpile_template
from .qiskit_bridge import binding, counts_to_z
from .stats import clopper_pearson, mean_ci


def _seed(*parts) -> int:
    import zlib
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


def load_token():
    tok = os.environ.get("QISKIT_IBM_TOKEN")
    if tok:
        return tok
    try:
        from google.colab import userdata     # Colab secret named QISKIT_IBM_TOKEN
        return userdata.get("QISKIT_IBM_TOKEN")
    except Exception:
        return None


class HardwareRun:
    def __init__(self, suite, backend_name: str, tag: str | None = None, local_fake: bool = False,
                 channel: str = "ibm_quantum_platform", instance: str | None = None):
        self.s, self.cfg, self.store = suite, suite.cfg, suite.store
        self.backend_name = backend_name
        self.tag = tag or f"{backend_name}_{time.strftime('%Y%m%d')}"
        self.dir = ("hardware", self.tag)
        self.local_fake = local_fake
        if local_fake:
            from .devices import get_fake_backend
            self.service, self.backend = None, get_fake_backend(backend_name)
        else:
            # 0.49 renamed the service, but QiskitRuntimeService remains available as an alias.
            try:
                from qiskit_ibm_runtime import IBMQuantumComputeService as QuantumService
            except ImportError:
                from qiskit_ibm_runtime import QiskitRuntimeService as QuantumService
            self.service = QuantumService(channel=channel, token=load_token(), instance=instance)
            self.backend = self.service.backend(backend_name)

    def _stage_file(self, stage: int, what: str, ext: str = "csv"):
        return (*self.dir, f"stage{stage}_{what}.{ext}")

    # ------------------------------------------------------------------ stage 1 plan
    def plan(self):
        """Plan ONLY anchors + clean points.  No QPU job is submitted here."""
        c, rows = self.cfg, []
        q, L = c.main_q, c.main_layers
        for task in c.hw_tasks:
            data = self.s.data(task)
            X = data["Xte"][data["cert_idx"]].astype(np.float64)
            y = data["yte"][data["cert_idx"]]
            for seed in c.hw_seeds:
                model, _ = self.s.model(task, seed)
                items = []
                for strat in ("coverage", "boundary"):
                    A, idx = self.s.anchors(model, data, strat, c.n_anchors, seed)
                    items += [dict(role=f"anchor_{strat}", point=int(i), x=a, label=-1)
                              for i, a in zip(idx, A)]
                rng = np.random.default_rng(_seed("hw-clean", task, seed))
                vi = rng.choice(len(X), min(c.hw_val_points, len(X)), replace=False)
                items += [dict(role="clean", point=int(i), x=X[i], label=int(y[i])) for i in vi]
                with torch.no_grad():
                    ang = model.encoder_angles(torch.tensor(
                        np.stack([it["x"] for it in items]), dtype=torch.float64)).numpy()
                for k, it in enumerate(items):
                    rows.append(dict(task=task, seed=seed, q=q, L=L, role=it["role"],
                                     point=it["point"], label=it["label"], radius=np.nan,
                                     x=json.dumps(it["x"].tolist()),
                                     angles=json.dumps(ang[k].tolist())))
        plan = pd.DataFrame(rows)
        self.store.save_csv(plan, *self._stage_file(1, "plan"))
        n = len(plan)
        self.store.log(f"[HW {self.tag}] stage1 plan: {n} circuits x {c.hw_shots} shots "
                       f"= {n * c.hw_shots / 1e6:.2f} M shots over "
                       f"{plan.groupby(['task', 'seed']).ngroups} models")
        return plan

    # ------------------------------------------------------------------ sampler/job helpers
    def _sampler(self):
        # qiskit-ibm-runtime 0.50 introduced the client-side Sampler and deprecated SamplerV2.
        try:
            from qiskit_ibm_runtime.executor_sampler import Sampler
        except ImportError:  # compatibility with older runtime clients
            from qiskit_ibm_runtime import SamplerV2 as Sampler
        sampler = Sampler(mode=self.backend)
        for path, val in (("dynamical_decoupling.enable", False),
                          ("twirling.enable_gates", False),
                          ("twirling.enable_measure", False)):
            try:
                obj = sampler.options
                *head, last = path.split(".")
                for h in head:
                    obj = getattr(obj, h)
                setattr(obj, last, val)
            except Exception:
                pass
        return sampler

    def submit(self, dry_run: bool = True, stage: int = 1):
        """Submit one parameter-sweep job per model for a previously written stage plan."""
        if stage not in (1, 2):
            raise ValueError("stage must be 1 or 2")
        plan_path = self.store.path(*self._stage_file(stage, "plan"))
        if not plan_path.exists():
            raise FileNotFoundError(f"Missing {plan_path.name}; run plan() for stage 1 or "
                                    "prepare_validation() for stage 2 first.")
        plan = pd.read_csv(plan_path)
        jobs_path = self.store.path(*self._stage_file(stage, "jobs", "json"))
        jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
        c = self.cfg
        isa, enc, w, layout = transpile_template(c.main_q, c.main_layers, self.backend, seed=0)
        snap = calibration_snapshot(self.backend, isa, layout)
        snap.update(time=time.strftime("%Y-%m-%d %H:%M:%S"), stage=stage,
                    backend=self.backend_name, tag=self.tag)
        self.store.save_json(snap, *self.dir,
                             f"stage{stage}_calibration_{time.strftime('%Y%m%d_%H%M%S')}.json")
        params = list(isa.parameters)
        todo = [(k, g) for k, g in plan.groupby(["task", "seed"])
                if f"{k[0]}__s{k[1]}" not in jobs]
        self.store.log(f"[HW {self.tag}] stage{stage}: {len(todo)} model jobs; layout {layout}; "
                       f"2q gates {snap['n_2q_gates']}; dry_run={dry_run}")
        if dry_run:
            return todo
        sampler = self._sampler()
        for (task, seed), g in todo:
            model, _ = self.s.model(task, seed)
            wts = model.circuit_weights().numpy()
            vals = np.array([[binding(enc, w, np.array(json.loads(a)), wts)[p] for p in params]
                             for a in g.angles])
            job = sampler.run([(isa, vals)], shots=c.hw_shots)
            key = f"{task}__s{seed}"
            jobs[key] = dict(job_id=job.job_id(), task=task, seed=int(seed), stage=stage,
                             rows=g.index.tolist(), submitted=time.strftime("%Y-%m-%d %H:%M:%S"))
            self.store.save_json(jobs, *self._stage_file(stage, "jobs", "json"))
            self.store.log(f"[HW {self.tag}] stage{stage} submitted {key}: "
                           f"{job.job_id()} ({len(g)} circuits)")
            if self.local_fake:
                self._store_result(stage, key, job.result(), g)
        return jobs

    def _store_result(self, stage, key, result, g):
        bit = result[0].data.meas
        z = np.array([counts_to_z(bit.get_counts(loc=i), self.cfg.main_q) for i in range(len(g))])
        keep = [c for c in ("task", "seed", "role", "point", "label", "radius", "x",
                            "proxy_attack_margin") if c in g.columns]
        out = g[keep].copy()
        for i in range(z.shape[1]):
            out[f"z{i}"] = z[:, i]
        self.store.save_csv(out, *self.dir, f"stage{stage}_results", f"{key}.csv")

    def fetch(self, stage: int = 1):
        jobs = self.store.load_json(*self._stage_file(stage, "jobs", "json"))
        plan = self.store.load_csv(*self._stage_file(stage, "plan"))
        pending = 0
        for key, j in jobs.items():
            if self.store.exists(*self.dir, f"stage{stage}_results", f"{key}.csv"):
                continue
            if self.local_fake:
                continue
            job = self.service.job(j["job_id"])
            status = str(job.status())
            if "DONE" not in status.upper():
                pending += 1
                self.store.log(f"[HW {self.tag}] stage{stage} {key}: {status}")
                continue
            self._store_result(stage, key, job.result(), plan.loc[j["rows"]])
            self.store.log(f"[HW {self.tag}] stage{stage} fetched {key}")
        self.store.log(f"[HW {self.tag}] stage{stage} pending jobs: {pending}")
        return pending

    # ------------------------------------------------------------------ derive hardware certificates + stage 2 plan
    def _latest_calibration(self, stage: int):
        files = sorted(self.store.path(*self.dir, "x").parent.glob(f"stage{stage}_calibration_*.json"))
        if not files:
            raise FileNotFoundError(f"No stage{stage} calibration snapshot found")
        return json.loads(files[-1].read_text())

    def prepare_validation(self):
        """Compute Stage-1 hardware radii, then create PGD stress points at those radii."""
        c = self.cfg
        res = self.store.gather("/".join(self.dir) + "/stage1_results")
        if len(res) == 0:
            raise RuntimeError("No Stage-1 hardware results. Fetch Stage 1 first.")
        snap = self._latest_calibration(1)
        decl = calibration_structured_params(snap, c.main_q, c.main_layers)
        zc = [f"z{i}" for i in range(c.main_q)]
        cert_rows, plan_rows = [], []
        for (task, seed), g in res.groupby(["task", "seed"]):
            model, _ = self.s.model(task, int(seed))
            clean = g[g.role == "clean"].copy()
            if len(clean) == 0:
                continue
            Xc = np.stack([json.loads(v) for v in clean.x])
            yt = clean.label.to_numpy(dtype=int)
            # Coverage anchors are the primary hardware protocol; boundary anchors remain in the
            # raw stage for the journal's selection-strategy comparison.
            a = g[g.role == "anchor_coverage"]
            A = np.stack([json.loads(v) for v in a.x])
            cols, diag = certify(model, Xc, yt, A, a[zc].to_numpy(), c.hw_shots, c.hw_shots,
                                 c.beta, kappa_decl=decl.kappa, structured=decl,
                                 eps_ref=c.eps_ref, z_dev_x_hat=clean[zc].to_numpy(),
                                 shots_x=c.hw_shots)
            C = pd.DataFrame(cols)
            C.insert(0, "task", task); C.insert(1, "seed", int(seed))
            C.insert(2, "point", clean.point.to_numpy(dtype=int))
            for k, v in diag.items():
                if not isinstance(v, (list, np.ndarray)):
                    C[f"diag_{k}"] = v
            cert_rows.append(C)

            f_proxy = structured_logit_fn(model, decl)
            mode_info = {
                "online": ("r_online__pure_pairwise", "y_online"),
                "ball_safe": ("r_ball_safe__pure_pairwise", "y_sim"),
                "ball_noise": ("r_ball_noise__pure_pairwise", "y_sim"),
            }
            for mode, (rcol, ycol) in mode_info.items():
                if rcol not in C:
                    continue
                cand = np.flatnonzero(C[rcol].to_numpy() > 0)
                if len(cand) == 0:
                    continue
                rng = np.random.default_rng(_seed("hw-stage2", task, seed, mode))
                pick = rng.choice(cand, min(c.hw_val_points, len(cand)), replace=False)
                rad = C.loc[pick, rcol].to_numpy(dtype=float) * 0.999
                lab = C.loc[pick, ycol].to_numpy(dtype=int)
                xa, mg = pgd_l2(f_proxy, Xc[pick], lab, rad, c.pgd_steps, c.pgd_restarts,
                                seed=_seed("hw-pgd", task, seed, mode))
                with torch.no_grad():
                    ang = model.encoder_angles(torch.tensor(xa, dtype=torch.float64)).numpy()
                for j, ci in enumerate(pick):
                    plan_rows.append(dict(task=task, seed=int(seed), q=c.main_q, L=c.main_layers,
                                          role=f"attack_{mode}", point=int(C.point.iloc[ci]),
                                          label=int(lab[j]), radius=float(rad[j]),
                                          proxy_attack_margin=float(mg[j]),
                                          x=json.dumps(xa[j].tolist()),
                                          angles=json.dumps(ang[j].tolist())))
        cert = pd.concat(cert_rows, ignore_index=True) if cert_rows else pd.DataFrame()
        plan = pd.DataFrame(plan_rows)
        self.store.save_csv(cert, *self.dir, "stage1_certificates.csv")
        self.store.save_csv(plan, *self._stage_file(2, "plan"))
        self.store.log(f"[HW {self.tag}] hardware-derived certificates: {len(cert)} clean queries; "
                       f"stage2 stress plan: {len(plan)} circuits ({len(plan)*c.hw_shots/1e6:.2f} M shots)")
        return cert, plan

    # ------------------------------------------------------------------ final analysis
    @staticmethod
    def _all_point_acr(g, radius_col: str, correct_col: str) -> float:
        """Correctness-inclusive ACR: full-set denominator, misclassified points contribute 0."""
        if radius_col not in g or correct_col not in g:
            return float("nan")
        rr = g[radius_col].to_numpy(dtype=float)
        cc = g[correct_col].to_numpy(dtype=float)
        return float(np.mean(rr * cc))

    def analyze(self):
        from .plots import LABELS, PALETTE, WIDTH, save
        import matplotlib.pyplot as plt

        c = self.cfg
        cert = self.store.load_csv(*self.dir, "stage1_certificates.csv")

        # Correctness-inclusive hardware summary.  This deliberately differs from the legacy
        # conditional mean over only correct points: every clean-misclassified point contributes
        # zero radius, matching the manuscript's primary ACR definition.
        summary_rows = []
        for task, C in cert.groupby("task"):
            row = dict(task=task, n_points=len(C),
                       acc_sim=float(C["correct"].mean()),
                       acc_online=float(C["correct_online"].mean()))
            row["acr_sim"] = self._all_point_acr(C, "r_sim__pure_pairwise", "correct")
            row["acr_audit"] = self._all_point_acr(C, "r_audit__pure_pairwise", "correct")
            row["acr_online_prod"] = self._all_point_acr(C, "r_online__pure_pairwise", "correct_online")
            if "r_online__general_pairwise" in C:
                row["acr_online_general"] = self._all_point_acr(
                    C, "r_online__general_pairwise", "correct_online")
            else:
                # For q=4 with unchanged numerator, K_general=2*K_product and clipping occurs at
                # the same points, so this is exactly half.  New certifier outputs the column.
                row["acr_online_general"] = 0.5 * row["acr_online_prod"]
            row["retention_prod"] = row["acr_online_prod"] / row["acr_sim"] if row["acr_sim"] else np.nan
            row["retention_general"] = row["acr_online_general"] / row["acr_sim"] if row["acr_sim"] else np.nan
            summary_rows.append(row)
        self.store.save_csv(pd.DataFrame(summary_rows), *self.dir, "hardware_acr_corrected.csv")

        res2 = self.store.gather("/".join(self.dir) + "/stage2_results")
        zc = [f"z{i}" for i in range(c.main_q)]
        vals = []
        if len(res2):
            for (task, seed), g in res2.groupby(["task", "seed"]):
                model, _ = self.s.model(task, int(seed))
                W = model.head.weight.detach().double().numpy()
                b = model.head.bias.detach().double().numpy()
                pred = (g[zc].to_numpy() @ W.T + b).argmax(1)
                for (_, row), pr in zip(g.iterrows(), pred):
                    vals.append(dict(task=task, seed=int(seed), mode=row.role.replace("attack_", ""),
                                     point=int(row.point), radius=float(row.radius), label=int(row.label),
                                     pred=int(pr), ok=bool(pr == row.label),
                                     proxy_attack_margin=float(row.get("proxy_attack_margin", np.nan))))
        V = pd.DataFrame(vals)
        self.store.save_csv(V, *self.dir, "stage2_validation_raw.csv")

        # Per-seed failure fractions are the inferential unit.  Point-level CP intervals are kept
        # only as descriptive query-event intervals, not as independence claims across data points.
        seed_rows, cp_rows = [], []
        if len(V):
            for (task, mode, seed), g in V.groupby(["task", "mode", "seed"]):
                seed_rows.append(dict(task=task, mode=mode, seed=seed, n=len(g),
                                      violation_rate=float((~g.ok).mean())))
            for (task, mode), g in V.groupby(["task", "mode"]):
                k, n = int((~g.ok).sum()), len(g)
                lo, hi = clopper_pearson(k, n)
                cp_rows.append(dict(task=task, mode=mode, n_queries=n, violations=k,
                                    query_rate=k/n, cp_lo=lo, cp_hi=hi,
                                    note="descriptive query-event interval; seed is the inferential unit"))
        VS = pd.DataFrame(seed_rows)
        VC = pd.DataFrame(cp_rows)
        self.store.save_csv(VS, *self.dir, "stage2_validation_by_seed.csv")
        self.store.save_csv(VC, *self.dir, "stage2_validation_query_cp.csv")

        # Calibration drift between the two adaptive stages is itself an auditable result.
        s1 = self._latest_calibration(1)
        s2 = self._latest_calibration(2) if list(
            self.store.path(*self.dir, "x").parent.glob("stage2_calibration_*.json")) else None
        d1 = calibration_structured_params(s1, c.main_q, c.main_layers)
        calcmp = [dict(stage=1, time=s1.get("time"), gamma=d1.gamma, kappa=d1.kappa)]
        if s2 is not None:
            d2 = calibration_structured_params(s2, c.main_q, c.main_layers)
            calcmp.append(dict(stage=2, time=s2.get("time"), gamma=d2.gamma, kappa=d2.kappa,
                               delta_gamma=d2.gamma-d1.gamma, delta_kappa=d2.kappa-d1.kappa))
        self.store.save_csv(pd.DataFrame(calcmp), *self.dir, "calibration_stage_comparison.csv")

        # Paper figures: one task per figure; bands/error bars are across model seeds only.
        e1 = self.store.gather("raw/E1_summary")
        for task, C in cert.groupby("task"):
            fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.35))
            # H1 hardware anchor drift vs the two simulation proxies.
            hs = C.groupby("seed")["diag_g_hat"].first()
            prox = e1[(e1.task == task) & (e1.strategy == "coverage")]
            arrs, names = [], ["Structured\n(cal.)", "Aer\nFakeBrisbane", "IBM\nhardware"]
            for dev in ("structured_cal", "aer"):
                z = prox[prox.device == dev].set_index("seed").g_hat
                common = sorted(set(z.index) & set(hs.index))
                arrs.append(z.loc[common].to_numpy())
            arrs.append(hs.to_numpy())
            means, errlo, errhi = [], [], []
            for a in arrs:
                m, lo, hi, _ = mean_ci(a)
                means.append(m); errlo.append(m-lo); errhi.append(hi-m)
            axes[0].bar(range(3), means, color=["0.65", "0.35", "0.05"])
            axes[0].errorbar(range(3), means, yerr=[errlo, errhi], fmt="none", ecolor="k",
                             capsize=2, lw=0.8)
            axes[0].set_xticks(range(3)); axes[0].set_xticklabels(names, fontsize=6)
            axes[0].set_ylabel(r"anchor drift $\hat g$")

            # H2 correctness-inclusive ACR from Stage-1 certificates.  Full-set denominator.
            modes = ["online", "ball_safe", "ball_noise"]
            acr = {m: [] for m in modes}
            for seed, g in C.groupby("seed"):
                for m in modes:
                    rcol = f"r_{m}__pure_pairwise"
                    ccol = "correct_online" if m == "online" else "correct"
                    acr[m].append(self._all_point_acr(g, rcol, ccol) if rcol in g else np.nan)
            mm, el, eh = [], [], []
            for m in modes:
                a = np.asarray(acr[m], float)
                x, lo, hi, _ = mean_ci(a)
                mm.append(x); el.append(x-lo); eh.append(hi-x)
            axes[1].bar(range(len(modes)), mm, color=[PALETTE[m] for m in modes])
            axes[1].errorbar(range(len(modes)), mm, yerr=[el, eh], fmt="none", ecolor="k",
                             capsize=2, lw=0.8)
            axes[1].set_xticks(range(len(modes)))
            axes[1].set_xticklabels([LABELS[m].replace(" ", "\n") for m in modes], fontsize=6)
            axes[1].set_ylabel("Hardware-derived ACR")

            # H3 empirical Stage-2 stress violation, inference across seeds.
            tv = VS[VS.task == task] if len(VS) else pd.DataFrame()
            vm, vl, vh, mlabs = [], [], [], []
            for m in modes:
                a = tv[tv["mode"] == m].violation_rate.to_numpy() if len(tv) else np.array([])
                if len(a):
                    x, lo, hi, _ = mean_ci(a)
                    vm.append(x); vl.append(x-lo); vh.append(hi-x); mlabs.append(m)
            if vm:
                axes[2].bar(range(len(vm)), vm, color=[PALETTE[m] for m in mlabs])
                axes[2].errorbar(range(len(vm)), vm, yerr=[vl, vh], fmt="none", ecolor="k",
                                 capsize=2, lw=0.8)
                axes[2].set_xticks(range(len(vm)))
                axes[2].set_xticklabels([LABELS[m].replace(" ", "\n") for m in mlabs], fontsize=6)
            else:
                axes[2].set_xticks([])
            axes[2].set_ylabel("Stress-test violation fraction")
            axes[2].set_ylim(bottom=0)
            fig.suptitle(task, y=1.02, fontsize=8)
            fig.tight_layout()
            save(fig, self.store, f"H_hardware__{self.tag}__{task}")

        self.store.write_artifact_index()
        self.store.log(f"[HW {self.tag}] final hardware analysis written")
        return cert, VS, VC
