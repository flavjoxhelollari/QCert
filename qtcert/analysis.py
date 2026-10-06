"""Figures and statistics from raw outputs only (re-runnable without recomputation).

Every figure: mean over model seeds with 95% t-CI bands; every comparison: paired over
seeds (exact sign-flip test + Wilcoxon), Holm-corrected within each family."""
from __future__ import annotations

import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .certify import certified_curves
from .plots import DEVICE_LABELS, LABELS, PALETTE, TASK_LABELS, WIDTH, band, save, top_legend
from .stats import add_holm, clopper_pearson, mean_ci, paired, seed_table, stars, to_latex

CURVE_MODES = ("sim", "online", "audit", "model_direct", "ball_noise", "ball_safe")
T = lambda t: TASK_LABELS.get(t, t)
D = lambda d: DEVICE_LABELS.get(d, d)


def _grid(n):
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    return rows, cols


class Analysis:
    def __init__(self, suite):
        self.s = suite
        self.store = suite.store
        self.cfg = suite.cfg

    def run(self):
        for name in ("E0_table", "E1_table", "E1_curves", "E1_paired", "E2_validation",
                     "E3_shots", "E4_anchors", "E5_noise", "E6_alpha", "E7_ablation",
                     "E8_abstention", "E9_scaling", "drift_diagnostics"):
            try:
                getattr(self, name)()
                self.store.log(f"analysis {name} ok")
            except Exception as ex:
                self.store.log(f"analysis {name} skipped: {ex!r}")
                with open(self.store.path("logs", "analysis_errors.log"), "a") as f:
                    f.write(traceback.format_exc() + "\n")
        try:
            self.store.write_artifact_index()
            self.store.log("artifact index updated")
        except Exception as ex:
            self.store.log(f"artifact index failed: {ex!r}")

    # ------------------------------------------------------------------ E0
    def E0_table(self):
        eq = self.store.load_csv("raw", "E0_equivalence.csv")
        cov = self.store.load_csv("raw", "E0_hoeffding_coverage.csv")
        self.store.save_csv(eq, "stats", "E0_equivalence.csv")
        self.store.save_csv(cov, "stats", "E0_hoeffding_coverage.csv")
        to_latex(eq, self.store.path("stats", "E0_equivalence.tex"),
                 "Semantic-equivalence and device-model checks.", "tab:e0")

    # ------------------------------------------------------------------ E1
    def _e1_summary(self):
        return self.store.gather("raw/E1_summary")

    def E1_table(self):
        df = self._e1_summary()
        vals = ["test_acc", "online_acc"] + [c for c in df.columns if c.startswith(("acr_", "cert_"))
                                              and "__" not in c]
        tab = seed_table(df, ("task", "device", "strategy"), vals)
        self.store.save_csv(tab, "stats", "E1_main_table.csv")
        compact = tab[["task", "device", "strategy", "n_seeds", "test_acc_mean"] +
                      [f"acr_{m}_mean" for m in CURVE_MODES if f"acr_{m}_mean" in tab]]
        to_latex(compact, self.store.path("stats", "E1_main_table.tex"),
                 "Average certified radius (ACR, correctly classified points) by certificate "
                 "mode; means over seeds.", "tab:main")
        pairs = [("sim", "audit"), ("online", "audit"), ("audit", "ball_noise"),
                 ("ball_noise", "ball_safe"), ("sim", "online")]
        rows = []
        for (task, dev, strat), g in df.groupby(["task", "device", "strategy"]):
            g = g.sort_values("seed")
            for a, b in pairs:
                if f"acr_{a}" in g and f"acr_{b}" in g:
                    r = paired(g[f"acr_{a}"].values, g[f"acr_{b}"].values, a, b)
                    r.update(task=task, device=dev, strategy=strat, metric="ACR")
                    rows.append(r)
        st = add_holm(pd.DataFrame(rows), "p_signflip", ["task", "device", "strategy"])
        self.store.save_csv(st, "stats", "E1_paired_tests.csv")

    def _e1_points(self):
        return self.store.gather("raw/E1")

    def E1_curves(self):
        pts = self._e1_points()
        emp = self.store.gather("raw/E2_empirical")
        eps = np.array(self.cfg.eps_grid)
        for dev in pts.device.unique():
            for strat in pts.strategy.unique():
                sub = pts[(pts.device == dev) & (pts.strategy == strat)]
                tasks = list(sub.task.unique())
                r, cc = _grid(len(tasks))
                fig, axes = plt.subplots(r, cc, figsize=(WIDTH, 2.0 * r), squeeze=False)
                for ax, task in zip(axes.flat, tasks):
                    st = sub[sub.task == task]
                    for mode in CURVE_MODES:
                        M = []
                        for seed, g in st.groupby("seed"):
                            cv = pd.DataFrame(certified_curves(g, eps, [mode]))
                            if len(cv):
                                M.append(cv.cert_acc.values)
                        if M:
                            band(ax, eps, np.array(M), PALETTE[mode], LABELS[mode])
                    # Only overlay a PGD curve when it attacks the same declared target shown
                    # in this panel.  We intentionally do not label structured-model PGD as an
                    # empirical upper bound for Aer hardware/noise.
                    if len(emp) and dev == "structured_cal":
                        e = emp[(emp.task == task) & (emp.target == "structured_cal")]
                        if len(e):
                            xs, means, los, his = [], [], [], []
                            for ep, ge in e.groupby("eps"):
                                m, lo, hi, _ = mean_ci(ge.robust_acc.to_numpy())
                                xs.append(ep); means.append(m); los.append(lo); his.append(hi)
                            order = np.argsort(xs)
                            xs = np.asarray(xs)[order]; means = np.asarray(means)[order]
                            los = np.asarray(los)[order]; his = np.asarray(his)[order]
                            ax.errorbar(xs, means, yerr=[means-los, his-means], fmt="k^", ms=3,
                                        lw=0.8, capsize=1.5, label="PGD on same target (95% CI)")
                    ax.set_title(T(task))
                    ax.set_xlabel(r"$\ell_2$ radius $\varepsilon$ (PCA space)")
                    ax.set_ylim(-0.02, 1.02)
                for ax in axes.flat[len(tasks):]:
                    ax.axis("off")
                axes[0, 0].set_ylabel("Certified accuracy")
                top_legend(fig, axes[0, 0], ncol=4, space=0.80 if r == 1 else 0.88)
                save(fig, self.store, f"E1_certified_accuracy__{dev}__{strat}")

    def E1_paired(self):
        df = self._e1_summary()
        st = self.store.load_csv("stats", "E1_paired_tests.csv") if self.store.exists(
            "stats", "E1_paired_tests.csv") else pd.DataFrame()
        modes = [m for m in ("sim", "online", "audit", "ball_noise") if f"acr_{m}" in df]
        for dev in df.device.unique():
            sub = df[(df.device == dev) & (df.strategy == "coverage")]
            tasks = list(sub.task.unique())
            fig, axes = plt.subplots(1, len(tasks), figsize=(WIDTH, 2.2), squeeze=False)
            for ax, task in zip(axes[0], tasks):
                g = sub[sub.task == task].sort_values("seed")
                V = g[[f"acr_{m}" for m in modes]].values
                for row in V:
                    ax.plot(range(len(modes)), row, color="0.75", lw=0.6, marker="o", ms=2)
                ax.plot(range(len(modes)), V.mean(0), color="k", lw=1.6, marker="o", ms=3)
                ymax = np.nanmax(V) if np.isfinite(np.nanmax(V)) else 1
                for k in range(len(modes) - 1):
                    a, b = modes[k], modes[k + 1]
                    q = st[(st.task == task) & (st.device == dev) &
                           (st.strategy == "coverage") & (st.A == a) & (st.B == b)] if len(st) else []
                    p = float(q.p_signflip_holm.iloc[0]) if len(q) else paired(
                        V[:, k], V[:, k + 1])["p_signflip"]
                    ax.text(k + 0.5, ymax * 1.02, stars(p), ha="center", fontsize=7)
                ax.set_xticks(range(len(modes)))
                ax.set_xticklabels([LABELS[m].replace(" ", "\n") for m in modes], fontsize=6)
                ax.set_title(T(task))
            axes[0, 0].set_ylabel("ACR (per seed)")
            fig.tight_layout()
            save(fig, self.store, f"E1_paired_slopes__{dev}")

    # ------------------------------------------------------------------ E2
    # ------------------------------------------------------------------ E2
    def E2_validation(self):
        v = self.store.gather("raw/E2")
        v = v[v.idx >= 0]

        def scope(dev, mode, check):
            if mode == "audit":
                return False, "diagnostic anchor audit; no ball-wide drift bound"
            if mode == "ball_fit":
                return False, "diagnostic fitted-drift ball; fitted slope is not a certified bound"
            if mode == "ball_safe":
                return True, "formal for any fixed CPTP device + classical readout"
            if mode == "online":
                return True, "formal for a time-stationary fixed CPTP device + readout"
            if mode in ("ball_noise", "model_direct"):
                if check == "declared model, exact" or dev == "structured_cal":
                    return True, "formal for the declared structured noise model"
                return False, "model-adequacy diagnostic on Aer; declared model != Aer target"
            return False, "diagnostic"

        rows = []
        for (dev, mode), g in v.groupby(["device", "mode"]):
            for col, lab in (("ok_model_exact_all", "declared model, exact"),
                             ("ok_device_shots_attack", "device, finite shots")):
                n = len(g)
                k = int((~g[col].astype(bool)).sum())
                lo, hi = clopper_pearson(k, n)
                formal, claim = scope(dev, mode, lab)
                rows.append(dict(device=dev, mode=mode, check=lab, formal_for_check=formal,
                                 claim_scope=claim, n=n, violations=k,
                                 rate=k / n if n else np.nan, cp_lo=lo, cp_hi=hi,
                                 beta=self.cfg.beta,
                                 beta_note="per-certificate shot-confidence budget; not a familywise bound over points"))
        tab = pd.DataFrame(rows)
        self.store.save_csv(tab, "stats", "E2_validation.csv")
        to_latex(tab[["device", "mode", "check", "formal_for_check", "n", "violations",
                      "rate", "cp_lo", "cp_hi"]],
                 self.store.path("stats", "E2_validation.tex"),
                 "Adversarial/probe validation at the certified radius. Formal claim scope is "
                 "reported separately from diagnostic modes; intervals are 95% Clopper--Pearson.",
                 "tab:validation")

        # Plot only modes whose theorem/model assumptions match the tested target.  This prevents
        # a diagnostic proxy check from being visually presented as a formal soundness test.
        devs = list(tab.device.unique())
        fig, axes = plt.subplots(1, len(devs), figsize=(WIDTH, 2.35), squeeze=False)
        for ax, dev in zip(axes[0], devs):
            t = tab[(tab.device == dev) & (tab.check == "device, finite shots") &
                    (tab.formal_for_check.astype(bool)) & (tab.n >= 5)].reset_index(drop=True)
            x = np.arange(len(t))
            if len(t):
                ax.bar(x, t.rate, color=[PALETTE.get(m, "0.5") for m in t["mode"]])
                ax.errorbar(x, t.rate, yerr=[t.rate - t.cp_lo, t.cp_hi - t.rate], fmt="none",
                            ecolor="k", lw=0.8, capsize=2)
                ax.set_xticks(x)
                ax.set_xticklabels([LABELS.get(m, m).replace(" ", "\n") for m in t["mode"]],
                                   fontsize=6)
                for xi, (n, k, hi) in enumerate(zip(t.n, t.violations, t.cp_hi)):
                    ax.text(xi, hi * 1.03 + 1e-3, f"{k}/{n}", ha="center", fontsize=6)
                ymax = max(0.12, float(t.cp_hi.max()) * 1.25)
            else:
                ymax = 0.12
                ax.set_xticks([])
            ax.set_title(D(dev) + " — assumption-matched modes")
            ax.axhline(self.cfg.beta, color="k", ls=":", lw=0.8,
                       label=r"per-query $\beta$ reference")
            ax.set_ylim(0, ymax)
            ax.text(0.01, 0.99, r"$\beta$ is not a familywise bound across test points",
                    transform=ax.transAxes, va="top", fontsize=5.5)
        axes[0, 0].set_ylabel("Observed finite-shot violation fraction")
        fig.tight_layout()
        save(fig, self.store, "E2_validation_formal")

    # ------------------------------------------------------------------ E3
    # ------------------------------------------------------------------ E3
    def E3_shots(self):
        df = self.store.gather("raw/E3")
        for (task, dev), sub0 in df.groupby(["task", "device"]):
            sub = sub0[sub0.strategy == "coverage"]
            Ns = np.sort(sub.shots.unique())
            fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
            for col, lab, colr in (("g_hat", r"measured anchor drift $\hat g$", PALETTE["audit"]),
                                   ("s_cal", r"calibration pad $s_{cal}$", PALETTE["ball_safe"]),
                                   ("s_test", r"test pad $s_{test}$", PALETTE["sim"])):
                P = sub.pivot_table(index="seed", columns="shots", values=col, aggfunc="mean").reindex(columns=Ns)
                band(axes[0], Ns, P.values, colr, lab, marker="o")
            ref = sub.s_test.max() * np.sqrt(Ns.min() / Ns)
            axes[0].plot(Ns, ref, "k:", lw=0.8, label=r"$N^{-1/2}$")
            axes[0].set_xscale("log", base=2); axes[0].set_yscale("log")
            axes[0].set_xlabel("Shots N"); axes[0].set_ylabel("Feature-space budget")
            axes[0].legend()
            for mode in ("sim", "online", "audit", "ball_noise"):
                if f"acr_{mode}" not in sub or sub[f"acr_{mode}"].isna().all():
                    continue
                P = sub.pivot_table(index="seed", columns="shots", values=f"acr_{mode}",
                                    aggfunc="mean").reindex(columns=Ns)
                band(axes[1], Ns, P.values, PALETTE[mode], LABELS[mode], marker="o")
            axes[1].set_xscale("log", base=2)
            axes[1].set_xlabel("Shots N"); axes[1].set_ylabel("ACR")
            axes[1].legend()
            fig.suptitle(f"{T(task)} — {D(dev)}", y=1.02, fontsize=8)
            fig.tight_layout()
            save(fig, self.store, f"E3_shots__{task}__{dev}")
        self.store.save_csv(seed_table(df, ("task", "device", "strategy", "shots"),
                                       ["g_hat", "s_cal", "s_test", "acr_audit", "acr_online"]),
                            "stats", "E3_shots.csv")

    # ------------------------------------------------------------------ E4
    # ------------------------------------------------------------------ E4
    def E4_anchors(self):
        df = self.store.gather("raw/E4")
        for (task, dev), sub in df.groupby(["task", "device"]):
            ms = np.sort(sub.n_anchors_req.unique())
            fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2))
            cols = {"boundary": PALETTE["audit"], "random": "0.5", "coverage": PALETTE["ball_noise"]}
            for strat, g in sub.groupby("strategy"):
                for ax, val in zip(axes, ("rho_median", "acr_audit", "acr_ball_noise")):
                    P = g.pivot_table(index="seed", columns="n_anchors_req", values=val,
                                      aggfunc="mean").reindex(columns=ms)
                    band(ax, ms, P.values, cols.get(strat, "k"), strat, marker="o")
            for ax, lab in zip(axes, (r"median coverage $\rho_A$", "ACR anchor audit",
                                      "ACR noise-aware ball")):
                ax.set_xscale("log", base=2); ax.set_xlabel("Anchors |A|"); ax.set_ylabel(lab)
            axes[0].legend()
            fig.suptitle(f"{T(task)} — {D(dev)}", y=1.02, fontsize=8)
            fig.tight_layout()
            save(fig, self.store, f"E4_anchors__{task}__{dev}")
        self.store.save_csv(seed_table(df, ("task", "device", "strategy", "n_anchors_req"),
                                       ["rho_median", "acr_audit", "acr_ball_noise"]),
                            "stats", "E4_anchors.csv")

    # ------------------------------------------------------------------ E5
    # ------------------------------------------------------------------ E5
    def E5_noise(self):
        df = self.store.gather("raw/E5")
        es = np.sort(df.readout.unique())
        ps = np.sort(df.p_layer.unique())
        for task, td in df.groupby("task"):
            fig, axes = plt.subplots(1, len(es), figsize=(WIDTH, 2.2), sharey=True, squeeze=False)
            for ax, e in zip(axes[0], es):
                g = td[td.readout == e]
                for mode in ("sim", "model_direct", "online", "audit", "ball_noise", "ball_safe"):
                    if f"acr_{mode}" in g and not g[f"acr_{mode}"].isna().all():
                        P = g.pivot_table(index="seed", columns="p_layer", values=f"acr_{mode}",
                                          aggfunc="mean").reindex(columns=ps)
                        band(ax, ps, P.values, PALETTE[mode], LABELS[mode], marker="o")
                ax.set_xscale("symlog", linthresh=1e-3)
                ax.set_title(f"readout error {e:g}")
                ax.set_xlabel("depolarizing rate per layer p")
            axes[0, 0].set_ylabel("ACR")
            top_legend(fig, axes[0, 0], ncol=3, space=0.78)
            fig.suptitle(T(task), y=1.03, fontsize=8)
            save(fig, self.store, f"E5_noise_sweep__{task}")
        self.store.save_csv(seed_table(df, ("task", "p_layer", "readout"),
                                       ["kappa_true", "acr_audit", "acr_ball_noise", "acr_online"]),
                            "stats", "E5_noise.csv")

    def E6_alpha(self):
        df = self.store.gather("raw/E6")
        al = np.sort(df.alpha.unique())
        for dev in df.device.unique():
            g = df[df.device == dev]
            fig, ax = plt.subplots(figsize=(3.3, 2.3))
            ax2 = ax.twinx()
            M = g.pivot_table(index=["task", "seed"], columns="alpha", values="test_acc")[al].values
            band(ax2, al, M, "0.3", "Test accuracy", ls="--", marker="s")
            for mode in ("sim", "online", "audit"):
                if f"acr_{mode}" not in g or g[f"acr_{mode}"].isna().all():
                    continue
                M = g.pivot_table(index=["task", "seed"], columns="alpha",
                                  values=f"acr_{mode}")[al].values
                band(ax, al, M, PALETTE[mode], LABELS[mode], marker="o")
            ax.set_xlabel(r"encoder scale $\alpha$"); ax.set_ylabel("ACR")
            ax2.set_ylabel("Test accuracy"); ax2.spines["right"].set_visible(True)
            ax.legend(loc="upper left")
            fig.tight_layout()
            save(fig, self.store, f"E6_alpha__{dev}")
        h = self.store.gather("raw/E6_heat")
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
        for ax, mode in zip(axes, ("audit", "online")):
            P = h.pivot_table(index="alpha", columns="shots", values=f"cert_{mode}", aggfunc="mean")
            im = ax.imshow(P.values, origin="lower", aspect="auto", cmap="viridis", vmin=0,
                           vmax=max(1e-9, np.nanmax(P.values)))
            ax.set_xticks(range(P.shape[1])); ax.set_xticklabels(P.columns)
            ax.set_yticks(range(P.shape[0])); ax.set_yticklabels([f"{a:.2f}" for a in P.index])
            for i in range(P.shape[0]):
                for j in range(P.shape[1]):
                    ax.text(j, i, f"{P.values[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="w" if P.values[i, j] < np.nanmax(P.values) / 2 else "k")
            ax.set_xlabel("Shots N"); ax.set_ylabel(r"$\alpha$")
            ax.set_title(f"Cert@{self.cfg.eps_ref:g}: {LABELS[mode]}")
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        save(fig, self.store, "E6_alpha_shots_heatmap")

    # ------------------------------------------------------------------ E7
    def E7_ablation(self):
        df = self._e1_summary()
        df = df[df.strategy == "coverage"]
        comps = [("acr_sim", "acr_sim__general_perlogit", "Both tightenings vs. paper constants"),
                 ("acr_sim", "acr_sim__general_pairwise", "Pure-product encoder bound"),
                 ("acr_sim", "acr_sim__pure_perlogit", "Pairwise margin coefficients"),
                 ("acr_audit", "acr_audit__general_perlogit", "Audit: both tightenings")]
        rows = []
        for (task, dev), g in df.groupby(["task", "device"]):
            g = g.sort_values("seed")
            for a, b, lab in comps:
                if a in g and b in g:
                    r = paired(g[a].values, g[b].values, a, b)
                    r.update(task=task, device=dev, comparison=lab)
                    rows.append(r)
        st = add_holm(pd.DataFrame(rows), "p_signflip", ["task", "device"])
        self.store.save_csv(st, "stats", "E7_ablation.csv")
        sub = st[st.device == st.device.iloc[0]]
        labs = list(sub.comparison.unique())
        tasks = list(sub.task.unique())
        fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
        w = 0.8 / len(tasks)
        for k, task in enumerate(tasks):
            t = sub[sub.task == task].set_index("comparison").loc[labs]
            x = np.arange(len(labs)) + k * w
            ax.bar(x, t.ratio, w, label=T(task))
            ax.errorbar(x, t.ratio, yerr=[t.ratio - t.ratio_lo, t.ratio_hi - t.ratio],
                        fmt="none", ecolor="k", lw=0.7, capsize=1.5)
            for xi, (rt, p) in enumerate(zip(t.ratio, t.p_signflip_holm)):
                ax.text(x[xi], rt * 1.02, stars(p), ha="center", fontsize=6)
        ax.axhline(1, color="k", lw=0.6)
        ax.set_xticks(np.arange(len(labs)) + 0.4 - w / 2)
        ax.set_xticklabels(labs, fontsize=7)
        ax.set_ylabel("ACR ratio (tight / loose)")
        ax.legend(ncol=2)
        fig.tight_layout()
        save(fig, self.store, "E7_ablation")

    # ------------------------------------------------------------------ E8
    def E8_abstention(self):
        pts = self._e1_points()
        pts = pts[(pts.correct == 1) & (pts.strategy == "coverage")]
        order = ["certified", "input", "shot", "anchor_drift", "drift_propagation"]
        colors = dict(certified=PALETTE["ball_noise"], input=PALETTE["sim"], shot="#56B4E9",
                      anchor_drift=PALETTE["audit"], drift_propagation=PALETTE["ball_safe"])
        rows = []
        for (task, dev), g in pts.groupby(["task", "device"]):
            for mode in ("audit", "ball_noise"):
                col = f"bind_{mode}"
                if col in g:
                    fr = g[col].value_counts(normalize=True)
                    rows.append(dict(task=task, device=dev, mode=mode,
                                     **{k: float(fr.get(k, 0.0)) for k in order}))
        tab = pd.DataFrame(rows)
        self.store.save_csv(tab, "stats", "E8_abstention.csv")
        devs = list(tab.device.unique())
        fig, axes = plt.subplots(1, len(devs), figsize=(WIDTH, 2.4), squeeze=False)
        for ax, dev in zip(axes[0], devs):
            t = tab[tab.device == dev].reset_index(drop=True)
            bottom = np.zeros(len(t))
            for k in order:
                ax.bar(range(len(t)), t[k], bottom=bottom, color=colors[k], label=k.replace("_", " "))
                bottom += t[k].values
            ax.set_xticks(range(len(t)))
            ax.set_xticklabels([f"{T(a)}\n{LABELS[m]}" for a, m in zip(t.task, t["mode"])],
                               fontsize=5, rotation=60, ha="right")
            ax.set_title(f"{D(dev)}, eps = {self.cfg.eps_ref:g}")
        axes[0, 0].set_ylabel("Fraction of correct points")
        axes[0, -1].legend(fontsize=6, loc="upper right")
        fig.tight_layout()
        save(fig, self.store, "E8_abstention")

    # ------------------------------------------------------------------ E9
    def E9_scaling(self):
        df = self.store.gather("raw/E9")
        df["arch"] = df.apply(lambda r: f"q={int(r.q)}, L={int(r.L)}", axis=1)
        archs = sorted(df.arch.unique(), key=lambda s: (int(s.split(",")[0][2:]), int(s[-1])))
        self.store.save_csv(seed_table(df, ("task", "device", "q", "L"),
                                       ["test_acc", "acr_sim", "acr_online", "acr_audit",
                                        "kappa_decl", "g_hat"]), "stats", "E9_scaling.csv")
        for task, td in df[df.device == "structured_cal"].groupby("task"):
            fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3))
            for mode in ("sim", "online", "audit"):
                P = td.pivot_table(index="seed", columns="arch", values=f"acr_{mode}").reindex(columns=archs)
                band(axes[0], range(len(archs)), P.values, PALETTE[mode], LABELS[mode], marker="o")
            P = td.pivot_table(index="seed", columns="arch", values="test_acc").reindex(columns=archs)
            band(axes[1], range(len(archs)), P.values, "0.3", "test accuracy", marker="s")
            P = td.pivot_table(index="seed", columns="arch", values="kappa_decl").reindex(columns=archs)
            band(axes[2], range(len(archs)), P.values, PALETTE["ball_safe"], r"calibrated $\kappa$", marker="o")
            P = td.pivot_table(index="seed", columns="arch", values="g_hat").reindex(columns=archs)
            band(axes[2], range(len(archs)), P.values, PALETTE["audit"], r"anchor drift $\hat g$", marker="o")
            for ax, lab in zip(axes, ("ACR", "Test accuracy", "Noise / drift")):
                ax.set_xticks(range(len(archs)))
                ax.set_xticklabels(archs, rotation=45, ha="right", fontsize=6)
                ax.set_ylabel(lab)
                ax.legend(fontsize=6)
            fig.suptitle(T(task), y=1.02, fontsize=8)
            fig.tight_layout()
            save(fig, self.store, f"E9_scaling__{task}")

    # ------------------------------------------------------------------ drift
    # ------------------------------------------------------------------ drift
    def drift_diagnostics(self):
        df = self._e1_summary()
        p = df.pivot_table(index=["task", "seed", "strategy"], columns="device",
                           values="g_hat").dropna()
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
        if {"aer", "structured_cal"} <= set(p.columns):
            axes[0].scatter(p["structured_cal"], p["aer"], s=8, color=PALETTE["audit"])
            lim = [0, max(p.max().max(), 1e-3) * 1.1]
            axes[0].plot(lim, lim, "k:", lw=0.8)
            axes[0].set_xlabel(r"$\hat g$ structured (calibrated) model")
            axes[0].set_ylabel(r"$\hat g$ Aer FakeBrisbane")
        g = df[df.strategy == "coverage"]
        for dev, gg in g.groupby("device"):
            axes[1].scatter(gg.kappa_decl, gg.kappa_fit, s=8, label=D(dev))
        lim = [0, max(g.kappa_fit.max(), g.kappa_decl.max()) * 1.1]
        axes[1].plot(lim, lim, "k:", lw=0.8)
        axes[1].set_xlabel(r"declared $\kappa$ (calibration)")
        axes[1].set_ylabel(r"fitted $\kappa$ (anchors, audit)")
        axes[1].legend()
        fig.tight_layout()
        save(fig, self.store, "drift_diagnostics")
