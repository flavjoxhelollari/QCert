"""Revision figures from the notebook outputs (OUT_ROOT CSVs).

usage: python make_revision_figures.py OUT_ROOT FIG_DIR
Writes revision_tightness.pdf and revision_adaptive_mc.pdf.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT, FIG = Path(sys.argv[1]), Path(sys.argv[2])
FIG.mkdir(parents=True, exist_ok=True)

TASK_NAME = {"mnist_3v8": "MNIST 3 vs 8", "fashion_sn_ab": "Fashion Sn/AB",
             "fashion_p_c": "Fashion P/C", "mnist_358": "MNIST {3,5,8}"}
TASK_ORDER = ["mnist_3v8", "fashion_sn_ab", "fashion_p_c", "mnist_358"]
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # fixed categorical order
BLUE_L, BLUE_D, ORNG_L, ORNG_D = "#84b9f3", "#1b64be", "#f8a77d", "#c4541c"
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


# ------------------------------------------------------------ Figure: tightness
b3 = pd.read_csv(OUT / "B3_tightness_raw.csv")
a5 = pd.read_csv(OUT / "A5_hardware_certificates_local_summary.csv")
f = b3[np.isfinite(b3.r_attack) & (b3.correct == 1) & (b3.r_global > 0)]
tasks = [t for t in TASK_ORDER if t in set(f.task)]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
for k, t in enumerate(tasks):
    g = f[f.task == t]
    for col, ls in (("r_global", "--"), ("r_local", "-")):
        v = np.sort(g.r_attack / g[col])
        ax1.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=CAT[k], lw=1.6, ls=ls)
ax1.axvline(1, color=INK2, lw=0.8, ls=":")
ax1.text(1.06, 0.04, "violation\nboundary", color=INK2, fontsize=6.5, va="bottom")
ax1.set_xscale("log")
ax1.set_xticks([1, 2, 5, 10, 20, 50]); ax1.set_xticklabels(["1", "2", "5", "10", "20", "50"]); ax1.minorticks_off()
ax1.set_xlabel("nearest attack found / certified radius")
ax1.set_ylabel("fraction of inputs")
ax1.set_title("(a) Ideal simulator: attack-to-certificate ratio", loc="left")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=CAT[k], lw=1.6) for k in range(len(tasks))] + \
    [Line2D([], [], color=INK2, lw=1.4, ls="--"), Line2D([], [], color=INK2, lw=1.4, ls="-")]
ax1.legend(h, [TASK_NAME[t] for t in tasks] + ["global $L_\\phi$", "local $L_\\phi(x,r)$"],
           frameon=False, loc="lower right", ncol=1)
clean(ax1)

hw = a5[a5.run == "ibm_marrakesh_20260929"].set_index("task")
order = [t for t in ("mnist_3v8", "fashion_sn_ab") if t in hw.index]
cols = [("ACR_r_vector", "vector, global", BLUE_L), ("ACR_r_vector_local", "vector, local", BLUE_D),
        ("ACR_r_margin", "margin, global", ORNG_L), ("ACR_r_margin_local", "margin, local", ORNG_D)]
w, gap = 0.19, 0.02
for i, t in enumerate(order):
    for j, (c, lab, colr) in enumerate(cols):
        x = i + (j - 1.5) * (w + gap)
        val = hw.loc[t, c]
        ax2.bar(x, val, w, color=colr, label=lab if i == 0 else None, zorder=3)
        ax2.text(x, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=6, color=INK)
ax2.set_xticks(range(len(order)), [TASK_NAME[t] for t in order])
ax2.set_ylabel("ACR (general state constant)")
ax2.set_title("(b) Marrakesh hardware, same shots", loc="left")
ax2.legend(frameon=False, loc="upper left", ncol=2)
ax2.set_ylim(0, max(hw[[c for c, *_ in cols]].max()) * 1.32)
clean(ax2)
ax2.grid(False, axis="x")
fig.tight_layout(w_pad=2.0)
fig.savefig(FIG / "revision_tightness.pdf", bbox_inches="tight")
fig.savefig(FIG / "revision_tightness.png", dpi=200, bbox_inches="tight")

# ------------------------------------------------------------ Figure: adaptive Monte Carlo
b2 = pd.read_csv(OUT / "B2_adaptive_montecarlo_summary.csv")
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.axvspan(0.8, 1.0, color="#eef4fc", zorder=0)
ax.text(0.83, 0.9, "certified\nregime", color=INK2, fontsize=6.5, va="top", transform=ax.get_xaxis_transform())
for k, t in enumerate([t for t in TASK_ORDER if t in set(b2.task)]):
    g = b2[b2.task == t].sort_values("rho")
    ax.plot(g.rho, g.joint_failure_rate, color=CAT[k], lw=2, marker="o", ms=4.5,
            mec="white", mew=1, label=TASK_NAME[t], zorder=3)
    ax.vlines(g.rho, g.joint_failure_rate, g.joint_failure_cp95_upper, color=CAT[k], lw=0.9, zorder=2)
ax.axhline(0.05, color=INK2, lw=0.8, ls="--")
ax.text(0.85, 0.058, r"$\delta_{\rm conf}=0.05$", color=INK2, fontsize=6.5)
ax.set_xscale("log")
ax.set_xlim(0.8, b2.rho.max() * 1.15)
ticks = sorted(set([1, 2, 5, 10, 20, 30]) & set(np.round(b2.rho).astype(int)) | {1})
ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()
ax.set_xlabel(r"attack radius / issued radius $\rho$")
ax.set_ylabel("joint failure rate")
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.12, 0.6))
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "revision_adaptive_mc.pdf", bbox_inches="tight")
fig.savefig(FIG / "revision_adaptive_mc.png", dpi=200, bbox_inches="tight")
print("figures written to", FIG)

# ------------------------------------------------------------ LaTeX numbers and tables
import math

def fl(x, d):            # round down (lower bounds)
    return f"{math.floor(x * 10**d) / 10**d:.{d}f}"

def num(x, d):
    return f"{x:.{d}f}"

def words(n):
    return {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
            9: "nine", 10: "ten"}.get(int(n), str(int(n)))

M = {}
b1s = pd.read_csv(OUT / "B1_four_targets_by_seed.csv")
b1 = pd.read_csv(OUT / "B1_four_targets_summary.csv")
n_tasks, n_seeds = b1s.task.nunique(), b1s.seed.nunique()
pilot = not (n_tasks >= 4 and n_seeds >= 10)
M["NScopeTasks"], M["NScopeSeeds"] = words(n_tasks), words(n_seeds)
pct = lambda v: f"{100 * v:.0f}"
M["BOneNoiseLo"], M["BOneNoiseHi"] = num(b1.matched_ratio_noise_cost_expected.min(), 3), num(b1.matched_ratio_noise_cost_expected.max(), 3)
M["BOneSampSimLo"], M["BOneSampSimHi"] = pct(b1.matched_ratio_sampling_cost_noiseless.min()), pct(b1.matched_ratio_sampling_cost_noiseless.max())
M["BOneSampDevLo"], M["BOneSampDevHi"] = pct(b1.matched_ratio_total.min()), pct(b1.matched_ratio_total.max())
M["BOneMarginLo"], M["BOneMarginHi"] = pct(b1.matched_ratio_margin_gain.min() - 1), pct(b1.matched_ratio_margin_gain.max() - 1)
M["BOneMatchedMin"] = pct((b1.n_matched / b1.n).min())

b2 = pd.read_csv(OUT / "B2_adaptive_montecarlo_summary.csv")
c = b2[b2.rho < 1]
M["BTwoTrials"] = f"{int(c.trials.sum()):,}".replace(",", "{,}")
M["BTwoFailCert"] = str(int(c.joint_fail.sum()))
cpm = c.joint_failure_cp95_upper.max()
cpe = int(math.floor(math.log10(cpm)))
M["BTwoCPCert"] = f"${math.ceil(cpm / 10**cpe * 10) / 10:.1f}\\times10^{{{cpe}}}$"
zero = b2.groupby("rho").joint_fail.sum()
M["BTwoZeroUpTo"] = f"{zero[zero == 0].index.max():g}" if (zero == 0).any() else "1"
M["BTwoFirstFail"] = f"{zero[zero > 0].index.min():g}" if (zero > 0).any() else f"{zero.index.max():g}"
top = b2[b2.rho == b2.rho.max()]
M["BTwoTopRho"] = f"{b2.rho.max():g}"
M["BTwoTopLo"], M["BTwoTopHi"] = pct(top.joint_failure_rate.min()), pct(top.joint_failure_rate.max())
M["BTwoIssueLo"], M["BTwoIssueHi"] = pct(c.issuance_rate.min()), pct(c.issuance_rate.max())

b3 = pd.read_csv(OUT / "B3_tightness_summary.csv")
M["BThreeN"] = f"{int(b3.n.sum()):,}".replace(",", "{,}")
M["BThreeViol"] = str(int(b3.violations.sum()))
M["BThreeGlobLo"], M["BThreeGlobHi"] = num(b3.median_attack_over_global.min(), 1), num(b3.median_attack_over_global.max(), 1)
M["BThreeLocLo"], M["BThreeLocHi"] = num(b3.median_attack_over_local.min(), 1), num(b3.median_attack_over_local.max(), 1)
M["BThreeGainLo"], M["BThreeGainHi"] = num(b3.median_local_over_global.min(), 2), num(b3.median_local_over_global.max(), 2)

b4 = pd.read_csv(OUT / "B4_offline_peranchor_sim_summary.csv")
M["BFourMaxACR"] = num(max(b4.acr_peranchor.max(), 0), 4)
for v, key in (("noise_aware", "Noise"), ("safe", "Safe")):
    r = (b4[b4.variant == v].mean_Ldf_dist / b4[b4.variant == v].mean_margin_over_c)
    M[f"BFour{key}Lo"], M[f"BFour{key}Hi"] = num(r.min(), 1), num(r.max(), 1)

a1 = pd.read_csv(OUT / "A1_spectral_norm_certified.csv")
M["AOneModels"] = str(len(a1))
assert a1.used_is_certified_upper.all(), "a used spectral norm is not certified"
a2 = pd.read_csv(OUT / "A2_isa_noiseless_replay.csv")
M["ATwoJobs"] = str(len(a2))
mx = a2.max_abs_feature_diff.max()
e = int(math.floor(math.log10(mx)))
M["ATwoMaxDiff"] = f"$\\num{{{math.ceil(mx / 10**e * 10) / 10}}}\\times10^{{{e}}}$".replace("\\num{", "{")
a3 = pd.read_csv(OUT / "A3_stress_query_norms.csv")
M["AThreeRatio"] = num(a3.ratio_general.min(), 3)
M["AThreeInside"] = str(int((a3.ratio_general < 1).sum()))
a4 = pd.read_csv(OUT / "A4_offline_peranchor_hardware_summary.csv")
a4 = a4[~a4.run.str.startswith("sim_")]
M["AFourMaxACR"] = num(a4.acr_peranchor.max(), 4)
for v, key in (("noise_aware", "Noise"), ("safe", "Safe")):
    g4 = a4[a4.variant == v]
    r = g4.mean_Ldf_dist / g4.mean_margin_over_c
    M[f"AFour{key}Lo"], M[f"AFour{key}Hi"] = num(r.min(), 1), num(r.max(), 1)
a5 = pd.read_csv(OUT / "A5_hardware_certificates_local_summary.csv")
mk = a5[a5.run == "ibm_marrakesh_20260929"].set_index("task")
for t, s in (("mnist_3v8", "M"), ("fashion_sn_ab", "F")):
    M[f"AFiveVec{s}"] = num(mk.loc[t, "ACR_r_vector"], 4)
    M[f"AFiveVecLoc{s}"] = num(mk.loc[t, "ACR_r_vector_local"], 4)
    M[f"AFiveMar{s}"] = num(mk.loc[t, "ACR_r_margin"], 4)
    M[f"AFiveMarLoc{s}"] = num(mk.loc[t, "ACR_r_margin_local"], 4)
    M[f"AFiveGain{s}"] = num(mk.loc[t, "ACR_r_vector_local"] / mk.loc[t, "ACR_r_vector"], 1)
hw5 = a5[~a5.run.str.startswith("sim_")]
g5 = hw5.ACR_r_vector_local / hw5.ACR_r_vector
M["AFiveGainAllLo"], M["AFiveGainAllHi"] = num(g5.min(), 1), num(g5.max(), 1)
a6 = pd.read_csv(OUT / "A6_confirmed_attack_brackets_local.csv").set_index("task")
for t, s in (("mnist_3v8", "M"), ("fashion_sn_ab", "F")):
    M[f"ASixLoc{s}"] = fl(a6.loc[t, "lower_local"], 4)
    M[f"ASixRatio{s}"] = num(a6.loc[t, "attack_radius"] / math.floor(a6.loc[t, "lower_local"] * 1e4) * 1e4, 1)

for k in [k for k in M if k.startswith(("AFive", "ASixLoc")) and not k.startswith("AFiveGain")]:
    M[k + "t"] = M[k][1:] if M[k].startswith("0.") else M[k]
lines = ["% Generated by make_revision_figures.py from the QCert revision notebook outputs. Do not edit.",
         "\\pilottrue" if pilot else "\\pilotfalse"]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
(FIG / "revision_numbers.tex").write_text("\n".join(lines) + "\n")

# four-target table
rows = []
for t in [t for t in TASK_ORDER if t in set(b1.task)]:
    g = b1[b1.task == t].iloc[0]
    rows.append(f"{TASK_NAME[t].replace('{', '$\\{').replace('}', '\\}$')} & {g.matched_mean_T1:.4f} & {g.matched_mean_T2:.4f} & "
                f"{g.matched_mean_T3:.4f} & \\textbf{{{g.matched_mean_T4:.4f}}} & {g.matched_mean_T4m:.4f} & "
                f"{100 * g.n_matched / g.n:.1f}\\% \\\\")
(FIG / "revision_four_targets_table.tex").write_text(
    "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
    "Task & \\shortstack{T1 exact\\\\simulator} & \\shortstack{T2 sampled\\\\simulator} & "
    "\\shortstack{T3 exact\\\\affine device} & \\shortstack{T4 sampled\\\\affine device} & "
    "\\shortstack{T4 margin\\\\certificate} & Matched \\\\\n\\midrule\n" + "\n".join(rows) +
    "\n\\bottomrule\n\\end{tabular}\n")

# per-processor hardware certificates (archived clean shots)
proc_rows, seen = [], {}
for _, g in a5.iterrows():
    name = g.run.lower()
    if name.startswith("sim"):
        continue
    p = "Marrakesh" if "marrakesh" in name else "Fez" if "fez" in name else "Kingston" if "kingston" in name else g.run
    key = (p, g.task)
    if key in seen and not name.startswith("hw_"):
        continue
    seen[key] = g
for (p, t), g in sorted(seen.items(), key=lambda kv: (["Marrakesh", "Fez", "Kingston"].index(kv[0][0]) if kv[0][0] in ("Marrakesh", "Fez", "Kingston") else 9, kv[0][1] != "mnist_3v8")):
    proc_rows.append(f"{p} & {TASK_NAME[t]} & {num(g.ACR_r_vector, 4)} & {num(g.ACR_r_margin, 4)} & "
                     f"{num(g.ACR_r_vector_local, 4)} & \\textbf{{{num(g.ACR_r_margin_local, 4)}}} \\\\")
(FIG / "revision_processor_certificates_table.tex").write_text(
    "\\begin{tabular}{llcccc}\n\\toprule\n"
    "Processor & Task & \\shortstack{Vector\\\\global $L_\\phi$} & \\shortstack{Margin\\\\global $L_\\phi$} & "
    "\\shortstack{Vector\\\\local $L_\\phi$} & \\shortstack{Margin\\\\local $L_\\phi$} \\\\\n\\midrule\n" +
    "\n".join(proc_rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("numbers and tables written; pilot =", pilot)
