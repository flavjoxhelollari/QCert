"""Recompute every IBM-hardware and architecture-attack number in the paper from archived results.

No QPU, no checkpoints and no torch are needed: everything is derived from the CSV/JSON files in
``results/``.  Each claim records the value printed in ``paper/main_paper.tex`` and the tolerance
implied by its printed precision (half of the last displayed digit).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .final_validation import confirmation_pad, rdev_lower, sha256_file

HW_TAG = "ibm_marrakesh_20260929"
Q = 4
STAGE_SHOTS = 4096
STAGE_BETA = 0.05


@dataclass
class Claim:
    section: str
    name: str
    paper: float
    value: float
    tol: float

    @property
    def ok(self) -> bool:
        return bool(np.isfinite(self.value) and abs(self.value - self.paper) <= self.tol + 1e-12)


def _digits_tol(x: str) -> float:
    """Half of the last displayed digit of a printed number, e.g. '.0352' -> 5e-5."""
    frac = x.split(".")[1] if "." in x else ""
    return 0.5 * 10 ** (-len(frac))


def _claim(section, name, printed: str, value) -> Claim:
    return Claim(section, name, float(printed), float(value), _digits_tol(printed))


def _acr(g: pd.DataFrame, radius: str, correct: str) -> float:
    return float(np.mean(g[radius].to_numpy(float) * g[correct].to_numpy(float)))


def stage_claims(hw: Path) -> list[Claim]:
    C = pd.read_csv(hw / "stage1_certificates.csv")
    out = []
    expect = {  # Table "IBM Marrakesh Stage 1/2 summary" (MNIST, Fashion)
        "mnist_3v8": dict(sim=".1139", gen=".0352", prod=".0704", audit=".0468", acc=".983"),
        "fashion_sn_ab": dict(sim=".1737", gen=".0629", prod=".1258", audit=".1033", acc=".883"),
    }
    for task, e in expect.items():
        g = C[C.task == task]
        prod = _acr(g, "r_online__pure_pairwise", "correct_online")
        # For q=4, K_general = 2 K_product and the numerator is unchanged, so the general-K online
        # radius is exactly half the product-K radius at every point (clipping coincides).
        assert np.allclose(g.diag_K_in_general, 2 * g.diag_K_in_pure)
        out += [_claim("stage1", f"{task} ACR_sim", e["sim"], _acr(g, "r_sim__pure_pairwise", "correct")),
                _claim("stage1", f"{task} ACR_online general-K", e["gen"], prod / 2),
                _claim("stage1", f"{task} ACR_online product-K", e["prod"], prod),
                _claim("stage1", f"{task} ACR_audit", e["audit"], _acr(g, "r_audit__pure_pairwise", "correct")),
                _claim("stage1", f"{task} hardware online accuracy", e["acc"], g.correct_online.mean())]
    V = pd.read_csv(hw / "stage2_validation_raw.csv")
    online = V[V["mode"] == "online"]
    out += [_claim("stage2", "in-radius online stress queries", "104", len(online)),
            _claim("stage2", "label changes among them", "0", int((~online.ok.astype(bool)).sum()))]
    return out


def confidence_sensitivity(hw: Path) -> pd.DataFrame:
    """Appendix table tab:confidence-sensitivity, recomputed from the archived Stage-1 radii.

    The archived product-K online radius was computed at beta=0.05, Q=1, so for every point with a
    positive radius the observed normalized margin is recovered exactly as
    m/c = r * K_product + s_x + s_test.  Points clipped to zero stay clipped under larger pads.
    """
    C = pd.read_csv(hw / "stage1_certificates.csv")
    pad = lambda beta, n_q: math.sqrt(Q) * math.sqrt(2.0 * math.log(4.0 * Q * n_q / beta) / STAGE_SHOTS)
    base = 2.0 * pad(STAGE_BETA, 1)
    rows = []
    for task, g in C.groupby("task"):
        r = g.r_online__pure_pairwise.to_numpy(float)
        mc = np.where(r > 0, r * g.diag_K_in_pure.to_numpy(float) + base, -np.inf)
        ok = g.correct_online.to_numpy(bool)
        Kg = g.diag_K_in_general.to_numpy(float)
        for beta in (0.05, 0.01, 0.001):
            for n_q in (1, 100):
                rg = np.maximum((mc - pad(beta, 1) - pad(beta, n_q)) / Kg, 0.0)
                rows.append(dict(task=task, conf=beta, Q=n_q, s_test=pad(beta, n_q),
                                 acr_online_general=float(np.mean(rg * ok)),
                                 cert_at_002=float(np.mean(ok & (rg > 0.02)))))
    return pd.DataFrame(rows)


def sensitivity_claims(hw: Path) -> list[Claim]:
    T = confidence_sensitivity(hw).set_index(["task", "conf", "Q"])
    printed = {  # task, conf, Q -> (s_test, ACR, Cert@0.02)
        ("fashion_sn_ab", .05, 1): (".106", ".0629", ".817"), ("fashion_sn_ab", .05, 100): (".142", ".0588", ".817"),
        ("fashion_sn_ab", .01, 1): (".120", ".0598", ".817"), ("fashion_sn_ab", .01, 100): (".153", ".0561", ".783"),
        ("fashion_sn_ab", .001, 1): (".138", ".0559", ".783"), ("fashion_sn_ab", .001, 100): (".167", ".0527", ".750"),
        ("mnist_3v8", .05, 1): (".106", ".0352", ".667"), ("mnist_3v8", .05, 100): (".142", ".0314", ".633"),
        ("mnist_3v8", .01, 1): (".120", ".0322", ".633"), ("mnist_3v8", .01, 100): (".153", ".0290", ".617"),
        ("mnist_3v8", .001, 1): (".138", ".0288", ".617"), ("mnist_3v8", .001, 100): (".167", ".0260", ".600"),
    }
    out = []
    for key, (s, a, c) in printed.items():
        row, tag = T.loc[key], f"{key[0]} conf={key[1]} Q={key[2]}"
        out += [_claim("sensitivity", f"{tag} s_test", s, row.s_test),
                _claim("sensitivity", f"{tag} ACR_online,gen", a, row.acr_online_general),
                _claim("sensitivity", f"{tag} Cert@0.02", c, row.cert_at_002)]
    return out


def final_validation_claims(hw: Path) -> list[Claim]:
    fv = hw / "final_validation"
    frozen = (fv / "final_batch_plan.sha256").read_text().strip()
    out = [Claim("final", "plan SHA-256 matches pre-registered digest", 1.0,
                 float(sha256_file(fv / "final_batch_plan.csv") == frozen), 0.0)]
    V = pd.read_csv(fv / "final_validation_results.csv")
    M = pd.read_csv(fv / "final_clean_margin_confirmation.csv")
    H = pd.read_csv(fv / "fashion_highshot_confirmation" / "fashion_highshot_confirmation.csv").iloc[0]
    C = pd.read_csv(hw / "stage1_certificates.csv")

    s8k = confirmation_pad(Q, 8192, 0.01)
    upper = V.attack_margin + V.c_yj * s8k
    out += [_claim("final", "s_confirm (8192 shots, delta=0.01)", "0.08488", s8k),
            _claim("final", "sampled attack flips (of 6)", "6", int(V.sampled_attack_flip.sum())),
            _claim("final", "confirmed expected-device flips (of 6)", "1", int((upper < 0).sum())),
            Claim("final", "archived upper bounds reproduced (max abs err)", 0.0,
                  float(np.max(np.abs(upper - V.attack_margin_upper))), 1e-12),
            _claim("final", "PRE clean labels confirmed (of 6)", "6",
                   int(((M.m_pre - V.c_yj * s8k) > 0).sum())),
            _claim("final", "POST clean labels confirmed (of 6)", "6",
                   int(((M.m_post - V.c_yj * s8k) > 0).sum())),
            _claim("final", "median PRE-POST drift", "0.0204", M.pre_post_drift_l2.median()),
            _claim("final", "max PRE-POST drift", "0.0300", M.pre_post_drift_l2.max())]

    # Appendix table tab:six-candidates: Stage-1 general radius and initial 8192-shot margin UB.
    six = {("fashion_sn_ab", 0): (".0108", "+.3460"), ("fashion_sn_ab", 1): (".0276", "+.3455"),
           ("fashion_sn_ab", 2): (".0359", "+.3072"), ("mnist_3v8", 0): (".0347", "-.0485"),
           ("mnist_3v8", 1): (".0205", "+.4912"), ("mnist_3v8", 2): (".0327", "+.3307")}
    for (t, sd), (rg, ub) in six.items():
        r = V[(V.task == t) & (V.seed == sd)].iloc[0]
        out += [_claim("candidates", f"{t} s{sd}/{int(r.point)} r_gen (Stage 1)", rg, r.r_general),
                _claim("candidates", f"{t} s{sd}/{int(r.point)} initial margin UB", ub,
                       r.attack_margin + r.c_yj * s8k)]
    fash = V[V.task == "fashion_sn_ab"]
    out.append(_claim("candidates", "high-shot follow-up = most negative Fashion attack margin (seed)", "2",
                      int(fash.loc[fash.attack_margin.idxmin(), "seed"])))

    s98k = confirmation_pad(Q, int(H.shots), float(H.delta_confirm))
    out += [_claim("highshot", "s_confirm (98304 shots)", "0.0245", s98k),
            _claim("highshot", "attack margin upper bound", "-0.0135", H.attack_margin + H.c_yj * s98k),
            _claim("highshot", "clean label confirmed", "1", float(H.clean_margin - H.c_yj * s98k > 0)),
            _claim("highshot", "expected-device flip confirmed", "1", float(H.attack_margin + H.c_yj * s98k < 0))]

    K = lambda t, s: float(C[(C.task == t) & (C.seed == s)].diag_K_in_general.iloc[0])
    m = V[(V.task == "mnist_3v8") & (V.seed == 0)].iloc[0]
    m_pre = float(M[(M.task == "mnist_3v8") & (M.seed == 0)].m_pre.iloc[0])
    lo_m = rdev_lower([m_pre], [m.c_yj], s8k, K("mnist_3v8", 0))
    lo_f = rdev_lower([H.clean_margin], [H.c_yj], s98k, K("fashion_sn_ab", 2))
    out += [_claim("sandwich", "MNIST r_dev lower (general K)", ".0468", lo_m),
            _claim("sandwich", "MNIST r_dev lower (product K)", ".0935", 2 * lo_m),
            _claim("sandwich", "MNIST attack radius (upper endpoint)", "0.990", m.attack_radius),
            _claim("sandwich", "MNIST gap general K", "21.2", m.attack_radius / lo_m),
            _claim("sandwich", "MNIST gap product K", "10.6", m.attack_radius / (2 * lo_m)),
            _claim("sandwich", "Fashion r_dev lower (general K)", ".0616", lo_f),
            _claim("sandwich", "Fashion r_dev lower (product K)", ".1233", 2 * lo_f),
            _claim("sandwich", "Fashion attack radius (upper endpoint)", "0.804", H.attack_radius),
            _claim("sandwich", "Fashion gap general K", "13.1", H.attack_radius / lo_f),
            _claim("sandwich", "Fashion gap product K", "6.5", H.attack_radius / (2 * lo_f)),
            _claim("sandwich", "familywise bound, 7 attack-side tests x delta/2", "0.035", 7 * 0.01 / 2)]
    return out


def architecture_claims(results: Path) -> list[Claim]:
    raw = pd.read_csv(results / "followup" / "architecture_attack_radii_raw.csv")
    pos = raw[raw.online_radius > 0]
    out = []
    for (t, q, L), g in pos.groupby(["task", "q", "L"]):
        if t == "fashion_sn_ab" or q >= 6:
            out.append(_claim("architecture", f"{t} (q={q},L={L}) attacks found on positive-certified points",
                              "0", int(g.attack_found.sum())))
    for (q, L), found, n, mn, med in (((4, 2), "12", "280", "7.98", "31.9"), ((4, 4), "7", "267", "9.53", "33.3")):
        g = pos[(pos.task == "mnist_3v8") & (pos.q == q) & (pos.L == L)]
        f = g[g.attack_found.astype(bool)]
        out += [_claim("architecture", f"mnist_3v8 (q={q},L={L}) attacks found", found, len(f)),
                _claim("architecture", f"mnist_3v8 (q={q},L={L}) eligible points", n, len(g)),
                _claim("architecture", f"mnist_3v8 (q={q},L={L}) min attack/cert ratio", mn,
                       f.ratio_attack_to_cert.min()),
                _claim("architecture", f"mnist_3v8 (q={q},L={L}) median attack/cert ratio", med,
                       f.ratio_attack_to_cert.median())]
    return out


def all_claims(results="results") -> list[Claim]:
    results = Path(results)
    hw = results / HW_TAG
    return (stage_claims(hw) + sensitivity_claims(hw) + final_validation_claims(hw)
            + architecture_claims(results))


def report(claims: list[Claim]) -> str:
    lines = [f"{'':2} {'section':13} {'claim':66} {'paper':>9} {'recomputed':>12}"]
    for c in claims:
        lines.append(f"{'ok' if c.ok else '!!':2} {c.section:13} {c.name[:66]:66} {c.paper:>9.4g} {c.value:>12.6g}")
    n_bad = sum(not c.ok for c in claims)
    lines.append(f"\n{len(claims) - n_bad}/{len(claims)} claims reproduced from archived results.")
    return "\n".join(lines)
