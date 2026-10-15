"""Pre-registered expected-device validation on IBM hardware (final Marrakesh study).

This module is the library form of ``notebooks/03_final_marrakesh_validation.ipynb``.  The
protocol has three steps:

1. **Freeze.**  One candidate per task/seed (``FROZEN_CANDIDATES``) is fixed before any QPU
   submission, a deterministic structured-proxy PGD attack is generated at
   ``attack_radius = 1.10 x proxy_boundary``, and the full plan is written to CSV together with
   its SHA-256 digest.
2. **Measure.**  One Sampler job with three PUBs on the *exact* Stage-1 ISA circuit: PRE clean
   replay, ATTACK, POST clean replay (same shot count per PUB).
3. **Decide.**  With the Hoeffding pad ``s = sqrt(q) sqrt(2 ln(4q/delta) / N)`` (failure
   probability ``delta/2`` per test), an expected-device label flip at the attacked input is
   *confirmed* iff ``min_j (m_yj + c_yj s) < 0``; the clean expected label is confirmed iff
   ``min_j (m_yj - c_yj s) > 0``.  The clean measurement also yields the expected-device lower
   bound of Corollary ``cor:rdev``:  ``r_dev >= [min_j (m_yj / c_yj - s_x) / K_dev]_+``.

Everything that touches torch, Qiskit or IBM Runtime is imported lazily so that the decision
rules, which are pure numpy, can be tested and audited without those dependencies.
"""
from __future__ import annotations

import hashlib
import json
import math
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# One candidate per task/seed, selected from archived Stage-1 data and the structured proxy
# BEFORE the final QPU submission (see docs/PROVENANCE.md for the selection rule; the selection
# script itself was not archived, so these values are the pre-registered input).
FROZEN_CANDIDATES = (
    # task,            seed, point, clean_hw_label, r_product, r_general, proxy_boundary, attack_radius
    ("fashion_sn_ab", 0, 839, 0, 0.021694, 0.010847, 0.712500, 0.783750),
    ("fashion_sn_ab", 1, 951, 1, 0.055179, 0.027589, 0.731250, 0.804375),
    ("fashion_sn_ab", 2, 555, 0, 0.071753, 0.035877, 0.731250, 0.804375),
    ("mnist_3v8",     0, 711, 1, 0.069452, 0.034726, 0.900000, 0.990000),
    ("mnist_3v8",     1, 534, 1, 0.040933, 0.020466, 0.853125, 0.938437),
    ("mnist_3v8",     2, 298, 1, 0.065303, 0.032651, 0.693750, 0.763125),
)
CANDIDATE_COLUMNS = ("task", "seed", "point", "clean_hw_label",
                     "r_product", "r_general", "proxy_boundary", "attack_radius")

ATTACK_RADIUS_FACTOR = 1.10      # attack radius = factor x estimated proxy boundary
PGD_STEPS, PGD_RESTARTS = 80, 6  # proxy attack used to build the frozen plan
SHOTS_FINAL = 8_192              # shots per binding in the executed three-PUB job
SHOTS_HIGHSHOT = 98_304          # shots per binding in the Fashion follow-up job
DELTA_CONFIRM = 0.01             # each confirmation test fails with probability <= DELTA/2


def candidates_frame() -> pd.DataFrame:
    df = pd.DataFrame(list(FROZEN_CANDIDATES), columns=list(CANDIDATE_COLUMNS))
    df["attack_over_general"] = df.attack_radius / df.r_general
    df["attack_over_product"] = df.attack_radius / df.r_product
    return df


def stable_seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


def pgd_seed(task: str, seed: int, point: int) -> int:
    return stable_seed("final-marrakesh", task, seed, point)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------
# decision rules (pure numpy)
# ------------------------------------------------------------------------------------------
def confirmation_pad(q: int, shots: int, delta: float) -> float:
    """l2 Hoeffding pad on a q-vector of <Z> estimates, failure probability delta/2.

    Identical to ``qtcert.certify.hoeffding_pad(q, shots, delta)`` (checked in the tests); it is
    restated here so that the decision rules do not import torch.
    """
    return math.sqrt(q) * math.sqrt(2.0 * math.log(4.0 * q / delta) / shots)


def pairwise_margins(W: np.ndarray, b: np.ndarray, z: np.ndarray, y: int):
    """Margins m_yj = F_y - F_j and coefficients c_yj = ||w_y - w_j|| for every competitor j != y."""
    W, b, z = np.asarray(W, float), np.asarray(b, float), np.asarray(z, float)
    logits = W @ z + b
    others = [j for j in range(W.shape[0]) if j != y]
    m = np.array([logits[y] - logits[j] for j in others])
    c = np.array([np.linalg.norm(W[y] - W[j]) for j in others])
    return logits, m, c


def flip_upper(m: np.ndarray, c: np.ndarray, s: float) -> float:
    """Upper confidence bound on the expected-device margin of label y (negative => confirmed flip)."""
    return float(np.min(np.asarray(m) + np.asarray(c) * s))


def clean_lower(m: np.ndarray, c: np.ndarray, s: float) -> float:
    """Lower confidence bound on the expected-device margin of label y (positive => confirmed)."""
    return float(np.min(np.asarray(m) - np.asarray(c) * s))


def rdev_lower(m: np.ndarray, c: np.ndarray, s_x: float, K_dev: float) -> float:
    """Corollary cor:rdev: certified lower bound on the expected-device robustness radius."""
    ratio = np.asarray(m, float) / np.asarray(c, float)
    return float(max(np.min(ratio - s_x) / K_dev, 0.0))


def analyze_batch(plan: pd.DataFrame, z_pre: np.ndarray, z_atk: np.ndarray, z_post: np.ndarray,
                  heads: dict, shots: int, delta: float = DELTA_CONFIRM) -> pd.DataFrame:
    """Evaluate the PRE / ATTACK / POST feature estimates of the three-PUB job.

    ``heads[(task, seed)] = (W, b)`` is the trained linear head of that model.  Returns one row per
    plan row with sampled and statistically confirmed outcomes and the PRE->POST drift diagnostic.
    """
    q = z_pre.shape[1]
    s = confirmation_pad(q, shots, delta)
    rows = []
    for i, r in enumerate(plan.itertuples(index=False)):
        W, b = heads[(r.task, int(r.seed))]
        y = int(r.label)
        lg_pre, m_pre, c = pairwise_margins(W, b, z_pre[i], y)
        lg_atk, m_atk, _ = pairwise_margins(W, b, z_atk[i], y)
        lg_post, m_post, _ = pairwise_margins(W, b, z_post[i], y)
        se = lambda zz: np.sqrt(np.maximum(0.0, 1.0 - zz ** 2) / shots)
        rows.append(dict(
            task=r.task, seed=int(r.seed), point=int(r.point), label=y,
            r_general=float(r.r_general), r_product=float(r.r_product),
            proxy_boundary=float(r.proxy_boundary), attack_radius=float(r.attack_radius),
            proxy_margin=float(r.proxy_margin),
            pred_pre=int(np.argmax(lg_pre)), pred_attack=int(np.argmax(lg_atk)),
            pred_post=int(np.argmax(lg_post)),
            clean_pre_correct=int(np.argmax(lg_pre)) == y, clean_post_correct=int(np.argmax(lg_post)) == y,
            sampled_attack_flip=int(np.argmax(lg_atk)) != y,
            attack_margin=float(np.min(m_atk)), c_yj=float(c[np.argmin(m_atk)]), s_confirm=s,
            attack_margin_upper=flip_upper(m_atk, c, s),
            confirmed_expected_label_flip=flip_upper(m_atk, c, s) < 0,
            m_pre=float(np.min(m_pre)), pre_margin_lower=clean_lower(m_pre, c, s),
            pre_expected_label_confirmed=clean_lower(m_pre, c, s) > 0,
            m_post=float(np.min(m_post)), post_margin_lower=clean_lower(m_post, c, s),
            post_expected_label_confirmed=clean_lower(m_post, c, s) > 0,
            pre_post_drift_l2=float(np.linalg.norm(z_pre[i] - z_post[i])),
            max_coordinate_diff=float(np.max(np.abs(z_pre[i] - z_post[i]))),
            max_combined_coordinate_se=float(np.max(np.sqrt(se(z_pre[i]) ** 2 + se(z_post[i]) ** 2))),
            attack_over_general=float(r.attack_radius / r.r_general),
            attack_over_product=float(r.attack_radius / r.r_product),
        ))
    return pd.DataFrame(rows)


@dataclass
class Sandwich:
    """Empirical bracket  lower <= r*_dev(x; y) <= upper  for one confirmed point."""
    task: str
    seed: int
    point: int
    lower_general: float
    lower_product: float
    upper: float

    @property
    def gap_general(self) -> float:
        return self.upper / self.lower_general

    @property
    def gap_product(self) -> float:
        return self.upper / self.lower_product


def sandwich(task, seed, point, m_clean, c, s_x, K_general, attack_radius) -> Sandwich:
    """Same-window sandwich from a confirmed attack and the clean margin measured in the same job.

    For q = 4 the conditional product-state constant is K_general / 2 (Corollary cor:kdev).
    """
    lo_g = rdev_lower(np.atleast_1d(m_clean), np.atleast_1d(c), s_x, K_general)
    lo_p = rdev_lower(np.atleast_1d(m_clean), np.atleast_1d(c), s_x, K_general / 2.0)
    return Sandwich(task, int(seed), int(point), lo_g, lo_p, float(attack_radius))


# ------------------------------------------------------------------------------------------
# QPU-facing steps (lazy imports; nothing here runs during tests)
# ------------------------------------------------------------------------------------------
def recover_isa(service, job_id: str):
    """Recover the exact submitted ISA circuit of a Stage-1 job (no re-transpilation).

    Asserts that the input enters only through four local RZ(pi + x_i) operations, which is the
    circuit-level condition used by Lemmas encoder-product / encoder-general.
    """
    job = service.job(job_id)
    qp = job.inputs["quantum_program"]
    items = getattr(qp, "items", None)
    if items is None and isinstance(qp, dict):
        items = qp["items"]
    isa = getattr(items[0], "circuit", None)
    if isa is None and isinstance(items[0], dict):
        isa = items[0]["circuit"]
    if isa is None:
        raise RuntimeError(f"could not recover the ISA circuit from job {job_id}")
    x_ops = []
    for inst in isa.data:
        ptxt = " | ".join(str(p) for p in getattr(inst.operation, "params", []))
        if "x[" in ptxt:
            x_ops.append((inst.operation.name, [isa.find_bit(qb).index for qb in inst.qubits], ptxt))
    if len(x_ops) != 4 or any(name != "rz" for name, _, _ in x_ops):
        raise RuntimeError(f"unexpected encoder structure in recovered ISA circuit: {x_ops}")
    return isa, list(isa.parameters), x_ops


def _param_vector(model, params, angles) -> np.ndarray:
    wts = model.circuit_weights().detach().cpu().numpy()
    by_name = {f"x[{i}]": float(a) for i, a in enumerate(angles)}
    by_name.update({f"w[{i}]": float(w) for i, w in enumerate(wts)})
    missing = [str(p) for p in params if str(p) not in by_name]
    if missing:
        raise RuntimeError(f"missing parameter values for: {missing}")
    return np.array([by_name[str(p)] for p in params], dtype=float)


def build_plan(suite, params, calibration_snapshot: dict, candidates: pd.DataFrame | None = None,
               steps: int = PGD_STEPS, restarts: int = PGD_RESTARTS):
    """Generate the frozen clean/attack inputs offline.  No IBM job is submitted.

    Returns ``(plan, vals_clean, vals_attack)``; the two arrays are parameter bindings in the order
    of ``params`` (the recovered ISA circuit's parameters).
    """
    import torch
    from .attacks import pgd_l2, structured_logit_fn
    from .devices import calibration_structured_params

    cfg = suite.cfg
    decl = calibration_structured_params(calibration_snapshot, cfg.main_q, cfg.main_layers)
    candidates = candidates_frame() if candidates is None else candidates
    rows, vals_clean, vals_attack = [], [], []
    for r in candidates.itertuples(index=False):
        data = suite.data(r.task)
        Xcert = data["Xte"][data["cert_idx"]].astype(np.float64)
        ycert = data["yte"][data["cert_idx"]].astype(int)
        x0 = Xcert[[int(r.point)]]
        model, _ = suite.model(r.task, int(r.seed))
        f_proxy = structured_logit_fn(model, decl)
        with torch.no_grad():
            pred0 = int(f_proxy(torch.tensor(x0, dtype=torch.float64)).argmax(1).item())
        if pred0 != int(r.clean_hw_label) or int(ycert[int(r.point)]) != int(r.clean_hw_label):
            raise RuntimeError(f"proxy/hardware/ground-truth label mismatch for {tuple(r)}")
        seed = pgd_seed(r.task, int(r.seed), int(r.point))
        xa, mg = pgd_l2(f_proxy, x0, np.array([int(r.clean_hw_label)]), np.array([float(r.attack_radius)]),
                        steps=steps, restarts=restarts, seed=seed)
        mg = float(mg[0])
        if not mg < 0:
            raise RuntimeError(f"proxy attack did not flip {r.task} seed={r.seed} point={r.point}: margin={mg}")
        with torch.no_grad():
            a_clean = model.encoder_angles(torch.tensor(x0, dtype=torch.float64)).numpy()[0]
            a_attack = model.encoder_angles(torch.tensor(xa, dtype=torch.float64)).numpy()[0]
        vals_clean.append(_param_vector(model, params, a_clean))
        vals_attack.append(_param_vector(model, params, a_attack))
        rows.append(dict(task=r.task, seed=int(r.seed), point=int(r.point), label=int(r.clean_hw_label),
                         r_product=float(r.r_product), r_general=float(r.r_general),
                         proxy_boundary=float(r.proxy_boundary), attack_radius=float(r.attack_radius),
                         attack_over_general=float(r.attack_radius / r.r_general),
                         attack_over_product=float(r.attack_radius / r.r_product),
                         proxy_margin=mg, x_clean=json.dumps(x0[0].tolist()),
                         x_attack=json.dumps(xa[0].tolist()), pgd_seed=seed))
    return pd.DataFrame(rows), np.stack(vals_clean), np.stack(vals_attack)


def freeze_plan(plan: pd.DataFrame, outdir) -> str:
    """Write the plan and its SHA-256 digest; refuse to overwrite a different frozen plan."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path, digest_path = outdir / "final_batch_plan.csv", outdir / "final_batch_plan.sha256"
    tmp = outdir / "final_batch_plan.csv.tmp"
    plan.to_csv(tmp, index=False)
    new = sha256_file(tmp)
    if digest_path.exists() and digest_path.read_text().strip() != new:
        tmp.unlink()
        raise RuntimeError(f"a different plan is already frozen in {outdir} "
                           f"({digest_path.read_text().strip()} != {new}); refusing to overwrite")
    tmp.replace(path)
    digest_path.write_text(new + "\n")
    return new


def build_pubs(isa, params, *binding_sets):
    """One SamplerPub per binding set, all on the same ISA circuit."""
    from qiskit.primitives import BindingsArray, SamplerPub
    pubs = [SamplerPub(isa, parameter_values=BindingsArray({tuple(params): v})) for v in binding_sets]
    for pub in pubs:
        pub.validate()
    return pubs


def submit_once(sampler, pubs, shots: int, job_id_path, submit: bool = False, dry_run: bool = True):
    """Submit at most once.  An existing job-id file is always reused, never resubmitted.

    ``submit=False`` (default) never contacts the QPU.  ``submit=True, dry_run=True`` asks IBM
    Runtime for a server-side dry run (zero QPU execution) where the client supports it.
    """
    job_id_path = Path(job_id_path)
    if job_id_path.exists():
        return job_id_path.read_text().strip(), False
    if not submit:
        return None, False
    job = sampler.run(pubs, shots=shots, dry_run=dry_run) if dry_run else sampler.run(pubs, shots=shots)
    if dry_run:
        return job, False
    job_id = job.job_id()
    job_id_path.parent.mkdir(parents=True, exist_ok=True)
    job_id_path.write_text(str(job_id) + "\n")
    return job_id, True


def pub_to_z(pub_result, nrows: int, q: int) -> np.ndarray:
    from .qiskit_bridge import counts_to_z
    bit = pub_result.data.meas
    return np.array([counts_to_z(bit.get_counts(loc=i), q) for i in range(nrows)])


# ---------------------------------------------------------------- later-window replay
def replay_bindings(suite, plan: pd.DataFrame, params):
    """Clean/attack parameter bindings rebuilt from the frozen plan's stored inputs (no PGD rerun)."""
    import torch
    clean, attack = [], []
    for r in plan.itertuples(index=False):
        model, _ = suite.model(r.task, int(r.seed))
        X = np.array([json.loads(r.x_clean), json.loads(r.x_attack)], dtype=np.float64)
        with torch.no_grad():
            ang = model.encoder_angles(torch.tensor(X, dtype=torch.float64)).numpy()
        clean.append(_param_vector(model, params, ang[0]))
        attack.append(_param_vector(model, params, ang[1]))
    return np.stack(clean), np.stack(attack)


def compare_replay(orig: pd.DataFrame, new: pd.DataFrame, q: int, shots_orig: int, shots_new: int,
                   delta: float = DELTA_CONFIRM) -> pd.DataFrame:
    """Test whether expected-device margins moved between the original window and a replay.

    ``orig`` and ``new`` hold, per (task, seed, point), the clean margin ``m_pre``, the attack margin
    ``attack_margin`` and ``c_yj``.  Without drift, each window's feature vector is within its
    confirmation pad of the same mean, so |m_new - m_orig| <= c (s_orig + s_new).  The pads are
    Bonferroni-corrected over all 2 x points comparisons, so ``exceeds`` is a simultaneous test.
    """
    keys = ["task", "seed", "point"]
    M = orig[keys + ["m_pre", "attack_margin"]].merge(
        new[keys + ["m_pre", "attack_margin", "c_yj"]], on=keys, suffixes=("_orig", "_new"))
    n_tests = 2 * len(M)
    band = confirmation_pad(q, shots_orig, delta / n_tests) + confirmation_pad(q, shots_new, delta / n_tests)
    for k in ("m_pre", "attack_margin"):
        M[f"{k}_shift"] = M[f"{k}_new"] - M[f"{k}_orig"]
        M[f"{k}_band"] = M["c_yj"] * band
        M[f"{k}_exceeds"] = M[f"{k}_shift"].abs() > M[f"{k}_band"]
    return M
