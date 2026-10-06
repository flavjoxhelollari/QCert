import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtcert import final_validation as fv

RESULTS = Path(__file__).resolve().parents[1] / "results" / "ibm_marrakesh_20260929" / "final_validation"


def test_pad_matches_certify_hoeffding_pad():
    certify = pytest.importorskip("qtcert.certify")
    for q, n, d in ((4, 8192, 0.01), (4, 98_304, 0.01), (6, 4096, 0.05)):
        assert fv.confirmation_pad(q, n, d) == pytest.approx(certify.hoeffding_pad(q, n, d), rel=0, abs=1e-15)
    assert fv.confirmation_pad(4, 8192, 0.01) == pytest.approx(0.08488134473378872, abs=1e-15)


def test_frozen_candidates_match_archived_plan():
    plan = pd.read_csv(RESULTS / "final_batch_plan.csv")
    cand = fv.candidates_frame()
    for col in ("task", "seed", "point"):
        assert list(plan[col]) == list(cand[col])
    assert list(plan.label) == list(cand.clean_hw_label)
    np.testing.assert_allclose(plan.attack_radius, cand.attack_radius)
    np.testing.assert_allclose(plan.attack_radius, fv.ATTACK_RADIUS_FACTOR * cand.proxy_boundary, atol=1e-6)
    # the deterministic PGD seeds are reproduced from (task, seed, point) alone
    assert [fv.pgd_seed(t, s, p) for t, s, p in zip(plan.task, plan.seed, plan.point)] == list(plan.pgd_seed)
    # every frozen attack crosses the proxy decision boundary
    assert (plan.proxy_margin < 0).all()


def test_frozen_candidates_consistent_with_stage1_certificates():
    """Selection-rule preconditions that are checkable from archived Stage-1 data."""
    C = pd.read_csv(RESULTS.parent / "stage1_certificates.csv")
    for r in fv.candidates_frame().itertuples():
        c = C[(C.task == r.task) & (C.seed == r.seed) & (C.point == r.point)]
        assert len(c) == 1
        c = c.iloc[0]
        assert int(c.y_true) == int(c.y_online) == r.clean_hw_label     # hardware label is correct
        assert c.r_online__pure_pairwise == pytest.approx(r.r_product, abs=5e-7)
        assert r.r_general == pytest.approx(r.r_product / 2, abs=1e-6)  # q=4: K_general = 2 K_product
        assert r.r_general > 0


def test_plan_digest():
    digest = (RESULTS / "final_batch_plan.sha256").read_text().strip()
    assert fv.sha256_file(RESULTS / "final_batch_plan.csv") == digest


def _binary_head():
    W = np.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]])
    return W, np.zeros(2)


def test_decision_rules_on_binary_head():
    W, b = _binary_head()          # m_01 = 2 z_0, c_01 = 2
    s = 0.05
    _, m, c = fv.pairwise_margins(W, b, np.array([0.2, 0, 0, 0]), y=0)
    assert m[0] == pytest.approx(0.4) and c[0] == pytest.approx(2.0)
    assert fv.clean_lower(m, c, s) == pytest.approx(0.3)
    assert fv.rdev_lower(m, c, s_x=s, K_dev=2.0) == pytest.approx((0.2 - 0.05) / 2.0)
    _, m_flip, _ = fv.pairwise_margins(W, b, np.array([-0.06, 0, 0, 0]), y=0)
    assert fv.flip_upper(m_flip, c, s) == pytest.approx(-0.02)          # confirmed
    _, m_weak, _ = fv.pairwise_margins(W, b, np.array([-0.04, 0, 0, 0]), y=0)
    assert fv.flip_upper(m_weak, c, s) > 0                               # sampled flip only
    assert fv.rdev_lower(m_weak, c, s_x=s, K_dev=2.0) == 0.0            # clipped


def test_analyze_batch_reproduces_archived_columns():
    W, b = _binary_head()
    plan = pd.DataFrame([dict(task="t", seed=0, point=1, label=0, r_general=0.01, r_product=0.02,
                              proxy_boundary=0.5, attack_radius=0.55, proxy_margin=-0.1)])
    z_pre = np.array([[0.30, 0.1, 0.0, 0.0]])
    z_post = np.array([[0.29, 0.1, 0.0, 0.0]])
    z_atk = np.array([[-0.20, 0.1, 0.0, 0.0]])
    out = fv.analyze_batch(plan, z_pre, z_atk, z_post, {("t", 0): (W, b)}, shots=8192, delta=0.01)
    r = out.iloc[0]
    s = fv.confirmation_pad(4, 8192, 0.01)
    assert r.sampled_attack_flip and r.confirmed_expected_label_flip
    assert r.attack_margin_upper == pytest.approx(-0.4 + 2.0 * s)
    assert r.pre_expected_label_confirmed and r.post_expected_label_confirmed
    assert r.pre_post_drift_l2 == pytest.approx(0.01)
    assert r.attack_over_general == pytest.approx(55.0)


class _ExplodingSampler:
    def run(self, *a, **k):
        raise AssertionError("the QPU must not be contacted")


def test_submit_once_never_resubmits(tmp_path):
    p = tmp_path / "job_id.txt"
    assert fv.submit_once(_ExplodingSampler(), [], 8192, p, submit=False) == (None, False)
    p.write_text("existing-job\n")
    assert fv.submit_once(_ExplodingSampler(), [], 8192, p, submit=True, dry_run=False) == ("existing-job", False)


def test_freeze_plan_refuses_to_overwrite(tmp_path):
    a = pd.DataFrame(dict(x=[1, 2]))
    digest = fv.freeze_plan(a, tmp_path)
    assert fv.freeze_plan(a, tmp_path) == digest              # idempotent
    with pytest.raises(RuntimeError):
        fv.freeze_plan(pd.DataFrame(dict(x=[1, 3])), tmp_path)
    assert fv.sha256_file(tmp_path / "final_batch_plan.csv") == digest


def test_sandwich_product_constant_halves_gap():
    sw = fv.sandwich("t", 0, 1, m_clean=3.5, c=7.5, s_x=0.08, K_general=8.0, attack_radius=0.99)
    assert sw.lower_product == pytest.approx(2 * sw.lower_general)
    assert sw.gap_product == pytest.approx(sw.gap_general / 2)
    assert math.isfinite(sw.gap_general)


def test_replay_comparison_identity_and_shot_recovery():
    import numpy as np
    import pandas as pd
    from qtcert import final_validation as fv
    d = "results/ibm_marrakesh_20260929/final_validation/"
    orig = pd.read_csv(d + "final_validation_results.csv").merge(
        pd.read_csv(d + "final_clean_margin_confirmation.csv")[["task", "seed", "point", "m_pre"]],
        on=["task", "seed", "point"])
    s = orig["s_confirm"].iloc[0]
    assert int(round(2 * np.log(4 * 4 / fv.DELTA_CONFIRM) * 4 / s ** 2)) == 8192
    M = fv.compare_replay(orig, orig, 4, 8192, 8192)
    assert len(M) == 6 and not M["m_pre_exceeds"].any() and not M["attack_margin_exceeds"].any()
    shifted = orig.assign(m_pre=orig["m_pre"] + 5 * orig["c_yj"])
    assert fv.compare_replay(orig, shifted, 4, 8192, 8192)["m_pre_exceeds"].all()
