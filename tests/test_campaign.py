import numpy as np
import pandas as pd

from qtcert import campaign

ARCH = "results/ibm_marrakesh_20260929"


def _window(rng, mu, shots):
    # finite-shot estimate of each +-1 Pauli expectation
    p = (1 + mu) / 2
    z = 2 * rng.binomial(shots, p) / shots - 1
    n = len(mu)
    return pd.DataFrame(dict(task="t", seed=0, role="clean", point=np.arange(n),
                             z0=z[:, 0], z1=z[:, 1], z2=z[:, 2], z3=z[:, 3]))


def test_drift_null_is_calibrated_and_detects_shift():
    rng = np.random.default_rng(0)
    mu = rng.uniform(-0.8, 0.8, size=(60, 4))
    w = {f"w{k}": _window(rng, mu, 4096) for k in range(3)}
    D = campaign.drift_test(w, q=4, shots=4096)
    assert len(D) == 120 and not D["exceeds"].any()
    w["w2"] = _window(rng, np.clip(mu + 0.15, -1, 1), 4096)
    assert campaign.drift_test(w, q=4, shots=4096).query("window=='w2'")["exceeds"].mean() > 0.9


def test_label_agreement_identical_windows():
    C = pd.read_csv(f"{ARCH}/stage1_certificates.csv")
    A = campaign.label_agreement({"a": C, "b": C})
    assert (A["label_agreement"] == 1).all() and (A["mean_radius_range"] == 0).all()


def test_summary_reproduces_paper_stress_counts():
    acr = pd.DataFrame(dict(task=["mnist_3v8", "fashion_sn_ab"], acr_sim=[0.1, 0.2]))
    S = campaign.summarize_run("x", "ibm_marrakesh", acr, pd.read_csv(f"{ARCH}/stage2_validation_by_seed.csv"))
    assert S["stress_queries"].sum() == 104 and S["stress_violations"].sum() == 0
    assert "ibm\\_marrakesh" in campaign.latex_rows(S, ["backend", "task", "acr_sim"])


def test_budget():
    b = campaign.circuit_budget(6, 12, 20, 4096)
    assert b["circuits"] == 264
