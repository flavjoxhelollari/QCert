"""The differentiable PyTorch simulator must equal the Qiskit circuit gate for gate (experiment E0)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("qiskit")

from qtcert.devices import StructuredDevice  # noqa: E402
from qtcert.model import HybridQML  # noqa: E402
from qtcert.qiskit_bridge import binding, build_circuit, counts_to_z, exact_z  # noqa: E402


@pytest.mark.parametrize("q,L", [(2, 1), (4, 2), (6, 2)])
def test_torch_matches_qiskit_statevector(q, L):
    torch.manual_seed(q * 10 + L)
    m = HybridQML(8, q, L, 2).double()
    X = torch.randn(5, 8, dtype=torch.float64)
    with torch.no_grad():
        zt, ang = m.features(X).numpy(), m.encoder_angles(X).numpy()
    qc, enc, w = build_circuit(q, L, measure=False)
    wt = m.circuit_weights().numpy()
    for k in range(len(X)):
        np.testing.assert_allclose(exact_z(qc, binding(enc, w, ang[k], wt), q), zt[k], atol=1e-10)


def test_counts_to_z_bit_order():
    # Qiskit keys are big-endian: the rightmost character is qubit 0.
    z = counts_to_z({"0001": 3, "0000": 1}, 4)
    np.testing.assert_allclose(z, [-0.5, 1.0, 1.0, 1.0])


def test_structured_device_analytic_equals_joint_distribution():
    torch.manual_seed(0)
    m = HybridQML(8, 4, 2, 2).double()
    dv = StructuredDevice(4, 2, 0.02, e0=[0.01, 0.02, 0.03, 0.0], e1=[0.04, 0.0, 0.01, 0.02])
    X = torch.randn(20, 8, dtype=torch.float64)
    with torch.no_grad():
        p, z = m.probs(X), m.features(X)
        err = (dv.expected_z(z) - dv.noisy_probs(p) @ m.zsign.double()).abs().max().item()
    assert err < 1e-12
