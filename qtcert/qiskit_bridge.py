"""Qiskit circuits that mirror HybridQML gate-for-gate, plus count decoding."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector


def build_circuit(q: int, n_layers: int, measure: bool = True, barrier_after_encoder: bool = True):
    """Parameterized circuit; returns (circuit, encoder_params, weight_params).

    ``barrier_after_encoder`` is enabled for future hardware runs so transpilation cannot
    optimize trainable ansatz gates across the input-encoding boundary.  It does not change
    the logical unitary and is not used retroactively to justify previously executed jobs.
    """
    enc = ParameterVector("x", q)
    w = ParameterVector("w", n_layers * q * 2)
    qc = QuantumCircuit(q)
    for i in range(q):
        qc.ry(enc[i], i)
    if barrier_after_encoder:
        qc.barrier()
    for layer in range(n_layers):
        for i in range(q):
            k = (layer * q + i) * 2
            qc.ry(w[k], i)
            qc.rz(w[k + 1], i)
        for i in range(q - 1):
            qc.cx(i, i + 1)
        if q > 2:
            qc.cx(q - 1, 0)
    if measure:
        qc.measure_all()
    return qc, enc, w


def binding(enc, w, angles: np.ndarray, weights: np.ndarray) -> dict:
    d = {p: float(v) for p, v in zip(enc, angles)}
    d.update({p: float(v) for p, v in zip(w, weights)})
    return d


def counts_to_z(counts: dict, q: int) -> np.ndarray:
    """Per-qubit <Z> estimates from a counts dict (Qiskit big-endian keys)."""
    z = np.zeros(q)
    total = 0
    for key, c in counts.items():
        bits = key.replace(" ", "")[::-1]
        total += c
        for i in range(q):
            z[i] += c if bits[i] == "0" else -c
    return z / max(total, 1)


def exact_z(qc_nomeas: QuantumCircuit, bind: dict, q: int) -> np.ndarray:
    from qiskit.quantum_info import Statevector
    sv = Statevector(qc_nomeas.assign_parameters(bind))
    p = np.abs(sv.data) ** 2
    idx = np.arange(p.size)
    return np.array([np.sum(p * (1 - 2 * ((idx >> i) & 1))) for i in range(q)])
