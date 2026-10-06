"""Deployment-device models.

StructuredDevice
    Global depolarizing noise after each of the L layers (contraction gamma =
    (1-p)^L on every Z expectation, since global depolarizing commutes with
    unitaries) followed by per-qubit asymmetric readout error
    e0_i = P(read 1 | 0), e1_i = P(read 0 | 1).  On features this is exactly
        z_dev = a * (gamma * z_sim) + c,  a_i = 1 - e0_i - e1_i,  c_i = e1_i - e0_i.
    Finite-shot estimates are sampled from the exact joint outcome
    distribution (multinomial over 2**q outcomes), not from independent
    per-qubit coins.

AerDevice
    Qiskit Aer simulator of a fake IBM backend (default FakeBrisbane) with
    its full calibrated noise model, transpiled layout and routing.  This is
    the realistic "device" whose noise is *not* of the structured form.

calibration_structured_params
    Maps a backend calibration snapshot onto the structured model for the
    physical qubits actually used by the transpiled circuit.  This mapping is
    a declared model, not a theorem; experiment E2 checks its adequacy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .qiskit_bridge import binding, build_circuit, counts_to_z


# ---------------------------------------------------------------- structured
@dataclass
class StructuredDevice:
    q: int
    n_layers: int
    p_layer: float = 0.0
    e0: np.ndarray | None = None
    e1: np.ndarray | None = None
    name: str = "structured"

    def __post_init__(self):
        self.e0 = np.zeros(self.q) if self.e0 is None else np.asarray(self.e0, float)
        self.e1 = np.zeros(self.q) if self.e1 is None else np.asarray(self.e1, float)

    @property
    def gamma(self) -> float:
        return (1.0 - self.p_layer) ** self.n_layers

    @property
    def a(self) -> np.ndarray:
        return 1.0 - self.e0 - self.e1

    @property
    def c(self) -> np.ndarray:
        return self.e1 - self.e0

    @property
    def kappa(self) -> float:
        """Drift-sensitivity factor: ||diag(gamma*a - 1)||_2 = max_i |1 - gamma a_i|."""
        return float(np.max(np.abs(1.0 - self.gamma * self.a)))

    def expected_z(self, z_sim: torch.Tensor) -> torch.Tensor:
        a = torch.as_tensor(self.a, dtype=z_sim.dtype, device=z_sim.device)
        c = torch.as_tensor(self.c, dtype=z_sim.dtype, device=z_sim.device)
        return a * (self.gamma * z_sim) + c

    def noisy_probs(self, probs: torch.Tensor) -> torch.Tensor:
        """Exact outcome distribution after depolarizing + readout confusion."""
        n = probs.shape[1]
        p = self.gamma * probs + (1 - self.gamma) / n
        b = p.shape[0]
        for i in range(self.q):
            conf = torch.tensor([[1 - self.e0[i], self.e1[i]],
                                 [self.e0[i], 1 - self.e1[i]]], dtype=p.dtype, device=p.device)
            v = p.reshape(b, 2 ** (self.q - i - 1), 2, 2 ** i)
            p = torch.einsum("ab,xhbl->xhal", conf, v).reshape(b, n)
        return p

    def sample_z(self, probs: torch.Tensor, shots: int, rng: np.random.Generator) -> np.ndarray:
        """Finite-shot per-qubit Z estimates from the joint device distribution."""
        p = self.noisy_probs(probs).detach().cpu().double().numpy()
        p = np.clip(p, 0, None)
        p /= p.sum(axis=1, keepdims=True)
        idx = np.arange(p.shape[1])
        sign = np.stack([1 - 2 * ((idx >> i) & 1) for i in range(self.q)], axis=1)
        out = np.empty((p.shape[0], self.q))
        for k in range(p.shape[0]):
            counts = rng.multinomial(shots, p[k])
            out[k] = counts @ sign / shots
        return out

    def describe(self) -> dict:
        return dict(device=self.name, p_layer=self.p_layer, gamma=self.gamma,
                    kappa=self.kappa, e0=self.e0.tolist(), e1=self.e1.tolist())


# ---------------------------------------------------------------- Aer / IBM
def get_fake_backend(name: str = "FakeBrisbane"):
    from qiskit_ibm_runtime import fake_provider
    return getattr(fake_provider, name)()


def transpile_template(q: int, n_layers: int, backend, seed: int = 0, optimization_level: int = 1):
    """Transpile the parameterized circuit once; returns (isa_circuit, enc, w, layout)."""
    from qiskit.transpiler import generate_preset_pass_manager
    qc, enc, w = build_circuit(q, n_layers, measure=True)
    pm = generate_preset_pass_manager(optimization_level=optimization_level,
                                      backend=backend, seed_transpiler=seed)
    isa = pm.run(qc)
    layout = list(isa.layout.final_index_layout()) if isa.layout is not None else list(range(q))
    return isa, enc, w, layout


def _prop(props, qubit, name, default):
    try:
        v = props.qubit_property(qubit, name)
        return float(v[0] if isinstance(v, tuple) else v)
    except Exception:
        return default


def calibration_snapshot(backend, isa_circuit, layout) -> dict:
    """Readout and gate errors relevant to the transpiled circuit."""
    target = backend.target
    snap = dict(backend=getattr(backend, "name", str(backend)), layout=[int(x) for x in layout])
    props = None
    try:
        props = backend.properties()
    except Exception:
        props = None
    e0, e1, sym = [], [], []
    for pq in layout:
        try:
            err = float(target["measure"][(pq,)].error)
        except Exception:
            err = float("nan")
        sym.append(err)
        if props is not None:
            e0.append(_prop(props, pq, "prob_meas1_prep0", err))
            e1.append(_prop(props, pq, "prob_meas0_prep1", err))
        else:
            e0.append(err)
            e1.append(err)
    snap.update(e0=e0, e1=e1, readout_error=sym)
    # accumulate gate errors along the transpiled circuit -> global depolarizing proxy
    log_gamma, n1, n2 = 0.0, 0, 0
    for inst in isa_circuit.data:
        name = inst.operation.name
        if name in ("measure", "barrier", "delay", "reset"):
            continue
        qargs = tuple(isa_circuit.find_bit(qb).index for qb in inst.qubits)
        try:
            err = target[name][qargs].error
        except Exception:
            err = None
        if err is None or not np.isfinite(err):
            continue
        d = 2 ** len(qargs)
        p_dep = min(1.0, err * d / (d - 1))            # average infidelity -> depolarizing prob.
        log_gamma += math.log(max(1e-12, 1.0 - p_dep))
        n1 += len(qargs) == 1
        n2 += len(qargs) == 2
    snap.update(gamma_gates=float(math.exp(log_gamma)), n_1q_gates=n1, n_2q_gates=n2)
    return snap


def calibration_structured_params(snap: dict, q: int, n_layers: int) -> StructuredDevice:
    """Structured device whose gamma and readout errors come from calibration."""
    gamma = snap["gamma_gates"]
    p_layer = 1.0 - gamma ** (1.0 / n_layers)
    return StructuredDevice(q, n_layers, p_layer=p_layer, e0=np.array(snap["e0"]),
                            e1=np.array(snap["e1"]), name="structured_cal")


class AerDevice:
    """Noisy Aer simulation of a fake IBM backend for one (q, L) architecture."""

    def __init__(self, q: int, n_layers: int, backend_name: str = "FakeBrisbane", seed: int = 0):
        from qiskit_aer import AerSimulator
        self.q, self.n_layers, self.name = q, n_layers, f"aer_{backend_name}"
        self.backend = get_fake_backend(backend_name)
        self.isa, self.enc, self.w, self.layout = transpile_template(q, n_layers, self.backend, seed)
        self.snapshot = calibration_snapshot(self.backend, self.isa, self.layout)
        self.active_qubits = len({self.isa.find_bit(qb).index
                                  for inst in self.isa.data for qb in inst.qubits})
        # Density-matrix simulation is exact and fast up to ~10 active qubits;
        # beyond that fall back to trajectory (statevector) simulation.
        method = "density_matrix" if self.active_qubits <= 10 else "statevector"
        self.method = method
        self.sim = AerSimulator.from_backend(self.backend, method=method)
        self.seed = seed

    def sample_z(self, angles: np.ndarray, weights: np.ndarray, shots: int,
                 seed: int | None = None, batch: int = 300) -> np.ndarray:
        circuits = [self.isa.assign_parameters(binding(self.enc, self.w, a, weights))
                    for a in angles]
        out = []
        for s in range(0, len(circuits), batch):
            chunk = circuits[s:s + batch]
            res = self.sim.run(chunk, shots=shots,
                               seed_simulator=None if seed is None else seed + s).result()
            out.extend(counts_to_z(res.get_counts(k), self.q) for k in range(len(chunk)))
        return np.array(out)

    def structured_fit(self) -> StructuredDevice:
        return calibration_structured_params(self.snapshot, self.q, self.n_layers)
